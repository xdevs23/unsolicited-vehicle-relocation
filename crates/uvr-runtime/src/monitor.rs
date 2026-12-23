// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use serde::Serialize;
use uvr_actor::{ActorHandle, AskError, ReactorHandle};
use uvr_runtime_core::{
    AudioPlaybackTelemetry, DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent,
    ShaderCompileActivity, TelemetrySink,
};

use crate::monitor_actor::{
    HudMetricsSample, MonitorCmd, MonitorReactorInit, spawn_monitor_reactor,
};
use crate::monitor_client::MonitorClientHandle;
use crate::monitor_metrics::{ActiveShaderCompile, DxCounters, IoCounters};
use crate::monitor_missing::{
    MissingApiFlushCmd, MissingApiKey, spawn_missing_api_flusher, write_missing_api_snapshot,
};
use crate::monitor_socket::MonitorSocketServer;

#[derive(Debug, Clone)]
pub(crate) struct MonitorConfig {
    pub(crate) socket_path: Option<PathBuf>,
    pub(crate) missing_apis_path: Option<PathBuf>,
    pub(crate) env_dx_trace: bool,
    pub(crate) hud_visible: bool,
}

#[derive(Serialize)]
struct DxTraceMessage<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    t_ms: u64,
    op: &'a str,
    handle: u64,
    args: [u64; 3],
}

pub struct LiveMonitor {
    pub(crate) client: MonitorClientHandle,
    env_dx_trace: bool,
    hud_visible: Arc<AtomicBool>,
    metrics_active: Arc<AtomicBool>,
    dx_trace_subscribers: Arc<AtomicUsize>,
    flusher: Option<ActorHandle<MissingApiFlushCmd>>,
    actor: Option<ReactorHandle<MonitorCmd>>,
    socket: Option<MonitorSocketServer>,
}

impl LiveMonitor {
    #[must_use]
    pub fn start_from_env() -> Arc<Self> {
        let state_dir = env::var_os("UVR_STATE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let socket_path = env::var_os("UVR_MONITOR_SOCKET")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| state_dir.as_ref().map(|dir| dir.join("monitor.sock")));
        let missing_apis_path = state_dir
            .as_ref()
            .map(|dir| dir.join("logs").join("missing-apis.json"));
        let env_dx_trace = env::var("UVR_DX_TRACE").is_ok_and(|raw| {
            let trimmed = raw.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        });
        let hud_visible = match env::var("UVR_HUD") {
            Ok(raw) => {
                let trimmed = raw.trim();
                !(trimmed == "0" || trimmed.eq_ignore_ascii_case("false"))
            }
            Err(_) => {
                env::var_os("UVR_WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty())
                    || env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty())
            }
        };
        Self::start(MonitorConfig {
            socket_path,
            missing_apis_path,
            env_dx_trace,
            hud_visible,
        })
    }

    #[must_use]
    pub(crate) fn start(config: MonitorConfig) -> Arc<Self> {
        let started_at = Instant::now();
        let initial_active = config.hud_visible || config.env_dx_trace;
        let dx = Arc::new(DxCounters::default());
        let io = Arc::new(IoCounters::default());
        let hud_visible = Arc::new(AtomicBool::new(config.hud_visible));
        let metrics_active = Arc::new(AtomicBool::new(initial_active));
        let dx_trace_subscribers = Arc::new(AtomicUsize::new(0));

        let flusher = if config.missing_apis_path.is_some() {
            match spawn_missing_api_flusher() {
                Ok(handle) => Some(handle),
                Err(err) => {
                    eprintln!("uvr-runtime: missing-API flush actor unavailable: {err}");
                    None
                }
            }
        } else {
            None
        };

        let actor = match spawn_monitor_reactor(MonitorReactorInit {
            dx: Arc::clone(&dx),
            env_dx_trace: config.env_dx_trace,
            hud_visible_initial: config.hud_visible,
            hud_visible_mirror: Arc::clone(&hud_visible),
            metrics_active: Arc::clone(&metrics_active),
            dx_trace_subscribers: Arc::clone(&dx_trace_subscribers),
            missing_apis_path: config.missing_apis_path,
            flusher: flusher.clone(),
        }) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-runtime: live monitor actor unavailable: {err}");
                None
            }
        };

        let client = MonitorClientHandle::new(
            started_at,
            dx,
            io,
            actor.as_ref().map(ReactorHandle::downgrade),
        );

        let socket = match (config.socket_path, actor.as_ref()) {
            (Some(socket_path), Some(_)) => {
                match MonitorSocketServer::spawn(client.clone(), socket_path) {
                    Ok(server) => Some(server),
                    Err(err) => {
                        eprintln!("uvr-runtime: live monitor socket unavailable: {err}");
                        None
                    }
                }
            }
            _ => None,
        };

        Arc::new(Self {
            client,
            env_dx_trace: config.env_dx_trace,
            hud_visible,
            metrics_active,
            dx_trace_subscribers,
            flusher,
            actor,
            socket,
        })
    }

    #[must_use]
    pub(crate) fn is_hud_visible(&self) -> bool {
        self.hud_visible.load(Ordering::Acquire)
    }

    #[must_use]
    pub(crate) fn phase_counters(
        &self,
    ) -> (
        Arc<crate::monitor_metrics::DxCounters>,
        Arc<crate::monitor_metrics::IoCounters>,
    ) {
        self.client.phase_counters()
    }

    pub(crate) fn set_hud_visible(&self, visible: bool) {
        let Some(actor) = &self.actor else {
            eprintln!("uvr-runtime: cannot update HUD visibility: monitor actor unavailable");
            return;
        };
        if let Err(err) = actor.ask(|reply| MonitorCmd::SetHudVisible { visible, reply }) {
            eprintln!("uvr-runtime: failed updating HUD visibility: {err}");
        }
    }

    pub(crate) fn poll_hud_sample_at(&self, now: Instant) -> Option<HudMetricsSample> {
        let actor = self.actor.as_ref()?;
        match actor.ask(|reply| MonitorCmd::PollHudSample {
            totals: Box::new(self.client.totals_at(now)),
            reply,
        }) {
            Ok(sample) => Some(sample),
            Err(err) => {
                eprintln!("uvr-runtime: failed polling HUD metrics sample: {err}");
                None
            }
        }
    }

    pub(crate) fn record_missing_api_on_first_seen(
        &self,
        event: MissingApiEvent<'_>,
        on_first_seen: impl FnOnce(),
    ) {
        let Some(actor) = &self.actor else {
            return;
        };
        let key = MissingApiKey::from_event(event);
        let now_ms = self.client.elapsed_ms();
        match actor.ask(|reply| MonitorCmd::RecordMissingApi {
            key,
            now_ms,
            reply: Some(reply),
        }) {
            Ok(true) => on_first_seen(),
            Ok(false) => {}
            Err(err) => {
                eprintln!("uvr-runtime: failed recording missing API: {err}");
            }
        }
    }

    pub fn shutdown(&self) {
        if let Some(socket) = &self.socket {
            socket.shutdown();
        }
        let mut final_snapshot = None;
        if let Some(actor) = &self.actor {
            if !actor.is_closed() {
                match actor.ask(|reply| MonitorCmd::ShutdownFlush { reply }) {
                    Ok(snapshot) => {
                        final_snapshot = snapshot;
                    }
                    Err(AskError::ActorStopped) => {}
                    Err(err) => {
                        eprintln!("uvr-runtime: failed flushing monitor on shutdown: {err}");
                    }
                }
            }
            if let Err(err) = actor.stop_and_wait() {
                eprintln!("uvr-runtime: failed stopping monitor reactor: {err}");
            }
        }
        if let Some(flusher) = &self.flusher {
            if !flusher.is_closed() {
                match flusher.ask(|reply| MissingApiFlushCmd::FlushAndSync {
                    snapshot: final_snapshot.take(),
                    reply,
                }) {
                    Ok(()) | Err(AskError::ActorStopped) => {}
                    Err(err) => {
                        eprintln!("uvr-runtime: failed draining missing-API flusher: {err}");
                    }
                }
            }
            if let Err(err) = flusher.stop_and_wait() {
                eprintln!("uvr-runtime: failed stopping missing-API flusher: {err}");
            }
        }
        if let Some(snapshot) = final_snapshot {
            write_missing_api_snapshot(&snapshot);
        }
    }
}

impl Drop for LiveMonitor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl TelemetrySink for LiveMonitor {
    fn metrics_enabled(&self) -> bool {
        self.metrics_active.load(Ordering::Relaxed)
    }

    fn record_dx_metric(&self, kind: DxMetricKind, count: u64) {
        if !matches!(kind, DxMetricKind::ShaderCompileDone) && !self.metrics_enabled() {
            return;
        }
        self.client.dx().record(kind, count);
    }

    fn dx_trace_enabled(&self) -> bool {
        self.metrics_enabled()
            && (self.env_dx_trace || self.dx_trace_subscribers.load(Ordering::Relaxed) > 0)
    }

    fn record_dx_trace(&self, event: DxTraceEvent<'_>) {
        let has_subscribers = self.dx_trace_subscribers.load(Ordering::Acquire) > 0;
        if !self.env_dx_trace && !has_subscribers {
            return;
        }
        let message = DxTraceMessage {
            msg_type: "dx_trace",
            t_ms: self.client.elapsed_ms(),
            op: event.op,
            handle: event.handle,
            args: [event.arg0, event.arg1, event.arg2],
        };
        let line = match serde_json::to_string(&message) {
            Ok(line) => line,
            Err(err) => {
                eprintln!("uvr-runtime: failed serializing dx trace message: {err}");
                return;
            }
        };
        if self.env_dx_trace {
            eprintln!("{line}");
        }
        if !has_subscribers {
            return;
        }
        if let Some(actor) = &self.actor
            && let Err(err) = actor.tell(MonitorCmd::PublishDxTrace {
                line: Arc::from(line),
            })
        {
            eprintln!("uvr-runtime: failed publishing dx trace: {err}");
        }
    }

    fn record_io(&self, kind: IoMetricKind, ops: u64, bytes: u64) {
        if !matches!(kind, IoMetricKind::InflightDone) && !self.metrics_enabled() {
            return;
        }
        self.client.io().record(kind, ops, bytes);
    }

    fn record_io_file(&self, path: &str, bytes: u64) {
        if !self.metrics_enabled() {
            return;
        }
        if let Some(actor) = &self.actor
            && let Err(err) = actor.tell(MonitorCmd::RecordIoFile {
                path: path.to_owned(),
                bytes,
                now_ms: self.client.elapsed_ms(),
            })
        {
            eprintln!("uvr-runtime: failed recording io file: {err}");
        }
    }

    fn record_audio_playback(&self, playback: AudioPlaybackTelemetry) {
        self.client.audio().record(playback);
    }

    fn record_missing_api(&self, event: MissingApiEvent<'_>) {
        if !self.metrics_enabled() {
            return;
        }
        let Some(actor) = &self.actor else {
            return;
        };
        let key = MissingApiKey::from_event(event);
        let now_ms = self.client.elapsed_ms();
        if let Err(err) = actor.tell(MonitorCmd::RecordMissingApi {
            key,
            now_ms,
            reply: None,
        }) {
            eprintln!("uvr-runtime: failed recording missing API: {err}");
        }
    }

    fn set_shader_compile_activity(&self, token: u64, activity: Option<ShaderCompileActivity>) {
        if activity.is_some() && !self.metrics_enabled() {
            return;
        }
        let entry = activity.map(|activity| ActiveShaderCompile {
            activity,
            started_at: Instant::now(),
        });
        if let Some(actor) = &self.actor
            && let Err(err) = actor.tell(MonitorCmd::SetShaderCompileActivity {
                token,
                activity: entry,
            })
        {
            eprintln!("uvr-runtime: failed recording shader compile activity: {err}");
        }
    }
}
