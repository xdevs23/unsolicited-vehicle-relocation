// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use uvr_actor::{
    ActorHandle, DrainPushError, DrainSender, Flow, Intake, ReactorBackend, ReactorHandle,
    ReactorWaker, ReplySender, SpawnError, spawn_reactor,
};

use crate::monitor_hud::u64_to_f64;
use crate::monitor_metrics::{
    ActiveShaderCompile, DxCounters, DxTotals, IoTotals, MetricsSnapshot, MissingApiEntryJson,
    MonitorMetricsInput, RateBaseline, RecentFileEntry, assemble_metrics_snapshot,
};
use crate::monitor_missing::{
    MissingApiFlushCmd, MissingApiKey, MissingApiSnapshot, MissingApiStore,
};
use crate::reactor_wake::EventFdWaker;

const RECENT_FILES_CAPACITY: usize = 32;
const MISSING_API_FLUSH_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Debug)]
pub(crate) enum MonitorStartError {
    EventFd { source: io::Error },
    Spawn(SpawnError),
}

impl fmt::Display for MonitorStartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EventFd { source } => {
                write!(f, "failed creating monitor wake eventfd: {source}")
            }
            Self::Spawn(err) => write!(f, "failed spawning monitor reactor: {err}"),
        }
    }
}

impl Error for MonitorStartError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::EventFd { source } => Some(source),
            Self::Spawn(err) => Some(err),
        }
    }
}

pub(crate) struct HudMetricsSample {
    pub(crate) prev_baseline: Option<RateBaseline>,
    pub(crate) snapshot: MetricsSnapshot,
    pub(crate) active_shader_compile: Option<ActiveShaderCompile>,
    pub(crate) missing_apis: Vec<MissingApiEntryJson>,
    pub(crate) last_present_at_ms: Option<u64>,
    pub(crate) last_frame_interval_ms: Option<f64>,
}

pub(crate) enum MonitorCmd {
    SetHudVisible {
        visible: bool,
        reply: ReplySender<()>,
    },
    AddSocketClient {
        reply: ReplySender<()>,
    },
    RemoveSocketClient {
        reply: ReplySender<()>,
    },
    SubscribeDxTrace {
        id: u64,
        sender: DrainSender<Arc<str>>,
        waker: EventFdWaker,
        reply: ReplySender<()>,
    },
    UnsubscribeDxTrace {
        id: u64,
        reply: ReplySender<()>,
    },
    PublishDxTrace {
        line: Arc<str>,
    },
    RecordIoFile {
        path: String,
        bytes: u64,
        now_ms: u64,
    },
    RecordMissingApi {
        key: MissingApiKey,
        now_ms: u64,
        reply: Option<ReplySender<bool>>,
    },
    SetShaderCompileActivity {
        token: u64,
        activity: Option<ActiveShaderCompile>,
    },
    SnapshotRecentAndMissing {
        reply: ReplySender<(Vec<RecentFileEntry>, usize, u64)>,
    },
    MissingApisSnapshot {
        reply: ReplySender<Vec<MissingApiEntryJson>>,
    },
    PollHudSample {
        t_ms: u64,
        dx: DxTotals,
        io: IoTotals,
        dx_trace_dropped: u64,
        reply: ReplySender<HudMetricsSample>,
    },
    ShutdownFlush {
        reply: ReplySender<Option<MissingApiSnapshot>>,
    },
}

struct TraceSubscriber {
    id: u64,
    sender: DrainSender<Arc<str>>,
    waker: EventFdWaker,
}

enum MonitorEvent {
    FlushMissingApis,
}

pub(crate) struct MonitorReactorInit {
    pub(crate) dx: Arc<DxCounters>,
    pub(crate) env_dx_trace: bool,
    pub(crate) hud_visible_initial: bool,
    pub(crate) hud_visible_mirror: Arc<AtomicBool>,
    pub(crate) metrics_active: Arc<AtomicBool>,
    pub(crate) dx_trace_subscribers: Arc<AtomicUsize>,
    pub(crate) missing_apis_path: Option<PathBuf>,
    pub(crate) flusher: Option<ActorHandle<MissingApiFlushCmd>>,
}

struct MonitorReactor {
    waker: EventFdWaker,
    dx: Arc<DxCounters>,
    env_dx_trace: bool,
    hud_visible: bool,
    hud_visible_mirror: Arc<AtomicBool>,
    socket_clients: usize,
    metrics_active: Arc<AtomicBool>,
    active: bool,
    dx_trace_subscribers: Arc<AtomicUsize>,
    hud_baseline: Option<RateBaseline>,
    last_present_count: u64,
    last_present_at_ms: Option<u64>,
    last_frame_interval_ms: Option<f64>,
    active_shader_compiles: Vec<(u64, ActiveShaderCompile)>,
    trace_sinks: Vec<TraceSubscriber>,
    recent_files: VecDeque<RecentFileEntry>,
    missing_apis: MissingApiStore,
    missing_apis_path: Option<PathBuf>,
    flusher: Option<ActorHandle<MissingApiFlushCmd>>,
    next_flush: Option<Instant>,
}

impl MonitorReactor {
    fn recompute_active(&mut self) {
        let next = self.hud_visible || self.socket_clients > 0 || self.env_dx_trace;
        self.active = next;
        self.metrics_active.store(next, Ordering::Release);
        self.sync_flush_schedule();
    }

    fn sync_flush_schedule(&mut self) {
        if self.active
            && self.missing_apis_path.is_some()
            && self.flusher.is_some()
            && self.missing_apis.is_dirty()
        {
            if self.next_flush.is_none() {
                self.next_flush = Some(Instant::now() + MISSING_API_FLUSH_INTERVAL);
            }
        } else {
            self.next_flush = None;
        }
    }

    fn enqueue_dirty_flush(&mut self) {
        let Some(path) = self.missing_apis_path.as_deref() else {
            return;
        };
        let Some(flusher) = &self.flusher else {
            return;
        };
        let Some(snapshot) = self.missing_apis.take_dirty_snapshot(path) else {
            return;
        };
        if let Err(err) = flusher.tell(MissingApiFlushCmd::Flush { snapshot }) {
            eprintln!("uvr-runtime: failed scheduling missing-API flush: {err}");
        }
    }

    fn record_io_file(&mut self, path: String, bytes: u64, now_ms: u64) {
        if let Some(pos) = self
            .recent_files
            .iter()
            .position(|entry| entry.path == path)
            && let Some(mut existing) = self.recent_files.remove(pos)
        {
            existing.read_ops = existing.read_ops.saturating_add(1);
            existing.total_bytes = existing.total_bytes.saturating_add(bytes);
            existing.last_seen_ms = now_ms;
            self.recent_files.push_back(existing);
            return;
        }
        if self.recent_files.len() >= RECENT_FILES_CAPACITY {
            drop(self.recent_files.pop_front());
        }
        self.recent_files.push_back(RecentFileEntry {
            path,
            read_ops: 1,
            total_bytes: bytes,
            last_seen_ms: now_ms,
        });
    }

    fn publish_dx_trace(&mut self, line: &Arc<str>) {
        let mut dropped = 0u64;
        let mut pruned = false;
        self.trace_sinks
            .retain(|sub| match sub.sender.push(Arc::clone(line)) {
                Ok(()) => {
                    sub.waker.wake();
                    true
                }
                Err(DrainPushError::Full(unsent)) => {
                    drop(unsent);
                    dropped = dropped.saturating_add(1);
                    true
                }
                Err(DrainPushError::Disconnected(unsent)) => {
                    drop(unsent);
                    pruned = true;
                    false
                }
            });
        if pruned {
            self.dx_trace_subscribers
                .store(self.trace_sinks.len(), Ordering::Release);
        }
        if dropped > 0 {
            self.dx.record_trace_dropped(dropped);
        }
    }

    fn set_shader_compile_activity(&mut self, token: u64, activity: Option<ActiveShaderCompile>) {
        if let Some(entry) = activity {
            if let Some((_, existing)) = self
                .active_shader_compiles
                .iter_mut()
                .find(|(id, _)| *id == token)
            {
                *existing = entry;
            } else {
                self.active_shader_compiles.push((token, entry));
            }
        } else {
            self.active_shader_compiles.retain(|(id, _)| *id != token);
        }
    }

    fn poll_hud_sample(
        &mut self,
        t_ms: u64,
        dx: DxTotals,
        io: IoTotals,
        dx_trace_dropped: u64,
    ) -> HudMetricsSample {
        let prev_baseline = self.hud_baseline;
        if dx.present > self.last_present_count {
            if let Some(prev_ms) = self.last_present_at_ms
                && t_ms > prev_ms
            {
                let dt = u64_to_f64(t_ms - prev_ms);
                let dp = u64_to_f64(dx.present - self.last_present_count);
                self.last_frame_interval_ms = Some(dt / dp);
            }
            self.last_present_count = dx.present;
            self.last_present_at_ms = Some(t_ms);
        }
        let recent_files = self.recent_files.iter().cloned().collect();
        let (missing_api_unique, missing_api_total) = self.missing_apis.counts();
        let snapshot = assemble_metrics_snapshot(
            MonitorMetricsInput {
                t_ms,
                dx,
                io,
                dx_trace_dropped,
                recent_files,
                missing_api_unique,
                missing_api_total,
            },
            &mut self.hud_baseline,
        );
        let active_shader_compile = self
            .active_shader_compiles
            .iter()
            .min_by_key(|(token, entry)| (entry.started_at, *token))
            .map(|(_, entry)| *entry);
        let missing_apis = self.missing_apis.snapshot();
        HudMetricsSample {
            prev_baseline,
            snapshot,
            active_shader_compile,
            missing_apis,
            last_present_at_ms: self.last_present_at_ms,
            last_frame_interval_ms: self.last_frame_interval_ms,
        }
    }
}

impl ReactorBackend for MonitorReactor {
    type Command = MonitorCmd;
    type Event = MonitorEvent;
    type Error = io::Error;
    type Waker = EventFdWaker;

    fn waker(&self) -> Self::Waker {
        self.waker.clone()
    }

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        match command {
            MonitorCmd::SetHudVisible { visible, reply } => {
                let was_visible = self.hud_visible;
                self.hud_visible = visible;
                self.hud_visible_mirror.store(visible, Ordering::Release);
                self.recompute_active();
                if visible && !was_visible {
                    self.hud_baseline = None;
                    self.last_present_count = self.dx.snapshot().present;
                    self.last_present_at_ms = None;
                    self.last_frame_interval_ms = None;
                }
                reply.send(());
            }
            MonitorCmd::AddSocketClient { reply } => {
                self.socket_clients = self.socket_clients.saturating_add(1);
                self.recompute_active();
                reply.send(());
            }
            MonitorCmd::RemoveSocketClient { reply } => {
                self.socket_clients = self.socket_clients.saturating_sub(1);
                self.recompute_active();
                reply.send(());
            }
            MonitorCmd::SubscribeDxTrace {
                id,
                sender,
                waker,
                reply,
            } => {
                self.trace_sinks.push(TraceSubscriber { id, sender, waker });
                self.dx_trace_subscribers
                    .store(self.trace_sinks.len(), Ordering::Release);
                reply.send(());
            }
            MonitorCmd::UnsubscribeDxTrace { id, reply } => {
                self.trace_sinks.retain(|sub| sub.id != id);
                self.dx_trace_subscribers
                    .store(self.trace_sinks.len(), Ordering::Release);
                reply.send(());
            }
            MonitorCmd::PublishDxTrace { line } => {
                self.publish_dx_trace(&line);
            }
            MonitorCmd::RecordIoFile {
                path,
                bytes,
                now_ms,
            } => {
                self.record_io_file(path, bytes, now_ms);
            }
            MonitorCmd::RecordMissingApi { key, now_ms, reply } => {
                let is_new = self.missing_apis.record(key, now_ms);
                self.sync_flush_schedule();
                if let Some(reply) = reply {
                    reply.send(is_new);
                }
            }
            MonitorCmd::SetShaderCompileActivity { token, activity } => {
                self.set_shader_compile_activity(token, activity);
            }
            MonitorCmd::SnapshotRecentAndMissing { reply } => {
                let recent_files = self.recent_files.iter().cloned().collect();
                let (unique, total) = self.missing_apis.counts();
                reply.send((recent_files, unique, total));
            }
            MonitorCmd::MissingApisSnapshot { reply } => {
                reply.send(self.missing_apis.snapshot());
            }
            MonitorCmd::PollHudSample {
                t_ms,
                dx,
                io,
                dx_trace_dropped,
                reply,
            } => {
                reply.send(self.poll_hud_sample(t_ms, dx, io, dx_trace_dropped));
            }
            MonitorCmd::ShutdownFlush { reply } => {
                self.active = false;
                self.metrics_active.store(false, Ordering::Release);
                self.next_flush = None;
                let final_snapshot = self
                    .missing_apis_path
                    .as_deref()
                    .and_then(|path| self.missing_apis.take_dirty_snapshot(path));
                reply.send(final_snapshot);
            }
        }
        Flow::Continue
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        if let Some(deadline) = self.next_flush {
            if Instant::now() >= deadline {
                events.push(MonitorEvent::FlushMissingApis);
                return Ok(());
            }
            let woken = self.waker.wait_until(Some(deadline))?;
            if !woken || Instant::now() >= deadline {
                events.push(MonitorEvent::FlushMissingApis);
            }
        } else if !self.waker.wait_until(None)? {
            eprintln!("uvr-runtime: unexpected idle timeout in monitor reactor");
        }
        Ok(())
    }

    fn handle_event(&mut self, event: Self::Event) -> Flow {
        match event {
            MonitorEvent::FlushMissingApis => {
                self.next_flush = None;
                self.enqueue_dirty_flush();
                self.sync_flush_schedule();
            }
        }
        Flow::Continue
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        eprintln!("uvr-runtime: monitor reactor poll error: {error}");
        Flow::Stop
    }

    fn on_stop(&mut self) {
        self.active = false;
        self.metrics_active.store(false, Ordering::Release);
        self.next_flush = None;
        self.enqueue_dirty_flush();
    }
}

pub(crate) fn spawn_monitor_reactor(
    init: MonitorReactorInit,
) -> Result<ReactorHandle<MonitorCmd>, MonitorStartError> {
    let waker = EventFdWaker::new().map_err(|source| MonitorStartError::EventFd { source })?;
    let active = init.metrics_active.load(Ordering::Acquire);
    let backend = MonitorReactor {
        waker,
        dx: init.dx,
        env_dx_trace: init.env_dx_trace,
        hud_visible: init.hud_visible_initial,
        hud_visible_mirror: init.hud_visible_mirror,
        socket_clients: 0,
        metrics_active: init.metrics_active,
        active,
        dx_trace_subscribers: init.dx_trace_subscribers,
        hud_baseline: None,
        last_present_count: 0,
        last_present_at_ms: None,
        last_frame_interval_ms: None,
        active_shader_compiles: Vec::new(),
        trace_sinks: Vec::new(),
        recent_files: VecDeque::with_capacity(RECENT_FILES_CAPACITY),
        missing_apis: MissingApiStore::new(),
        missing_apis_path: init.missing_apis_path,
        flusher: init.flusher,
        next_flush: None,
    };
    spawn_reactor("uvr-monitor", Intake::unbounded(), backend).map_err(MonitorStartError::Spawn)
}
