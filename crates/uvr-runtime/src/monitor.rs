// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::env;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Serialize;
use uvr_runtime_core::{DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent, TelemetrySink};

use crate::monitor_metrics::{
    DxCounters, IoCounters, MetricsSnapshot, MissingApiEntryJson, MonitorMetricsInput,
    RateBaseline, RecentFileEntry, assemble_metrics_snapshot,
};
use crate::monitor_missing::MissingApiStore;
use crate::monitor_socket::MonitorSocketServer;

const RECENT_FILES_CAPACITY: usize = 32;
const DX_TRACE_CHANNEL_CAPACITY: usize = 256;
const MISSING_API_FLUSH_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Debug, Clone)]
pub(crate) struct MonitorConfig {
    pub(crate) socket_path: Option<PathBuf>,
    pub(crate) missing_apis_path: Option<PathBuf>,
    pub(crate) env_dx_trace: bool,
    pub(crate) hud_visible: bool,
}

struct FlusherWakeState {
    stopped: bool,
    active: bool,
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

struct TraceSubscriber {
    id: u64,
    tx: SyncSender<Arc<str>>,
}

pub(crate) struct DxTraceGuard {
    monitor: Arc<LiveMonitor>,
    id: u64,
}

impl Drop for DxTraceGuard {
    fn drop(&mut self) {
        self.monitor.unsubscribe_dx_trace(self.id);
    }
}

pub(crate) fn join_if_other_thread(handle: JoinHandle<()>, label: &str) {
    if handle.thread().id() == thread::current().id() {
        return;
    }
    if handle.join().is_err() {
        eprintln!("uvr-runtime: {label} thread panicked");
    }
}

pub struct LiveMonitor {
    started_at: Instant,
    dx: DxCounters,
    io: IoCounters,
    env_dx_trace: bool,
    hud_visible: AtomicBool,
    socket_clients: AtomicUsize,
    metrics_active: AtomicBool,
    hud_baseline: Mutex<Option<RateBaseline>>,
    dx_trace_subscribers: AtomicUsize,
    next_subscriber_id: AtomicU64,
    trace_sinks: Mutex<Vec<TraceSubscriber>>,
    recent_files: Mutex<VecDeque<RecentFileEntry>>,
    missing_apis: MissingApiStore,
    missing_apis_path: Option<PathBuf>,
    shutdown_flag: Arc<AtomicBool>,
    flusher_wakeup: Arc<(Mutex<FlusherWakeState>, Condvar)>,
    flusher: Mutex<Option<JoinHandle<()>>>,
    socket: Mutex<Option<MonitorSocketServer>>,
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
        let initial_active = config.hud_visible || config.env_dx_trace;
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let flusher_wakeup = Arc::new((
            Mutex::new(FlusherWakeState {
                stopped: false,
                active: initial_active,
            }),
            Condvar::new(),
        ));
        let has_missing_path = config.missing_apis_path.is_some();
        let monitor = Arc::new(Self {
            started_at: Instant::now(),
            dx: DxCounters::default(),
            io: IoCounters::default(),
            env_dx_trace: config.env_dx_trace,
            hud_visible: AtomicBool::new(config.hud_visible),
            socket_clients: AtomicUsize::new(0),
            metrics_active: AtomicBool::new(initial_active),
            hud_baseline: Mutex::new(None),
            dx_trace_subscribers: AtomicUsize::new(0),
            next_subscriber_id: AtomicU64::new(1),
            trace_sinks: Mutex::new(Vec::new()),
            recent_files: Mutex::new(VecDeque::with_capacity(RECENT_FILES_CAPACITY)),
            missing_apis: MissingApiStore::new(),
            missing_apis_path: config.missing_apis_path,
            shutdown_flag: Arc::clone(&shutdown_flag),
            flusher_wakeup: Arc::clone(&flusher_wakeup),
            flusher: Mutex::new(None),
            socket: Mutex::new(None),
        });
        if has_missing_path {
            let weak_monitor = Arc::downgrade(&monitor);
            match thread::Builder::new()
                .name(String::from("uvr-monitor-flush"))
                .spawn(move || run_missing_flusher(&weak_monitor, &flusher_wakeup))
            {
                Ok(handle) => {
                    if let Ok(mut guard) = monitor.flusher.lock() {
                        *guard = Some(handle);
                    }
                }
                Err(err) => {
                    eprintln!("uvr-runtime: live monitor flusher unavailable: {err}");
                }
            }
        }
        if let Some(socket_path) = config.socket_path {
            match MonitorSocketServer::spawn(Arc::downgrade(&monitor), shutdown_flag, socket_path) {
                Ok(server) => {
                    if let Ok(mut guard) = monitor.socket.lock() {
                        *guard = Some(server);
                    }
                }
                Err(err) => {
                    eprintln!("uvr-runtime: live monitor socket unavailable: {err}");
                }
            }
        }
        monitor
    }

    #[must_use]
    pub(crate) fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn update_active_locked(&self, state: &mut FlusherWakeState, cv: &Condvar) {
        let next = self.hud_visible.load(Ordering::Acquire)
            || self.socket_clients.load(Ordering::Acquire) > 0
            || self.env_dx_trace;
        let was_active = state.active;
        state.active = next;
        self.metrics_active.store(next, Ordering::Release);
        if !was_active && next {
            cv.notify_all();
        }
    }

    #[must_use]
    pub(crate) fn is_hud_visible(&self) -> bool {
        self.hud_visible.load(Ordering::Acquire)
    }

    pub(crate) fn set_hud_visible(&self, visible: bool) {
        let (lock, cv) = &*self.flusher_wakeup;
        let was_visible = if let Ok(mut state) = lock.lock() {
            let prev = self.hud_visible.swap(visible, Ordering::AcqRel);
            self.update_active_locked(&mut state, cv);
            prev
        } else {
            self.hud_visible.swap(visible, Ordering::AcqRel)
        };
        if visible
            && !was_visible
            && let Ok(mut guard) = self.hud_baseline.lock()
        {
            *guard = None;
        }
    }

    pub(crate) fn add_socket_client(&self) {
        let (lock, cv) = &*self.flusher_wakeup;
        if let Ok(mut state) = lock.lock() {
            let prev = self.socket_clients.fetch_add(1, Ordering::AcqRel);
            debug_assert!(prev < usize::MAX);
            self.update_active_locked(&mut state, cv);
        }
    }

    pub(crate) fn remove_socket_client(&self) {
        let (lock, cv) = &*self.flusher_wakeup;
        if let Ok(mut state) = lock.lock() {
            let prev = self.socket_clients.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev > 0);
            self.update_active_locked(&mut state, cv);
        }
    }

    pub(crate) fn hud_baseline(&self) -> &Mutex<Option<RateBaseline>> {
        &self.hud_baseline
    }

    pub(crate) fn subscribe_dx_trace(self: &Arc<Self>) -> (DxTraceGuard, Receiver<Arc<str>>) {
        let id = self.next_subscriber_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::sync_channel(DX_TRACE_CHANNEL_CAPACITY);
        if let Ok(mut sinks) = self.trace_sinks.lock() {
            sinks.push(TraceSubscriber { id, tx });
            self.dx_trace_subscribers
                .store(sinks.len(), Ordering::Release);
        }
        (
            DxTraceGuard {
                monitor: Arc::clone(self),
                id,
            },
            rx,
        )
    }

    fn unsubscribe_dx_trace(&self, id: u64) {
        if let Ok(mut sinks) = self.trace_sinks.lock() {
            sinks.retain(|sub| sub.id != id);
            self.dx_trace_subscribers
                .store(sinks.len(), Ordering::Release);
        }
    }

    pub(crate) fn record_missing_api_on_first_seen(
        &self,
        event: MissingApiEvent<'_>,
        on_first_seen: impl FnOnce(),
    ) {
        let now_ms = self.elapsed_ms();
        if self.missing_apis.record(event, now_ms) {
            on_first_seen();
        }
    }

    #[must_use]
    pub(crate) fn missing_apis_snapshot(&self) -> Vec<MissingApiEntryJson> {
        self.missing_apis.snapshot()
    }

    fn persist_missing_apis_if_dirty(&self) {
        let Some(target_path) = self.missing_apis_path.as_deref() else {
            return;
        };
        self.missing_apis.persist_if_dirty(target_path);
    }

    #[must_use]
    pub(crate) fn build_metrics_snapshot(
        &self,
        baseline: &mut Option<RateBaseline>,
    ) -> MetricsSnapshot {
        let recent_files = self
            .recent_files
            .lock()
            .map_or_else(|_| Vec::new(), |guard| guard.iter().cloned().collect());
        let (missing_api_unique, missing_api_total) = self.missing_apis.counts();
        assemble_metrics_snapshot(
            MonitorMetricsInput {
                t_ms: self.elapsed_ms(),
                dx: self.dx.snapshot(),
                io: self.io.snapshot(),
                dx_trace_dropped: self.dx.trace_dropped(),
                recent_files,
                missing_api_unique,
                missing_api_total,
            },
            baseline,
        )
    }

    pub fn shutdown(&self) {
        self.shutdown_flag.store(true, Ordering::Release);
        let (lock, cv) = &*self.flusher_wakeup;
        if let Ok(mut state) = lock.lock() {
            state.stopped = true;
            cv.notify_all();
        }
        let flusher = self.flusher.lock().ok().and_then(|mut guard| guard.take());
        if let Some(handle) = flusher {
            join_if_other_thread(handle, "monitor missing-api flusher");
        }
        let server = self.socket.lock().ok().and_then(|mut guard| guard.take());
        if let Some(server) = server {
            server.shutdown();
        }
        self.persist_missing_apis_if_dirty();
    }
}

impl Drop for LiveMonitor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn run_missing_flusher(
    weak_monitor: &Weak<LiveMonitor>,
    wakeup: &Arc<(Mutex<FlusherWakeState>, Condvar)>,
) {
    let (lock, cv) = &**wakeup;
    loop {
        let should_flush = {
            let Ok(guard) = lock.lock() else {
                break;
            };
            if guard.stopped {
                break;
            }
            if guard.active {
                let Ok((guard, wait_res)) =
                    cv.wait_timeout_while(guard, MISSING_API_FLUSH_INTERVAL, |st| {
                        !st.stopped && st.active
                    })
                else {
                    break;
                };
                if guard.stopped {
                    break;
                }
                wait_res.timed_out()
            } else {
                let Ok(guard) = cv.wait_while(guard, |st| !st.stopped && !st.active) else {
                    break;
                };
                if guard.stopped {
                    break;
                }
                false
            }
        };
        if should_flush {
            let Some(monitor) = weak_monitor.upgrade() else {
                break;
            };
            monitor.persist_missing_apis_if_dirty();
        }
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
        self.dx.record(kind, count);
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
            t_ms: self.elapsed_ms(),
            op: event.op,
            handle: event.handle,
            args: [event.arg0, event.arg1, event.arg2],
        };
        let Ok(line) = serde_json::to_string(&message) else {
            return;
        };
        if self.env_dx_trace {
            eprintln!("{line}");
        }
        if !has_subscribers {
            return;
        }
        let shared_line: Arc<str> = Arc::from(line);
        if let Ok(mut sinks) = self.trace_sinks.lock() {
            let mut dropped = 0u64;
            sinks.retain(|sub| match sub.tx.try_send(Arc::clone(&shared_line)) {
                Ok(()) => true,
                Err(TrySendError::Full(unsent)) => {
                    drop(unsent);
                    dropped = dropped.saturating_add(1);
                    true
                }
                Err(TrySendError::Disconnected(unsent)) => {
                    drop(unsent);
                    false
                }
            });
            if dropped > 0 {
                self.dx.record_trace_dropped(dropped);
            }
            self.dx_trace_subscribers
                .store(sinks.len(), Ordering::Release);
        }
    }

    fn record_io(&self, kind: IoMetricKind, ops: u64, bytes: u64) {
        if !matches!(kind, IoMetricKind::InflightDone) && !self.metrics_enabled() {
            return;
        }
        self.io.record(kind, ops, bytes);
    }

    fn record_io_file(&self, path: &str, bytes: u64) {
        if !self.metrics_enabled() {
            return;
        }
        let now_ms = self.elapsed_ms();
        let Ok(mut files) = self.recent_files.lock() else {
            return;
        };
        if let Some(pos) = files.iter().position(|entry| entry.path == path)
            && let Some(mut existing) = files.remove(pos)
        {
            existing.read_ops = existing.read_ops.saturating_add(1);
            existing.total_bytes = existing.total_bytes.saturating_add(bytes);
            existing.last_seen_ms = now_ms;
            files.push_back(existing);
            return;
        }
        if files.len() >= RECENT_FILES_CAPACITY {
            drop(files.pop_front());
        }
        files.push_back(RecentFileEntry {
            path: path.to_owned(),
            read_ops: 1,
            total_bytes: bytes,
            last_seen_ms: now_ms,
        });
    }

    fn record_missing_api(&self, event: MissingApiEvent<'_>) {
        if !self.metrics_enabled() {
            return;
        }
        self.record_missing_api_on_first_seen(event, || {});
    }
}
