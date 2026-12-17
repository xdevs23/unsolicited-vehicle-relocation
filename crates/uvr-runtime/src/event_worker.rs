// SPDX-License-Identifier: MIT

use std::cell::Cell;
use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};

use uvr_runtime_core::CarrierVmError;

static EVENT_WORKER_REQUESTED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static IN_WINE_BRIDGE_CALL: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn request_event_worker() {
    EVENT_WORKER_REQUESTED.store(true, Ordering::Release);
}

pub(crate) fn clear_event_worker_request() {
    EVENT_WORKER_REQUESTED.store(false, Ordering::Release);
}

#[must_use]
pub(crate) fn take_event_worker_request() -> bool {
    EVENT_WORKER_REQUESTED.load(Ordering::Acquire)
        && EVENT_WORKER_REQUESTED.swap(false, Ordering::AcqRel)
}

pub(crate) struct WineThreadGuard {
    previous: bool,
}

impl WineThreadGuard {
    #[must_use]
    pub(crate) fn enter() -> Self {
        let previous = IN_WINE_BRIDGE_CALL.with(|flag| {
            let prev = flag.get();
            flag.set(true);
            prev
        });
        Self { previous }
    }
}

impl Drop for WineThreadGuard {
    fn drop(&mut self) {
        IN_WINE_BRIDGE_CALL.with(|flag| flag.set(self.previous));
    }
}

#[must_use]
pub(crate) fn is_on_wine_thread() -> bool {
    IN_WINE_BRIDGE_CALL.with(Cell::get)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EventSignalCmd {
    SetEvent(NonZeroU64),
    CloseHandle(NonZeroU64),
}

struct EventQueueInner {
    pending: VecDeque<EventSignalCmd>,
    shutdown: bool,
    worker_seen: bool,
}

pub(crate) struct EventSignalQueue {
    inner: Mutex<EventQueueInner>,
    wakeup: Condvar,
}

impl EventSignalQueue {
    #[must_use]
    pub(crate) fn new() -> Self {
        request_event_worker();
        Self {
            inner: Mutex::new(EventQueueInner {
                pending: VecDeque::new(),
                shutdown: false,
                worker_seen: false,
            }),
            wakeup: Condvar::new(),
        }
    }

    pub(crate) fn enqueue(&self, cmd: EventSignalCmd) -> Result<(), CarrierVmError> {
        let Ok(mut state) = self.inner.lock() else {
            eprintln!("uvr-runtime: event signal queue lock poisoned");
            return Err(CarrierVmError::Unsupported);
        };
        if state.shutdown {
            return Err(CarrierVmError::Unsupported);
        }
        state.pending.push_back(cmd);
        if !state.worker_seen {
            request_event_worker();
        }
        self.wakeup.notify_one();
        Ok(())
    }

    pub(crate) fn try_enqueue_if_active_or_pending(
        &self,
        cmd: EventSignalCmd,
    ) -> Result<bool, CarrierVmError> {
        let Ok(mut state) = self.inner.lock() else {
            eprintln!("uvr-runtime: event signal queue lock poisoned");
            return Err(CarrierVmError::Unsupported);
        };
        if state.shutdown || (!state.worker_seen && state.pending.is_empty()) {
            return Ok(false);
        }
        state.pending.push_back(cmd);
        if !state.worker_seen {
            request_event_worker();
        }
        self.wakeup.notify_one();
        Ok(true)
    }

    #[must_use]
    pub(crate) fn wait_next(&self) -> Option<EventSignalCmd> {
        let Ok(mut state) = self.inner.lock() else {
            eprintln!("uvr-runtime: event signal queue lock poisoned on wait");
            return None;
        };
        state.worker_seen = true;
        clear_event_worker_request();
        loop {
            if state.shutdown {
                while let Some(cmd) = state.pending.pop_front() {
                    if matches!(cmd, EventSignalCmd::CloseHandle(_)) {
                        return Some(cmd);
                    }
                }
                return None;
            }
            if let Some(cmd) = state.pending.pop_front() {
                return Some(cmd);
            }
            state = match self.wakeup.wait(state) {
                Ok(guard) => guard,
                Err(err) => {
                    eprintln!("uvr-runtime: event signal queue wait failed: {err}");
                    return None;
                }
            };
        }
    }

    pub(crate) fn shutdown(&self) {
        clear_event_worker_request();
        match self.inner.lock() {
            Ok(mut state) => {
                state.shutdown = true;
                self.wakeup.notify_all();
            }
            Err(err) => {
                eprintln!("uvr-runtime: event signal queue lock poisoned on shutdown: {err}");
            }
        }
    }
}
