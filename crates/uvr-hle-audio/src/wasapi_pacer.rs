// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;
use std::io;
use std::num::NonZeroU64;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use uvr_runtime_core::{CarrierHost, CarrierVmError};

use crate::wasapi_constants::WASAPI_QUANTUM_DURATION;

#[derive(Debug)]
pub(crate) enum PacerError {
    SpawnFailed { source: io::Error },
    StatePoisoned,
}

impl fmt::Display for PacerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SpawnFailed { source } => {
                write!(f, "failed to spawn WASAPI quantum pacer thread: {source}")
            }
            Self::StatePoisoned => f.write_str("WASAPI quantum pacer state lock poisoned"),
        }
    }
}

impl Error for PacerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::SpawnFailed { source } => Some(source),
            Self::StatePoisoned => None,
        }
    }
}

pub(crate) struct OwnedEventHandle {
    handle: NonZeroU64,
    host: Option<Arc<dyn CarrierHost>>,
}

impl OwnedEventHandle {
    pub(crate) fn acquire(
        raw: NonZeroU64,
        host: Option<Arc<dyn CarrierHost>>,
    ) -> Result<Self, CarrierVmError> {
        let Some(carrier) = host else {
            return Ok(Self {
                handle: raw,
                host: None,
            });
        };
        let duplicated = carrier.duplicate_handle(raw)?;
        Ok(Self {
            handle: duplicated,
            host: Some(carrier),
        })
    }

    #[must_use]
    pub(crate) const fn handle(&self) -> NonZeroU64 {
        self.handle
    }
}

impl Drop for OwnedEventHandle {
    fn drop(&mut self) {
        if let Some(host) = self.host.as_deref()
            && let Err(err) = host.close_handle(self.handle)
        {
            eprintln!("uvr-hle-audio: failed to close duplicated WASAPI event handle: {err}");
        }
    }
}

struct PacerState {
    running: bool,
    shutdown: bool,
    event_handle: Arc<OwnedEventHandle>,
}

struct PacerShared {
    state: Mutex<PacerState>,
    wakeup: Condvar,
}

pub(crate) struct QuantumPacer {
    carrier_host: Option<Arc<dyn CarrierHost>>,
    shared: Arc<PacerShared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl QuantumPacer {
    pub(crate) fn spawn(
        event_handle: Arc<OwnedEventHandle>,
        carrier_host: Option<Arc<dyn CarrierHost>>,
    ) -> Result<Self, PacerError> {
        let shared = Arc::new(PacerShared {
            state: Mutex::new(PacerState {
                running: false,
                shutdown: false,
                event_handle,
            }),
            wakeup: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker_host = carrier_host.clone();
        let thread = thread::Builder::new()
            .name(String::from("uvr-wasapi-pacer"))
            .spawn(move || pacer_loop(&worker_shared, worker_host.as_deref()))
            .map_err(|source| PacerError::SpawnFailed { source })?;
        Ok(Self {
            carrier_host,
            shared,
            thread: Mutex::new(Some(thread)),
        })
    }

    pub(crate) fn start(&self, event_handle: &Arc<OwnedEventHandle>) -> Result<(), PacerError> {
        {
            let Ok(mut state) = self.shared.state.lock() else {
                return Err(PacerError::StatePoisoned);
            };
            if state.shutdown {
                return Ok(());
            }
            state.event_handle = Arc::clone(event_handle);
            state.running = true;
            self.shared.wakeup.notify_all();
        }
        if let Some(host) = self.carrier_host.as_deref()
            && let Err(err) = host.signal_event(event_handle.handle())
        {
            eprintln!("uvr-hle-audio: initial WASAPI event signal failed: {err}");
        }
        Ok(())
    }

    pub(crate) fn set_event_handle(
        &self,
        event_handle: Arc<OwnedEventHandle>,
    ) -> Result<(), PacerError> {
        let Ok(mut state) = self.shared.state.lock() else {
            return Err(PacerError::StatePoisoned);
        };
        if !state.shutdown {
            state.event_handle = event_handle;
        }
        Ok(())
    }

    pub(crate) fn stop(&self) -> Result<(), PacerError> {
        let Ok(mut state) = self.shared.state.lock() else {
            return Err(PacerError::StatePoisoned);
        };
        state.running = false;
        self.shared.wakeup.notify_all();
        Ok(())
    }

    pub(crate) fn shutdown(&self) {
        match self.shared.state.lock() {
            Ok(mut state) => {
                state.running = false;
                state.shutdown = true;
                self.shared.wakeup.notify_all();
            }
            Err(err) => {
                eprintln!("uvr-hle-audio: WASAPI pacer state lock poisoned on shutdown: {err}");
            }
        }
        let join_handle = match self.thread.lock() {
            Ok(mut slot) => slot.take(),
            Err(err) => {
                eprintln!("uvr-hle-audio: WASAPI pacer thread lock poisoned on shutdown: {err}");
                None
            }
        };
        if let Some(handle) = join_handle
            && handle.join().is_err()
        {
            eprintln!("uvr-hle-audio: WASAPI pacer thread panicked on shutdown");
        }
    }
}

impl Drop for QuantumPacer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn pacer_loop(shared: &PacerShared, carrier_host: Option<&dyn CarrierHost>) {
    let mut next_tick: Option<Instant> = None;
    let mut logged_signal_error = false;
    let Ok(mut state) = shared.state.lock() else {
        eprintln!("uvr-hle-audio: WASAPI pacer loop lock poisoned");
        return;
    };
    while !state.shutdown {
        if !state.running {
            next_tick = None;
            state = match shared.wakeup.wait(state) {
                Ok(guard) => guard,
                Err(err) => {
                    eprintln!("uvr-hle-audio: WASAPI pacer wait lock poisoned: {err}");
                    return;
                }
            };
            continue;
        }
        let now = Instant::now();
        let target = match next_tick {
            Some(deadline) => deadline,
            None => now + WASAPI_QUANTUM_DURATION,
        };
        if now < target {
            let remaining = target.saturating_duration_since(now);
            let (guard, wait_res) = match shared.wakeup.wait_timeout(state, remaining) {
                Ok(pair) => pair,
                Err(err) => {
                    eprintln!("uvr-hle-audio: WASAPI pacer wait_timeout lock poisoned: {err}");
                    return;
                }
            };
            state = guard;
            if state.shutdown || !state.running {
                next_tick = None;
                continue;
            }
            if !wait_res.timed_out() && Instant::now() < target {
                next_tick = Some(target);
                continue;
            }
        }
        let fired_at = Instant::now();
        let candidate = target + WASAPI_QUANTUM_DURATION;
        next_tick = Some(if fired_at >= candidate {
            fired_at + WASAPI_QUANTUM_DURATION
        } else {
            candidate
        });
        let event_handle = Arc::clone(&state.event_handle);
        drop(state);
        if let Some(host) = carrier_host
            && let Err(err) = host.signal_event(event_handle.handle())
            && !logged_signal_error
        {
            eprintln!("uvr-hle-audio: WASAPI quantum event signal failed: {err}");
            logged_signal_error = true;
        }
        drop(event_handle);
        state = match shared.state.lock() {
            Ok(guard) => guard,
            Err(err) => {
                eprintln!("uvr-hle-audio: WASAPI pacer relock poisoned: {err}");
                return;
            }
        };
    }
}
