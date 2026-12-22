// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;
use std::io;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustix::io::Errno;
use rustix::process::setpriority_process;
use rustix::thread::gettid;
use uvr_actor::{
    AskError, Flow, Intake, OnceInit, ReactorBackend, ReactorHandle, ReplySender, SpawnError,
    spawn_reactor,
};
use uvr_runtime_core::{CarrierHost, CarrierVmError};

use crate::reactor_wake::EventFdWaker;
use crate::wasapi_constants::WASAPI_QUANTUM_DURATION;

pub(crate) const MAX_CATCHUP_QUANTA: u32 = 4;
const AUDIO_THREAD_NICE: i32 = -5;

#[must_use]
pub(crate) fn advance_periodic_deadline(
    target: Instant,
    fired_at: Instant,
    period: Duration,
    max_catchup_quanta: u32,
) -> Instant {
    let candidate = target + period;
    let max_lag = period.saturating_mul(max_catchup_quanta);
    if fired_at.saturating_duration_since(candidate) > max_lag {
        fired_at + period
    } else {
        candidate
    }
}

pub(crate) fn try_boost_audio_thread_priority() {
    if let Err(err) = setpriority_process(Some(gettid()), AUDIO_THREAD_NICE)
        && err != Errno::PERM
        && err != Errno::ACCESS
    {
        eprintln!("uvr-hle-audio: failed setting audio thread priority: {err}");
    }
}

#[derive(Debug)]
pub(crate) enum PacerError {
    EventFd { source: io::Error },
    Spawn { source: SpawnError },
    Poll { source: Arc<io::Error> },
    ActorAsk { source: AskError },
}

impl fmt::Display for PacerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EventFd { source } => {
                write!(f, "failed to create WASAPI quantum pacer eventfd: {source}")
            }
            Self::Spawn { source } => {
                write!(f, "failed to spawn WASAPI quantum pacer reactor: {source}")
            }
            Self::Poll { source } => {
                write!(f, "WASAPI quantum pacer reactor poll failed: {source}")
            }
            Self::ActorAsk { source } => {
                write!(f, "WASAPI quantum pacer ask failed: {source}")
            }
        }
    }
}

impl Error for PacerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::EventFd { source } => Some(source),
            Self::Spawn { source } => Some(source),
            Self::Poll { source } => Some(source.as_ref()),
            Self::ActorAsk { source } => Some(source),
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

enum PacerCommand {
    Start {
        event_handle: Arc<OwnedEventHandle>,
        reply: ReplySender<()>,
    },
    SetEventHandle {
        event_handle: Arc<OwnedEventHandle>,
        reply: ReplySender<()>,
    },
    Stop {
        reply: ReplySender<()>,
    },
}

enum PacerEvent {
    Tick,
}

struct PacerReactor {
    waker: EventFdWaker,
    fatal_error: Arc<OnceInit<Arc<io::Error>>>,
    carrier_host: Option<Arc<dyn CarrierHost>>,
    running: bool,
    event_handle: Arc<OwnedEventHandle>,
    next_tick: Option<Instant>,
    logged_signal_error: bool,
    priority_applied: bool,
}

impl PacerReactor {
    fn ensure_thread_priority(&mut self) {
        if !self.priority_applied {
            self.priority_applied = true;
            try_boost_audio_thread_priority();
        }
    }
}

impl ReactorBackend for PacerReactor {
    type Command = PacerCommand;
    type Event = PacerEvent;
    type Error = io::Error;
    type Waker = EventFdWaker;

    fn waker(&self) -> Self::Waker {
        self.waker.clone()
    }

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        self.ensure_thread_priority();
        match command {
            PacerCommand::Start {
                event_handle,
                reply,
            } => {
                self.event_handle = event_handle;
                self.running = true;
                self.next_tick = None;
                reply.send(());
            }
            PacerCommand::SetEventHandle {
                event_handle,
                reply,
            } => {
                self.event_handle = event_handle;
                reply.send(());
            }
            PacerCommand::Stop { reply } => {
                self.running = false;
                self.next_tick = None;
                reply.send(());
            }
        }
        Flow::Continue
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        self.ensure_thread_priority();
        if !self.running {
            self.next_tick = None;
            if !self.waker.wait_until(None)? {
                eprintln!("uvr-hle-audio: unexpected idle timeout in WASAPI pacer");
            }
            return Ok(());
        }
        let now = Instant::now();
        let target = match self.next_tick {
            Some(deadline) => deadline,
            None => now + WASAPI_QUANTUM_DURATION,
        };
        self.next_tick = Some(target);
        if now < target {
            let woken = self.waker.wait_until(Some(target))?;
            if woken && Instant::now() < target {
                return Ok(());
            }
        }
        if Instant::now() >= target {
            events.push(PacerEvent::Tick);
        }
        Ok(())
    }

    fn handle_event(&mut self, event: Self::Event) -> Flow {
        match event {
            PacerEvent::Tick => {
                if !self.running {
                    return Flow::Continue;
                }
                let fired_at = Instant::now();
                let target = self.next_tick.unwrap_or(fired_at);
                self.next_tick = Some(advance_periodic_deadline(
                    target,
                    fired_at,
                    WASAPI_QUANTUM_DURATION,
                    MAX_CATCHUP_QUANTA,
                ));
                if let Some(host) = self.carrier_host.as_deref()
                    && let Err(err) = host.signal_event(self.event_handle.handle())
                    && !self.logged_signal_error
                {
                    eprintln!("uvr-hle-audio: WASAPI quantum event signal failed: {err}");
                    self.logged_signal_error = true;
                }
            }
        }
        Flow::Continue
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        let recorded = self.fatal_error.get_or_init(|| Arc::new(error));
        eprintln!("uvr-hle-audio: WASAPI quantum pacer reactor error: {recorded}");
        Flow::Stop
    }
}

pub(crate) struct QuantumPacer {
    carrier_host: Option<Arc<dyn CarrierHost>>,
    handle: ReactorHandle<PacerCommand>,
    fatal_error: Arc<OnceInit<Arc<io::Error>>>,
}

impl QuantumPacer {
    pub(crate) fn spawn(
        event_handle: Arc<OwnedEventHandle>,
        carrier_host: Option<Arc<dyn CarrierHost>>,
    ) -> Result<Self, PacerError> {
        let waker = EventFdWaker::new().map_err(|source| PacerError::EventFd { source })?;
        let fatal_error = Arc::new(OnceInit::new());
        let reactor = PacerReactor {
            waker,
            fatal_error: Arc::clone(&fatal_error),
            carrier_host: carrier_host.clone(),
            running: false,
            event_handle,
            next_tick: None,
            logged_signal_error: false,
            priority_applied: false,
        };
        let handle = spawn_reactor("uvr-wasapi-pacer", Intake::unbounded(), reactor)
            .map_err(|source| PacerError::Spawn { source })?;
        Ok(Self {
            carrier_host,
            handle,
            fatal_error,
        })
    }

    fn map_ask_error(&self, source: AskError) -> PacerError {
        if matches!(source, AskError::ActorStopped)
            && let Some(poll_err) = self.fatal_error.get()
        {
            return PacerError::Poll {
                source: Arc::clone(poll_err),
            };
        }
        PacerError::ActorAsk { source }
    }

    pub(crate) fn start(&self, event_handle: &Arc<OwnedEventHandle>) -> Result<(), PacerError> {
        self.handle
            .ask(|reply| PacerCommand::Start {
                event_handle: Arc::clone(event_handle),
                reply,
            })
            .map_err(|err| self.map_ask_error(err))?;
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
        self.handle
            .ask(|reply| PacerCommand::SetEventHandle {
                event_handle,
                reply,
            })
            .map_err(|err| self.map_ask_error(err))
    }

    pub(crate) fn stop(&self) -> Result<(), PacerError> {
        self.handle
            .ask(|reply| PacerCommand::Stop { reply })
            .map_err(|err| self.map_ask_error(err))
    }

    pub(crate) fn shutdown(&self) {
        if let Err(err) = self.handle.stop_and_wait() {
            eprintln!("uvr-hle-audio: WASAPI pacer stop failed: {err}");
        }
    }
}

impl Drop for QuantumPacer {
    fn drop(&mut self) {
        self.shutdown();
    }
}
