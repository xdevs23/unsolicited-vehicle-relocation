// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;
use std::io;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Instant;

use uvr_actor::{
    AskError, ConsistentCell, Flow, Intake, Latest, LatestReader, OnceInit, ReactorBackend,
    ReactorHandle, ReplySender, SpawnError, ThreadSchedulingClass, spawn_reactor,
};
use uvr_runtime_core::{
    AudioBackend, AudioDemandCadence, AudioDemandSource, AudioPacing, CarrierHost, CarrierVmError,
    EventLane,
};

use crate::quantum_cadence::{DemandRelay, DemandSignal, QuantumCadence};
use crate::reactor_wake::EventFdWaker;
use crate::wasapi_constants::{WASAPI_OUTPUT_QUANTUM_FRAMES, WASAPI_QUANTUM_DURATION};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DevicePlayback {
    pub(crate) pacing: AudioPacing,
    pub(crate) requested_periods: u64,
}

impl DevicePlayback {
    const IDLE: Self = Self {
        pacing: AudioPacing::MonotonicFallback,
        requested_periods: 0,
    };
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
            && let Err(err) = host.close_handle(EventLane::Audio, self.handle)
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
    Demand(DemandSignal),
}

impl From<DemandSignal> for PacerCommand {
    fn from(signal: DemandSignal) -> Self {
        Self::Demand(signal)
    }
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
    cadence: QuantumCadence,
    playback: Latest<DevicePlayback>,
    logged_signal_error: bool,
}

impl PacerReactor {
    fn publish_playback(&self, requested_periods: u64) {
        let playback = DevicePlayback {
            pacing: self.cadence.pacing(),
            requested_periods,
        };
        if self.playback.publish(playback) == 0 {
            eprintln!("uvr-hle-audio: WASAPI playback version wrapped");
        }
    }

    fn requested_periods(&self) -> u64 {
        self.playback.load().requested_periods
    }

    fn reset_cadence(&mut self) {
        self.cadence.reset();
        self.publish_playback(self.requested_periods());
    }

    fn signal_event(&mut self) {
        if let Some(host) = self.carrier_host.as_deref()
            && let Err(err) = host.signal_event(EventLane::Audio, self.event_handle.handle())
            && !self.logged_signal_error
        {
            eprintln!("uvr-hle-audio: WASAPI quantum event signal failed: {err}");
            self.logged_signal_error = true;
        }
    }

    fn signal_tick(&mut self) {
        self.cadence.complete_tick(Instant::now());
        if self.cadence.pacing() == AudioPacing::DeviceDemand {
            self.publish_playback(self.requested_periods().wrapping_add(1));
        }
        self.signal_event();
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

    fn scheduling_class(&self) -> ThreadSchedulingClass {
        ThreadSchedulingClass::Realtime
    }

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        match command {
            PacerCommand::Start {
                event_handle,
                reply,
            } => {
                self.event_handle = event_handle;
                self.running = true;
                self.reset_cadence();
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
                self.reset_cadence();
                reply.send(());
            }
            PacerCommand::Demand(DemandSignal::QuantumReissued) => {
                if self.running && self.cadence.pacing() == AudioPacing::DeviceDemand {
                    self.signal_event();
                }
            }
            PacerCommand::Demand(signal) => {
                if self.running {
                    self.cadence.apply(signal);
                    self.publish_playback(self.requested_periods());
                }
            }
        }
        Flow::Continue
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        if !self.running {
            if !self.waker.wait_until(None)? {
                eprintln!("uvr-hle-audio: unexpected idle timeout in WASAPI pacer");
            }
            return Ok(());
        }
        if self.cadence.wait_for_tick(&self.waker)? {
            events.push(PacerEvent::Tick);
        }
        Ok(())
    }

    fn handle_event(&mut self, event: Self::Event) -> Flow {
        match event {
            PacerEvent::Tick => {
                if self.running {
                    self.signal_tick();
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
    source_id: u64,
    demand_backend: ConsistentCell<Option<Arc<dyn AudioBackend>>>,
    playback: LatestReader<DevicePlayback>,
}

impl QuantumPacer {
    pub(crate) fn spawn(
        source_id: u64,
        event_handle: Arc<OwnedEventHandle>,
        carrier_host: Option<Arc<dyn CarrierHost>>,
    ) -> Result<Self, PacerError> {
        let waker = EventFdWaker::new().map_err(|source| PacerError::EventFd { source })?;
        let fatal_error = Arc::new(OnceInit::new());
        let playback = Latest::new(DevicePlayback::IDLE);
        let playback_reader = playback.reader();
        let reactor = PacerReactor {
            waker,
            fatal_error: Arc::clone(&fatal_error),
            carrier_host: carrier_host.clone(),
            running: false,
            event_handle,
            cadence: QuantumCadence::new(WASAPI_QUANTUM_DURATION),
            playback,
            logged_signal_error: false,
        };
        let handle = spawn_reactor("uvr-wasapi-pacer", Intake::unbounded(), reactor)
            .map_err(|source| PacerError::Spawn { source })?;
        Ok(Self {
            carrier_host,
            handle,
            fatal_error,
            source_id,
            demand_backend: ConsistentCell::new(None),
            playback: playback_reader,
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

    #[must_use]
    pub(crate) fn playback(&self) -> DevicePlayback {
        *self.playback.load()
    }

    fn attach_demand(&self, backend: &Arc<dyn AudioBackend>, started_at: Instant) {
        self.detach_demand();
        match backend.attach_demand_source(AudioDemandSource {
            source_id: self.source_id,
            period_frames: usize::try_from(WASAPI_OUTPUT_QUANTUM_FRAMES).unwrap_or(usize::MAX),
            cadence: AudioDemandCadence::PeriodPaced {
                last_tick_at: Some(started_at),
            },
            listener: Arc::new(DemandRelay::new(self.handle.downgrade())),
        }) {
            Ok(()) => drop(
                self.demand_backend
                    .modify(|cur| (Some(Arc::clone(backend)), cur.clone())),
            ),
            Err(err) => eprintln!("uvr-hle-audio: WASAPI stream keeps timer pacing: {err}"),
        }
    }

    fn detach_demand(&self) {
        if let Some(backend) = self.demand_backend.modify(|cur| (None, cur.clone()))
            && let Err(err) = backend.detach_demand_source(self.source_id)
        {
            eprintln!("uvr-hle-audio: WASAPI demand detach failed: {err}");
        }
    }

    pub(crate) fn start(
        &self,
        event_handle: &Arc<OwnedEventHandle>,
        backend: &Arc<dyn AudioBackend>,
    ) -> Result<(), PacerError> {
        self.handle
            .ask(|reply| PacerCommand::Start {
                event_handle: Arc::clone(event_handle),
                reply,
            })
            .map_err(|err| self.map_ask_error(err))?;
        if let Some(host) = self.carrier_host.as_deref()
            && let Err(err) = host.signal_event(EventLane::Audio, event_handle.handle())
        {
            eprintln!("uvr-hle-audio: initial WASAPI event signal failed: {err}");
        }
        let started_at = Instant::now();
        self.attach_demand(backend, started_at);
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
        self.detach_demand();
        self.handle
            .ask(|reply| PacerCommand::Stop { reply })
            .map_err(|err| self.map_ask_error(err))
    }

    pub(crate) fn shutdown(&self) {
        self.detach_demand();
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
