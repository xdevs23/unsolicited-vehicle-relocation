// SPDX-License-Identifier: MIT

use std::io;
use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_actor::{
    ActorHandle, AskError, ConsistentReader, Flow, Intake, OnceInit, ReactorBackend, ReactorHandle,
    ThreadSchedulingClass, WeakActorHandle, WeakReactorHandle, spawn_reactor_with_weak,
};
use uvr_runtime_core::{
    AudioBackend, AudioDemandCadence, AudioDemandListener, AudioDemandSource, AudioPacing,
};

use crate::quantum_cadence::{DemandSignal, QuantumCadence};
use crate::reactor_wake::EventFdWaker;
use crate::wasapi_constants::{WASAPI_OUTPUT_QUANTUM_FRAMES, WASAPI_QUANTUM_DURATION};
use crate::xaudio2_actor::{XAUDIO2_HANDLE_PREFIX, XAudio2Command};

pub(crate) const MIXER_QUANTUM: Duration = WASAPI_QUANTUM_DURATION;
pub(crate) const MIXER_DEMAND_SOURCE_ID: u64 = XAUDIO2_HANDLE_PREFIX;

pub(crate) fn submit_rendered_chunks(backend: &dyn AudioBackend, chunks: &[(u64, Vec<f32>)]) {
    if let Err(err) = backend.submit_source_quantum(MIXER_DEMAND_SOURCE_ID, chunks) {
        eprintln!("uvr-hle-audio: audio backend submit failed: {err}");
    }
}

struct MixerDemandListener {
    reactor: WeakReactorHandle<MixerCommand>,
    generation: u64,
}

impl MixerDemandListener {
    fn relay(&self, signal: DemandSignal) {
        if let Err(err) = self.reactor.tell(MixerCommand::Demand {
            generation: self.generation,
            signal,
        }) {
            eprintln!("uvr-hle-audio: xaudio2 demand reached a stopped reactor: {err}");
        }
    }
}

impl AudioDemandListener for MixerDemandListener {
    fn request_quantum(&self) {
        self.relay(DemandSignal::QuantumRequested);
    }

    fn reissue_quantum(&self) {}

    fn pacing_changed(&self, pacing: AudioPacing) {
        self.relay(DemandSignal::PacingChanged(pacing));
    }
}

enum MixerCommand {
    Wake,
    Demand {
        generation: u64,
        signal: DemandSignal,
    },
}

enum MixerEvent {
    Pump,
}

struct MixerReactor {
    actor: WeakActorHandle<XAudio2Command>,
    backend: ConsistentReader<Arc<dyn AudioBackend>>,
    own_handle: WeakReactorHandle<MixerCommand>,
    waker: EventFdWaker,
    fatal_error: Arc<OnceInit<Arc<io::Error>>>,
    cadence: QuantumCadence,
    demand_backend: Option<Arc<dyn AudioBackend>>,
    demand_generation: u64,
    has_active: bool,
    pending_pump: bool,
}

impl MixerReactor {
    fn set_render_pacing(&self, pacing: AudioPacing) {
        if let Some(actor) = self.actor.upgrade()
            && let Err(err) = actor.tell(XAudio2Command::SetRenderPacing {
                pacing,
                now: Instant::now(),
            })
        {
            eprintln!("uvr-hle-audio: xaudio2 render pacing change failed: {err}");
        }
    }

    fn attach_demand(&mut self) {
        let backend = Arc::clone(&self.backend.read());
        if let Some(attached) = &self.demand_backend {
            if Arc::ptr_eq(attached, &backend) {
                return;
            }
            self.detach_demand();
        }
        let generation = self.demand_generation.wrapping_add(1);
        self.demand_generation = generation;
        match backend.attach_demand_source(AudioDemandSource {
            source_id: MIXER_DEMAND_SOURCE_ID,
            period_frames: usize::try_from(WASAPI_OUTPUT_QUANTUM_FRAMES).unwrap_or(usize::MAX),
            cadence: AudioDemandCadence::OnDemand,
            listener: Arc::new(MixerDemandListener {
                reactor: self.own_handle.clone(),
                generation,
            }),
        }) {
            Ok(()) => self.demand_backend = Some(backend),
            Err(err) => {
                eprintln!("uvr-hle-audio: xaudio2 mixer keeps timer pacing: {err}");
            }
        }
    }

    fn detach_demand(&mut self) {
        self.demand_generation = self.demand_generation.wrapping_add(1);
        if let Some(backend) = self.demand_backend.take()
            && let Err(err) = backend.detach_demand_source(MIXER_DEMAND_SOURCE_ID)
        {
            eprintln!("uvr-hle-audio: xaudio2 mixer demand detach failed: {err}");
        }
        if self.cadence.pacing() == AudioPacing::DeviceDemand {
            self.set_render_pacing(AudioPacing::MonotonicFallback);
        }
        self.cadence.reset();
    }

    fn sync_demand_backend(&mut self) {
        let current = Arc::clone(&self.backend.read());
        if let Some(attached) = &self.demand_backend {
            if Arc::ptr_eq(attached, &current) {
                return;
            }
            self.detach_demand();
        }
        if self.has_active {
            self.attach_demand();
        }
    }

    fn pump_actor(&self, actor: &ActorHandle<XAudio2Command>) -> Result<bool, AskError> {
        let now = Instant::now();
        let (rendered, has_active) =
            actor.ask(|reply| XAudio2Command::PumpActiveVoices { now, reply })?;
        submit_rendered_chunks(self.backend.read().as_ref(), &rendered);
        Ok(has_active)
    }

    fn pump_now(&mut self) -> Flow {
        let Some(actor) = self.actor.upgrade() else {
            return Flow::Stop;
        };
        let fired_at = Instant::now();
        match self.pump_actor(&actor) {
            Ok(has_active) => {
                self.has_active = has_active;
                if has_active {
                    self.cadence.complete_tick(fired_at);
                    self.attach_demand();
                } else {
                    self.detach_demand();
                }
                Flow::Continue
            }
            Err(AskError::ActorStopped) => Flow::Stop,
            Err(err) => {
                eprintln!("uvr-hle-audio: xaudio2 mixer pump failed: {err}");
                self.has_active = false;
                self.detach_demand();
                Flow::Continue
            }
        }
    }
}

impl ReactorBackend for MixerReactor {
    type Command = MixerCommand;
    type Event = MixerEvent;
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
            MixerCommand::Wake => {
                self.sync_demand_backend();
                if self.cadence.pacing() == AudioPacing::MonotonicFallback {
                    self.cadence.reset();
                    self.pending_pump = true;
                }
            }
            MixerCommand::Demand { generation, signal } => {
                if self.demand_backend.is_some() && generation == self.demand_generation {
                    if let DemandSignal::PacingChanged(pacing) = signal {
                        self.set_render_pacing(pacing);
                    }
                    self.cadence.apply(signal);
                }
            }
        }
        Flow::Continue
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        if self.pending_pump {
            self.pending_pump = false;
            events.push(MixerEvent::Pump);
            return Ok(());
        }
        if !self.has_active {
            if !self.waker.wait_until(None)? {
                eprintln!("uvr-hle-audio: unexpected idle timeout in xaudio2 mixer");
            }
            return Ok(());
        }
        if self.cadence.wait_for_tick(&self.waker)? {
            events.push(MixerEvent::Pump);
        }
        Ok(())
    }

    fn handle_event(&mut self, event: Self::Event) -> Flow {
        match event {
            MixerEvent::Pump => self.pump_now(),
        }
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        let recorded = self.fatal_error.get_or_init(|| Arc::new(error));
        eprintln!("uvr-hle-audio: xaudio2 mixer reactor error: {recorded}");
        Flow::Stop
    }

    fn on_stop(&mut self) {
        self.detach_demand();
    }
}

pub(crate) struct MixerReactorHandle {
    handle: ReactorHandle<MixerCommand>,
    fatal_error: Arc<OnceInit<Arc<io::Error>>>,
}

impl MixerReactorHandle {
    pub(crate) fn spawn(
        actor: WeakActorHandle<XAudio2Command>,
        backend: ConsistentReader<Arc<dyn AudioBackend>>,
    ) -> Option<Self> {
        let waker = match EventFdWaker::new() {
            Ok(waker) => waker,
            Err(err) => {
                eprintln!("uvr-hle-audio: failed to create xaudio2 mixer eventfd: {err}");
                return None;
            }
        };
        let fatal_error = Arc::new(OnceInit::new());
        let reactor_error = Arc::clone(&fatal_error);
        let spawned =
            spawn_reactor_with_weak("uvr-xaudio2-mix", Intake::unbounded(), |own_handle| {
                MixerReactor {
                    actor,
                    backend,
                    own_handle,
                    waker,
                    fatal_error: reactor_error,
                    cadence: QuantumCadence::new(MIXER_QUANTUM),
                    demand_backend: None,
                    demand_generation: 0,
                    has_active: false,
                    pending_pump: true,
                }
            });
        match spawned {
            Ok(handle) => Some(Self {
                handle,
                fatal_error,
            }),
            Err(err) => {
                eprintln!("uvr-hle-audio: failed to spawn xaudio2 mixer reactor: {err}");
                None
            }
        }
    }

    pub(crate) fn notify(&self) {
        if let Err(err) = self.handle.tell(MixerCommand::Wake) {
            if let Some(poll_err) = self.fatal_error.get() {
                eprintln!("uvr-hle-audio: xaudio2 mixer stopped due to poll error: {poll_err}");
            } else {
                eprintln!("uvr-hle-audio: xaudio2 mixer notify failed: {err}");
            }
        }
    }

    pub(crate) fn stop_and_wait(&self) {
        if let Err(err) = self.handle.stop_and_wait() {
            eprintln!("uvr-hle-audio: xaudio2 mixer stop failed: {err}");
        }
    }
}
