// SPDX-License-Identifier: MIT

use std::io;
use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_actor::{
    AskError, ConsistentReader, Flow, Intake, OnceInit, ReactorBackend, ReactorHandle,
    WeakActorHandle, spawn_reactor,
};
use uvr_runtime_core::AudioBackend;

use crate::reactor_wake::EventFdWaker;
use crate::xaudio2_actor::XAudio2Command;
use crate::xaudio2_state::pump_actor_active_voices;

const MIXER_QUANTUM: Duration = Duration::from_millis(10);

enum MixerCommand {
    Wake,
}

enum MixerEvent {
    Pump,
}

struct MixerReactor {
    actor: WeakActorHandle<XAudio2Command>,
    backend: ConsistentReader<Arc<dyn AudioBackend>>,
    waker: EventFdWaker,
    fatal_error: Arc<OnceInit<Arc<io::Error>>>,
    has_active: bool,
    pending_pump: bool,
}

impl MixerReactor {
    fn pump_now(&mut self) -> Flow {
        let Some(actor) = self.actor.upgrade() else {
            return Flow::Stop;
        };
        let backend = self.backend.read();
        match pump_actor_active_voices(&actor, backend.as_ref(), Instant::now()) {
            Ok(has_active) => {
                self.has_active = has_active;
                Flow::Continue
            }
            Err(AskError::ActorStopped) => Flow::Stop,
            Err(err) => {
                eprintln!("uvr-hle-audio: xaudio2 mixer pump failed: {err}");
                self.has_active = false;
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

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        match command {
            MixerCommand::Wake => {
                self.pending_pump = true;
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
        let timeout = self.has_active.then_some(MIXER_QUANTUM);
        let woken = self.waker.poll_wait(timeout)?;
        if self.has_active && !woken {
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
        let reactor = MixerReactor {
            actor,
            backend,
            waker,
            fatal_error: Arc::clone(&fatal_error),
            has_active: false,
            pending_pump: true,
        };
        match spawn_reactor("uvr-xaudio2-mix", Intake::unbounded(), reactor) {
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
