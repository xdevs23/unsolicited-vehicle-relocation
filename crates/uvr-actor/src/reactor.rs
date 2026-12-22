// SPDX-License-Identifier: MIT

use std::error::Error;
use std::sync::{Arc, OnceLock};
use std::thread;

use crate::actor::Flow;
use crate::affinity::restore_host_affinity;
use crate::error::{AskError, SendError, SpawnError, WaitError};
use crate::handle::{MailboxExitGuard, MailboxHandle, WeakMailboxHandle, validate_thread_name};
use crate::mailbox::{DeliveryMode, DrainOutcome, Intake, Mailbox, MailboxPort};
use crate::priority::{ThreadSchedulingClass, enter_scheduling_class};
use crate::reply::ReplySender;

pub trait ReactorWaker: Send + Sync + 'static {
    fn wake(&self);
}

pub trait ReactorBackend: Send + 'static {
    type Command: Send + 'static;
    type Event;
    type Error: Error + Send + 'static;
    type Waker: ReactorWaker;

    fn waker(&self) -> Self::Waker;

    fn handle_command(&mut self, command: Self::Command) -> Flow;

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error>;

    fn handle_event(&mut self, event: Self::Event) -> Flow;

    fn handle_error(&mut self, error: Self::Error) -> Flow;

    fn has_pending_work(&self) -> bool {
        false
    }

    fn scheduling_class(&self) -> ThreadSchedulingClass {
        ThreadSchedulingClass::Normal
    }

    fn on_shutdown(&mut self) -> Flow {
        Flow::Stop
    }

    fn on_stop(&mut self) {}
}

pub struct ReactorHandle<C> {
    handle: MailboxHandle<C>,
}

impl<C> Clone for ReactorHandle<C> {
    fn clone(&self) -> Self {
        Self {
            handle: self.handle.clone(),
        }
    }
}

impl<C: Send + 'static> ReactorHandle<C> {
    pub fn tell(&self, command: C) -> Result<(), SendError<C>> {
        self.handle.tell(command)
    }

    pub fn try_tell(&self, command: C) -> Result<(), SendError<C>> {
        self.handle.try_tell(command)
    }

    pub fn ask<R, F>(&self, build: F) -> Result<R, AskError>
    where
        F: FnOnce(ReplySender<R>) -> C,
        R: Send + 'static,
    {
        self.handle.ask(build)
    }

    #[must_use]
    pub fn downgrade(&self) -> WeakReactorHandle<C> {
        WeakReactorHandle {
            handle: self.handle.downgrade(),
        }
    }

    pub fn stop(&self) {
        self.handle.stop();
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.handle.is_closed()
    }

    pub fn wait_stopped(&self) -> Result<(), WaitError> {
        self.handle.wait_stopped()
    }

    pub fn stop_and_wait(&self) -> Result<(), WaitError> {
        self.handle.stop_and_wait()
    }
}

pub struct WeakReactorHandle<C> {
    handle: WeakMailboxHandle<C>,
}

impl<C> Clone for WeakReactorHandle<C> {
    fn clone(&self) -> Self {
        Self {
            handle: self.handle.clone(),
        }
    }
}

impl<C: Send + 'static> WeakReactorHandle<C> {
    #[must_use]
    pub fn upgrade(&self) -> Option<ReactorHandle<C>> {
        self.handle.upgrade().map(|handle| ReactorHandle { handle })
    }

    pub fn tell(&self, command: C) -> Result<(), SendError<C>> {
        self.handle.tell(command)
    }
}

fn run_reactor_loop<B, F>(mut backend: B, mailbox: &Mailbox<B::Command, (), F>)
where
    B: ReactorBackend,
    F: Fn(&B::Command) -> DeliveryMode<()>,
{
    enter_scheduling_class(backend.scheduling_class());
    let mut commands = Vec::new();
    let mut events = Vec::new();
    let mut shutting_down = false;

    loop {
        commands.clear();
        let outcome = mailbox.drain_ready(&mut commands);

        let mut stop_now = false;
        for command in commands.drain(..) {
            if backend.handle_command(command) == Flow::Stop {
                stop_now = true;
                break;
            }
        }
        if stop_now {
            break;
        }

        let should_begin_shutdown = match outcome {
            DrainOutcome::StopRequested => true,
            DrainOutcome::Ready { producers_closed } => producers_closed,
        };
        if should_begin_shutdown && !shutting_down {
            shutting_down = true;
            if backend.on_shutdown() == Flow::Stop {
                break;
            }
        }
        if shutting_down && !backend.has_pending_work() {
            break;
        }

        events.clear();
        match backend.wait_events(&mut events) {
            Ok(()) => {
                for event in events.drain(..) {
                    if backend.handle_event(event) == Flow::Stop {
                        stop_now = true;
                        break;
                    }
                }
                if stop_now {
                    break;
                }
            }
            Err(error) => {
                if backend.handle_error(error) == Flow::Stop {
                    break;
                }
            }
        }
    }

    backend.on_stop();
}

pub fn spawn_reactor<B>(
    name: &str,
    intake: Intake,
    backend: B,
) -> Result<ReactorHandle<B::Command>, SpawnError>
where
    B: ReactorBackend,
{
    spawn_reactor_with_weak(name, intake, move |_| backend)
}

pub fn spawn_reactor_with_weak<B, F>(
    name: &str,
    intake: Intake,
    build: F,
) -> Result<ReactorHandle<B::Command>, SpawnError>
where
    B: ReactorBackend,
    F: FnOnce(WeakReactorHandle<B::Command>) -> B,
{
    validate_thread_name(name)?;
    let waker_slot: Arc<OnceLock<B::Waker>> = Arc::new(OnceLock::new());
    let waker_for_hook = Arc::clone(&waker_slot);
    let wake_hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        if let Some(waker) = waker_for_hook.get() {
            waker.wake();
        }
    });

    let mailbox = Arc::new(Mailbox::new(
        intake,
        |_| DeliveryMode::<()>::Appends,
        Some(wake_hook),
    ));
    let port: Arc<dyn MailboxPort<B::Command>> =
        Arc::clone(&mailbox) as Arc<dyn MailboxPort<B::Command>>;
    let handle = ReactorHandle {
        handle: MailboxHandle::new(port),
    };
    let weak = handle.downgrade();

    let backend = build(weak);
    let waker = backend.waker();
    match waker_slot.set(waker) {
        Ok(()) | Err(_) => {}
    }

    let mailbox_for_thread = Arc::clone(&mailbox);
    let spawn_result = thread::Builder::new().name(name.to_owned()).spawn(move || {
        restore_host_affinity();
        mailbox_for_thread.register_owner_thread(thread::current().id());
        let exit_guard = MailboxExitGuard::new(Arc::clone(&mailbox_for_thread));
        run_reactor_loop(backend, &mailbox_for_thread);
        drop(exit_guard);
    });

    match spawn_result {
        Ok(join_handle) => {
            mailbox.register_owner_thread(join_handle.thread().id());
            drop(join_handle);
            Ok(handle)
        }
        Err(source) => {
            mailbox.mark_stopped_and_drain();
            Err(SpawnError::ThreadSpawn { source })
        }
    }
}
