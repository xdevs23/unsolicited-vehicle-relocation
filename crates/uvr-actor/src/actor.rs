// SPDX-License-Identifier: MIT

use std::hash::Hash;
use std::sync::Arc;
use std::thread;

use crate::affinity::restore_host_affinity;
use crate::error::{AskError, SendError, SpawnError, WaitError};
use crate::handle::{MailboxExitGuard, MailboxHandle, WeakMailboxHandle, validate_thread_name};
use crate::mailbox::{Coalesce, DeliveryMode, Intake, Mailbox, MailboxPort};
use crate::priority::{ThreadSchedulingClass, enter_scheduling_class};
use crate::reply::ReplySender;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    Continue,
    Stop,
}

pub trait Actor: Send + 'static {
    type Message: Send + 'static;

    fn handle(&mut self, message: Self::Message) -> Flow;

    fn scheduling_class(&self) -> ThreadSchedulingClass {
        ThreadSchedulingClass::Normal
    }

    fn on_stop(&mut self) {}
}

pub struct ActorHandle<M> {
    handle: MailboxHandle<M>,
}

impl<M> Clone for ActorHandle<M> {
    fn clone(&self) -> Self {
        Self {
            handle: self.handle.clone(),
        }
    }
}

impl<M: Send + 'static> ActorHandle<M> {
    pub fn tell(&self, message: M) -> Result<(), SendError<M>> {
        self.handle.tell(message)
    }

    pub fn try_tell(&self, message: M) -> Result<(), SendError<M>> {
        self.handle.try_tell(message)
    }

    pub fn ask<R, F>(&self, build: F) -> Result<R, AskError>
    where
        F: FnOnce(ReplySender<R>) -> M,
        R: Send + 'static,
    {
        self.handle.ask(build)
    }

    #[must_use]
    pub fn downgrade(&self) -> WeakActorHandle<M> {
        WeakActorHandle {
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

pub struct WeakActorHandle<M> {
    handle: WeakMailboxHandle<M>,
}

impl<M> Clone for WeakActorHandle<M> {
    fn clone(&self) -> Self {
        Self {
            handle: self.handle.clone(),
        }
    }
}

impl<M: Send + 'static> WeakActorHandle<M> {
    #[must_use]
    pub fn upgrade(&self) -> Option<ActorHandle<M>> {
        self.handle.upgrade().map(|handle| ActorHandle { handle })
    }

    pub fn tell(&self, message: M) -> Result<(), SendError<M>> {
        self.handle.tell(message)
    }
}

fn spawn_inner<A, K, E, B>(
    name: &str,
    intake: Intake,
    extract_mode: E,
    build: B,
) -> Result<ActorHandle<A::Message>, SpawnError>
where
    A: Actor,
    K: Eq + Hash + Send + Sync + 'static,
    E: Fn(&A::Message) -> DeliveryMode<K> + Send + Sync + 'static,
    B: FnOnce(WeakActorHandle<A::Message>) -> A + Send + 'static,
{
    validate_thread_name(name)?;
    let mailbox = Arc::new(Mailbox::new(intake, extract_mode, None));
    let port: Arc<dyn MailboxPort<A::Message>> =
        Arc::clone(&mailbox) as Arc<dyn MailboxPort<A::Message>>;
    let handle = ActorHandle {
        handle: MailboxHandle::new(port),
    };
    let weak = handle.downgrade();

    let mailbox_for_thread = Arc::clone(&mailbox);
    let spawn_result = thread::Builder::new().name(name.to_owned()).spawn(move || {
        restore_host_affinity();
        mailbox_for_thread.register_owner_thread(thread::current().id());
        let exit_guard = MailboxExitGuard::new(Arc::clone(&mailbox_for_thread));
        let mut actor = build(weak);
        enter_scheduling_class(actor.scheduling_class());
        while let Some(message) = mailbox_for_thread.recv_blocking() {
            if actor.handle(message) == Flow::Stop {
                break;
            }
        }
        actor.on_stop();
        drop(actor);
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

pub fn spawn<A: Actor>(
    name: &str,
    intake: Intake,
    actor: A,
) -> Result<ActorHandle<A::Message>, SpawnError> {
    spawn_inner(
        name,
        intake,
        |_| DeliveryMode::<()>::Appends,
        move |_| actor,
    )
}

pub fn spawn_with_weak<A, B>(
    name: &str,
    intake: Intake,
    build: B,
) -> Result<ActorHandle<A::Message>, SpawnError>
where
    A: Actor,
    B: FnOnce(WeakActorHandle<A::Message>) -> A + Send + 'static,
{
    spawn_inner(name, intake, |_| DeliveryMode::<()>::Appends, build)
}

pub fn spawn_coalescing<A>(
    name: &str,
    intake: Intake,
    actor: A,
) -> Result<ActorHandle<A::Message>, SpawnError>
where
    A: Actor,
    A::Message: Coalesce,
{
    spawn_inner(name, intake, Coalesce::delivery_mode, move |_| actor)
}

pub fn spawn_coalescing_with_weak<A, B>(
    name: &str,
    intake: Intake,
    build: B,
) -> Result<ActorHandle<A::Message>, SpawnError>
where
    A: Actor,
    A::Message: Coalesce,
    B: FnOnce(WeakActorHandle<A::Message>) -> A + Send + 'static,
{
    spawn_inner(name, intake, Coalesce::delivery_mode, build)
}
