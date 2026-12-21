// SPDX-License-Identifier: MIT

use std::hash::Hash;
use std::sync::{Arc, Weak};

use crate::error::{AskError, SendError, SpawnError, WaitError};
use crate::mailbox::{DeliveryMode, Mailbox, MailboxPort};
use crate::reply::{ReplySender, reply_channel};

pub(crate) fn validate_thread_name(name: &str) -> Result<(), SpawnError> {
    if name.contains('\0') {
        return Err(SpawnError::InvalidName);
    }
    Ok(())
}

struct StrongMailboxInner<M> {
    port: Arc<dyn MailboxPort<M>>,
}

impl<M> Drop for StrongMailboxInner<M> {
    fn drop(&mut self) {
        self.port.close_producers();
    }
}

pub(crate) struct MailboxHandle<M> {
    inner: Arc<StrongMailboxInner<M>>,
}

impl<M> Clone for MailboxHandle<M> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<M: Send + 'static> MailboxHandle<M> {
    pub(crate) fn new(port: Arc<dyn MailboxPort<M>>) -> Self {
        Self {
            inner: Arc::new(StrongMailboxInner { port }),
        }
    }

    pub(crate) fn tell(&self, message: M) -> Result<(), SendError<M>> {
        self.inner.port.send(message, true)
    }

    pub(crate) fn try_tell(&self, message: M) -> Result<(), SendError<M>> {
        self.inner.port.send(message, false)
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, AskError>
    where
        F: FnOnce(ReplySender<R>) -> M,
        R: Send + 'static,
    {
        if self.inner.port.is_owner_thread() {
            return Err(AskError::SelfCall);
        }
        let (reply_tx, reply_rx) = reply_channel();
        let message = build(reply_tx);
        match self.tell(message) {
            Ok(()) => reply_rx.recv(),
            Err(SendError::ActorStopped(_)) => Err(AskError::ActorStopped),
            Err(SendError::Full(_)) => Err(AskError::MailboxFull),
            Err(SendError::SelfCall(_)) => Err(AskError::SelfCall),
        }
    }

    pub(crate) fn downgrade(&self) -> WeakMailboxHandle<M> {
        WeakMailboxHandle {
            inner: Arc::downgrade(&self.inner),
        }
    }

    pub(crate) fn stop(&self) {
        self.inner.port.request_stop();
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.inner.port.is_closed()
    }

    pub(crate) fn wait_stopped(&self) -> Result<(), WaitError> {
        self.inner.port.wait_stopped()
    }

    pub(crate) fn stop_and_wait(&self) -> Result<(), WaitError> {
        if self.inner.port.is_owner_thread() {
            return Err(WaitError::SelfCall);
        }
        self.stop();
        self.wait_stopped()
    }
}

pub(crate) struct WeakMailboxHandle<M> {
    inner: Weak<StrongMailboxInner<M>>,
}

impl<M> Clone for WeakMailboxHandle<M> {
    fn clone(&self) -> Self {
        Self {
            inner: Weak::clone(&self.inner),
        }
    }
}

impl<M: Send + 'static> WeakMailboxHandle<M> {
    pub(crate) fn upgrade(&self) -> Option<MailboxHandle<M>> {
        self.inner.upgrade().map(|inner| MailboxHandle { inner })
    }

    pub(crate) fn tell(&self, message: M) -> Result<(), SendError<M>> {
        match self.upgrade() {
            Some(handle) => handle.tell(message),
            None => Err(SendError::ActorStopped(message)),
        }
    }
}

pub(crate) struct MailboxExitGuard<M, K, F>
where
    K: Eq + Hash,
    F: Fn(&M) -> DeliveryMode<K>,
{
    mailbox: Arc<Mailbox<M, K, F>>,
}

impl<M, K, F> MailboxExitGuard<M, K, F>
where
    K: Eq + Hash,
    F: Fn(&M) -> DeliveryMode<K>,
{
    pub(crate) fn new(mailbox: Arc<Mailbox<M, K, F>>) -> Self {
        Self { mailbox }
    }
}

impl<M, K, F> Drop for MailboxExitGuard<M, K, F>
where
    K: Eq + Hash,
    F: Fn(&M) -> DeliveryMode<K>,
{
    fn drop(&mut self) {
        self.mailbox.mark_stopped_and_drain();
    }
}
