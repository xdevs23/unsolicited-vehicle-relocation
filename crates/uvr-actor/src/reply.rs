// SPDX-License-Identifier: MIT

use std::fmt;
use std::sync::{Arc, Condvar, Mutex};

use crate::error::AskError;
use crate::sync::{lock_unpoisoned, wait_unpoisoned};

struct ReplyState<R> {
    value: Option<R>,
    abandoned: bool,
    receiver_dropped: bool,
}

struct ReplySlot<R> {
    state: Mutex<ReplyState<R>>,
    ready: Condvar,
}

impl<R> ReplySlot<R> {
    fn new() -> Self {
        Self {
            state: Mutex::new(ReplyState {
                value: None,
                abandoned: false,
                receiver_dropped: false,
            }),
            ready: Condvar::new(),
        }
    }

    fn complete(&self, value: R) {
        let mut state = lock_unpoisoned(&self.state);
        state.value = Some(value);
        drop(state);
        self.ready.notify_one();
    }

    fn try_complete(&self, value: R) -> Result<(), R> {
        let mut state = lock_unpoisoned(&self.state);
        if state.receiver_dropped {
            return Err(value);
        }
        state.value = Some(value);
        drop(state);
        self.ready.notify_one();
        Ok(())
    }

    fn abandon(&self) {
        let mut state = lock_unpoisoned(&self.state);
        state.abandoned = true;
        drop(state);
        self.ready.notify_one();
    }

    fn abandon_receiver(&self) {
        let mut state = lock_unpoisoned(&self.state);
        state.receiver_dropped = true;
        drop(state);
    }

    fn recv(&self) -> Result<R, AskError> {
        let mut state = lock_unpoisoned(&self.state);
        while state.value.is_none() && !state.abandoned {
            state = wait_unpoisoned(&self.ready, state);
        }
        state.value.take().ok_or(AskError::ActorStopped)
    }
}

pub struct ReplySender<R> {
    slot: Option<Arc<ReplySlot<R>>>,
}

impl<R> ReplySender<R> {
    pub fn send(mut self, value: R) {
        if let Some(slot) = self.slot.take() {
            slot.complete(value);
        }
    }

    pub fn try_send(mut self, value: R) -> Result<(), R> {
        match self.slot.take() {
            Some(slot) => slot.try_complete(value),
            None => Err(value),
        }
    }
}

impl<R> Drop for ReplySender<R> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            slot.abandon();
        }
    }
}

impl<R> fmt::Debug for ReplySender<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReplySender")
            .field("pending", &self.slot.is_some())
            .finish()
    }
}

pub struct ReplyReceiver<R> {
    slot: Arc<ReplySlot<R>>,
}

impl<R> Drop for ReplyReceiver<R> {
    fn drop(&mut self) {
        self.slot.abandon_receiver();
    }
}

impl<R> fmt::Debug for ReplyReceiver<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReplyReceiver").finish_non_exhaustive()
    }
}

impl<R> ReplyReceiver<R> {
    pub fn recv(self) -> Result<R, AskError> {
        self.slot.recv()
    }
}

#[must_use]
pub fn reply_channel<R>() -> (ReplySender<R>, ReplyReceiver<R>) {
    let slot = Arc::new(ReplySlot::new());
    let sender = ReplySender {
        slot: Some(Arc::clone(&slot)),
    };
    let receiver = ReplyReceiver { slot };
    (sender, receiver)
}
