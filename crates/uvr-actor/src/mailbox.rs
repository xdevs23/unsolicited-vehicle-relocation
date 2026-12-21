// SPDX-License-Identifier: MIT

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::num::NonZeroUsize;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, ThreadId};

use crate::error::{SendError, WaitError};
use crate::sync::{lock_unpoisoned, wait_unpoisoned};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeliveryMode<K> {
    Overwrites(K),
    Appends,
}

pub trait Coalesce {
    type Key: Eq + Hash + Send + Sync + 'static;

    fn delivery_mode(&self) -> DeliveryMode<Self::Key>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backpressure {
    Block,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intake {
    Unbounded,
    Bounded {
        capacity: NonZeroUsize,
        backpressure: Backpressure,
    },
}

impl Intake {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self::Unbounded
    }

    #[must_use]
    pub const fn blocking(capacity: NonZeroUsize) -> Self {
        Self::Bounded {
            capacity,
            backpressure: Backpressure::Block,
        }
    }

    #[must_use]
    pub const fn rejecting(capacity: NonZeroUsize) -> Self {
        Self::Bounded {
            capacity,
            backpressure: Backpressure::Reject,
        }
    }
}

enum QueueEntry<M, K> {
    Append(M),
    Coalesced { key: Arc<K>, generation: u64 },
}

struct CoalescedSlot<M> {
    message: M,
    generation: u64,
}

pub struct MergeQueue<M, K> {
    order: VecDeque<QueueEntry<M, K>>,
    coalesced: HashMap<Arc<K>, CoalescedSlot<M>>,
    live_count: usize,
    next_generation: u64,
}

impl<M, K> Default for MergeQueue<M, K>
where
    K: Eq + Hash,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<M, K> MergeQueue<M, K>
where
    K: Eq + Hash,
{
    #[must_use]
    pub fn new() -> Self {
        Self {
            order: VecDeque::new(),
            coalesced: HashMap::new(),
            live_count: 0,
            next_generation: 0,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.live_count
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    #[must_use]
    pub fn can_accept_within(&self, mode: &DeliveryMode<K>, capacity: NonZeroUsize) -> bool {
        if self.live_count < capacity.get() {
            return true;
        }
        match mode {
            DeliveryMode::Appends => false,
            DeliveryMode::Overwrites(key) => self.coalesced.contains_key(key),
        }
    }

    fn alloc_generation(&mut self) -> u64 {
        self.next_generation = self.next_generation.wrapping_add(1);
        self.next_generation
    }

    fn compact_tombstones(&mut self) {
        self.order.retain(|entry| match entry {
            QueueEntry::Append(_) => true,
            QueueEntry::Coalesced { key, generation } => self
                .coalesced
                .get(key)
                .is_some_and(|slot| slot.generation == *generation),
        });
    }

    pub fn push(&mut self, message: M, mode: DeliveryMode<K>) -> Option<M> {
        match mode {
            DeliveryMode::Appends => {
                self.order.push_back(QueueEntry::Append(message));
                self.live_count += 1;
                None
            }
            DeliveryMode::Overwrites(key) => {
                if let Some((existing_key, _)) = self.coalesced.get_key_value(&key) {
                    let shared_key = Arc::clone(existing_key);
                    let already_at_tail = matches!(
                        self.order.back(),
                        Some(QueueEntry::Coalesced { key: back_key, .. }) if *back_key == shared_key
                    );
                    if already_at_tail {
                        let slot = self.coalesced.get_mut(&shared_key)?;
                        return Some(std::mem::replace(&mut slot.message, message));
                    }
                    let generation = self.alloc_generation();
                    let previous = {
                        let slot = self.coalesced.get_mut(&shared_key)?;
                        slot.generation = generation;
                        std::mem::replace(&mut slot.message, message)
                    };
                    self.order.push_back(QueueEntry::Coalesced {
                        key: shared_key,
                        generation,
                    });
                    if self.order.len() > self.live_count.saturating_mul(2).max(16) {
                        self.compact_tombstones();
                    }
                    Some(previous)
                } else {
                    let shared_key = Arc::new(key);
                    let generation = self.alloc_generation();
                    self.order.push_back(QueueEntry::Coalesced {
                        key: Arc::clone(&shared_key),
                        generation,
                    });
                    let previous = self.coalesced.insert(
                        shared_key,
                        CoalescedSlot {
                            message,
                            generation,
                        },
                    );
                    self.live_count += 1;
                    previous.map(|slot| slot.message)
                }
            }
        }
    }

    pub fn pop(&mut self) -> Option<M> {
        while let Some(entry) = self.order.pop_front() {
            match entry {
                QueueEntry::Append(message) => {
                    self.live_count -= 1;
                    return Some(message);
                }
                QueueEntry::Coalesced { key, generation } => {
                    let is_current = self
                        .coalesced
                        .get(&key)
                        .is_some_and(|slot| slot.generation == generation);
                    if is_current && let Some(slot) = self.coalesced.remove(&key) {
                        self.live_count -= 1;
                        return Some(slot.message);
                    }
                }
            }
        }
        None
    }

    pub fn drain_all(&mut self) -> Vec<M> {
        let mut drained = Vec::with_capacity(self.live_count);
        while let Some(message) = self.pop() {
            drained.push(message);
        }
        self.coalesced.clear();
        drained
    }
}

pub(crate) trait MailboxPort<M>: Send + Sync {
    fn send(&self, message: M, allow_block: bool) -> Result<(), SendError<M>>;
    fn close_producers(&self);
    fn request_stop(&self);
    fn is_closed(&self) -> bool;
    fn is_owner_thread(&self) -> bool;
    fn wait_stopped(&self) -> Result<(), WaitError>;
}

pub(crate) enum DrainOutcome {
    Ready { producers_closed: bool },
    StopRequested,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MailboxLifecycle {
    Open,
    ProducersClosed,
    Stopping,
    Stopped,
}

struct MailboxState<M, K> {
    queue: MergeQueue<M, K>,
    lifecycle: MailboxLifecycle,
}

pub(crate) struct Mailbox<M, K, F> {
    intake: Intake,
    extract_mode: F,
    wake_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    owner_thread: OnceLock<ThreadId>,
    state: Mutex<MailboxState<M, K>>,
    not_empty: Condvar,
    not_full: Condvar,
    stopped: Condvar,
}

impl<M, K, F> Mailbox<M, K, F>
where
    K: Eq + Hash,
    F: Fn(&M) -> DeliveryMode<K>,
{
    pub(crate) fn new(
        intake: Intake,
        extract_mode: F,
        wake_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        Self {
            intake,
            extract_mode,
            wake_hook,
            owner_thread: OnceLock::new(),
            state: Mutex::new(MailboxState {
                queue: MergeQueue::new(),
                lifecycle: MailboxLifecycle::Open,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            stopped: Condvar::new(),
        }
    }

    pub(crate) fn register_owner_thread(&self, thread_id: ThreadId) {
        if self.owner_thread.get().is_none() {
            match self.owner_thread.set(thread_id) {
                Ok(()) | Err(_) => {}
            }
        }
    }

    fn is_current_owner(&self) -> bool {
        self.owner_thread.get().copied() == Some(thread::current().id())
    }

    fn notify_wake(&self) {
        if let Some(hook) = &self.wake_hook {
            hook();
        }
    }

    pub(crate) fn recv_blocking(&self) -> Option<M> {
        let mut state = lock_unpoisoned(&self.state);
        loop {
            if matches!(
                state.lifecycle,
                MailboxLifecycle::Stopping | MailboxLifecycle::Stopped
            ) {
                return None;
            }
            if let Some(message) = state.queue.pop() {
                drop(state);
                self.not_full.notify_one();
                return Some(message);
            }
            if state.lifecycle == MailboxLifecycle::ProducersClosed {
                return None;
            }
            state = wait_unpoisoned(&self.not_empty, state);
        }
    }

    pub(crate) fn drain_ready(&self, out: &mut Vec<M>) -> DrainOutcome {
        let mut state = lock_unpoisoned(&self.state);
        if matches!(
            state.lifecycle,
            MailboxLifecycle::Stopping | MailboxLifecycle::Stopped
        ) {
            return DrainOutcome::StopRequested;
        }
        while let Some(message) = state.queue.pop() {
            out.push(message);
        }
        let producers_closed = state.lifecycle == MailboxLifecycle::ProducersClosed;
        let drained_any = !out.is_empty();
        drop(state);
        if drained_any {
            self.not_full.notify_all();
        }
        DrainOutcome::Ready { producers_closed }
    }

    pub(crate) fn mark_stopped_and_drain(&self) {
        let mut state = lock_unpoisoned(&self.state);
        state.lifecycle = MailboxLifecycle::Stopped;
        let remaining = state.queue.drain_all();
        drop(state);
        self.not_full.notify_all();
        self.stopped.notify_all();
        drop(remaining);
    }
}

impl<M, K, F> MailboxPort<M> for Mailbox<M, K, F>
where
    M: Send,
    K: Eq + Hash + Send + Sync,
    F: Fn(&M) -> DeliveryMode<K> + Send + Sync,
{
    fn send(&self, message: M, allow_block: bool) -> Result<(), SendError<M>> {
        let mode = (self.extract_mode)(&message);
        let mut state = lock_unpoisoned(&self.state);
        loop {
            if state.lifecycle != MailboxLifecycle::Open {
                return Err(SendError::ActorStopped(message));
            }
            if let Intake::Bounded {
                capacity,
                backpressure,
            } = self.intake
                && !state.queue.can_accept_within(&mode, capacity)
            {
                if allow_block && backpressure == Backpressure::Block {
                    if self.is_current_owner() {
                        return Err(SendError::SelfCall(message));
                    }
                    state = wait_unpoisoned(&self.not_full, state);
                    continue;
                }
                return Err(SendError::Full(message));
            }
            let superseded = state.queue.push(message, mode);
            drop(state);
            self.not_empty.notify_one();
            self.notify_wake();
            drop(superseded);
            return Ok(());
        }
    }

    fn close_producers(&self) {
        let mut state = lock_unpoisoned(&self.state);
        if state.lifecycle == MailboxLifecycle::Open {
            state.lifecycle = MailboxLifecycle::ProducersClosed;
        }
        drop(state);
        self.not_empty.notify_all();
        self.notify_wake();
    }

    fn request_stop(&self) {
        let mut state = lock_unpoisoned(&self.state);
        if state.lifecycle != MailboxLifecycle::Stopped {
            state.lifecycle = MailboxLifecycle::Stopping;
        }
        drop(state);
        self.not_empty.notify_all();
        self.not_full.notify_all();
        self.notify_wake();
    }

    fn is_closed(&self) -> bool {
        lock_unpoisoned(&self.state).lifecycle != MailboxLifecycle::Open
    }

    fn is_owner_thread(&self) -> bool {
        self.is_current_owner()
    }

    fn wait_stopped(&self) -> Result<(), WaitError> {
        if self.is_current_owner() {
            return Err(WaitError::SelfCall);
        }
        let mut state = lock_unpoisoned(&self.state);
        while state.lifecycle != MailboxLifecycle::Stopped {
            state = wait_unpoisoned(&self.stopped, state);
        }
        Ok(())
    }
}
