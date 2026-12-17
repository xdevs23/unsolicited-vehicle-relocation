// SPDX-License-Identifier: MIT

mod ring;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, VecDeque};
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use io_uring::{IoUring, opcode, types};
use rustix::io::Errno;
use uvr_gfx_core::{GfxError, GfxOperation, QueueRole, TimelinePoint};

pub use self::ring::EventFd;
use self::ring::{
    collect_cqes, create_ring_probing, initial_sq_entries, poll_in_mask, submit_and_wait_one,
    submit_ring,
};
use crate::error::VulkanError;
use crate::sync_tracker::CompletionTracker;

const WAKE_TOKEN: u64 = 0;
const CANCEL_TOKEN: u64 = u64::MAX;

struct PendingPoll {
    role: QueueRole,
    point: TimelinePoint,
    fd: OwnedFd,
}

struct ActorInbox {
    pending: VecDeque<PendingPoll>,
    ring_sq_entries: u32,
    shutdown: bool,
}

pub struct UringCompletionActor {
    inbox: Arc<Mutex<ActorInbox>>,
    wake_fd: Arc<EventFd>,
    tracker: Arc<CompletionTracker>,
    worker: Option<JoinHandle<()>>,
}

impl UringCompletionActor {
    pub fn spawn<F>(
        tracker: Arc<CompletionTracker>,
        active_queues: usize,
        confirm: F,
    ) -> Result<Self, VulkanError>
    where
        F: Fn(QueueRole, TimelinePoint) -> Option<TimelinePoint> + Send + 'static,
    {
        let requested_sq = initial_sq_entries(active_queues);
        let (ring, actual_sq) =
            create_ring_probing(requested_sq).map_err(|source| VulkanError::Io {
                operation: GfxOperation::InitCompletionDriver,
                source,
            })?;
        let wake_fd = Arc::new(EventFd::new()?);
        let inbox = Arc::new(Mutex::new(ActorInbox {
            pending: VecDeque::new(),
            ring_sq_entries: actual_sq,
            shutdown: false,
        }));

        let worker_inbox = Arc::clone(&inbox);
        let worker_wake = Arc::clone(&wake_fd);
        let worker_tracker = Arc::clone(&tracker);
        let worker = thread::Builder::new()
            .name(String::from("uvr-gfx-sync-uring"))
            .spawn(move || {
                run_uring_actor(
                    ring,
                    actual_sq,
                    &worker_inbox,
                    &worker_wake,
                    &worker_tracker,
                    &confirm,
                );
            })
            .map_err(|source| VulkanError::Io {
                operation: GfxOperation::InitCompletionDriver,
                source,
            })?;

        Ok(Self {
            inbox,
            wake_fd,
            tracker,
            worker: Some(worker),
        })
    }

    pub fn enqueue(
        &self,
        role: QueueRole,
        point: TimelinePoint,
        fd: OwnedFd,
    ) -> Result<(), VulkanError> {
        {
            let mut guard = self
                .inbox
                .lock()
                .map_err(|_| VulkanError::SyncLockPoisoned)?;
            if guard.shutdown {
                return Err(VulkanError::from(GfxError::CompletionActorStopped));
            }
            guard.pending.push_back(PendingPoll { role, point, fd });
        }
        self.wake_fd.signal()
    }

    pub fn shutdown(&mut self) {
        if let Ok(mut guard) = self.inbox.lock() {
            guard.shutdown = true;
        } else {
            self.tracker.mark_failed();
        }
        if self.wake_fd.signal().is_err() {
            self.tracker.mark_failed();
        }
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            self.tracker.mark_failed();
        }
    }
}

impl Drop for UringCompletionActor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ActorRingState {
    ring: IoUring,
    sq_entries: u32,
    max_in_flight: usize,
    growth_capped: bool,
    pending_overflow: VecDeque<PendingPoll>,
    in_flight: HashMap<u64, PendingPoll>,
    cqe_buf: Vec<(u64, i32)>,
    next_token: u64,
    wake_armed: bool,
}

impl ActorRingState {
    fn new(mut ring: IoUring, sq_entries: u32) -> Self {
        let max_in_flight = ring.completion().capacity().saturating_sub(1).max(1);
        Self {
            ring,
            sq_entries,
            max_in_flight,
            growth_capped: false,
            pending_overflow: VecDeque::new(),
            in_flight: HashMap::new(),
            cqe_buf: Vec::new(),
            next_token: 1,
            wake_armed: false,
        }
    }

    fn alloc_token(&mut self) -> u64 {
        loop {
            let candidate = self.next_token;
            self.next_token = self.next_token.wrapping_add(1).max(1);
            if candidate != WAKE_TOKEN
                && candidate != CANCEL_TOKEN
                && !self.in_flight.contains_key(&candidate)
            {
                return candidate;
            }
        }
    }
}

enum DrainMode<'a> {
    Migrate {
        wake_fd: &'a EventFd,
        requeued: &'a mut Vec<PendingPoll>,
    },
    Shutdown,
}

fn reap_drain_cqes<F: Fn(QueueRole, TimelinePoint) -> Option<TimelinePoint>>(
    state: &mut ActorRingState,
    pending_cancels: &mut usize,
    tracker: &CompletionTracker,
    confirm: &F,
    mode: &mut DrainMode<'_>,
) -> bool {
    let canceled_code = -Errno::CANCELED.raw_os_error();
    let mut had_error = false;
    collect_cqes(&mut state.ring, &mut state.cqe_buf);
    for (token, result_code) in state.cqe_buf.drain(..) {
        if token == CANCEL_TOKEN {
            *pending_cancels = pending_cancels.saturating_sub(1);
        } else if token == WAKE_TOKEN {
            state.wake_armed = false;
            if let DrainMode::Migrate { wake_fd, .. } = mode {
                if result_code >= 0 {
                    if wake_fd.drain().is_err() {
                        had_error = true;
                    }
                } else if result_code != canceled_code {
                    had_error = true;
                }
            }
        } else if let Some(entry) = state.in_flight.remove(&token) {
            if result_code >= 0 {
                drop(entry.fd);
                if let Some(completed_point) = confirm(entry.role, entry.point) {
                    tracker.mark_completed(entry.role, completed_point);
                } else {
                    had_error = true;
                }
            } else if result_code == canceled_code {
                match mode {
                    DrainMode::Migrate { requeued, .. } => requeued.push(entry),
                    DrainMode::Shutdown => {
                        drop(entry.fd);
                        had_error = true;
                    }
                }
            } else {
                drop(entry.fd);
                had_error = true;
            }
        }
    }
    had_error
}

fn cancel_and_drain_active<F: Fn(QueueRole, TimelinePoint) -> Option<TimelinePoint>>(
    state: &mut ActorRingState,
    tracker: &CompletionTracker,
    confirm: &F,
    mode: &mut DrainMode<'_>,
) -> bool {
    if state.in_flight.is_empty() && !state.wake_armed {
        return false;
    }
    if submit_ring(&mut state.ring).is_err() {
        return true;
    }

    let mut targets: Vec<u64> = state.in_flight.keys().copied().collect();
    if state.wake_armed {
        targets.push(WAKE_TOKEN);
    }

    let mut pending_cancels = 0usize;
    let mut had_error = reap_drain_cqes(state, &mut pending_cancels, tracker, confirm, mode);
    let mut ring_ok = true;

    for target in targets {
        let still_active = if target == WAKE_TOKEN {
            state.wake_armed
        } else {
            state.in_flight.contains_key(&target)
        };
        if !still_active {
            continue;
        }
        let cancel_sqe = opcode::AsyncCancel::new(target)
            .build()
            .user_data(CANCEL_TOKEN);
        // SAFETY: `AsyncCancel` references no user memory buffer and `target` is an active `user_data` token on `state.ring`.
        if unsafe { state.ring.submission().push(&cancel_sqe) }.is_err() {
            ring_ok = false;
            had_error = true;
            break;
        }
        pending_cancels = pending_cancels.saturating_add(1);
        if submit_and_wait_one(&mut state.ring).is_err() {
            ring_ok = false;
            had_error = true;
            break;
        }
        if reap_drain_cqes(state, &mut pending_cancels, tracker, confirm, mode) {
            had_error = true;
        }
    }

    while ring_ok && (!state.in_flight.is_empty() || state.wake_armed || pending_cancels > 0) {
        if submit_and_wait_one(&mut state.ring).is_err() {
            had_error = true;
            break;
        }
        if reap_drain_cqes(state, &mut pending_cancels, tracker, confirm, mode) {
            had_error = true;
        }
    }

    had_error || !state.in_flight.is_empty() || state.wake_armed
}

fn try_grow_ring<F: Fn(QueueRole, TimelinePoint) -> Option<TimelinePoint>>(
    state: &mut ActorRingState,
    inbox: &Mutex<ActorInbox>,
    wake_fd: &EventFd,
    tracker: &CompletionTracker,
    confirm: &F,
) -> Result<bool, ()> {
    let Some(next_sq) = state.sq_entries.checked_mul(2) else {
        state.growth_capped = true;
        return Ok(false);
    };
    let Ok(mut new_ring) = IoUring::new(next_sq) else {
        state.growth_capped = true;
        return Ok(false);
    };
    let actual_sq = u32::try_from(new_ring.submission().capacity()).unwrap_or(next_sq);
    if actual_sq <= state.sq_entries {
        state.growth_capped = true;
        drop(new_ring);
        return Ok(false);
    }

    let mut requeued = Vec::with_capacity(state.in_flight.len());
    let mut mode = DrainMode::Migrate {
        wake_fd,
        requeued: &mut requeued,
    };
    let drain_failed = cancel_and_drain_active(state, tracker, confirm, &mut mode);
    if drain_failed {
        drop(new_ring);
        for item in requeued.into_iter().rev() {
            state.pending_overflow.push_front(item);
        }
        return Err(());
    }

    let old_ring = std::mem::replace(&mut state.ring, new_ring);
    drop(old_ring);
    state.sq_entries = actual_sq;
    state.max_in_flight = state.ring.completion().capacity().saturating_sub(1).max(1);
    for item in requeued.into_iter().rev() {
        state.pending_overflow.push_front(item);
    }
    if let Ok(mut guard) = inbox.lock() {
        guard.ring_sq_entries = actual_sq;
    }
    Ok(true)
}

fn shutdown_uring_actor<F: Fn(QueueRole, TimelinePoint) -> Option<TimelinePoint>>(
    mut state: ActorRingState,
    inbox: &Mutex<ActorInbox>,
    tracker: &CompletionTracker,
    confirm: &F,
) {
    if let Ok(mut guard) = inbox.lock() {
        state.pending_overflow.extend(guard.pending.drain(..));
    }

    let mut mode = DrainMode::Shutdown;
    let unresolved = cancel_and_drain_active(&mut state, tracker, confirm, &mut mode);

    if !state.in_flight.is_empty() || !state.pending_overflow.is_empty() || unresolved {
        tracker.mark_failed();
    }

    drop(state.ring);
    state.in_flight.clear();
    state.pending_overflow.clear();
}

fn run_uring_actor<F: Fn(QueueRole, TimelinePoint) -> Option<TimelinePoint>>(
    ring: IoUring,
    initial_sq: u32,
    inbox: &Mutex<ActorInbox>,
    wake_fd: &EventFd,
    tracker: &CompletionTracker,
    confirm: &F,
) {
    let mut state = ActorRingState::new(ring, initial_sq);

    'actor: loop {
        let shutdown = if let Ok(mut guard) = inbox.lock() {
            state.pending_overflow.extend(guard.pending.drain(..));
            guard.shutdown
        } else {
            tracker.mark_failed();
            break;
        };

        if shutdown {
            break;
        }

        let total_demand = state
            .in_flight
            .len()
            .saturating_add(state.pending_overflow.len());
        if !state.growth_capped && total_demand > state.max_in_flight {
            match try_grow_ring(&mut state, inbox, wake_fd, tracker, confirm) {
                Ok(true) => continue 'actor,
                Ok(false) => {}
                Err(()) => {
                    tracker.mark_failed();
                    break 'actor;
                }
            }
        }

        if !state.wake_armed {
            if state.ring.submission().is_full() && submit_ring(&mut state.ring).is_err() {
                tracker.mark_failed();
                break;
            }
            let wake_sqe = opcode::PollAdd::new(types::Fd(wake_fd.as_raw_fd()), poll_in_mask())
                .build()
                .user_data(WAKE_TOKEN);
            // SAFETY: `wake_fd` outlives `state.ring` because `state.ring` is dropped before `run_uring_actor` returns, and `PollAdd` references no user memory buffer.
            if unsafe { state.ring.submission().push(&wake_sqe) }.is_ok() {
                state.wake_armed = true;
            } else {
                tracker.mark_failed();
                break;
            }
        }

        while state.in_flight.len() < state.max_in_flight {
            let Some(item) = state.pending_overflow.pop_front() else {
                break;
            };
            if state.ring.submission().is_full() && submit_ring(&mut state.ring).is_err() {
                state.pending_overflow.push_front(item);
                tracker.mark_failed();
                break 'actor;
            }
            let token = state.alloc_token();
            let raw_fd = state.in_flight.entry(token).or_insert(item).fd.as_raw_fd();
            let poll_sqe = opcode::PollAdd::new(types::Fd(raw_fd), poll_in_mask())
                .build()
                .user_data(token);
            // SAFETY: `state.in_flight` owns the `OwnedFd` for `raw_fd` until the matching CQE is reaped or `state.ring` is dropped before `state.in_flight`, and `PollAdd` references no user memory buffer.
            if unsafe { state.ring.submission().push(&poll_sqe) }.is_err() {
                if let Some(returned) = state.in_flight.remove(&token) {
                    state.pending_overflow.push_front(returned);
                }
                break;
            }
        }

        if submit_and_wait_one(&mut state.ring).is_err() {
            tracker.mark_failed();
            break;
        }

        collect_cqes(&mut state.ring, &mut state.cqe_buf);
        let mut failed = false;
        for (token, result_code) in state.cqe_buf.drain(..) {
            if token == WAKE_TOKEN {
                state.wake_armed = false;
                if !failed && (result_code < 0 || wake_fd.drain().is_err()) {
                    failed = true;
                }
                continue;
            }
            if let Some(entry) = state.in_flight.remove(&token) {
                drop(entry.fd);
                if !failed {
                    if result_code < 0 {
                        failed = true;
                    } else if let Some(completed_point) = confirm(entry.role, entry.point) {
                        tracker.mark_completed(entry.role, completed_point);
                    } else {
                        failed = true;
                    }
                }
            }
        }
        if failed {
            tracker.mark_failed();
            break 'actor;
        }
    }

    shutdown_uring_actor(state, inbox, tracker, confirm);
}
