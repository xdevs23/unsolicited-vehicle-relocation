// SPDX-License-Identifier: MIT

use std::collections::{HashMap, VecDeque};
use std::io;
use std::os::fd::OwnedFd;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use io_uring::{IoUring, opcode};
use rustix::io::Errno;
use uvr_gfx_core::{QueueRole, TimelinePoint};

use super::ring::{EventFd, collect_cqes, submit_and_wait_one, submit_ring};
use crate::sync_tracker::CompletionTracker;

pub(super) const WAKE_TOKEN: u64 = 0;
pub(super) const CANCEL_TOKEN: u64 = u64::MAX;

pub(super) struct PendingPoll {
    pub(super) role: QueueRole,
    pub(super) point: TimelinePoint,
    pub(super) fd: OwnedFd,
    tracker: Arc<CompletionTracker>,
    disarmed: bool,
}

impl PendingPoll {
    pub(super) fn new(
        role: QueueRole,
        point: TimelinePoint,
        fd: OwnedFd,
        tracker: Arc<CompletionTracker>,
    ) -> Self {
        Self {
            role,
            point,
            fd,
            tracker,
            disarmed: false,
        }
    }

    pub(super) fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for PendingPoll {
    fn drop(&mut self) {
        if !self.disarmed {
            self.tracker.mark_failed();
        }
    }
}

pub(super) struct ActorRingState {
    pub(super) ring: IoUring,
    pub(super) sq_entries: Arc<AtomicU32>,
    pub(super) max_in_flight: usize,
    pub(super) growth_capped: bool,
    pub(super) pending_overflow: VecDeque<PendingPoll>,
    pub(super) in_flight: HashMap<u64, PendingPoll>,
    pub(super) cqe_buf: Vec<(u64, i32)>,
    next_token: u64,
    pub(super) wake_armed: bool,
}

impl ActorRingState {
    pub(super) fn new(mut ring: IoUring, sq_entries: Arc<AtomicU32>) -> Self {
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

    pub(super) fn alloc_token(&mut self) -> u64 {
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

pub(super) enum DrainMode<'a> {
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
        } else if let Some(mut entry) = state.in_flight.remove(&token) {
            if result_code >= 0 {
                if let Some(completed_point) = confirm(entry.role, entry.point) {
                    tracker.mark_completed(entry.role, completed_point);
                    entry.disarm();
                } else {
                    had_error = true;
                }
                drop(entry);
            } else if result_code == canceled_code {
                match mode {
                    DrainMode::Migrate { requeued, .. } => requeued.push(entry),
                    DrainMode::Shutdown => {
                        had_error = true;
                        drop(entry);
                    }
                }
            } else {
                had_error = true;
                drop(entry);
            }
        }
    }
    had_error
}

pub(super) fn cancel_and_drain_active<F: Fn(QueueRole, TimelinePoint) -> Option<TimelinePoint>>(
    state: &mut ActorRingState,
    tracker: &CompletionTracker,
    confirm: &F,
    mode: &mut DrainMode<'_>,
) -> Result<(), Option<io::Error>> {
    if state.in_flight.is_empty() && !state.wake_armed {
        return Ok(());
    }
    if let Err(err) = submit_ring(&mut state.ring) {
        return Err(Some(err));
    }

    let mut targets: Vec<u64> = state.in_flight.keys().copied().collect();
    if state.wake_armed {
        targets.push(WAKE_TOKEN);
    }

    let mut pending_cancels = 0usize;
    let mut had_error = reap_drain_cqes(state, &mut pending_cancels, tracker, confirm, mode);
    let mut first_io_err: Option<io::Error> = None;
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
        if let Err(err) = submit_and_wait_one(&mut state.ring) {
            ring_ok = false;
            had_error = true;
            if first_io_err.is_none() {
                first_io_err = Some(err);
            }
            break;
        }
        if reap_drain_cqes(state, &mut pending_cancels, tracker, confirm, mode) {
            had_error = true;
        }
    }

    while ring_ok && (!state.in_flight.is_empty() || state.wake_armed || pending_cancels > 0) {
        if let Err(err) = submit_and_wait_one(&mut state.ring) {
            had_error = true;
            if first_io_err.is_none() {
                first_io_err = Some(err);
            }
            break;
        }
        if reap_drain_cqes(state, &mut pending_cancels, tracker, confirm, mode) {
            had_error = true;
        }
    }

    if had_error || !state.in_flight.is_empty() || state.wake_armed {
        Err(first_io_err)
    } else {
        Ok(())
    }
}

pub(super) fn try_grow_ring<F: Fn(QueueRole, TimelinePoint) -> Option<TimelinePoint>>(
    state: &mut ActorRingState,
    wake_fd: &EventFd,
    tracker: &CompletionTracker,
    confirm: &F,
) -> Result<bool, Option<io::Error>> {
    let current_sq = state.sq_entries.load(Ordering::Acquire);
    let Some(next_sq) = current_sq.checked_mul(2) else {
        state.growth_capped = true;
        return Ok(false);
    };
    let Ok(mut new_ring) = IoUring::new(next_sq) else {
        state.growth_capped = true;
        return Ok(false);
    };
    let actual_sq = u32::try_from(new_ring.submission().capacity()).unwrap_or(next_sq);
    if actual_sq <= current_sq {
        state.growth_capped = true;
        drop(new_ring);
        return Ok(false);
    }

    let mut requeued = Vec::with_capacity(state.in_flight.len());
    let mut mode = DrainMode::Migrate {
        wake_fd,
        requeued: &mut requeued,
    };
    if let Err(err) = cancel_and_drain_active(state, tracker, confirm, &mut mode) {
        drop(new_ring);
        for item in requeued.into_iter().rev() {
            state.pending_overflow.push_front(item);
        }
        return Err(err);
    }

    let old_ring = std::mem::replace(&mut state.ring, new_ring);
    drop(old_ring);
    state.sq_entries.store(actual_sq, Ordering::Release);
    state.max_in_flight = state.ring.completion().capacity().saturating_sub(1).max(1);
    for item in requeued.into_iter().rev() {
        state.pending_overflow.push_front(item);
    }
    Ok(true)
}
