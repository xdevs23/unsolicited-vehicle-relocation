// SPDX-License-Identifier: MIT

mod ring;
mod state;
#[cfg(test)]
mod tests;

use std::error::Error;
use std::fmt;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use io_uring::{opcode, types};
use uvr_actor::{
    Flow, Intake, ReactorBackend, ReactorHandle, ReactorWaker, WeakReactorHandle, spawn_reactor,
};
use uvr_gfx_core::{GfxActorRole, GfxOperation, QueueRole, TimelinePoint};

pub use self::ring::EventFd;
use self::ring::{
    collect_cqes, create_ring_probing, initial_sq_entries, poll_in_mask, submit_and_wait_one,
    submit_ring,
};
use self::state::{
    ActorRingState, DrainMode, PendingPoll, WAKE_TOKEN, cancel_and_drain_active, try_grow_ring,
};
use crate::error::VulkanError;
use crate::sync_tracker::CompletionTracker;

enum UringCommand {
    Poll(PendingPoll),
    Shutdown,
}

#[derive(Debug)]
enum UringReactorError {
    StateUnavailable,
    Submit(io::Error),
    WakeDrain(io::Error),
    SubmissionQueueFull,
    MigrationDrainFailed { source: Option<io::Error> },
    BatchCompletionFailed,
}

impl fmt::Display for UringReactorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StateUnavailable => f.write_str("io_uring completion state unavailable"),
            Self::Submit(err) => write!(f, "io_uring submit failed: {err}"),
            Self::WakeDrain(err) => write!(f, "io_uring wakeup eventfd drain failed: {err}"),
            Self::SubmissionQueueFull => {
                f.write_str("io_uring submission queue full while arming wakeup")
            }
            Self::MigrationDrainFailed { source: Some(err) } => {
                write!(f, "io_uring ring growth drain failed: {err}")
            }
            Self::MigrationDrainFailed { source: None } => {
                f.write_str("io_uring ring growth drain failed")
            }
            Self::BatchCompletionFailed => {
                f.write_str("io_uring completion batch reported poll or timeline failure")
            }
        }
    }
}

impl Error for UringReactorError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Submit(err)
            | Self::WakeDrain(err)
            | Self::MigrationDrainFailed { source: Some(err) } => Some(err),
            Self::StateUnavailable
            | Self::SubmissionQueueFull
            | Self::MigrationDrainFailed { source: None }
            | Self::BatchCompletionFailed => None,
        }
    }
}

struct UringWaker {
    wake_fd: Arc<EventFd>,
    tracker: Arc<CompletionTracker>,
}

impl ReactorWaker for UringWaker {
    fn wake(&self) {
        if let Err(err) = self.wake_fd.signal() {
            eprintln!("uvr-gfx-vulkan: io_uring wakeup signal failed: {err}");
            self.tracker.mark_failed();
        }
    }
}

#[derive(Clone)]
pub struct UringEnqueueHandle {
    handle: WeakReactorHandle<UringCommand>,
    tracker: Arc<CompletionTracker>,
}

impl UringEnqueueHandle {
    pub fn enqueue(
        &self,
        role: QueueRole,
        point: TimelinePoint,
        fd: OwnedFd,
    ) -> Result<(), VulkanError> {
        let poll = PendingPoll::new(role, point, fd, Arc::clone(&self.tracker));
        match self.handle.tell(UringCommand::Poll(poll)) {
            Ok(()) => Ok(()),
            Err(err) => {
                if let UringCommand::Poll(mut returned) = err.into_inner() {
                    returned.disarm();
                }
                Err(VulkanError::actor_stopped(GfxActorRole::CompletionDriver))
            }
        }
    }
}

pub struct UringCompletionActor {
    handle: ReactorHandle<UringCommand>,
    tracker: Arc<CompletionTracker>,
    ring_sq_entries: Arc<AtomicU32>,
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
        let ring_sq_entries = Arc::new(AtomicU32::new(actual_sq));
        let wake_fd = Arc::new(EventFd::new()?);
        let backend = UringReactorBackend {
            state: Some(ActorRingState::new(ring, Arc::clone(&ring_sq_entries))),
            wake_fd,
            tracker: Arc::clone(&tracker),
            confirm,
        };
        let handle = spawn_reactor("uvr-gfx-sync-uring", Intake::unbounded(), backend).map_err(
            |source| VulkanError::ActorSpawn {
                actor: GfxActorRole::CompletionDriver,
                source,
            },
        )?;

        Ok(Self {
            handle,
            tracker,
            ring_sq_entries,
        })
    }

    #[must_use]
    pub fn enqueue_handle(&self) -> UringEnqueueHandle {
        UringEnqueueHandle {
            handle: self.handle.downgrade(),
            tracker: Arc::clone(&self.tracker),
        }
    }

    pub fn shutdown(&self) {
        let wait_res = if self.handle.tell(UringCommand::Shutdown).is_ok() {
            self.handle.wait_stopped()
        } else {
            self.handle.stop_and_wait()
        };
        if let Err(err) = wait_res {
            let sq = self.ring_sq_entries.load(Ordering::Acquire);
            eprintln!("uvr-gfx-vulkan: io_uring completion reactor (sq={sq}) stop failed: {err}");
            self.tracker.mark_failed();
        }
    }
}

impl Drop for UringCompletionActor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct UringReactorBackend<F> {
    state: Option<ActorRingState>,
    wake_fd: Arc<EventFd>,
    tracker: Arc<CompletionTracker>,
    confirm: F,
}

impl<F> ReactorBackend for UringReactorBackend<F>
where
    F: Fn(QueueRole, TimelinePoint) -> Option<TimelinePoint> + Send + 'static,
{
    type Command = UringCommand;
    type Event = ();
    type Error = UringReactorError;
    type Waker = UringWaker;

    fn waker(&self) -> Self::Waker {
        UringWaker {
            wake_fd: Arc::clone(&self.wake_fd),
            tracker: Arc::clone(&self.tracker),
        }
    }

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        match command {
            UringCommand::Poll(poll) => {
                if let Some(state) = self.state.as_mut() {
                    state.pending_overflow.push_back(poll);
                    Flow::Continue
                } else {
                    drop(poll);
                    Flow::Stop
                }
            }
            UringCommand::Shutdown => Flow::Stop,
        }
    }

    fn wait_events(&mut self, _events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        let Some(state) = self.state.as_mut() else {
            return Err(UringReactorError::StateUnavailable);
        };

        let total_demand = state
            .in_flight
            .len()
            .saturating_add(state.pending_overflow.len());
        if !state.growth_capped && total_demand > state.max_in_flight {
            match try_grow_ring(state, &self.wake_fd, &self.tracker, &self.confirm) {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(source) => return Err(UringReactorError::MigrationDrainFailed { source }),
            }
        }

        if !state.wake_armed {
            if state.ring.submission().is_full() {
                submit_ring(&mut state.ring).map_err(UringReactorError::Submit)?;
            }
            let wake_sqe =
                opcode::PollAdd::new(types::Fd(self.wake_fd.as_raw_fd()), poll_in_mask())
                    .build()
                    .user_data(WAKE_TOKEN);
            // SAFETY: `self.wake_fd` outlives `state.ring` because `on_stop` drops `state.ring` before `self` drops, and `PollAdd` references no user memory buffer.
            if unsafe { state.ring.submission().push(&wake_sqe) }.is_ok() {
                state.wake_armed = true;
            } else {
                return Err(UringReactorError::SubmissionQueueFull);
            }
        }

        while state.in_flight.len() < state.max_in_flight {
            let Some(item) = state.pending_overflow.pop_front() else {
                break;
            };
            if state.ring.submission().is_full()
                && let Err(err) = submit_ring(&mut state.ring)
            {
                state.pending_overflow.push_front(item);
                return Err(UringReactorError::Submit(err));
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

        submit_and_wait_one(&mut state.ring).map_err(UringReactorError::Submit)?;

        collect_cqes(&mut state.ring, &mut state.cqe_buf);
        let mut batch_err: Option<UringReactorError> = None;
        for (token, result_code) in state.cqe_buf.drain(..) {
            if token == WAKE_TOKEN {
                state.wake_armed = false;
                if batch_err.is_none() {
                    if result_code < 0 {
                        batch_err = Some(UringReactorError::BatchCompletionFailed);
                    } else if let Err(err) = self.wake_fd.drain() {
                        batch_err = Some(UringReactorError::WakeDrain(err));
                    }
                }
                continue;
            }
            if let Some(mut entry) = state.in_flight.remove(&token) {
                if batch_err.is_none() {
                    if result_code < 0 {
                        batch_err = Some(UringReactorError::BatchCompletionFailed);
                    } else if let Some(completed_point) = (self.confirm)(entry.role, entry.point) {
                        self.tracker.mark_completed(entry.role, completed_point);
                        entry.disarm();
                    } else {
                        batch_err = Some(UringReactorError::BatchCompletionFailed);
                    }
                }
                drop(entry);
            }
        }
        if let Some(err) = batch_err {
            return Err(err);
        }
        Ok(())
    }

    fn handle_event(&mut self, (): Self::Event) -> Flow {
        Flow::Continue
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        eprintln!("uvr-gfx-vulkan: io_uring completion reactor stopped: {error}");
        self.tracker.mark_failed();
        Flow::Stop
    }

    fn on_stop(&mut self) {
        if let Some(mut state) = self.state.take() {
            let mut mode = DrainMode::Shutdown;
            let drain_res =
                cancel_and_drain_active(&mut state, &self.tracker, &self.confirm, &mut mode);
            if !state.in_flight.is_empty()
                || !state.pending_overflow.is_empty()
                || drain_res.is_err()
            {
                self.tracker.mark_failed();
            }
            drop(state.ring);
            state.in_flight.clear();
            state.pending_overflow.clear();
        }
    }
}
