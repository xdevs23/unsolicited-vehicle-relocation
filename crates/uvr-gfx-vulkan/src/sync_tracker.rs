// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use uvr_actor::{
    Actor, ActorHandle, Coalesce, ConsistentCell, ConsistentReader, DeliveryMode, Flow, Intake,
    ReplySender, spawn_coalescing,
};
use uvr_gfx_core::{GfxActorRole, GfxError, QueueRole, TimelinePoint};

use crate::error::VulkanError;

#[derive(Clone, Copy)]
struct TrackerState {
    graphics_completed: u64,
    transfer_completed: u64,
    failed: bool,
}

impl TrackerState {
    const fn completed_for(self, role: QueueRole) -> u64 {
        match role {
            QueueRole::Graphics | QueueRole::Compute => self.graphics_completed,
            QueueRole::Transfer => self.transfer_completed,
        }
    }

    const fn check_ready(
        self,
        role: QueueRole,
        target: TimelinePoint,
    ) -> Option<Result<(), GfxError>> {
        if self.completed_for(role) >= target.get() {
            Some(Ok(()))
        } else if self.failed {
            Some(Err(GfxError::CompletionActorStopped))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum TrackerCoalesceKey {
    Notify,
}

enum TrackerCommand {
    Notify,
    Wait {
        role: QueueRole,
        target: TimelinePoint,
        reply: ReplySender<Result<(), GfxError>>,
    },
}

impl Coalesce for TrackerCommand {
    type Key = TrackerCoalesceKey;

    fn delivery_mode(&self) -> DeliveryMode<Self::Key> {
        match self {
            Self::Notify => DeliveryMode::Overwrites(TrackerCoalesceKey::Notify),
            Self::Wait { .. } => DeliveryMode::Appends,
        }
    }
}

struct PendingWaiter {
    role: QueueRole,
    target: TimelinePoint,
    reply: ReplySender<Result<(), GfxError>>,
}

struct TrackerWaiterActor {
    state: ConsistentReader<TrackerState>,
    waiters: Vec<PendingWaiter>,
}

impl TrackerWaiterActor {
    fn wake_ready(&mut self) {
        let current = *self.state.read();
        let mut idx = 0;
        while idx < self.waiters.len() {
            let waiter = &self.waiters[idx];
            if let Some(outcome) = current.check_ready(waiter.role, waiter.target) {
                let ready = self.waiters.swap_remove(idx);
                ready.reply.send(outcome);
            } else {
                idx += 1;
            }
        }
    }
}

impl Actor for TrackerWaiterActor {
    type Message = TrackerCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            TrackerCommand::Notify => self.wake_ready(),
            TrackerCommand::Wait {
                role,
                target,
                reply,
            } => {
                let current = *self.state.read();
                if let Some(outcome) = current.check_ready(role, target) {
                    reply.send(outcome);
                } else {
                    self.waiters.push(PendingWaiter {
                        role,
                        target,
                        reply,
                    });
                }
            }
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        let current = *self.state.read();
        for waiter in self.waiters.drain(..) {
            let outcome = current
                .check_ready(waiter.role, waiter.target)
                .unwrap_or(Err(GfxError::CompletionActorStopped));
            waiter.reply.send(outcome);
        }
    }
}

pub struct CompletionTracker {
    state: ConsistentCell<TrackerState>,
    waiter_actor: ActorHandle<TrackerCommand>,
    stopped: AtomicBool,
}

impl CompletionTracker {
    pub fn new() -> Result<Self, VulkanError> {
        let state = ConsistentCell::new(TrackerState {
            graphics_completed: 0,
            transfer_completed: 0,
            failed: false,
        });
        let waiter_actor = spawn_coalescing(
            "uvr-gfx-tracker",
            Intake::unbounded(),
            TrackerWaiterActor {
                state: state.reader(),
                waiters: Vec::new(),
            },
        )
        .map_err(|source| VulkanError::ActorSpawn {
            actor: GfxActorRole::CompletionTracker,
            source,
        })?;
        Ok(Self {
            state,
            waiter_actor,
            stopped: AtomicBool::new(false),
        })
    }

    pub fn mark_completed(&self, role: QueueRole, point: TimelinePoint) {
        let changed = self.state.modify(|current| {
            let mut next = *current;
            let advanced = match role {
                QueueRole::Graphics | QueueRole::Compute => {
                    let prev = next.graphics_completed;
                    next.graphics_completed = prev.max(point.get());
                    next.graphics_completed > prev
                }
                QueueRole::Transfer => {
                    let prev = next.transfer_completed;
                    next.transfer_completed = prev.max(point.get());
                    next.transfer_completed > prev
                }
            };
            (next, advanced)
        });
        if changed && self.waiter_actor.tell(TrackerCommand::Notify).is_err() {
            self.mark_state_failed();
        }
    }

    fn mark_state_failed(&self) {
        self.state.modify(|current| {
            let mut next = *current;
            next.failed = true;
            (next, ())
        });
    }

    pub fn mark_failed(&self) {
        self.mark_state_failed();
        if self.waiter_actor.tell(TrackerCommand::Notify).is_err() {
            self.waiter_actor.stop();
        }
    }

    pub fn is_completed(
        &self,
        role: QueueRole,
        target: TimelinePoint,
    ) -> Result<bool, VulkanError> {
        let current = *self.state.read();
        match current.check_ready(role, target) {
            Some(Ok(())) => Ok(true),
            Some(Err(err)) => Err(VulkanError::from(err)),
            None => Ok(false),
        }
    }

    pub fn wait_until(&self, role: QueueRole, target: TimelinePoint) -> Result<(), VulkanError> {
        let current = *self.state.read();
        if let Some(outcome) = current.check_ready(role, target) {
            return outcome.map_err(VulkanError::from);
        }
        self.waiter_actor
            .ask(|reply| TrackerCommand::Wait {
                role,
                target,
                reply,
            })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::CompletionTracker, source))?
            .map_err(VulkanError::from)
    }

    pub fn shutdown(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        self.mark_state_failed();
        if let Err(err) = self.waiter_actor.stop_and_wait() {
            eprintln!("uvr-gfx-vulkan: completion tracker waiter actor stop failed: {err}");
        }
    }
}

impl Drop for CompletionTracker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use uvr_actor::reply_channel;
    use uvr_gfx_core::{GfxError, QueueRole, TimelinePoint};

    use super::{CompletionTracker, TrackerCommand};

    fn point(value: u64) -> TimelinePoint {
        let Some(nz) = NonZeroU64::new(value) else {
            panic!("timeline point must be non-zero");
        };
        TimelinePoint::new(nz)
    }

    #[test]
    fn tracker_failure_wakes_registered_waiter_without_false_completion() {
        let Ok(tracker) = CompletionTracker::new() else {
            panic!("completion tracker must spawn");
        };
        let p1 = point(1);
        let p2 = point(2);

        tracker.mark_completed(QueueRole::Transfer, p1);
        assert_eq!(
            tracker.is_completed(QueueRole::Transfer, p1).ok(),
            Some(true)
        );
        assert_eq!(
            tracker.is_completed(QueueRole::Transfer, p2).ok(),
            Some(false)
        );

        let (wait_tx, wait_rx) = reply_channel();
        if let Err(err) = tracker.waiter_actor.tell(TrackerCommand::Wait {
            role: QueueRole::Transfer,
            target: p2,
            reply: wait_tx,
        }) {
            panic!("enqueue waiter failed: {err}");
        }
        let barrier = tracker.waiter_actor.ask(|reply| TrackerCommand::Wait {
            role: QueueRole::Transfer,
            target: p1,
            reply,
        });
        assert_eq!(barrier, Ok(Ok(())));

        tracker.mark_failed();

        assert_eq!(wait_rx.recv(), Ok(Err(GfxError::CompletionActorStopped)));
        assert_eq!(
            tracker.is_completed(QueueRole::Transfer, p1).ok(),
            Some(true)
        );
        assert_eq!(
            tracker
                .is_completed(QueueRole::Transfer, p2)
                .map_err(GfxError::from),
            Err(GfxError::CompletionActorStopped)
        );
        tracker.shutdown();
        assert!(tracker.waiter_actor.is_closed());
    }

    #[test]
    fn tracker_completion_wakes_registered_waiter_deterministically() {
        let Ok(tracker) = CompletionTracker::new() else {
            panic!("completion tracker must spawn");
        };
        let p1 = point(1);
        let p2 = point(2);
        tracker.mark_completed(QueueRole::Graphics, p1);

        let (wait_tx, wait_rx) = reply_channel();
        if let Err(err) = tracker.waiter_actor.tell(TrackerCommand::Wait {
            role: QueueRole::Graphics,
            target: p2,
            reply: wait_tx,
        }) {
            panic!("enqueue waiter failed: {err}");
        }
        let barrier = tracker.waiter_actor.ask(|reply| TrackerCommand::Wait {
            role: QueueRole::Graphics,
            target: p1,
            reply,
        });
        assert_eq!(barrier, Ok(Ok(())));

        tracker.mark_completed(QueueRole::Graphics, p2);
        assert_eq!(wait_rx.recv(), Ok(Ok(())));

        tracker.shutdown();
        assert!(tracker.waiter_actor.is_closed());
    }
}
