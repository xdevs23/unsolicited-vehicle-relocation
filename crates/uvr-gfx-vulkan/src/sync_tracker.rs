// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::{Condvar, Mutex};

use uvr_gfx_core::{GfxError, QueueRole, TimelinePoint};

use crate::error::VulkanError;

struct TrackerState {
    graphics_completed: u64,
    transfer_completed: u64,
    failed: bool,
}

pub struct CompletionTracker {
    state: Mutex<TrackerState>,
    condvar: Condvar,
}

impl CompletionTracker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(TrackerState {
                graphics_completed: 0,
                transfer_completed: 0,
                failed: false,
            }),
            condvar: Condvar::new(),
        }
    }

    pub fn mark_completed(&self, role: QueueRole, point: TimelinePoint) {
        if let Ok(mut guard) = self.state.lock() {
            match role {
                QueueRole::Graphics | QueueRole::Compute => {
                    guard.graphics_completed = guard.graphics_completed.max(point.get());
                }
                QueueRole::Transfer => {
                    guard.transfer_completed = guard.transfer_completed.max(point.get());
                }
            }
            self.condvar.notify_all();
        }
    }

    pub fn mark_failed(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.failed = true;
            self.condvar.notify_all();
        }
    }

    pub fn is_completed(
        &self,
        role: QueueRole,
        target: TimelinePoint,
    ) -> Result<bool, VulkanError> {
        let guard = self
            .state
            .lock()
            .map_err(|_| VulkanError::SyncLockPoisoned)?;
        let current = match role {
            QueueRole::Graphics | QueueRole::Compute => guard.graphics_completed,
            QueueRole::Transfer => guard.transfer_completed,
        };
        if current >= target.get() {
            return Ok(true);
        }
        if guard.failed {
            return Err(VulkanError::from(GfxError::CompletionActorStopped));
        }
        Ok(false)
    }

    pub fn wait_until(&self, role: QueueRole, target: TimelinePoint) -> Result<(), VulkanError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VulkanError::SyncLockPoisoned)?;
        loop {
            let current = match role {
                QueueRole::Graphics | QueueRole::Compute => guard.graphics_completed,
                QueueRole::Transfer => guard.transfer_completed,
            };
            if current >= target.get() {
                return Ok(());
            }
            if guard.failed {
                return Err(VulkanError::from(GfxError::CompletionActorStopped));
            }
            guard = self
                .condvar
                .wait(guard)
                .map_err(|_| VulkanError::SyncLockPoisoned)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::thread;

    use uvr_gfx_core::{GfxError, QueueRole, TimelinePoint};

    use super::CompletionTracker;

    #[test]
    fn tracker_failure_wakes_and_errors_waiters_without_false_completion() {
        let tracker = Arc::new(CompletionTracker::new());
        let p1 = TimelinePoint::new(NonZeroU64::MIN);
        let Some(two) = NonZeroU64::new(2) else {
            panic!("2 is non-zero");
        };
        let p2 = TimelinePoint::new(two);

        let waiter_tracker = Arc::clone(&tracker);
        let waiter = thread::spawn(move || waiter_tracker.wait_until(QueueRole::Transfer, p2));

        tracker.mark_completed(QueueRole::Transfer, p1);
        assert_eq!(
            tracker.is_completed(QueueRole::Transfer, p1).ok(),
            Some(true)
        );
        assert_eq!(
            tracker.is_completed(QueueRole::Transfer, p2).ok(),
            Some(false)
        );

        tracker.mark_failed();

        let Ok(wait_result) = waiter.join() else {
            panic!("waiter thread must not panic");
        };
        assert_eq!(
            wait_result.map_err(GfxError::from),
            Err(GfxError::CompletionActorStopped)
        );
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
    }
}
