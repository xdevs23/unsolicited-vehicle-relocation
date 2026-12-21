// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_actor::ActorHandle;
use uvr_gfx_core::{GfxOperation, QueueRole, SubmissionTicket};

use super::ops::{QueueOps, VulkanQueueOps};
use super::{QueueCommand, SubmitCompletion, SubmitOutcome};
use crate::error::VulkanError;
use crate::sync_tracker::CompletionTracker;

struct FallbackWaitGuard<'a, O: QueueOps> {
    ops: &'a O,
    queue_actor: &'a ActorHandle<QueueCommand>,
    role: QueueRole,
    retired_binary_sem: Option<vk::Semaphore>,
}

impl<O: QueueOps> FallbackWaitGuard<'_, O> {
    fn take_retired_binary_sem(&mut self) -> Option<vk::Semaphore> {
        self.retired_binary_sem.take()
    }
}

impl<O: QueueOps> Drop for FallbackWaitGuard<'_, O> {
    fn drop(&mut self) {
        let retired_binary_sem = self.retired_binary_sem.take();
        let accepted = match self
            .queue_actor
            .ask(|reply| QueueCommand::FinishFallbackWait {
                retired_binary_sem,
                reply,
            }) {
            Ok(accepted) => accepted,
            Err(err) => {
                eprintln!(
                    "uvr-gfx-vulkan: failed to finish {:?} fallback wait: {err}",
                    self.role
                );
                false
            }
        };
        if !accepted && let Some(sem) = retired_binary_sem {
            self.ops.destroy_semaphore(sem);
        }
    }
}

pub(crate) fn finish_vulkan_submit_outcome(
    device: &ash::Device,
    queue_actor: &ActorHandle<QueueCommand>,
    tracker: &CompletionTracker,
    outcome: SubmitOutcome,
) -> Result<SubmissionTicket, VulkanError> {
    if matches!(outcome.completion, SubmitCompletion::Tracked) {
        return Ok(outcome.ticket);
    }
    finish_submit_outcome(
        &VulkanQueueOps {
            device: device.clone(),
            sync_fd: None,
        },
        queue_actor,
        tracker,
        outcome,
    )
}

pub(super) fn finish_submit_outcome<O: QueueOps>(
    ops: &O,
    queue_actor: &ActorHandle<QueueCommand>,
    tracker: &CompletionTracker,
    outcome: SubmitOutcome,
) -> Result<SubmissionTicket, VulkanError> {
    let ticket = outcome.ticket;
    match outcome.completion {
        SubmitCompletion::Tracked => Ok(ticket),
        SubmitCompletion::ConfirmTimeline { timeline_sem } => {
            let guard = FallbackWaitGuard {
                ops,
                queue_actor,
                role: ticket.role,
                retired_binary_sem: None,
            };
            let confirmed = ops.confirm_timeline(timeline_sem, ticket.point);
            drop(guard);
            if let Some(completed_point) = confirmed {
                tracker.mark_completed(ticket.role, completed_point);
                Ok(ticket)
            } else {
                tracker.mark_failed();
                Err(VulkanError::driver(
                    GfxOperation::ExportSemaphoreFd,
                    vk::Result::ERROR_DEVICE_LOST,
                ))
            }
        }
        SubmitCompletion::WaitTimeline {
            timeline_sem,
            post_wait_error,
            retired_binary_sem,
        } => {
            let mut guard = FallbackWaitGuard {
                ops,
                queue_actor,
                role: ticket.role,
                retired_binary_sem,
            };
            let wait_res = ops.wait_timeline(timeline_sem, ticket.point);
            match wait_res {
                Ok(()) => {
                    tracker.mark_completed(ticket.role, ticket.point);
                    if let Some(sem) = guard.take_retired_binary_sem() {
                        ops.destroy_semaphore(sem);
                    }
                    drop(guard);
                    post_wait_error.map_or(Ok(ticket), Err)
                }
                Err(wait_err) => {
                    tracker.mark_failed();
                    drop(guard);
                    Err(wait_err)
                }
            }
        }
    }
}
