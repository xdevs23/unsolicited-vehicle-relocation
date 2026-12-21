// SPDX-License-Identifier: MIT

mod fallback;
mod ops;
#[cfg(test)]
mod tests;

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use uvr_actor::{Actor, ActorHandle, Flow, Intake, ReplySender, spawn};
use uvr_gfx_core::{GfxActorRole, GfxError, QueueRole, SubmissionTicket, TimelinePoint};

pub(crate) use self::fallback::finish_vulkan_submit_outcome;
use self::ops::{QueueOps, SyncFdExportResult, VulkanQueueOps};
pub(crate) use self::ops::{
    create_queue_sync_state, destroy_queue_binary_semaphores, destroy_queue_sync_state,
    destroy_semaphore_if_valid,
};
use crate::error::VulkanError;
use crate::sync_tracker::CompletionTracker;
use crate::sync_uring::UringEnqueueHandle;
use crate::sync_waiter::RawQueueSubmit;

pub(crate) struct QueueSyncState {
    pub(crate) queue: vk::Queue,
    pub(crate) timeline_sem: vk::Semaphore,
    pub(crate) export_binary_sem: Option<vk::Semaphore>,
    pub(crate) retired_binary_sems: Vec<vk::Semaphore>,
    pub(crate) next_point: Option<NonZeroU64>,
}

#[derive(Clone)]
pub(crate) struct SyncFdExporter {
    pub(crate) ext_sem_fd: ash::khr::external_semaphore_fd::Device,
    pub(crate) uring: UringEnqueueHandle,
}

#[derive(Clone, Copy)]
pub struct QueuePresentRequest {
    pub swapchain: vk::SwapchainKHR,
    pub image_index: u32,
    pub wait_semaphore: vk::Semaphore,
}

pub(crate) enum SubmitCompletion {
    Tracked,
    ConfirmTimeline {
        timeline_sem: vk::Semaphore,
    },
    WaitTimeline {
        timeline_sem: vk::Semaphore,
        post_wait_error: Option<VulkanError>,
        retired_binary_sem: Option<vk::Semaphore>,
    },
}

pub(crate) struct SubmitOutcome {
    pub(crate) ticket: SubmissionTicket,
    pub(crate) completion: SubmitCompletion,
}

pub(crate) enum QueueCommand {
    Submit {
        cmd_buf: vk::CommandBuffer,
        wait_deps: [Option<(vk::Semaphore, TimelinePoint)>; 2],
        extra_wait_binary_sem: Option<vk::Semaphore>,
        extra_signal_binary_sem: Option<vk::Semaphore>,
        reply: ReplySender<Result<SubmitOutcome, VulkanError>>,
    },
    Present {
        swapchain_loader: ash::khr::swapchain::Device,
        request: QueuePresentRequest,
        reply: ReplySender<Result<bool, VulkanError>>,
    },
    WaitIdle {
        reply: ReplySender<Result<(), VulkanError>>,
    },
    FinishFallbackWait {
        retired_binary_sem: Option<vk::Semaphore>,
        reply: ReplySender<bool>,
    },
    TakeState {
        reply: ReplySender<Option<QueueSyncState>>,
    },
}

struct QueueActor<O: QueueOps> {
    ops: O,
    role: QueueRole,
    use_sync2: bool,
    state: Option<QueueSyncState>,
    tracker: Arc<CompletionTracker>,
    last_submitted: Arc<AtomicU64>,
    active_fallback_waits: usize,
    pending_take_state: Option<ReplySender<Option<QueueSyncState>>>,
}

impl<O: QueueOps> QueueActor<O> {
    const fn new(
        ops: O,
        role: QueueRole,
        use_sync2: bool,
        state: QueueSyncState,
        tracker: Arc<CompletionTracker>,
        last_submitted: Arc<AtomicU64>,
    ) -> Self {
        Self {
            ops,
            role,
            use_sync2,
            state: Some(state),
            tracker,
            last_submitted,
            active_fallback_waits: 0,
            pending_take_state: None,
        }
    }
}

fn export_sync_fd_nonblocking<O: QueueOps>(
    ops: &O,
    role: QueueRole,
    tracker: &CompletionTracker,
    queue_state: &mut QueueSyncState,
    point: TimelinePoint,
) -> SubmitCompletion {
    let timeline_sem = queue_state.timeline_sem;
    let Some(binary_sem) = queue_state.export_binary_sem else {
        return SubmitCompletion::WaitTimeline {
            timeline_sem,
            post_wait_error: None,
            retired_binary_sem: None,
        };
    };

    match ops.export_sync_fd(binary_sem) {
        Ok(SyncFdExportResult::AlreadySignaled) => {
            if let Some(completed_point) = ops.try_confirm_timeline(timeline_sem, point) {
                tracker.mark_completed(role, completed_point);
                SubmitCompletion::Tracked
            } else {
                SubmitCompletion::ConfirmTimeline { timeline_sem }
            }
        }
        Ok(SyncFdExportResult::Fd(owned_fd)) => {
            if ops.enqueue_uring(role, point, owned_fd).is_ok() {
                SubmitCompletion::Tracked
            } else {
                SubmitCompletion::WaitTimeline {
                    timeline_sem,
                    post_wait_error: None,
                    retired_binary_sem: None,
                }
            }
        }
        Err(export_err) => {
            queue_state.export_binary_sem = None;
            let post_wait_error = match ops.create_export_binary_sem() {
                Ok(replacement) => {
                    queue_state.export_binary_sem = Some(replacement);
                    export_err
                }
                Err(recreate_err) => recreate_err,
            };
            SubmitCompletion::WaitTimeline {
                timeline_sem,
                post_wait_error: Some(post_wait_error),
                retired_binary_sem: Some(binary_sem),
            }
        }
    }
}

impl<O: QueueOps> QueueActor<O> {
    fn stopped_error(&self) -> VulkanError {
        VulkanError::actor_stopped(GfxActorRole::Queue(self.role))
    }

    fn handle_submit(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        wait_deps: [Option<(vk::Semaphore, TimelinePoint)>; 2],
        extra_wait_binary_sem: Option<vk::Semaphore>,
        extra_signal_binary_sem: Option<vk::Semaphore>,
    ) -> Result<SubmitOutcome, VulkanError> {
        if self.pending_take_state.is_some() {
            return Err(self.stopped_error());
        }
        let Some(queue_state) = self.state.as_mut() else {
            return Err(self.stopped_error());
        };
        let point_nz = queue_state
            .next_point
            .ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
        let point = TimelinePoint::new(point_nz);
        let raw = RawQueueSubmit {
            queue: queue_state.queue,
            timeline_sem: queue_state.timeline_sem,
            export_binary_sem: queue_state.export_binary_sem,
            extra_wait_binary_sem,
            extra_signal_binary_sem,
            cmd_buf,
            point,
            wait_deps,
        };
        self.ops.submit(self.use_sync2, &raw)?;
        queue_state.next_point = point_nz.checked_add(1);
        self.last_submitted.store(point.get(), Ordering::Release);

        let completion = if self.ops.has_sync_fd() {
            export_sync_fd_nonblocking(&self.ops, self.role, &self.tracker, queue_state, point)
        } else {
            SubmitCompletion::Tracked
        };
        if !matches!(completion, SubmitCompletion::Tracked) {
            self.active_fallback_waits = self.active_fallback_waits.saturating_add(1);
        }
        Ok(SubmitOutcome {
            ticket: SubmissionTicket {
                role: self.role,
                point,
            },
            completion,
        })
    }

    fn cleanup_uncollected_state(&mut self) {
        if let Some(take_reply) = self.pending_take_state.take() {
            take_reply.send(None);
        }
        if let Some(mut state) = self.state.take() {
            self.tracker.mark_failed();
            if let Err(err) = self.ops.wait_queue_idle(state.queue) {
                eprintln!(
                    "uvr-gfx-vulkan: {:?} queue wait_idle during unexpected teardown failed: {err}",
                    self.role
                );
            }
            if let Some(binary) = state.export_binary_sem.take() {
                self.ops.destroy_semaphore(binary);
            }
            for retired in state.retired_binary_sems.drain(..) {
                self.ops.destroy_semaphore(retired);
            }
        }
    }
}

impl<O: QueueOps> Drop for QueueActor<O> {
    fn drop(&mut self) {
        self.cleanup_uncollected_state();
    }
}

impl<O: QueueOps> Actor for QueueActor<O> {
    type Message = QueueCommand;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            QueueCommand::Submit {
                cmd_buf,
                wait_deps,
                extra_wait_binary_sem,
                extra_signal_binary_sem,
                reply,
            } => {
                let result = self.handle_submit(
                    cmd_buf,
                    wait_deps,
                    extra_wait_binary_sem,
                    extra_signal_binary_sem,
                );
                reply.send(result);
            }
            QueueCommand::Present {
                swapchain_loader,
                request,
                reply,
            } => {
                let result = if self.pending_take_state.is_some() {
                    Err(self.stopped_error())
                } else if let Some(queue_state) = self.state.as_ref() {
                    self.ops
                        .present(&swapchain_loader, queue_state.queue, request)
                } else {
                    Err(self.stopped_error())
                };
                reply.send(result);
            }
            QueueCommand::WaitIdle { reply } => {
                let result = if self.pending_take_state.is_some() {
                    Err(self.stopped_error())
                } else if let Some(queue_state) = self.state.as_ref() {
                    self.ops.wait_queue_idle(queue_state.queue)
                } else {
                    Err(self.stopped_error())
                };
                reply.send(result);
            }
            QueueCommand::FinishFallbackWait {
                retired_binary_sem,
                reply,
            } => {
                self.active_fallback_waits = self.active_fallback_waits.saturating_sub(1);
                let accepted = match (retired_binary_sem, self.state.as_mut()) {
                    (Some(sem), Some(queue_state)) => {
                        queue_state.retired_binary_sems.push(sem);
                        true
                    }
                    (Some(_), None) => false,
                    (None, _) => true,
                };
                reply.send(accepted);
                if self.active_fallback_waits == 0
                    && let Some(take_reply) = self.pending_take_state.take()
                {
                    take_reply.send(self.state.take());
                    return Flow::Stop;
                }
            }
            QueueCommand::TakeState { reply } => {
                if self.active_fallback_waits == 0 {
                    reply.send(self.state.take());
                    return Flow::Stop;
                }
                if let Some(previous) = self.pending_take_state.replace(reply) {
                    previous.send(None);
                }
            }
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        self.cleanup_uncollected_state();
    }
}

pub(crate) struct QueueActorPairSpec {
    pub(crate) use_sync2: bool,
    pub(crate) graphics_state: QueueSyncState,
    pub(crate) transfer_state: Option<QueueSyncState>,
    pub(crate) tracker: Arc<CompletionTracker>,
    pub(crate) graphics_last_submitted: Arc<AtomicU64>,
    pub(crate) transfer_last_submitted: Arc<AtomicU64>,
    pub(crate) sync_fd: Option<SyncFdExporter>,
}

pub(crate) fn spawn_queue_actor_pair<F: FnOnce()>(
    device: &ash::Device,
    spec: QueueActorPairSpec,
    shutdown_driver: F,
) -> Result<(ActorHandle<QueueCommand>, Option<ActorHandle<QueueCommand>>), VulkanError> {
    let QueueActorPairSpec {
        use_sync2,
        graphics_state,
        mut transfer_state,
        tracker,
        graphics_last_submitted,
        transfer_last_submitted,
        sync_fd,
    } = spec;
    let graphics_timeline_sem = graphics_state.timeline_sem;

    let graphics = match spawn_queue_actor(
        "uvr-gfx-queue-gfx",
        QueueActor::new(
            VulkanQueueOps {
                device: device.clone(),
                sync_fd: sync_fd.clone(),
            },
            QueueRole::Graphics,
            use_sync2,
            graphics_state,
            Arc::clone(&tracker),
            graphics_last_submitted,
        ),
    ) {
        Ok(handle) => handle,
        Err(err) => {
            shutdown_driver();
            destroy_semaphore_if_valid(device, graphics_timeline_sem);
            if let Some(ref mut t_state) = transfer_state {
                destroy_queue_sync_state(device, t_state);
            }
            tracker.shutdown();
            return Err(err);
        }
    };

    let transfer = match transfer_state {
        Some(t_state) => {
            let transfer_timeline_sem = t_state.timeline_sem;
            match spawn_queue_actor(
                "uvr-gfx-queue-xfer",
                QueueActor::new(
                    VulkanQueueOps {
                        device: device.clone(),
                        sync_fd,
                    },
                    QueueRole::Transfer,
                    use_sync2,
                    t_state,
                    Arc::clone(&tracker),
                    transfer_last_submitted,
                ),
            ) {
                Ok(handle) => Some(handle),
                Err(err) => {
                    let recovered_graphics =
                        take_and_stop_queue_actor(&graphics, QueueRole::Graphics);
                    shutdown_driver();
                    if let Some(mut g_state) = recovered_graphics {
                        destroy_queue_binary_semaphores(device, &mut g_state);
                    }
                    destroy_semaphore_if_valid(device, graphics_timeline_sem);
                    destroy_semaphore_if_valid(device, transfer_timeline_sem);
                    tracker.shutdown();
                    return Err(err);
                }
            }
        }
        None => None,
    };

    Ok((graphics, transfer))
}

fn spawn_queue_actor(
    name: &str,
    actor: QueueActor<VulkanQueueOps>,
) -> Result<ActorHandle<QueueCommand>, VulkanError> {
    let role = actor.role;
    spawn(name, Intake::unbounded(), actor).map_err(|source| VulkanError::ActorSpawn {
        actor: GfxActorRole::Queue(role),
        source,
    })
}

pub(crate) fn take_and_stop_queue_actor(
    handle: &ActorHandle<QueueCommand>,
    role: QueueRole,
) -> Option<QueueSyncState> {
    let state = match handle.ask(|reply| QueueCommand::TakeState { reply }) {
        Ok(state) => state,
        Err(err) => {
            eprintln!("uvr-gfx-vulkan: {role:?} queue actor stop state request failed: {err}");
            None
        }
    };
    if let Err(err) = handle.stop_and_wait() {
        eprintln!("uvr-gfx-vulkan: {role:?} queue actor stop wait failed: {err}");
    }
    state
}
