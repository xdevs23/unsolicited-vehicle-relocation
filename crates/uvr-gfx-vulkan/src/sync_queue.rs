// SPDX-License-Identifier: MIT

mod ops;
#[cfg(test)]
mod tests;

use std::num::NonZeroU64;
use std::sync::Arc;

use ash::vk;
use uvr_actor::{Actor, ActorHandle, Flow, Intake, ReplySender, spawn};
use uvr_gfx_core::{
    GfxActorRole, GfxError, GfxOperation, QueueRole, SubmissionTicket, TimelinePoint,
};

use self::ops::{QueueOps, SyncFdExportResult, VulkanQueueOps};
pub(crate) use self::ops::{
    create_queue_sync_state, destroy_queue_binary_semaphores, destroy_queue_sync_state,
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

pub(crate) enum QueueCommand {
    Submit {
        cmd_buf: vk::CommandBuffer,
        wait_deps: [Option<(vk::Semaphore, TimelinePoint)>; 2],
        extra_wait_binary_sem: Option<vk::Semaphore>,
        extra_signal_binary_sem: Option<vk::Semaphore>,
        reply: ReplySender<Result<SubmissionTicket, VulkanError>>,
    },
    Present {
        swapchain_loader: ash::khr::swapchain::Device,
        request: QueuePresentRequest,
        reply: ReplySender<Result<bool, VulkanError>>,
    },
    WaitIdle {
        reply: ReplySender<Result<(), VulkanError>>,
    },
    WaitDeviceIdle {
        transfer: ActorHandle<QueueCommand>,
        reply: ReplySender<Result<(), VulkanError>>,
    },
    RunDeviceWaitIdle {
        reply: ReplySender<Result<(), VulkanError>>,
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
}

fn wait_timeline_point<O: QueueOps>(
    ops: &O,
    role: QueueRole,
    tracker: &CompletionTracker,
    timeline_sem: vk::Semaphore,
    point: TimelinePoint,
) -> Result<(), VulkanError> {
    match ops.wait_timeline(timeline_sem, point) {
        Ok(()) => {
            tracker.mark_completed(role, point);
            Ok(())
        }
        Err(err) => {
            tracker.mark_failed();
            Err(err)
        }
    }
}

fn export_or_wait_sync_fd<O: QueueOps>(
    ops: &O,
    role: QueueRole,
    tracker: &CompletionTracker,
    queue_state: &mut QueueSyncState,
    point: TimelinePoint,
) -> Result<(), VulkanError> {
    let Some(binary_sem) = queue_state.export_binary_sem else {
        return wait_timeline_point(ops, role, tracker, queue_state.timeline_sem, point);
    };

    match ops.export_sync_fd(binary_sem) {
        Ok(SyncFdExportResult::AlreadySignaled) => {
            if let Some(completed_point) = ops.confirm_timeline(queue_state.timeline_sem, point) {
                tracker.mark_completed(role, completed_point);
                Ok(())
            } else {
                tracker.mark_failed();
                Err(VulkanError::driver(
                    GfxOperation::ExportSemaphoreFd,
                    vk::Result::ERROR_DEVICE_LOST,
                ))
            }
        }
        Ok(SyncFdExportResult::Fd(owned_fd)) => {
            if ops.enqueue_uring(role, point, owned_fd).is_err() {
                wait_timeline_point(ops, role, tracker, queue_state.timeline_sem, point)?;
            }
            Ok(())
        }
        Err(export_err) => {
            match wait_timeline_point(ops, role, tracker, queue_state.timeline_sem, point) {
                Ok(()) => {
                    ops.destroy_semaphore(binary_sem);
                    queue_state.export_binary_sem = None;
                    let replacement = ops.create_export_binary_sem()?;
                    queue_state.export_binary_sem = Some(replacement);
                    Err(export_err)
                }
                Err(wait_err) => {
                    queue_state.retired_binary_sems.push(binary_sem);
                    queue_state.export_binary_sem = None;
                    Err(wait_err)
                }
            }
        }
    }
}

impl<O: QueueOps> QueueActor<O> {
    fn handle_submit(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        wait_deps: [Option<(vk::Semaphore, TimelinePoint)>; 2],
        extra_wait_binary_sem: Option<vk::Semaphore>,
        extra_signal_binary_sem: Option<vk::Semaphore>,
    ) -> Result<SubmissionTicket, VulkanError> {
        let Some(queue_state) = self.state.as_mut() else {
            return Err(VulkanError::actor_stopped(GfxActorRole::Queue(self.role)));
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

        if self.ops.has_sync_fd() {
            export_or_wait_sync_fd(&self.ops, self.role, &self.tracker, queue_state, point)?;
        }
        Ok(SubmissionTicket {
            role: self.role,
            point,
        })
    }

    fn cleanup_uncollected_state(&mut self) {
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
                Flow::Continue
            }
            QueueCommand::Present {
                swapchain_loader,
                request,
                reply,
            } => {
                let result = if let Some(queue_state) = self.state.as_ref() {
                    self.ops
                        .present(&swapchain_loader, queue_state.queue, request)
                } else {
                    Err(VulkanError::actor_stopped(GfxActorRole::Queue(self.role)))
                };
                reply.send(result);
                Flow::Continue
            }
            QueueCommand::WaitIdle { reply } => {
                let result = if let Some(queue_state) = self.state.as_ref() {
                    self.ops.wait_queue_idle(queue_state.queue)
                } else {
                    Err(VulkanError::actor_stopped(GfxActorRole::Queue(self.role)))
                };
                reply.send(result);
                Flow::Continue
            }
            QueueCommand::WaitDeviceIdle { transfer, reply } => {
                let result = if self.state.is_some() {
                    match transfer
                        .ask(|inner_reply| QueueCommand::RunDeviceWaitIdle { reply: inner_reply })
                    {
                        Ok(inner) => inner,
                        Err(source) => Err(VulkanError::actor_ask(
                            GfxActorRole::Queue(QueueRole::Transfer),
                            source,
                        )),
                    }
                } else {
                    Err(VulkanError::actor_stopped(GfxActorRole::Queue(self.role)))
                };
                reply.send(result);
                Flow::Continue
            }
            QueueCommand::RunDeviceWaitIdle { reply } => {
                let result = if self.state.is_some() {
                    self.ops.wait_device_idle()
                } else {
                    Err(VulkanError::actor_stopped(GfxActorRole::Queue(self.role)))
                };
                reply.send(result);
                Flow::Continue
            }
            QueueCommand::TakeState { reply } => {
                reply.send(self.state.take());
                Flow::Stop
            }
        }
    }

    fn on_stop(&mut self) {
        self.cleanup_uncollected_state();
    }
}

pub(crate) fn spawn_queue_actor(
    name: &str,
    device: ash::Device,
    role: QueueRole,
    use_sync2: bool,
    state: QueueSyncState,
    tracker: Arc<CompletionTracker>,
    sync_fd: Option<SyncFdExporter>,
) -> Result<ActorHandle<QueueCommand>, VulkanError> {
    let actor = QueueActor {
        ops: VulkanQueueOps { device, sync_fd },
        role,
        use_sync2,
        state: Some(state),
        tracker,
    };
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
