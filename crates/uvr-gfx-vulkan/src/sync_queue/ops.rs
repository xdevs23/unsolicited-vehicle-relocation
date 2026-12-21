// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::os::fd::{FromRawFd, OwnedFd};

use ash::vk;
use uvr_gfx_core::{GfxActorRole, GfxOperation, QueueRole, TimelinePoint};

use super::{QueuePresentRequest, QueueSyncState, SyncFdExporter};
use crate::error::VulkanError;
use crate::sync_waiter::{
    RawQueueSubmit, confirm_timeline_completion, create_exportable_binary_semaphore,
    create_timeline_semaphore, submit_queue_raw,
};

pub(crate) fn create_queue_sync_state(
    device: &ash::Device,
    queue: vk::Queue,
    use_sync_fd: bool,
) -> Result<QueueSyncState, VulkanError> {
    let timeline_sem = create_timeline_semaphore(device)?;
    let export_binary_sem = if use_sync_fd {
        match create_exportable_binary_semaphore(device) {
            Ok(sem) => Some(sem),
            Err(err) => {
                // SAFETY: `timeline_sem` was just created on `device` and never submitted.
                unsafe { device.destroy_semaphore(timeline_sem, None) };
                return Err(err);
            }
        }
    } else {
        None
    };

    Ok(QueueSyncState {
        queue,
        timeline_sem,
        export_binary_sem,
        retired_binary_sems: Vec::new(),
        next_point: Some(NonZeroU64::MIN),
    })
}

pub(crate) fn destroy_queue_binary_semaphores(device: &ash::Device, state: &mut QueueSyncState) {
    if let Some(binary) = state.export_binary_sem.take() {
        // SAFETY: Queue actor has stopped or queue is idle before destroying owned binary semaphores.
        unsafe { device.destroy_semaphore(binary, None) };
    }
    for retired in state.retired_binary_sems.drain(..) {
        // SAFETY: Queue is idle or completion actors have stopped before destroying retired semaphores.
        unsafe { device.destroy_semaphore(retired, None) };
    }
}

pub(crate) fn destroy_queue_sync_state(device: &ash::Device, state: &mut QueueSyncState) {
    if state.timeline_sem != vk::Semaphore::null() {
        // SAFETY: Completion actors have stopped and all submissions completed before destroying device semaphores.
        unsafe { device.destroy_semaphore(state.timeline_sem, None) };
        state.timeline_sem = vk::Semaphore::null();
    }
    destroy_queue_binary_semaphores(device, state);
}

pub(super) enum SyncFdExportResult {
    AlreadySignaled,
    Fd(OwnedFd),
}

pub(super) trait QueueOps: Send + 'static {
    fn submit(&self, use_sync2: bool, raw: &RawQueueSubmit) -> Result<(), VulkanError>;
    fn present(
        &self,
        swapchain_loader: &ash::khr::swapchain::Device,
        queue: vk::Queue,
        request: QueuePresentRequest,
    ) -> Result<bool, VulkanError>;
    fn wait_queue_idle(&self, queue: vk::Queue) -> Result<(), VulkanError>;
    fn wait_timeline(
        &self,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> Result<(), VulkanError>;
    fn try_confirm_timeline(
        &self,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> Option<TimelinePoint>;
    fn confirm_timeline(
        &self,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> Option<TimelinePoint>;
    fn export_sync_fd(&self, binary_sem: vk::Semaphore) -> Result<SyncFdExportResult, VulkanError>;
    fn enqueue_uring(
        &self,
        role: QueueRole,
        point: TimelinePoint,
        fd: OwnedFd,
    ) -> Result<(), VulkanError>;
    fn has_sync_fd(&self) -> bool;
    fn create_export_binary_sem(&self) -> Result<vk::Semaphore, VulkanError>;
    fn destroy_semaphore(&self, sem: vk::Semaphore);
}

pub(super) struct VulkanQueueOps {
    pub(super) device: ash::Device,
    pub(super) sync_fd: Option<SyncFdExporter>,
}

impl QueueOps for VulkanQueueOps {
    fn submit(&self, use_sync2: bool, raw: &RawQueueSubmit) -> Result<(), VulkanError> {
        submit_queue_raw(&self.device, use_sync2, raw)
    }

    fn present(
        &self,
        swapchain_loader: &ash::khr::swapchain::Device,
        queue: vk::Queue,
        request: QueuePresentRequest,
    ) -> Result<bool, VulkanError> {
        let swapchains = [request.swapchain];
        let image_indices = [request.image_index];
        let wait_sems = [request.wait_semaphore];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&image_indices);
        // SAFETY: `queue` is owned exclusively by this actor and `present_info` references live swapchain and semaphore handles.
        unsafe { swapchain_loader.queue_present(queue, &present_info) }
            .map_err(|err| VulkanError::driver(GfxOperation::QueuePresent, err))
    }

    fn wait_queue_idle(&self, queue: vk::Queue) -> Result<(), VulkanError> {
        // SAFETY: `queue` is a live queue created from `self.device` and owned exclusively by this actor.
        unsafe { self.device.queue_wait_idle(queue) }
            .map_err(|err| VulkanError::driver(GfxOperation::WaitIdle, err))
    }

    fn wait_timeline(
        &self,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> Result<(), VulkanError> {
        let sems = [timeline_sem];
        let values = [point.get()];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&values);
        // SAFETY: `timeline_sem` is a live timeline semaphore owned by `CompletionEngine` and outlives this call.
        unsafe { self.device.wait_semaphores(&wait_info, u64::MAX) }
            .map_err(|err| VulkanError::driver(GfxOperation::WaitIdle, err))
    }

    fn try_confirm_timeline(
        &self,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> Option<TimelinePoint> {
        // SAFETY: `timeline_sem` is a live timeline semaphore owned by `CompletionEngine`.
        match unsafe { self.device.get_semaphore_counter_value(timeline_sem) } {
            Ok(val) if val >= point.get() => NonZeroU64::new(val).map(TimelinePoint::new),
            Ok(_) => None,
            Err(err) => {
                eprintln!("uvr-gfx-vulkan: get_semaphore_counter_value failed: {err}");
                None
            }
        }
    }

    fn confirm_timeline(
        &self,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> Option<TimelinePoint> {
        confirm_timeline_completion(&self.device, timeline_sem, None, point)
    }

    fn export_sync_fd(&self, binary_sem: vk::Semaphore) -> Result<SyncFdExportResult, VulkanError> {
        let Some(exporter) = &self.sync_fd else {
            return Err(VulkanError::driver(
                GfxOperation::ExportSemaphoreFd,
                vk::Result::ERROR_EXTENSION_NOT_PRESENT,
            ));
        };
        let get_info = vk::SemaphoreGetFdInfoKHR::default()
            .semaphore(binary_sem)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        // SAFETY: `binary_sem` was just signaled with a SYNC_FD exportable payload on this queue actor.
        let raw_fd = unsafe { exporter.ext_sem_fd.get_semaphore_fd(&get_info) }
            .map_err(|err| VulkanError::driver(GfxOperation::ExportSemaphoreFd, err))?;
        if raw_fd < 0 {
            Ok(SyncFdExportResult::AlreadySignaled)
        } else {
            // SAFETY: `get_semaphore_fd` transferred ownership of a fresh sync_file fd >= 0 to this caller.
            Ok(SyncFdExportResult::Fd(unsafe {
                OwnedFd::from_raw_fd(raw_fd)
            }))
        }
    }

    fn enqueue_uring(
        &self,
        role: QueueRole,
        point: TimelinePoint,
        fd: OwnedFd,
    ) -> Result<(), VulkanError> {
        let Some(exporter) = &self.sync_fd else {
            return Err(VulkanError::actor_stopped(GfxActorRole::CompletionDriver));
        };
        exporter.uring.enqueue(role, point, fd)
    }

    fn has_sync_fd(&self) -> bool {
        self.sync_fd.is_some()
    }

    fn create_export_binary_sem(&self) -> Result<vk::Semaphore, VulkanError> {
        create_exportable_binary_semaphore(&self.device)
    }

    fn destroy_semaphore(&self, sem: vk::Semaphore) {
        // SAFETY: All GPU work referencing `sem` has completed before destroying it.
        unsafe { self.device.destroy_semaphore(sem, None) };
    }
}
