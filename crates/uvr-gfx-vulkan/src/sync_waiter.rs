// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use ash::vk;
use uvr_gfx_core::{GfxOperation, QueueRole, TimelinePoint};

use crate::error::VulkanError;
use crate::sync_tracker::CompletionTracker;

pub struct RawQueueSubmit {
    pub queue: vk::Queue,
    pub timeline_sem: vk::Semaphore,
    pub export_binary_sem: Option<vk::Semaphore>,
    pub extra_wait_binary_sem: Option<vk::Semaphore>,
    pub extra_signal_binary_sem: Option<vk::Semaphore>,
    pub cmd_buf: vk::CommandBuffer,
    pub point: TimelinePoint,
    pub wait_deps: [Option<(vk::Semaphore, TimelinePoint)>; 2],
}

pub fn submit_queue_raw(
    device: &ash::Device,
    use_sync2: bool,
    submit: &RawQueueSubmit,
) -> Result<(), VulkanError> {
    if use_sync2 {
        let cmd_info = [vk::CommandBufferSubmitInfo::default().command_buffer(submit.cmd_buf)];
        let mut wait_infos = [vk::SemaphoreSubmitInfo::default(); 3];
        let mut wait_count = 0usize;
        for (wait_sem, wait_point) in submit.wait_deps.into_iter().flatten() {
            wait_infos[wait_count] = vk::SemaphoreSubmitInfo::default()
                .semaphore(wait_sem)
                .value(wait_point.get())
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            wait_count += 1;
        }
        if let Some(binary_wait) = submit.extra_wait_binary_sem {
            wait_infos[wait_count] = vk::SemaphoreSubmitInfo::default()
                .semaphore(binary_wait)
                .value(0)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            wait_count += 1;
        }
        let mut signal_infos = [vk::SemaphoreSubmitInfo::default(); 3];
        signal_infos[0] = vk::SemaphoreSubmitInfo::default()
            .semaphore(submit.timeline_sem)
            .value(submit.point.get())
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let mut signal_count = 1usize;
        if let Some(binary_sem) = submit.export_binary_sem {
            signal_infos[signal_count] = vk::SemaphoreSubmitInfo::default()
                .semaphore(binary_sem)
                .value(0)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            signal_count += 1;
        }
        if let Some(extra_sig) = submit.extra_signal_binary_sem {
            signal_infos[signal_count] = vk::SemaphoreSubmitInfo::default()
                .semaphore(extra_sig)
                .value(0)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            signal_count += 1;
        }
        let submit_info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos[..wait_count])
            .command_buffer_infos(&cmd_info)
            .signal_semaphore_infos(&signal_infos[..signal_count]);
        // SAFETY: `submit.queue` is externally synchronized, `submit.cmd_buf` is executable, and all semaphores outlive the submission.
        unsafe { device.queue_submit2(submit.queue, &[submit_info], vk::Fence::null()) }
            .map_err(|err| VulkanError::driver(GfxOperation::SubmitQueue, err))
    } else {
        let cmd_bufs = [submit.cmd_buf];
        let mut wait_sems = [vk::Semaphore::null(); 3];
        let mut wait_vals = [0u64; 3];
        let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS; 3];
        let mut wait_count = 0usize;
        for (wait_sem, wait_point) in submit.wait_deps.into_iter().flatten() {
            wait_sems[wait_count] = wait_sem;
            wait_vals[wait_count] = wait_point.get();
            wait_count += 1;
        }
        if let Some(binary_wait) = submit.extra_wait_binary_sem {
            wait_sems[wait_count] = binary_wait;
            wait_vals[wait_count] = 0;
            wait_count += 1;
        }
        let mut signal_sems = [
            submit.timeline_sem,
            vk::Semaphore::null(),
            vk::Semaphore::null(),
        ];
        let mut signal_vals = [submit.point.get(), 0, 0];
        let mut signal_count = 1usize;
        if let Some(binary_sem) = submit.export_binary_sem {
            signal_sems[signal_count] = binary_sem;
            signal_vals[signal_count] = 0;
            signal_count += 1;
        }
        if let Some(extra_sig) = submit.extra_signal_binary_sem {
            signal_sems[signal_count] = extra_sig;
            signal_vals[signal_count] = 0;
            signal_count += 1;
        }
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_vals[..wait_count])
            .signal_semaphore_values(&signal_vals[..signal_count]);
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems[..wait_count])
            .wait_dst_stage_mask(&wait_stages[..wait_count])
            .command_buffers(&cmd_bufs)
            .signal_semaphores(&signal_sems[..signal_count])
            .push_next(&mut timeline_info);
        // SAFETY: `submit.queue` is externally synchronized, `submit.cmd_buf` is executable, and `timeline_info` outlives `submit_info`.
        unsafe { device.queue_submit(submit.queue, &[submit_info], vk::Fence::null()) }
            .map_err(|err| VulkanError::driver(GfxOperation::SubmitQueue, err))
    }
}

pub fn create_timeline_semaphore(device: &ash::Device) -> Result<vk::Semaphore, VulkanError> {
    let mut type_info = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
    // SAFETY: `device` is a live logical device with timeline semaphore enabled and `type_info` outlives `create_info`.
    unsafe { device.create_semaphore(&create_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateSemaphore, err))
}

pub fn create_exportable_binary_semaphore(
    device: &ash::Device,
) -> Result<vk::Semaphore, VulkanError> {
    let mut export_info = vk::ExportSemaphoreCreateInfo::default()
        .handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
    let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut export_info);
    // SAFETY: `device` is a live logical device with `VK_KHR_external_semaphore_fd` enabled and `export_info` outlives `create_info`.
    unsafe { device.create_semaphore(&create_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateSemaphore, err))
}

pub fn signal_wake_semaphore(
    device: &ash::Device,
    wake_sem: vk::Semaphore,
    tracker: &CompletionTracker,
) {
    let signal_info = vk::SemaphoreSignalInfo::default()
        .semaphore(wake_sem)
        .value(1);
    // SAFETY: `wake_sem` is a live timeline semaphore owned by `CompletionEngine`.
    if unsafe { device.signal_semaphore(&signal_info) }.is_err() {
        tracker.mark_failed();
    }
}

pub fn confirm_timeline_completion(
    device: &ash::Device,
    sem: vk::Semaphore,
    wake_sem: Option<vk::Semaphore>,
    target: TimelinePoint,
) -> Option<TimelinePoint> {
    // SAFETY: `sem` is a live timeline semaphore owned by `CompletionEngine`, which joins all completion actors before destroying semaphores.
    match unsafe { device.get_semaphore_counter_value(sem) } {
        Ok(val) if val >= target.get() => NonZeroU64::new(val).map(TimelinePoint::new),
        Ok(_) => {
            if let Some(wake) = wake_sem {
                let sems = [sem, wake];
                let values = [target.get(), 1];
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .flags(vk::SemaphoreWaitFlags::ANY)
                    .semaphores(&sems)
                    .values(&values);
                // SAFETY: `sem` and `wake` are live timeline semaphores owned by `CompletionEngine` and outlive this wait call.
                unsafe { device.wait_semaphores(&wait_info, u64::MAX) }.ok()?;
                // SAFETY: `sem` is a live timeline semaphore owned by `CompletionEngine`.
                match unsafe { device.get_semaphore_counter_value(sem) } {
                    Ok(val) if val >= target.get() => NonZeroU64::new(val).map(TimelinePoint::new),
                    Ok(_) | Err(_) => None,
                }
            } else {
                let sems = [sem];
                let values = [target.get()];
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&sems)
                    .values(&values);
                // SAFETY: `sem` is a live timeline semaphore owned by `CompletionEngine` and outlives this wait call.
                if unsafe { device.wait_semaphores(&wait_info, u64::MAX) }.is_ok() {
                    Some(target)
                } else {
                    None
                }
            }
        }
        Err(_) => None,
    }
}

pub struct TimelineWaiterActor {
    wake_sem: vk::Semaphore,
    worker: Option<JoinHandle<()>>,
}

impl TimelineWaiterActor {
    pub fn spawn(
        device: &ash::Device,
        graphics_sem: vk::Semaphore,
        transfer_sem: Option<vk::Semaphore>,
        tracker: Arc<CompletionTracker>,
    ) -> Result<Self, VulkanError> {
        let wake_sem = create_timeline_semaphore(device)?;
        let waiter_device = device.clone();
        let worker = match thread::Builder::new()
            .name(String::from("uvr-gfx-sync-waiter"))
            .spawn(move || {
                run_timeline_waiter(
                    &waiter_device,
                    graphics_sem,
                    transfer_sem,
                    wake_sem,
                    &tracker,
                );
            }) {
            Ok(handle) => handle,
            Err(source) => {
                // SAFETY: `wake_sem` was just created and never submitted or waited on.
                unsafe { device.destroy_semaphore(wake_sem, None) };
                return Err(VulkanError::Io {
                    operation: GfxOperation::InitCompletionDriver,
                    source,
                });
            }
        };
        Ok(Self {
            wake_sem,
            worker: Some(worker),
        })
    }

    pub fn shutdown(&mut self, device: &ash::Device, tracker: &CompletionTracker) {
        signal_wake_semaphore(device, self.wake_sem, tracker);
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            tracker.mark_failed();
        }
        // SAFETY: `self.worker` has exited and been joined, so no thread uses `wake_sem`.
        unsafe { device.destroy_semaphore(self.wake_sem, None) };
    }
}

fn poll_timeline_counter(
    device: &ash::Device,
    sem: vk::Semaphore,
    role: QueueRole,
    seen: &mut u64,
    tracker: &CompletionTracker,
) -> bool {
    // SAFETY: `sem` is a live timeline semaphore on `device` kept alive until this thread joins.
    if let Ok(val) = unsafe { device.get_semaphore_counter_value(sem) } {
        if val > *seen
            && let Some(nz) = NonZeroU64::new(val)
        {
            *seen = val;
            tracker.mark_completed(role, TimelinePoint::new(nz));
        }
        true
    } else {
        tracker.mark_failed();
        false
    }
}

fn run_timeline_waiter(
    device: &ash::Device,
    graphics_sem: vk::Semaphore,
    transfer_sem: Option<vk::Semaphore>,
    wake_sem: vk::Semaphore,
    tracker: &CompletionTracker,
) {
    let mut graphics_seen = 0u64;
    let mut transfer_seen = 0u64;

    loop {
        let mut sems = [vk::Semaphore::null(); 3];
        let mut values = [0u64; 3];
        let mut count = 0usize;

        sems[count] = graphics_sem;
        values[count] = graphics_seen.saturating_add(1);
        count += 1;

        if let Some(t_sem) = transfer_sem {
            sems[count] = t_sem;
            values[count] = transfer_seen.saturating_add(1);
            count += 1;
        }

        sems[count] = wake_sem;
        values[count] = 1;
        count += 1;

        let wait_info = vk::SemaphoreWaitInfo::default()
            .flags(vk::SemaphoreWaitFlags::ANY)
            .semaphores(&sems[..count])
            .values(&values[..count]);

        // SAFETY: All semaphores in `sems[..count]` remain alive until this thread exits and is joined during device shutdown.
        if unsafe { device.wait_semaphores(&wait_info, u64::MAX) }.is_err() {
            tracker.mark_failed();
            break;
        }

        // SAFETY: `wake_sem` is a live timeline semaphore on `device`.
        match unsafe { device.get_semaphore_counter_value(wake_sem) } {
            Ok(val) if val >= 1 => break,
            Ok(_) => {}
            Err(_) => {
                tracker.mark_failed();
                break;
            }
        }

        if !poll_timeline_counter(
            device,
            graphics_sem,
            QueueRole::Graphics,
            &mut graphics_seen,
            tracker,
        ) {
            break;
        }

        if let Some(t_sem) = transfer_sem
            && !poll_timeline_counter(
                device,
                t_sem,
                QueueRole::Transfer,
                &mut transfer_seen,
                tracker,
            )
        {
            break;
        }
    }
}
