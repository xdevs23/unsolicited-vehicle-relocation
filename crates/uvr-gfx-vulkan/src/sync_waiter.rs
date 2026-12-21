// SPDX-License-Identifier: MIT

#[cfg(test)]
mod tests;

use std::error::Error;
use std::fmt;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk::{self, Handle};
use uvr_actor::{Flow, Intake, ReactorBackend, ReactorHandle, ReactorWaker, spawn_reactor};
use uvr_gfx_core::{GfxActorRole, GfxOperation, QueueRole, TimelinePoint};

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
    if let Err(err) = unsafe { device.signal_semaphore(&signal_info) } {
        eprintln!("uvr-gfx-vulkan: signal wake semaphore failed: {err}");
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
                if let Err(err) = unsafe { device.wait_semaphores(&wait_info, u64::MAX) } {
                    eprintln!(
                        "uvr-gfx-vulkan: wait_semaphores during completion confirm failed: {err}"
                    );
                    return None;
                }
                // SAFETY: `sem` is a live timeline semaphore owned by `CompletionEngine`.
                match unsafe { device.get_semaphore_counter_value(sem) } {
                    Ok(val) if val >= target.get() => NonZeroU64::new(val).map(TimelinePoint::new),
                    Ok(_) => None,
                    Err(err) => {
                        eprintln!("uvr-gfx-vulkan: get_semaphore_counter_value failed: {err}");
                        None
                    }
                }
            } else {
                let sems = [sem];
                let values = [target.get()];
                let wait_info = vk::SemaphoreWaitInfo::default()
                    .semaphores(&sems)
                    .values(&values);
                // SAFETY: `sem` is a live timeline semaphore owned by `CompletionEngine` and outlives this wait call.
                match unsafe { device.wait_semaphores(&wait_info, u64::MAX) } {
                    Ok(()) => Some(target),
                    Err(err) => {
                        eprintln!("uvr-gfx-vulkan: timeline semaphore wait failed: {err}");
                        None
                    }
                }
            }
        }
        Err(err) => {
            eprintln!("uvr-gfx-vulkan: get_semaphore_counter_value failed: {err}");
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TimelineWaiterError {
    WaitSemaphores(vk::Result),
    GetWakeCounter(vk::Result),
    GetQueueCounter { role: QueueRole, result: vk::Result },
}

impl fmt::Display for TimelineWaiterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::WaitSemaphores(err) => write!(f, "timeline semaphore wait failed: {err}"),
            Self::GetWakeCounter(err) => write!(f, "wake semaphore counter query failed: {err}"),
            Self::GetQueueCounter { role, result } => {
                write!(
                    f,
                    "{role:?} timeline semaphore counter query failed: {result}"
                )
            }
        }
    }
}

impl Error for TimelineWaiterError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::WaitSemaphores(err) | Self::GetWakeCounter(err) => Some(err),
            Self::GetQueueCounter { result, .. } => Some(result),
        }
    }
}

enum TimelineWaiterEvent {
    WakeSignaled,
}

struct GuardedWaker<F> {
    closed: Arc<AtomicBool>,
    signal: F,
}

impl<F: Fn() + Send + Sync + 'static> ReactorWaker for GuardedWaker<F> {
    fn wake(&self) {
        if !self.closed.load(Ordering::Acquire) {
            (self.signal)();
        }
    }
}

struct TimelineWaiterBackend {
    device: ash::Device,
    graphics_sem: vk::Semaphore,
    transfer_sem: Option<vk::Semaphore>,
    wake_sem: vk::Semaphore,
    wake_closed: Arc<AtomicBool>,
    tracker: Arc<CompletionTracker>,
    graphics_seen: u64,
    transfer_seen: u64,
}

impl ReactorBackend for TimelineWaiterBackend {
    type Command = ();
    type Event = TimelineWaiterEvent;
    type Error = TimelineWaiterError;
    type Waker = GuardedWaker<Box<dyn Fn() + Send + Sync>>;

    fn waker(&self) -> Self::Waker {
        let device = self.device.clone();
        let wake_sem = self.wake_sem;
        let tracker = Arc::clone(&self.tracker);
        GuardedWaker {
            closed: Arc::clone(&self.wake_closed),
            signal: Box::new(move || signal_wake_semaphore(&device, wake_sem, &tracker)),
        }
    }

    fn handle_command(&mut self, (): Self::Command) -> Flow {
        Flow::Continue
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        let mut sems = [vk::Semaphore::null(); 3];
        let mut values = [0u64; 3];
        let mut count = 0usize;

        sems[count] = self.graphics_sem;
        values[count] = self.graphics_seen.saturating_add(1);
        count += 1;

        if let Some(t_sem) = self.transfer_sem {
            sems[count] = t_sem;
            values[count] = self.transfer_seen.saturating_add(1);
            count += 1;
        }

        sems[count] = self.wake_sem;
        values[count] = 1;
        count += 1;

        let wait_info = vk::SemaphoreWaitInfo::default()
            .flags(vk::SemaphoreWaitFlags::ANY)
            .semaphores(&sems[..count])
            .values(&values[..count]);

        // SAFETY: All semaphores in `sems[..count]` remain alive until this reactor exits and is stopped during device shutdown.
        if let Err(err) = unsafe { self.device.wait_semaphores(&wait_info, u64::MAX) } {
            return Err(TimelineWaiterError::WaitSemaphores(err));
        }

        // SAFETY: `self.wake_sem` is a live timeline semaphore on `self.device`.
        match unsafe { self.device.get_semaphore_counter_value(self.wake_sem) } {
            Ok(val) if val >= 1 => {
                events.push(TimelineWaiterEvent::WakeSignaled);
                return Ok(());
            }
            Ok(_) => {}
            Err(err) => return Err(TimelineWaiterError::GetWakeCounter(err)),
        }

        poll_timeline_counter(
            &self.device,
            self.graphics_sem,
            QueueRole::Graphics,
            &mut self.graphics_seen,
            &self.tracker,
        )?;

        if let Some(t_sem) = self.transfer_sem {
            poll_timeline_counter(
                &self.device,
                t_sem,
                QueueRole::Transfer,
                &mut self.transfer_seen,
                &self.tracker,
            )?;
        }

        Ok(())
    }

    fn handle_event(&mut self, event: Self::Event) -> Flow {
        match event {
            TimelineWaiterEvent::WakeSignaled => Flow::Stop,
        }
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        eprintln!("uvr-gfx-vulkan: timeline waiter reactor stopped: {error}");
        self.tracker.mark_failed();
        Flow::Stop
    }
}

pub struct TimelineWaiterActor {
    device: ash::Device,
    tracker: Arc<CompletionTracker>,
    wake_sem: AtomicU64,
    wake_closed: Arc<AtomicBool>,
    handle: ReactorHandle<()>,
}

impl TimelineWaiterActor {
    pub fn spawn(
        device: &ash::Device,
        graphics_sem: vk::Semaphore,
        transfer_sem: Option<vk::Semaphore>,
        tracker: Arc<CompletionTracker>,
    ) -> Result<Self, VulkanError> {
        let wake_sem = create_timeline_semaphore(device)?;
        let wake_closed = Arc::new(AtomicBool::new(false));
        let backend = TimelineWaiterBackend {
            device: device.clone(),
            graphics_sem,
            transfer_sem,
            wake_sem,
            wake_closed: Arc::clone(&wake_closed),
            tracker: Arc::clone(&tracker),
            graphics_seen: 0,
            transfer_seen: 0,
        };
        let handle = match spawn_reactor("uvr-gfx-sync-waiter", Intake::unbounded(), backend) {
            Ok(handle) => handle,
            Err(source) => {
                wake_closed.store(true, Ordering::Release);
                // SAFETY: `wake_sem` was just created and `spawn_reactor` dropped the handle before returning `Err`.
                unsafe { device.destroy_semaphore(wake_sem, None) };
                return Err(VulkanError::ActorSpawn {
                    actor: GfxActorRole::CompletionDriver,
                    source,
                });
            }
        };
        Ok(Self {
            device: device.clone(),
            tracker,
            wake_sem: AtomicU64::new(wake_sem.as_raw()),
            wake_closed,
            handle,
        })
    }

    pub fn shutdown(&self) {
        if let Err(err) = self.handle.stop_and_wait() {
            eprintln!("uvr-gfx-vulkan: timeline waiter reactor stop failed: {err}");
            self.tracker.mark_failed();
        }
        self.wake_closed.store(true, Ordering::Release);
        let raw_sem = self.wake_sem.swap(0, Ordering::AcqRel);
        if raw_sem != 0 {
            // SAFETY: `self.handle` has stopped and exited, and `wake_closed` prevents any future `wake()` signal when `self.handle` drops.
            unsafe {
                self.device
                    .destroy_semaphore(vk::Semaphore::from_raw(raw_sem), None);
            }
        }
    }
}

impl Drop for TimelineWaiterActor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn poll_timeline_counter(
    device: &ash::Device,
    sem: vk::Semaphore,
    role: QueueRole,
    seen: &mut u64,
    tracker: &CompletionTracker,
) -> Result<(), TimelineWaiterError> {
    // SAFETY: `sem` is a live timeline semaphore on `device` kept alive until this reactor exits.
    let val = unsafe { device.get_semaphore_counter_value(sem) }
        .map_err(|result| TimelineWaiterError::GetQueueCounter { role, result })?;
    if val > *seen
        && let Some(nz) = NonZeroU64::new(val)
    {
        *seen = val;
        tracker.mark_completed(role, TimelinePoint::new(nz));
    }
    Ok(())
}
