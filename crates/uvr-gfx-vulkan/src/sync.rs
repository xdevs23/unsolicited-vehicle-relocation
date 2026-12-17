// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex};

use ash::vk;
use uvr_gfx_core::{GfxError, GfxOperation, QueueRole, SubmissionTicket, TimelinePoint};

use crate::error::VulkanError;
use crate::instance::VulkanInstance;
use crate::sync_tracker::CompletionTracker;
use crate::sync_uring::UringCompletionActor;
use crate::sync_waiter::{
    RawQueueSubmit, TimelineWaiterActor, confirm_timeline_completion,
    create_exportable_binary_semaphore, create_timeline_semaphore, signal_wake_semaphore,
    submit_queue_raw,
};

struct QueueSyncState {
    queue: vk::Queue,
    timeline_sem: vk::Semaphore,
    export_binary_sem: Option<vk::Semaphore>,
    retired_binary_sems: Vec<vk::Semaphore>,
    next_point: Option<NonZeroU64>,
}

enum CompletionDriver {
    SyncFdUring {
        ext_sem_fd: ash::khr::external_semaphore_fd::Device,
        wake_sem: vk::Semaphore,
        actor: UringCompletionActor,
    },
    TimelineWaiter(TimelineWaiterActor),
}

pub struct CompletionEngine {
    device: ash::Device,
    use_sync2: bool,
    graphics_timeline_sem: vk::Semaphore,
    transfer_timeline_sem: Option<vk::Semaphore>,
    graphics: Mutex<QueueSyncState>,
    transfer: Option<Mutex<QueueSyncState>>,
    tracker: Arc<CompletionTracker>,
    driver: Option<CompletionDriver>,
}

fn create_queue_sync_state(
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

fn destroy_queue_sync_state(device: &ash::Device, state: &mut QueueSyncState) {
    if state.timeline_sem != vk::Semaphore::null() {
        // SAFETY: Completion actors have stopped and all submissions completed before destroying device semaphores.
        unsafe { device.destroy_semaphore(state.timeline_sem, None) };
        state.timeline_sem = vk::Semaphore::null();
    }
    if let Some(binary) = state.export_binary_sem.take() {
        // SAFETY: Completion actors have stopped and all submissions completed before destroying device semaphores.
        unsafe { device.destroy_semaphore(binary, None) };
    }
    for retired in state.retired_binary_sems.drain(..) {
        // SAFETY: All device queues are idle and completion actors have stopped before destroying retired semaphores.
        unsafe { device.destroy_semaphore(retired, None) };
    }
}

impl CompletionEngine {
    pub fn new(
        instance: &VulkanInstance,
        device: ash::Device,
        graphics_queue: vk::Queue,
        transfer_queue: Option<vk::Queue>,
        use_sync2: bool,
        use_sync_fd: bool,
    ) -> Result<Self, VulkanError> {
        let mut graphics_state = create_queue_sync_state(&device, graphics_queue, use_sync_fd)?;
        let mut transfer_state = match transfer_queue {
            Some(queue) => match create_queue_sync_state(&device, queue, use_sync_fd) {
                Ok(state) => Some(state),
                Err(err) => {
                    destroy_queue_sync_state(&device, &mut graphics_state);
                    return Err(err);
                }
            },
            None => None,
        };

        let graphics_timeline_sem = graphics_state.timeline_sem;
        let transfer_timeline_sem = transfer_state.as_ref().map(|s| s.timeline_sem);
        let tracker = Arc::new(CompletionTracker::new());

        let active_queues = 1usize + usize::from(transfer_state.is_some());
        let driver_result = if use_sync_fd {
            create_timeline_semaphore(&device).and_then(|wake_sem| {
                let ext_sem_fd =
                    ash::khr::external_semaphore_fd::Device::new(instance.raw(), &device);
                let confirm_device = device.clone();
                match UringCompletionActor::spawn(
                    Arc::clone(&tracker),
                    active_queues,
                    move |role, point| {
                        let sem = match (role, transfer_timeline_sem) {
                            (QueueRole::Transfer, Some(t_sem)) => t_sem,
                            _ => graphics_timeline_sem,
                        };
                        confirm_timeline_completion(&confirm_device, sem, Some(wake_sem), point)
                    },
                ) {
                    Ok(actor) => Ok(CompletionDriver::SyncFdUring {
                        ext_sem_fd,
                        wake_sem,
                        actor,
                    }),
                    Err(err) => {
                        // SAFETY: `wake_sem` was just created and actor spawn failed before any use.
                        unsafe { device.destroy_semaphore(wake_sem, None) };
                        Err(err)
                    }
                }
            })
        } else {
            TimelineWaiterActor::spawn(
                &device,
                graphics_timeline_sem,
                transfer_timeline_sem,
                Arc::clone(&tracker),
            )
            .map(CompletionDriver::TimelineWaiter)
        };

        let driver = match driver_result {
            Ok(driver) => driver,
            Err(err) => {
                destroy_queue_sync_state(&device, &mut graphics_state);
                if let Some(ref mut t_state) = transfer_state {
                    destroy_queue_sync_state(&device, t_state);
                }
                return Err(err);
            }
        };

        Ok(Self {
            device,
            use_sync2,
            graphics_timeline_sem,
            transfer_timeline_sem,
            graphics: Mutex::new(graphics_state),
            transfer: transfer_state.map(Mutex::new),
            tracker,
            driver: Some(driver),
        })
    }

    #[must_use]
    pub const fn transfer_queue_role(&self) -> QueueRole {
        if self.transfer.is_some() {
            QueueRole::Transfer
        } else {
            QueueRole::Graphics
        }
    }

    fn queue_for_role(&self, role: QueueRole) -> (QueueRole, &Mutex<QueueSyncState>) {
        match (role, self.transfer.as_ref()) {
            (QueueRole::Transfer, Some(transfer)) => (QueueRole::Transfer, transfer),
            _ => (QueueRole::Graphics, &self.graphics),
        }
    }

    const fn normalize_role(&self, role: QueueRole) -> QueueRole {
        match role {
            QueueRole::Transfer if self.transfer.is_some() => QueueRole::Transfer,
            QueueRole::Graphics | QueueRole::Compute | QueueRole::Transfer => QueueRole::Graphics,
        }
    }

    const fn timeline_sem_for(&self, role: QueueRole) -> vk::Semaphore {
        match (role, self.transfer_timeline_sem) {
            (QueueRole::Transfer, Some(sem)) => sem,
            _ => self.graphics_timeline_sem,
        }
    }

    pub fn mark_failed(&self) {
        self.tracker.mark_failed();
    }

    fn wait_timeline_point(
        &self,
        role: QueueRole,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) -> bool {
        let sems = [timeline_sem];
        let values = [point.get()];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&values);
        // SAFETY: `timeline_sem` is a live timeline semaphore owned by `self` and outlives this call.
        if unsafe { self.device.wait_semaphores(&wait_info, u64::MAX) }.is_ok() {
            self.tracker.mark_completed(role, point);
            true
        } else {
            self.tracker.mark_failed();
            false
        }
    }

    fn wait_timeline_and_record(
        &self,
        role: QueueRole,
        timeline_sem: vk::Semaphore,
        point: TimelinePoint,
    ) {
        if !self.wait_timeline_point(role, timeline_sem, point) {
            self.tracker.mark_failed();
        }
    }

    pub fn submit_command_buffer(
        &self,
        role: QueueRole,
        cmd_buf: vk::CommandBuffer,
        wait_ticket: Option<SubmissionTicket>,
    ) -> Result<SubmissionTicket, VulkanError> {
        let wait_slice = wait_ticket.as_slice();
        self.submit_command_buffer_with_waits(role, cmd_buf, wait_slice)
    }

    pub fn submit_command_buffer_with_waits(
        &self,
        role: QueueRole,
        cmd_buf: vk::CommandBuffer,
        wait_tickets: &[SubmissionTicket],
    ) -> Result<SubmissionTicket, VulkanError> {
        self.submit_internal(role, cmd_buf, wait_tickets, None, None)
    }

    pub fn submit_present_blit(
        &self,
        cmd_buf: vk::CommandBuffer,
        wait_tickets: &[SubmissionTicket],
        acquire_sem: vk::Semaphore,
        present_sem: vk::Semaphore,
    ) -> Result<SubmissionTicket, VulkanError> {
        self.submit_internal(
            QueueRole::Graphics,
            cmd_buf,
            wait_tickets,
            Some(acquire_sem),
            Some(present_sem),
        )
    }

    pub fn queue_present(
        &self,
        swapchain_loader: &ash::khr::swapchain::Device,
        present_info: &vk::PresentInfoKHR<'_>,
    ) -> Result<bool, VulkanError> {
        let queue_state = self
            .graphics
            .lock()
            .map_err(|_| VulkanError::SyncLockPoisoned)?;
        // SAFETY: `queue_state.queue` is serialized by `self.graphics` and `present_info` holds live swapchain and semaphore handles.
        let result = unsafe { swapchain_loader.queue_present(queue_state.queue, present_info) };
        drop(queue_state);
        result.map_err(|err| VulkanError::driver(GfxOperation::QueuePresent, err))
    }

    fn submit_internal(
        &self,
        role: QueueRole,
        cmd_buf: vk::CommandBuffer,
        wait_tickets: &[SubmissionTicket],
        extra_wait_binary_sem: Option<vk::Semaphore>,
        extra_signal_binary_sem: Option<vk::Semaphore>,
    ) -> Result<SubmissionTicket, VulkanError> {
        let Some(driver) = self.driver.as_ref() else {
            return Err(VulkanError::from(GfxError::CompletionActorStopped));
        };
        let (norm_role, queue_mutex) = self.queue_for_role(role);
        let (wait_deps, wait_count) = self.collect_wait_deps(wait_tickets);

        let mut queue_state = queue_mutex
            .lock()
            .map_err(|_| VulkanError::SyncLockPoisoned)?;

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
            wait_deps: &wait_deps[..wait_count],
        };
        submit_queue_raw(&self.device, self.use_sync2, &raw)?;
        queue_state.next_point = point_nz.checked_add(1);

        if let CompletionDriver::SyncFdUring {
            ext_sem_fd, actor, ..
        } = driver
        {
            if let Some(binary_sem) = queue_state.export_binary_sem {
                let get_info = vk::SemaphoreGetFdInfoKHR::default()
                    .semaphore(binary_sem)
                    .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
                // SAFETY: `binary_sem` was just signaled with a SYNC_FD exportable payload on `queue_state.queue`, serialized under `queue_state`.
                match unsafe { ext_sem_fd.get_semaphore_fd(&get_info) } {
                    Ok(raw_fd) if raw_fd < 0 => {
                        if let Some(completed_point) = confirm_timeline_completion(
                            &self.device,
                            queue_state.timeline_sem,
                            None,
                            point,
                        ) {
                            self.tracker.mark_completed(norm_role, completed_point);
                        } else {
                            self.tracker.mark_failed();
                        }
                    }
                    Ok(raw_fd) => {
                        // SAFETY: `get_semaphore_fd` transferred ownership of a fresh sync_file fd >= 0 to this caller.
                        let owned_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
                        if actor.enqueue(norm_role, point, owned_fd).is_err() {
                            self.wait_timeline_and_record(
                                norm_role,
                                queue_state.timeline_sem,
                                point,
                            );
                        }
                    }
                    Err(_) => {
                        let completed =
                            self.wait_timeline_point(norm_role, queue_state.timeline_sem, point);
                        if completed {
                            // SAFETY: `timeline_sem` reached `point` on the submission that signaled `binary_sem`, so `binary_sem` is idle.
                            unsafe { self.device.destroy_semaphore(binary_sem, None) };
                            queue_state.export_binary_sem =
                                create_exportable_binary_semaphore(&self.device).ok();
                        } else {
                            queue_state.retired_binary_sems.push(binary_sem);
                            queue_state.export_binary_sem = None;
                        }
                    }
                }
            } else {
                self.wait_timeline_and_record(norm_role, queue_state.timeline_sem, point);
            }
        }

        drop(queue_state);
        Ok(SubmissionTicket {
            role: norm_role,
            point,
        })
    }

    fn collect_wait_deps(
        &self,
        wait_tickets: &[SubmissionTicket],
    ) -> ([(vk::Semaphore, TimelinePoint); 2], usize) {
        let mut graphics_max: Option<TimelinePoint> = None;
        let mut transfer_max: Option<TimelinePoint> = None;
        for &wt in wait_tickets {
            match self.normalize_role(wt.role) {
                QueueRole::Transfer => {
                    transfer_max = Some(match transfer_max {
                        Some(cur) => cur.max(wt.point),
                        None => wt.point,
                    });
                }
                QueueRole::Graphics | QueueRole::Compute => {
                    graphics_max = Some(match graphics_max {
                        Some(cur) => cur.max(wt.point),
                        None => wt.point,
                    });
                }
            }
        }
        let mut deps = [(vk::Semaphore::null(), TimelinePoint::new(NonZeroU64::MIN)); 2];
        let mut count = 0usize;
        if let Some(pt) = graphics_max {
            deps[count] = (self.timeline_sem_for(QueueRole::Graphics), pt);
            count += 1;
        }
        if let Some(pt) = transfer_max {
            deps[count] = (self.timeline_sem_for(QueueRole::Transfer), pt);
            count += 1;
        }
        (deps, count)
    }

    pub fn is_completed(&self, ticket: SubmissionTicket) -> Result<bool, VulkanError> {
        let norm_role = self.normalize_role(ticket.role);
        self.tracker.is_completed(norm_role, ticket.point)
    }

    pub fn wait_ticket(&self, ticket: SubmissionTicket) -> Result<(), VulkanError> {
        let norm_role = self.normalize_role(ticket.role);
        self.tracker.wait_until(norm_role, ticket.point)
    }

    pub fn wait_queues_idle(&self) -> Result<(), VulkanError> {
        let g_guard = self
            .graphics
            .lock()
            .map_err(|_| VulkanError::SyncLockPoisoned)?;
        let t_guard = match &self.transfer {
            Some(transfer_mutex) => Some(
                transfer_mutex
                    .lock()
                    .map_err(|_| VulkanError::SyncLockPoisoned)?,
            ),
            None => None,
        };
        // SAFETY: `g_guard.queue` is a live queue created from `self.device`, serialized by `g_guard`.
        unsafe { self.device.queue_wait_idle(g_guard.queue) }
            .map_err(|err| VulkanError::driver(GfxOperation::WaitIdle, err))?;
        if let Some(ref transfer_state) = t_guard {
            // SAFETY: `transfer_state.queue` is a live queue created from `self.device`, serialized by `t_guard`.
            unsafe { self.device.queue_wait_idle(transfer_state.queue) }
                .map_err(|err| VulkanError::driver(GfxOperation::WaitIdle, err))?;
        }
        drop(t_guard);
        drop(g_guard);
        Ok(())
    }

    pub fn shutdown_and_destroy(&mut self) {
        if let Some(driver) = self.driver.take() {
            match driver {
                CompletionDriver::SyncFdUring {
                    wake_sem,
                    mut actor,
                    ..
                } => {
                    signal_wake_semaphore(&self.device, wake_sem, &self.tracker);
                    actor.shutdown();
                    // SAFETY: `actor` has exited and been joined, so no thread uses `wake_sem`.
                    unsafe { self.device.destroy_semaphore(wake_sem, None) };
                }
                CompletionDriver::TimelineWaiter(mut waiter) => {
                    waiter.shutdown(&self.device, &self.tracker);
                }
            }
        }

        if let Ok(mut guard) = self.graphics.lock() {
            destroy_queue_sync_state(&self.device, &mut guard);
        }
        if let Some(transfer_mutex) = &self.transfer
            && let Ok(mut guard) = transfer_mutex.lock()
        {
            destroy_queue_sync_state(&self.device, &mut guard);
        }
    }
}
