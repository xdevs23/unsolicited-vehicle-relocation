// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk::{self, Handle};
use uvr_actor::ActorHandle;
use uvr_gfx_core::{GfxActorRole, QueueRole, SubmissionTicket, TimelinePoint};

use crate::error::VulkanError;
use crate::instance::VulkanInstance;
use crate::queue_tickets::QueueTicketSet;
use crate::sync_queue::{
    QueueCommand, QueuePresentRequest, SyncFdExporter, create_queue_sync_state,
    destroy_queue_binary_semaphores, destroy_queue_sync_state, spawn_queue_actor,
    take_and_stop_queue_actor,
};
use crate::sync_tracker::CompletionTracker;
use crate::sync_uring::UringCompletionActor;
use crate::sync_waiter::{
    TimelineWaiterActor, confirm_timeline_completion, create_timeline_semaphore,
    signal_wake_semaphore,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueStep<T> {
    Done(T),
    Wait(SubmissionTicket),
}

const fn normalize_queue_role(role: QueueRole, has_transfer: bool) -> QueueRole {
    match role {
        QueueRole::Transfer if has_transfer => QueueRole::Transfer,
        QueueRole::Graphics | QueueRole::Compute | QueueRole::Transfer => QueueRole::Graphics,
    }
}

fn destroy_semaphore_if_valid(device: &ash::Device, sem: vk::Semaphore) {
    if sem != vk::Semaphore::null() {
        // SAFETY: All actors and submissions referencing `sem` have completed before destruction.
        unsafe { device.destroy_semaphore(sem, None) };
    }
}

fn destroy_atomic_semaphore(device: &ash::Device, slot: &AtomicU64) {
    let raw = slot.swap(0, Ordering::AcqRel);
    if raw != 0 {
        destroy_semaphore_if_valid(device, vk::Semaphore::from_raw(raw));
    }
}

#[derive(Clone)]
pub struct CompletionProbe {
    tracker: Arc<CompletionTracker>,
    has_transfer: bool,
}

impl CompletionProbe {
    pub fn is_completed(&self, ticket: SubmissionTicket) -> Result<bool, VulkanError> {
        let norm_role = normalize_queue_role(ticket.role, self.has_transfer);
        self.tracker.is_completed(norm_role, ticket.point)
    }
}

enum CompletionDriver {
    SyncFdUring {
        wake_sem: AtomicU64,
        actor: UringCompletionActor,
    },
    TimelineWaiter(Box<TimelineWaiterActor>),
}

impl CompletionDriver {
    fn shutdown(&self, device: &ash::Device, tracker: &CompletionTracker) {
        match self {
            Self::SyncFdUring { wake_sem, actor } => {
                let raw_wake = wake_sem.load(Ordering::Acquire);
                if raw_wake != 0 {
                    signal_wake_semaphore(device, vk::Semaphore::from_raw(raw_wake), tracker);
                }
                actor.shutdown();
                destroy_atomic_semaphore(device, wake_sem);
            }
            Self::TimelineWaiter(waiter) => {
                waiter.shutdown();
            }
        }
    }
}

fn init_completion_driver(
    instance: &VulkanInstance,
    device: &ash::Device,
    graphics_timeline_sem: vk::Semaphore,
    transfer_timeline_sem: Option<vk::Semaphore>,
    tracker: &Arc<CompletionTracker>,
    use_sync_fd: bool,
) -> Result<(CompletionDriver, Option<SyncFdExporter>), VulkanError> {
    let active_queues = 1usize + usize::from(transfer_timeline_sem.is_some());
    if !use_sync_fd {
        return TimelineWaiterActor::spawn(
            device,
            graphics_timeline_sem,
            transfer_timeline_sem,
            Arc::clone(tracker),
        )
        .map(|waiter| (CompletionDriver::TimelineWaiter(Box::new(waiter)), None));
    }

    let wake_sem = create_timeline_semaphore(device)?;
    let ext_sem_fd = ash::khr::external_semaphore_fd::Device::new(instance.raw(), device);
    let confirm_device = device.clone();
    match UringCompletionActor::spawn(Arc::clone(tracker), active_queues, move |role, point| {
        let sem = match (role, transfer_timeline_sem) {
            (QueueRole::Transfer, Some(t_sem)) => t_sem,
            _ => graphics_timeline_sem,
        };
        confirm_timeline_completion(&confirm_device, sem, Some(wake_sem), point)
    }) {
        Ok(actor) => {
            let exporter = SyncFdExporter {
                ext_sem_fd,
                uring: actor.enqueue_handle(),
            };
            Ok((
                CompletionDriver::SyncFdUring {
                    wake_sem: AtomicU64::new(wake_sem.as_raw()),
                    actor,
                },
                Some(exporter),
            ))
        }
        Err(err) => {
            destroy_semaphore_if_valid(device, wake_sem);
            Err(err)
        }
    }
}

fn spawn_queue_actors(
    device: &ash::Device,
    use_sync2: bool,
    graphics_state: crate::sync_queue::QueueSyncState,
    mut transfer_state: Option<crate::sync_queue::QueueSyncState>,
    tracker: &Arc<CompletionTracker>,
    driver: &CompletionDriver,
    sync_fd: Option<SyncFdExporter>,
) -> Result<(ActorHandle<QueueCommand>, Option<ActorHandle<QueueCommand>>), VulkanError> {
    let graphics_timeline_sem = graphics_state.timeline_sem;
    let graphics_export_sem = graphics_state.export_binary_sem;
    let transfer_timeline_sem = transfer_state.as_ref().map(|s| s.timeline_sem);
    let transfer_export_sem = transfer_state.as_ref().and_then(|s| s.export_binary_sem);

    let graphics = match spawn_queue_actor(
        "uvr-gfx-queue-gfx",
        device.clone(),
        QueueRole::Graphics,
        use_sync2,
        graphics_state,
        Arc::clone(tracker),
        sync_fd.clone(),
    ) {
        Ok(handle) => handle,
        Err(err) => {
            driver.shutdown(device, tracker);
            destroy_semaphore_if_valid(device, graphics_timeline_sem);
            if let Some(binary) = graphics_export_sem {
                destroy_semaphore_if_valid(device, binary);
            }
            if let Some(ref mut t_state) = transfer_state {
                destroy_queue_sync_state(device, t_state);
            }
            tracker.shutdown();
            return Err(err);
        }
    };

    let transfer = match transfer_state {
        Some(t_state) => match spawn_queue_actor(
            "uvr-gfx-queue-xfer",
            device.clone(),
            QueueRole::Transfer,
            use_sync2,
            t_state,
            Arc::clone(tracker),
            sync_fd,
        ) {
            Ok(handle) => Some(handle),
            Err(err) => {
                let recovered_graphics = take_and_stop_queue_actor(&graphics, QueueRole::Graphics);
                driver.shutdown(device, tracker);
                if let Some(mut g_state) = recovered_graphics {
                    destroy_queue_binary_semaphores(device, &mut g_state);
                }
                destroy_semaphore_if_valid(device, graphics_timeline_sem);
                if let Some(t_timeline) = transfer_timeline_sem {
                    destroy_semaphore_if_valid(device, t_timeline);
                }
                if let Some(t_export) = transfer_export_sem {
                    destroy_semaphore_if_valid(device, t_export);
                }
                tracker.shutdown();
                return Err(err);
            }
        },
        None => None,
    };

    Ok((graphics, transfer))
}

pub struct CompletionEngine {
    device: ash::Device,
    graphics_timeline_sem: AtomicU64,
    transfer_timeline_sem: AtomicU64,
    graphics: ActorHandle<QueueCommand>,
    transfer: Option<ActorHandle<QueueCommand>>,
    tracker: Arc<CompletionTracker>,
    driver: CompletionDriver,
    shutdown_started: AtomicBool,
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

        let tracker = match CompletionTracker::new() {
            Ok(tracker) => Arc::new(tracker),
            Err(err) => {
                destroy_queue_sync_state(&device, &mut graphics_state);
                if let Some(ref mut t_state) = transfer_state {
                    destroy_queue_sync_state(&device, t_state);
                }
                return Err(err);
            }
        };

        let (driver, sync_fd) = match init_completion_driver(
            instance,
            &device,
            graphics_timeline_sem,
            transfer_timeline_sem,
            &tracker,
            use_sync_fd,
        ) {
            Ok(parts) => parts,
            Err(err) => {
                tracker.shutdown();
                destroy_queue_sync_state(&device, &mut graphics_state);
                if let Some(ref mut t_state) = transfer_state {
                    destroy_queue_sync_state(&device, t_state);
                }
                return Err(err);
            }
        };

        let (graphics, transfer) = spawn_queue_actors(
            &device,
            use_sync2,
            graphics_state,
            transfer_state,
            &tracker,
            &driver,
            sync_fd,
        )?;

        Ok(Self {
            device,
            graphics_timeline_sem: AtomicU64::new(graphics_timeline_sem.as_raw()),
            transfer_timeline_sem: AtomicU64::new(
                transfer_timeline_sem.map_or(0, vk::Semaphore::as_raw),
            ),
            graphics,
            transfer,
            tracker,
            driver,
            shutdown_started: AtomicBool::new(false),
        })
    }

    #[must_use]
    pub fn probe(&self) -> CompletionProbe {
        CompletionProbe {
            tracker: Arc::clone(&self.tracker),
            has_transfer: self.transfer.is_some(),
        }
    }

    #[must_use]
    pub const fn transfer_queue_role(&self) -> QueueRole {
        if self.transfer.is_some() {
            QueueRole::Transfer
        } else {
            QueueRole::Graphics
        }
    }

    fn queue_for_role(&self, role: QueueRole) -> (&ActorHandle<QueueCommand>, QueueRole) {
        match (role, self.transfer.as_ref()) {
            (QueueRole::Transfer, Some(transfer)) => (transfer, QueueRole::Transfer),
            _ => (&self.graphics, QueueRole::Graphics),
        }
    }

    fn timeline_sem_for(&self, role: QueueRole) -> vk::Semaphore {
        let raw = match role {
            QueueRole::Transfer if self.transfer.is_some() => {
                self.transfer_timeline_sem.load(Ordering::Acquire)
            }
            QueueRole::Graphics | QueueRole::Compute | QueueRole::Transfer => {
                self.graphics_timeline_sem.load(Ordering::Acquire)
            }
        };
        vk::Semaphore::from_raw(raw)
    }

    pub fn mark_failed(&self) {
        self.tracker.mark_failed();
    }

    pub fn submit_command_buffer_with_waits(
        &self,
        role: QueueRole,
        cmd_buf: vk::CommandBuffer,
        wait_tickets: QueueTicketSet,
    ) -> Result<SubmissionTicket, VulkanError> {
        self.submit_internal(role, cmd_buf, wait_tickets, None, None)
    }

    pub fn submit_present_blit(
        &self,
        cmd_buf: vk::CommandBuffer,
        wait_tickets: QueueTicketSet,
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
        request: QueuePresentRequest,
    ) -> Result<bool, VulkanError> {
        self.graphics
            .ask(|reply| QueueCommand::Present {
                swapchain_loader: swapchain_loader.clone(),
                request,
                reply,
            })
            .map_err(|source| {
                VulkanError::actor_ask(GfxActorRole::Queue(QueueRole::Graphics), source)
            })?
    }

    fn submit_internal(
        &self,
        role: QueueRole,
        cmd_buf: vk::CommandBuffer,
        wait_tickets: QueueTicketSet,
        extra_wait_binary_sem: Option<vk::Semaphore>,
        extra_signal_binary_sem: Option<vk::Semaphore>,
    ) -> Result<SubmissionTicket, VulkanError> {
        if self.shutdown_started.load(Ordering::Acquire) {
            return Err(VulkanError::actor_stopped(GfxActorRole::CompletionDriver));
        }
        let (queue_actor, norm_role) = self.queue_for_role(role);
        let wait_deps = self.collect_wait_deps(wait_tickets);
        queue_actor
            .ask(|reply| QueueCommand::Submit {
                cmd_buf,
                wait_deps,
                extra_wait_binary_sem,
                extra_signal_binary_sem,
                reply,
            })
            .map_err(|source| VulkanError::actor_ask(GfxActorRole::Queue(norm_role), source))?
    }

    fn collect_wait_deps(
        &self,
        wait_tickets: QueueTicketSet,
    ) -> [Option<(vk::Semaphore, TimelinePoint)>; 2] {
        let mut graphics_max: Option<TimelinePoint> = None;
        let mut transfer_max: Option<TimelinePoint> = None;
        let has_transfer = self.transfer.is_some();
        for wt in wait_tickets {
            match normalize_queue_role(wt.role, has_transfer) {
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
        [
            graphics_max.map(|pt| (self.timeline_sem_for(QueueRole::Graphics), pt)),
            transfer_max.map(|pt| (self.timeline_sem_for(QueueRole::Transfer), pt)),
        ]
    }

    pub fn is_completed(&self, ticket: SubmissionTicket) -> Result<bool, VulkanError> {
        let norm_role = normalize_queue_role(ticket.role, self.transfer.is_some());
        self.tracker.is_completed(norm_role, ticket.point)
    }

    pub fn wait_ticket(&self, ticket: SubmissionTicket) -> Result<(), VulkanError> {
        let norm_role = normalize_queue_role(ticket.role, self.transfer.is_some());
        self.tracker.wait_until(norm_role, ticket.point)
    }

    pub fn wait_queues_idle(&self) -> Result<(), VulkanError> {
        if let Some(transfer) = &self.transfer {
            let transfer_handle = transfer.clone();
            self.graphics
                .ask(|reply| QueueCommand::WaitDeviceIdle {
                    transfer: transfer_handle,
                    reply,
                })
                .map_err(|source| {
                    VulkanError::actor_ask(GfxActorRole::Queue(QueueRole::Graphics), source)
                })?
        } else {
            self.graphics
                .ask(|reply| QueueCommand::WaitIdle { reply })
                .map_err(|source| {
                    VulkanError::actor_ask(GfxActorRole::Queue(QueueRole::Graphics), source)
                })?
        }
    }

    pub fn shutdown_and_destroy(&self) {
        if self.shutdown_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let graphics_state = take_and_stop_queue_actor(&self.graphics, QueueRole::Graphics);
        let transfer_state = self
            .transfer
            .as_ref()
            .and_then(|handle| take_and_stop_queue_actor(handle, QueueRole::Transfer));

        self.driver.shutdown(&self.device, &self.tracker);

        if let Some(mut state) = graphics_state {
            destroy_queue_binary_semaphores(&self.device, &mut state);
        }
        if let Some(mut state) = transfer_state {
            destroy_queue_binary_semaphores(&self.device, &mut state);
        }
        destroy_atomic_semaphore(&self.device, &self.graphics_timeline_sem);
        destroy_atomic_semaphore(&self.device, &self.transfer_timeline_sem);
        self.tracker.shutdown();
    }
}

impl Drop for CompletionEngine {
    fn drop(&mut self) {
        self.shutdown_and_destroy();
    }
}
