// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxOperation, SubmissionTicket};

use crate::error::VulkanError;

pub struct PresentResources {
    pub cmd_pool: vk::CommandPool,
    pub cmd_buf: vk::CommandBuffer,
    pub acquire_sem: vk::Semaphore,
    pub present_sems: Vec<vk::Semaphore>,
    pub last_present_ticket: Option<SubmissionTicket>,
    pub needs_recreate: bool,
}

fn create_binary_semaphore(device: &ash::Device) -> Result<vk::Semaphore, VulkanError> {
    let sem_info = vk::SemaphoreCreateInfo::default();
    // SAFETY: `device` is live and `sem_info` borrows nothing.
    unsafe { device.create_semaphore(&sem_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateSemaphore, err))
}

fn create_present_semaphores(
    device: &ash::Device,
    image_count: usize,
) -> Result<Vec<vk::Semaphore>, VulkanError> {
    let mut sems = Vec::with_capacity(image_count);
    for _ in 0..image_count {
        match create_binary_semaphore(device) {
            Ok(sem) => sems.push(sem),
            Err(err) => {
                for created in sems {
                    // SAFETY: Newly created semaphores were never submitted.
                    unsafe { device.destroy_semaphore(created, None) };
                }
                return Err(err);
            }
        }
    }
    Ok(sems)
}

impl PresentResources {
    pub fn new(
        device: &ash::Device,
        graphics_family: u32,
        image_count: usize,
    ) -> Result<Self, VulkanError> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(graphics_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `device` is live and `graphics_family` is a valid queue family index.
        let cmd_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateCommandPool, err))?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `cmd_pool` belongs to `device` and was just created exclusively for `self`.
        let bufs = match unsafe { device.allocate_command_buffers(&alloc_info) } {
            Ok(bufs) => bufs,
            Err(err) => {
                // SAFETY: `cmd_pool` was just created and failed command buffer allocation.
                unsafe { device.destroy_command_pool(cmd_pool, None) };
                return Err(VulkanError::driver(GfxOperation::CreateCommandPool, err));
            }
        };
        let Some(&cmd_buf) = bufs.first() else {
            // SAFETY: `cmd_pool` was just created and allocation returned empty slice.
            unsafe { device.destroy_command_pool(cmd_pool, None) };
            return Err(VulkanError::driver(
                GfxOperation::CreateCommandPool,
                vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            ));
        };

        let acquire_sem = match create_binary_semaphore(device) {
            Ok(sem) => sem,
            Err(err) => {
                // SAFETY: `cmd_pool` has no in-flight work.
                unsafe { device.destroy_command_pool(cmd_pool, None) };
                return Err(err);
            }
        };
        let present_sems = match create_present_semaphores(device, image_count) {
            Ok(sems) => sems,
            Err(err) => {
                // SAFETY: `acquire_sem` and `cmd_pool` were never submitted.
                unsafe {
                    device.destroy_semaphore(acquire_sem, None);
                    device.destroy_command_pool(cmd_pool, None);
                }
                return Err(err);
            }
        };

        Ok(Self {
            cmd_pool,
            cmd_buf,
            acquire_sem,
            present_sems,
            last_present_ticket: None,
            needs_recreate: false,
        })
    }

    pub fn recreate_semaphores(
        &mut self,
        device: &ash::Device,
        image_count: usize,
    ) -> Result<(), VulkanError> {
        for sem in self.present_sems.drain(..) {
            if sem != vk::Semaphore::null() {
                // SAFETY: Device is idle during swapchain recreation before destroying present semaphores.
                unsafe { device.destroy_semaphore(sem, None) };
            }
        }
        if self.acquire_sem != vk::Semaphore::null() {
            // SAFETY: Device is idle during swapchain recreation before destroying acquire semaphore.
            unsafe { device.destroy_semaphore(self.acquire_sem, None) };
            self.acquire_sem = vk::Semaphore::null();
        }
        let acquire_sem = create_binary_semaphore(device)?;
        let present_sems = match create_present_semaphores(device, image_count) {
            Ok(sems) => sems,
            Err(err) => {
                // SAFETY: `acquire_sem` was just created and never submitted.
                unsafe { device.destroy_semaphore(acquire_sem, None) };
                return Err(err);
            }
        };
        self.acquire_sem = acquire_sem;
        self.present_sems = present_sems;
        Ok(())
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        for sem in self.present_sems.drain(..) {
            if sem != vk::Semaphore::null() {
                // SAFETY: Device is idle during swapchain drop before destroying present semaphores.
                unsafe { device.destroy_semaphore(sem, None) };
            }
        }
        if self.acquire_sem != vk::Semaphore::null() {
            // SAFETY: Device is idle during swapchain drop before destroying acquire semaphore.
            unsafe { device.destroy_semaphore(self.acquire_sem, None) };
            self.acquire_sem = vk::Semaphore::null();
        }
        if self.cmd_pool != vk::CommandPool::null() {
            // SAFETY: Device is idle during swapchain drop before destroying present command pool.
            unsafe { device.destroy_command_pool(self.cmd_pool, None) };
            self.cmd_pool = vk::CommandPool::null();
        }
    }
}
