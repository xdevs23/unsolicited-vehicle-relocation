// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    GfxError, GfxOperation, GpuFeatureFlags, ImageHandle, PresentationFailureKind,
    SubmissionTicket, Swapchain,
};

use crate::command_barrier::{ImageTransition, transition_image_layout};
use crate::error::VulkanError;
use crate::swapchain::VulkanSwapchain;

pub struct PresentResources {
    pub cmd_pool: vk::CommandPool,
    pub cmd_buf: vk::CommandBuffer,
    pub acquire_sem: vk::Semaphore,
    pub present_sem: vk::Semaphore,
    pub last_present_ticket: Option<SubmissionTicket>,
    pub needs_recreate: bool,
}

impl PresentResources {
    pub fn new(device: &ash::Device, graphics_family: u32) -> Result<Self, VulkanError> {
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

        let sem_info = vk::SemaphoreCreateInfo::default();
        // SAFETY: `device` is live and `sem_info` borrows nothing.
        let acquire_sem = match unsafe { device.create_semaphore(&sem_info, None) } {
            Ok(sem) => sem,
            Err(err) => {
                // SAFETY: `cmd_pool` has no in-flight work.
                unsafe { device.destroy_command_pool(cmd_pool, None) };
                return Err(VulkanError::driver(GfxOperation::CreateSemaphore, err));
            }
        };
        // SAFETY: `device` is live and `sem_info` borrows nothing.
        let present_sem = match unsafe { device.create_semaphore(&sem_info, None) } {
            Ok(sem) => sem,
            Err(err) => {
                // SAFETY: `acquire_sem` and `cmd_pool` were never submitted.
                unsafe {
                    device.destroy_semaphore(acquire_sem, None);
                    device.destroy_command_pool(cmd_pool, None);
                }
                return Err(VulkanError::driver(GfxOperation::CreateSemaphore, err));
            }
        };

        Ok(Self {
            cmd_pool,
            cmd_buf,
            acquire_sem,
            present_sem,
            last_present_ticket: None,
            needs_recreate: false,
        })
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        if self.present_sem != vk::Semaphore::null() {
            // SAFETY: Device is idle during swapchain drop before destroying present semaphore.
            unsafe { device.destroy_semaphore(self.present_sem, None) };
            self.present_sem = vk::Semaphore::null();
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

struct BlitSource {
    image: vk::Image,
    extent: vk::Extent3D,
    layout: vk::ImageLayout,
    aspect: vk::ImageAspectFlags,
    last_ticket: Option<SubmissionTicket>,
}

fn desired_swapchain_extent(swapchain: &VulkanSwapchain) -> uvr_gfx_core::SurfaceExtent {
    swapchain
        .surface_owner
        .as_ref()
        .and_then(|owner| owner.current_extent())
        .unwrap_or(swapchain.info.extent)
}

pub(crate) fn prepare_present_acquire(
    swapchain: &mut VulkanSwapchain,
) -> Result<(vk::SwapchainKHR, u32, bool, vk::Image), GfxError> {
    let target_extent = swapchain
        .surface_owner
        .as_ref()
        .and_then(|owner| owner.current_extent());
    let extent_changed = target_extent.is_some_and(|ext| ext != swapchain.info.extent);
    if swapchain.present.needs_recreate || extent_changed {
        let recreated_info = swapchain.recreate(target_extent.unwrap_or(swapchain.info.extent))?;
        debug_assert!(recreated_info.image_count > 0);
    }

    if let Some(ticket) = swapchain.present.last_present_ticket.take() {
        swapchain
            .device
            .completion()
            .wait_ticket(ticket)
            .map_err(GfxError::from)?;
    }

    let (vk_swapchain, image_index, acquire_suboptimal) = acquire_next_swapchain_image(swapchain)?;
    let dst_idx = usize::try_from(image_index).map_err(|_| {
        GfxError::from(VulkanError::driver(
            GfxOperation::AcquireNextImage,
            vk::Result::ERROR_OUT_OF_DATE_KHR,
        ))
    })?;
    let Some(&dst_image) = swapchain.images.get(dst_idx) else {
        return Err(GfxError::from(VulkanError::driver(
            GfxOperation::AcquireNextImage,
            vk::Result::ERROR_OUT_OF_DATE_KHR,
        )));
    };
    Ok((vk_swapchain, image_index, acquire_suboptimal, dst_image))
}

fn acquire_next_swapchain_image(
    swapchain: &mut VulkanSwapchain,
) -> Result<(vk::SwapchainKHR, u32, bool), GfxError> {
    for attempt in 0..2 {
        let Some(handle) = swapchain.swapchain else {
            return Err(GfxError::PresentationUnavailable {
                reason: PresentationFailureKind::SurfaceUnsupported,
            });
        };
        // SAFETY: `handle` and `acquire_sem` belong to `swapchain.device` and previous present completed.
        let acquired = unsafe {
            swapchain.swapchain_loader.acquire_next_image(
                handle,
                u64::MAX,
                swapchain.present.acquire_sem,
                vk::Fence::null(),
            )
        };
        match acquired {
            Ok((image_index, suboptimal)) => return Ok((handle, image_index, suboptimal)),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) if attempt == 0 => {
                let recreated_info = swapchain.recreate(desired_swapchain_extent(swapchain))?;
                debug_assert!(recreated_info.image_count > 0);
            }
            Err(err) => {
                return Err(GfxError::from(VulkanError::driver(
                    GfxOperation::AcquireNextImage,
                    err,
                )));
            }
        }
    }
    Err(GfxError::from(VulkanError::driver(
        GfxOperation::AcquireNextImage,
        vk::Result::ERROR_OUT_OF_DATE_KHR,
    )))
}

fn build_blit_region(
    src_extent: vk::Extent3D,
    src_aspect: vk::ImageAspectFlags,
    dst_extent: vk::Extent2D,
) -> (vk::ImageBlit, vk::Filter) {
    let src_blit_aspect = if src_aspect.contains(vk::ImageAspectFlags::COLOR) {
        vk::ImageAspectFlags::COLOR
    } else {
        vk::ImageAspectFlags::DEPTH
    };
    let filter = if src_blit_aspect == vk::ImageAspectFlags::COLOR {
        vk::Filter::LINEAR
    } else {
        vk::Filter::NEAREST
    };
    let src_w = i32::try_from(src_extent.width.max(1)).unwrap_or(i32::MAX);
    let src_h = i32::try_from(src_extent.height.max(1)).unwrap_or(i32::MAX);
    let dst_w = i32::try_from(dst_extent.width.max(1)).unwrap_or(i32::MAX);
    let dst_h = i32::try_from(dst_extent.height.max(1)).unwrap_or(i32::MAX);
    let region = vk::ImageBlit::default()
        .src_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(src_blit_aspect)
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1),
        )
        .src_offsets([
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: src_w,
                y: src_h,
                z: 1,
            },
        ])
        .dst_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(0)
                .base_array_layer(0)
                .layer_count(1),
        )
        .dst_offsets([
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: dst_w,
                y: dst_h,
                z: 1,
            },
        ]);
    (region, filter)
}

fn record_present_blit(
    device: &ash::Device,
    cmd_buf: vk::CommandBuffer,
    use_sync2: bool,
    src: &BlitSource,
    dst_image: vk::Image,
    dst_extent: vk::Extent2D,
) -> Result<(), VulkanError> {
    // SAFETY: Previous present submission on `cmd_buf` completed and pool has `RESET_COMMAND_BUFFER`.
    unsafe { device.reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty()) }
        .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;
    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `cmd_buf` was just reset and belongs to `device`.
    unsafe { device.begin_command_buffer(cmd_buf, &begin_info) }
        .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;

    transition_image_layout(
        device,
        cmd_buf,
        use_sync2,
        false,
        ImageTransition {
            image: src.image,
            aspect: src.aspect,
            old_layout: src.layout,
            new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        },
    );
    transition_image_layout(
        device,
        cmd_buf,
        use_sync2,
        false,
        ImageTransition {
            image: dst_image,
            aspect: vk::ImageAspectFlags::COLOR,
            old_layout: vk::ImageLayout::UNDEFINED,
            new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        },
    );

    let (region, filter) = build_blit_region(src.extent, src.aspect, dst_extent);
    // SAFETY: `cmd_buf` is recording outside any render pass and both images were transitioned for transfer blit.
    unsafe {
        device.cmd_blit_image(
            cmd_buf,
            src.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
            filter,
        );
    }

    transition_image_layout(
        device,
        cmd_buf,
        use_sync2,
        false,
        ImageTransition {
            image: dst_image,
            aspect: vk::ImageAspectFlags::COLOR,
            old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            new_layout: vk::ImageLayout::PRESENT_SRC_KHR,
        },
    );
    transition_image_layout(
        device,
        cmd_buf,
        use_sync2,
        false,
        ImageTransition {
            image: src.image,
            aspect: src.aspect,
            old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            new_layout: vk::ImageLayout::GENERAL,
        },
    );

    // SAFETY: `cmd_buf` is recording outside any render pass.
    unsafe { device.end_command_buffer(cmd_buf) }
        .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))
}

pub(crate) fn finish_present_submission(
    swapchain: &mut VulkanSwapchain,
    vk_swapchain: vk::SwapchainKHR,
    image_index: u32,
    acquire_suboptimal: bool,
) -> Result<(), GfxError> {
    let swapchains = [vk_swapchain];
    let image_indices = [image_index];
    let wait_sems = [swapchain.present.present_sem];
    let present_info = vk::PresentInfoKHR::default()
        .wait_semaphores(&wait_sems)
        .swapchains(&swapchains)
        .image_indices(&image_indices);

    match swapchain
        .device
        .completion()
        .queue_present(&swapchain.swapchain_loader, &present_info)
    {
        Ok(present_suboptimal) => {
            if acquire_suboptimal || present_suboptimal {
                swapchain.present.needs_recreate = true;
            }
            Ok(())
        }
        Err(VulkanError::Driver {
            result: vk::Result::ERROR_OUT_OF_DATE_KHR,
            ..
        }) => {
            swapchain.present.needs_recreate = true;
            Ok(())
        }
        Err(err) => Err(GfxError::from(err)),
    }
}

pub fn present_swapchain_image(
    swapchain: &mut VulkanSwapchain,
    image: ImageHandle,
    wait_tickets: &[SubmissionTicket],
) -> Result<(), GfxError> {
    let (vk_swapchain, image_index, acquire_suboptimal, dst_image) =
        prepare_present_acquire(swapchain)?;

    let src = swapchain.device.with_memory_state(|_, subsystem| {
        let rec = subsystem.images.get(image)?;
        Ok(BlitSource {
            image: rec.image,
            extent: rec.extent,
            layout: rec.current_layout,
            aspect: rec.aspect,
            last_ticket: rec.last_ticket,
        })
    })?;

    let mut all_waits = wait_tickets.to_vec();
    if let Some(src_ticket) = src.last_ticket
        && !swapchain
            .device
            .completion()
            .is_completed(src_ticket)
            .map_err(GfxError::from)?
    {
        all_waits.push(src_ticket);
    }

    let use_sync2 = swapchain
        .device
        .capabilities()
        .features
        .contains(GpuFeatureFlags::SYNCHRONIZATION2);
    let dst_extent = vk::Extent2D {
        width: swapchain.info.extent.width.get(),
        height: swapchain.info.extent.height.get(),
    };
    record_present_blit(
        swapchain.device.raw(),
        swapchain.present.cmd_buf,
        use_sync2,
        &src,
        dst_image,
        dst_extent,
    )
    .map_err(GfxError::from)?;

    let ticket = swapchain
        .device
        .completion()
        .submit_present_blit(
            swapchain.present.cmd_buf,
            &all_waits,
            swapchain.present.acquire_sem,
            swapchain.present.present_sem,
        )
        .map_err(GfxError::from)?;
    swapchain.present.last_present_ticket = Some(ticket);

    swapchain.device.with_memory_state(|_, subsystem| {
        if let Ok(rec) = subsystem.images.get_mut(image) {
            rec.current_layout = vk::ImageLayout::GENERAL;
            rec.last_ticket = Some(ticket);
        }
        Ok(())
    })?;

    finish_present_submission(swapchain, vk_swapchain, image_index, acquire_suboptimal)
}
