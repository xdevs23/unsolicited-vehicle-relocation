// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    GfxError, GfxOperation, GpuFeatureFlags, ImageHandle, PresentationFailureKind,
    SubmissionTicket, Swapchain,
};

use crate::allocator::AllocatorContext;
use crate::command_barrier::{ImageTransition, transition_image_layout};
use crate::device::MemorySubsystem;
use crate::device_memory::PresentBlitCommand;
use crate::error::VulkanError;
use crate::queue_tickets::QueueTicketSet;
use crate::swapchain::VulkanSwapchain;
use crate::sync_queue::QueuePresentRequest;

pub(crate) struct AcquiredSwapchainImage {
    pub vk_swapchain: vk::SwapchainKHR,
    pub image_index: u32,
    pub acquire_suboptimal: bool,
    pub dst_image: vk::Image,
    pub present_sem: vk::Semaphore,
}

struct BlitSource {
    image: vk::Image,
    extent: vk::Extent3D,
    layout: vk::ImageLayout,
    aspect: vk::ImageAspectFlags,
    tickets: QueueTicketSet,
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
) -> Result<AcquiredSwapchainImage, GfxError> {
    let target_extent = swapchain
        .surface_owner
        .as_ref()
        .and_then(|owner| owner.current_extent());
    let extent_changed = target_extent.is_some_and(|ext| ext != swapchain.info.extent);
    if swapchain.present.needs_recreate || extent_changed {
        let recreated_info = swapchain.recreate(target_extent.unwrap_or(swapchain.info.extent))?;
        debug_assert!(recreated_info.image_count > 0);
    }

    if let Some(ticket) = swapchain.present.last_present_ticket {
        swapchain
            .device
            .completion()
            .wait_ticket(ticket)
            .map_err(GfxError::from)?;
        swapchain.present.last_present_ticket = None;
    }

    let (vk_swapchain, image_index, acquire_suboptimal) = acquire_next_swapchain_image(swapchain)?;
    let dst_idx = usize::try_from(image_index).map_err(|_| {
        swapchain.present.needs_recreate = true;
        GfxError::from(VulkanError::driver(
            GfxOperation::AcquireNextImage,
            vk::Result::ERROR_OUT_OF_DATE_KHR,
        ))
    })?;
    let Some(&dst_image) = swapchain.images.get(dst_idx) else {
        swapchain.present.needs_recreate = true;
        return Err(GfxError::from(VulkanError::driver(
            GfxOperation::AcquireNextImage,
            vk::Result::ERROR_OUT_OF_DATE_KHR,
        )));
    };
    let Some(&present_sem) = swapchain.present.present_sems.get(dst_idx) else {
        swapchain.present.needs_recreate = true;
        return Err(GfxError::from(VulkanError::driver(
            GfxOperation::AcquireNextImage,
            vk::Result::ERROR_OUT_OF_DATE_KHR,
        )));
    };
    Ok(AcquiredSwapchainImage {
        vk_swapchain,
        image_index,
        acquire_suboptimal,
        dst_image,
        present_sem,
    })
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
    acquired: &AcquiredSwapchainImage,
) -> Result<(), GfxError> {
    let request = QueuePresentRequest {
        swapchain: acquired.vk_swapchain,
        image_index: acquired.image_index,
        wait_semaphore: acquired.present_sem,
    };

    match swapchain
        .device
        .completion()
        .queue_present(&swapchain.swapchain_loader, request)
    {
        Ok(present_suboptimal) => {
            if acquired.acquire_suboptimal || present_suboptimal {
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
        Err(err) => {
            swapchain.present.needs_recreate = true;
            Err(GfxError::from(err))
        }
    }
}

pub(crate) fn execute_present_blit_on_memory(
    ctx: &AllocatorContext<'_>,
    subsystem: &mut MemorySubsystem,
    command: &PresentBlitCommand,
) -> Result<SubmissionTicket, VulkanError> {
    subsystem
        .commands
        .harvest_completed_busy_timings(ctx.device, ctx.completion)?;
    let src = {
        let rec = subsystem.images.get(command.image)?;
        BlitSource {
            image: rec.image,
            extent: rec.extent,
            layout: rec.current_layout,
            aspect: rec.aspect,
            tickets: rec.tickets,
        }
    };
    let mut all_waits = QueueTicketSet::from_slice(&command.wait_tickets);
    all_waits.merge(src.tickets.pending_tickets(ctx.completion)?);
    record_present_blit(
        ctx.device,
        command.cmd_buf,
        command.use_sync2,
        &src,
        command.dst_image,
        command.dst_extent,
    )?;
    let ticket = ctx.completion.submit_present_blit(
        command.cmd_buf,
        all_waits,
        command.acquire_sem,
        command.present_sem,
    )?;
    if let Ok(rec) = subsystem.images.get_mut(command.image) {
        rec.current_layout = vk::ImageLayout::GENERAL;
        rec.tickets.record(ticket);
        if rec.is_in_resource_heap() && rec.current_layout != rec.heap_target_layout() {
            subsystem.resource_heaps.mark_image_dirty(command.image);
        }
    }
    Ok(ticket)
}

fn validate_blit_source(swapchain: &VulkanSwapchain, image: ImageHandle) -> Result<(), GfxError> {
    swapchain.device.memory_actor().validate_image(image)
}

fn submit_present_image_blit(
    swapchain: &VulkanSwapchain,
    image: ImageHandle,
    wait_tickets: &[SubmissionTicket],
    acquired: &AcquiredSwapchainImage,
) -> Result<SubmissionTicket, GfxError> {
    let use_sync2 = swapchain
        .device
        .capabilities()
        .features
        .contains(GpuFeatureFlags::SYNCHRONIZATION2);
    let dst_extent = vk::Extent2D {
        width: swapchain.info.extent.width.get(),
        height: swapchain.info.extent.height.get(),
    };
    let command = PresentBlitCommand {
        image,
        wait_tickets: Box::from(wait_tickets),
        use_sync2,
        dst_extent,
        cmd_buf: swapchain.present.cmd_buf,
        acquire_sem: swapchain.present.acquire_sem,
        dst_image: acquired.dst_image,
        present_sem: acquired.present_sem,
    };
    let outcome = swapchain
        .device
        .memory_actor()
        .submit_present_blit(command)?;
    swapchain.device.finish_memory_op(outcome)
}

pub fn present_swapchain_image(
    swapchain: &mut VulkanSwapchain,
    image: ImageHandle,
    wait_tickets: &[SubmissionTicket],
) -> Result<(), GfxError> {
    validate_blit_source(swapchain, image)?;
    let acquired = prepare_present_acquire(swapchain)?;
    let ticket = match submit_present_image_blit(swapchain, image, wait_tickets, &acquired) {
        Ok(ticket) => ticket,
        Err(err) => {
            swapchain.present.needs_recreate = true;
            return Err(err);
        }
    };
    swapchain.present.last_present_ticket = Some(ticket);
    finish_present_submission(swapchain, &acquired)
}
