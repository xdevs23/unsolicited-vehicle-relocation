// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxError, GfxOperation, GpuFeatureFlags};

use crate::command_barrier::{ImageTransition, transition_image_layout};
use crate::error::VulkanError;
use crate::queue_tickets::QueueTicketSet;
use crate::swapchain::VulkanSwapchain;
use crate::swapchain_present::{finish_present_submission, prepare_present_acquire};

fn record_present_clear(
    device: &ash::Device,
    cmd_buf: vk::CommandBuffer,
    use_sync2: bool,
    dst_image: vk::Image,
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
            image: dst_image,
            aspect: vk::ImageAspectFlags::COLOR,
            old_layout: vk::ImageLayout::UNDEFINED,
            new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        },
    );

    let clear_value = vk::ClearColorValue {
        float32: [0.0, 0.0, 0.0, 1.0],
    };
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(0)
        .level_count(1)
        .base_array_layer(0)
        .layer_count(1);
    // SAFETY: `cmd_buf` is recording outside any render pass and `dst_image` is in `TRANSFER_DST_OPTIMAL`.
    unsafe {
        device.cmd_clear_color_image(
            cmd_buf,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &clear_value,
            &[range],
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

    // SAFETY: `cmd_buf` is recording outside any render pass.
    unsafe { device.end_command_buffer(cmd_buf) }
        .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))
}

pub fn present_swapchain_clear(swapchain: &mut VulkanSwapchain) -> Result<(), GfxError> {
    let acquired = prepare_present_acquire(swapchain)?;
    let use_sync2 = swapchain
        .device
        .capabilities()
        .features
        .contains(GpuFeatureFlags::SYNCHRONIZATION2);
    let submit_res = record_present_clear(
        swapchain.device.raw(),
        swapchain.present.cmd_buf,
        use_sync2,
        acquired.dst_image,
    )
    .and_then(|()| {
        swapchain.device.completion().submit_present_blit(
            swapchain.present.cmd_buf,
            QueueTicketSet::default(),
            swapchain.present.acquire_sem,
            acquired.present_sem,
        )
    });
    let ticket = match submit_res {
        Ok(ticket) => ticket,
        Err(err) => {
            swapchain.present.needs_recreate = true;
            return Err(GfxError::from(err));
        }
    };
    swapchain.present.last_present_ticket = Some(ticket);

    finish_present_submission(swapchain, &acquired)
}
