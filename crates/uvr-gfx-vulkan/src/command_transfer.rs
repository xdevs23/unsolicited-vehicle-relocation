// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{BufferCopyOp, BufferImageCopyOp, BufferUsageFlags, GfxError, ImageCopyOp};

use crate::command_record::RecordState;
use crate::command_transfer_validate::{
    ImageCopyTarget, copy_ranges_overlap, plan_image_copy_region, validate_buffer_image_bounds,
    validate_image_copy_bounds,
};
use crate::error::VulkanError;

fn copy_aspect(aspect: vk::ImageAspectFlags) -> vk::ImageAspectFlags {
    if aspect.contains(vk::ImageAspectFlags::COLOR) {
        vk::ImageAspectFlags::COLOR
    } else if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else {
        aspect
    }
}

pub fn record_copy_buffer(
    rec: &mut RecordState<'_>,
    copy: BufferCopyOp,
) -> Result<(), VulkanError> {
    rec.close_render_pass();
    let (src_buf, src_tickets) = rec.buffers.copy_endpoint(
        copy.src,
        copy.src_offset,
        copy.size,
        BufferUsageFlags::TRANSFER_SRC,
    )?;
    let (dst_buf, dst_tickets) = rec.buffers.copy_endpoint(
        copy.dst,
        copy.dst_offset,
        copy.size,
        BufferUsageFlags::TRANSFER_DST,
    )?;
    if (copy.src == copy.dst || src_buf == dst_buf)
        && copy_ranges_overlap(copy.src_offset, copy.dst_offset, copy.size)
    {
        return Err(VulkanError::from(GfxError::OverlappingBufferCopy {
            buffer: copy.src,
            src_offset: copy.src_offset,
            dst_offset: copy.dst_offset,
            size: copy.size,
        }));
    }
    rec.note_tickets(src_tickets)?;
    rec.note_tickets(dst_tickets)?;
    rec.touched_buffers.push(copy.src);
    rec.touched_buffers.push(copy.dst);
    if copy.size == 0 {
        return Ok(());
    }
    if rec.use_sync2 {
        let regions = [vk::BufferCopy2::default()
            .src_offset(copy.src_offset)
            .dst_offset(copy.dst_offset)
            .size(copy.size)];
        let info = vk::CopyBufferInfo2::default()
            .src_buffer(src_buf)
            .dst_buffer(dst_buf)
            .regions(&regions);
        // SAFETY: `rec.cmd_buf` is recording outside any render pass and copy bounds were validated.
        unsafe { rec.device.cmd_copy_buffer2(rec.cmd_buf, &info) };
    } else {
        let regions = [vk::BufferCopy::default()
            .src_offset(copy.src_offset)
            .dst_offset(copy.dst_offset)
            .size(copy.size)];
        // SAFETY: `rec.cmd_buf` is recording outside any render pass and copy bounds were validated.
        unsafe {
            rec.device
                .cmd_copy_buffer(rec.cmd_buf, src_buf, dst_buf, &regions);
        }
    }
    Ok(())
}

pub fn record_buffer_image_copy(
    rec: &mut RecordState<'_>,
    copy: BufferImageCopyOp,
    buffer_to_image: bool,
) -> Result<(), VulkanError> {
    rec.close_render_pass();
    let buf = rec.buffers.get(copy.buffer)?;
    let required_buf_usage = if buffer_to_image {
        BufferUsageFlags::TRANSFER_SRC
    } else {
        BufferUsageFlags::TRANSFER_DST
    };
    if !buf.usage.contains(required_buf_usage) {
        return Err(VulkanError::from(GfxError::InvalidBufferUsage));
    }
    let vk_buf = buf.buffer;
    let buf_size = buf.size;
    let buf_tickets = buf.tickets;
    let img = rec.images.get(copy.image)?;
    let vk_img = img.image;
    let img_format = img.pixel_format;
    let img_vk_format = img.vk_format;
    let aspect = copy_aspect(img.aspect);
    let img_tickets = img.tickets;
    let target = ImageCopyTarget::from_record(copy.image, img, aspect)?;
    rec.note_tickets(buf_tickets)?;
    rec.note_tickets(img_tickets)?;
    rec.touched_buffers.push(copy.buffer);
    rec.touched_images.push(copy.image);

    if copy.image_extent[0] == 0 || copy.image_extent[1] == 0 || copy.image_extent[2] == 0 {
        return Ok(());
    }
    let (vk_offset, vk_extent) = validate_image_copy_bounds(
        target,
        copy.mip_level,
        copy.array_layer,
        copy.image_offset,
        copy.image_extent,
    )?;
    let clamped_copy = BufferImageCopyOp {
        image_extent: [vk_extent.width, vk_extent.height, vk_extent.depth],
        ..copy
    };
    validate_buffer_image_bounds(clamped_copy, buf_size, img_format, img_vk_format, aspect)?;
    let dst_layout = if buffer_to_image {
        vk::ImageLayout::TRANSFER_DST_OPTIMAL
    } else {
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
    };
    rec.transition_image(copy.image, dst_layout)?;

    let region = vk::BufferImageCopy::default()
        .buffer_offset(copy.buffer_offset)
        .buffer_row_length(copy.row_length_texels)
        .buffer_image_height(copy.image_height_texels)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .mip_level(copy.mip_level)
                .base_array_layer(copy.array_layer)
                .layer_count(1),
        )
        .image_offset(vk_offset)
        .image_extent(vk_extent);

    if buffer_to_image {
        // SAFETY: `rec.cmd_buf` is recording outside any render pass and `vk_img` was transitioned to `TRANSFER_DST_OPTIMAL`.
        unsafe {
            rec.device
                .cmd_copy_buffer_to_image(rec.cmd_buf, vk_buf, vk_img, dst_layout, &[region]);
        }
    } else {
        // SAFETY: `rec.cmd_buf` is recording outside any render pass and `vk_img` was transitioned to `TRANSFER_SRC_OPTIMAL`.
        unsafe {
            rec.device
                .cmd_copy_image_to_buffer(rec.cmd_buf, vk_img, dst_layout, vk_buf, &[region]);
        }
    }
    Ok(())
}

pub fn record_image_copy(rec: &mut RecordState<'_>, copy: ImageCopyOp) -> Result<(), VulkanError> {
    rec.close_render_pass();
    let src = rec.images.get(copy.src)?;
    let dst = rec.images.get(copy.dst)?;
    let src_img = src.image;
    let dst_img = dst.image;
    let src_aspect = copy_aspect(src.aspect);
    let dst_aspect = copy_aspect(dst.aspect);
    let src_target = ImageCopyTarget::from_record(copy.src, src, src_aspect)?;
    let dst_target = ImageCopyTarget::from_record(copy.dst, dst, dst_aspect)?;
    let src_tickets = src.tickets;
    let dst_tickets = dst.tickets;
    rec.note_tickets(src_tickets)?;
    rec.note_tickets(dst_tickets)?;
    rec.touched_images.push(copy.src);
    rec.touched_images.push(copy.dst);

    if copy.extent[0] == 0 || copy.extent[1] == 0 || copy.extent[2] == 0 {
        return Ok(());
    }
    let region = plan_image_copy_region(
        src_target,
        dst_target,
        copy,
        src_aspect,
        dst_aspect,
        copy.src == copy.dst || src_img == dst_img,
    )?;
    let (src_layout, dst_layout) = if copy.src == copy.dst {
        rec.transition_image(copy.src, vk::ImageLayout::GENERAL)?;
        (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL)
    } else {
        rec.transition_image(copy.src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        rec.transition_image(copy.dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
        (
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        )
    };
    // SAFETY: `rec.cmd_buf` is recording outside any render pass and both images were transitioned above.
    unsafe {
        rec.device.cmd_copy_image(
            rec.cmd_buf,
            src_img,
            src_layout,
            dst_img,
            dst_layout,
            &[region],
        );
    }
    Ok(())
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "command_transfer_tests.rs"]
mod tests;
