// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    BufferCopyOp, BufferImageCopyOp, BufferUsageFlags, FillBufferOp, GfxError, ImageCopyOp,
    ImageHandle, ResolveImageOp,
};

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

fn offset_end(
    start: vk::Offset3D,
    extent: vk::Extent3D,
    handle: ImageHandle,
) -> Result<vk::Offset3D, VulkanError> {
    let oob = || VulkanError::from(GfxError::ImageCopyOutOfBounds { handle });
    let add = |origin: i32, size: u32| -> Result<i32, VulkanError> {
        let delta = i32::try_from(size).map_err(|_| oob())?;
        origin.checked_add(delta).ok_or_else(oob)
    };
    Ok(vk::Offset3D {
        x: add(start.x, extent.width)?,
        y: add(start.y, extent.height)?,
        z: add(start.z, extent.depth)?,
    })
}

fn build_depth_blit_region(
    region: vk::ImageCopy,
    src_handle: ImageHandle,
    dst_handle: ImageHandle,
) -> Result<vk::ImageBlit, VulkanError> {
    let src_end = offset_end(region.src_offset, region.extent, src_handle)?;
    let dst_end = offset_end(region.dst_offset, region.extent, dst_handle)?;
    Ok(vk::ImageBlit::default()
        .src_subresource(region.src_subresource)
        .src_offsets([region.src_offset, src_end])
        .dst_subresource(region.dst_subresource)
        .dst_offsets([region.dst_offset, dst_end]))
}

pub fn record_image_copy(rec: &mut RecordState<'_>, copy: ImageCopyOp) -> Result<(), VulkanError> {
    rec.close_render_pass();
    let src = rec.images.get(copy.src)?;
    let dst = rec.images.get(copy.dst)?;
    let src_img = src.image;
    let dst_img = dst.image;
    let src_vk_format = src.vk_format;
    let dst_vk_format = dst.vk_format;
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
    let cross_format_depth = src_vk_format != dst_vk_format
        && src_aspect == vk::ImageAspectFlags::DEPTH
        && dst_aspect == vk::ImageAspectFlags::DEPTH;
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
    if cross_format_depth {
        let blit = build_depth_blit_region(region, copy.src, copy.dst)?;
        // SAFETY: `rec.cmd_buf` is recording outside any render pass, both depth images were transitioned above, and `Filter::NEAREST` is valid for depth blits.
        unsafe {
            rec.device.cmd_blit_image(
                rec.cmd_buf,
                src_img,
                src_layout,
                dst_img,
                dst_layout,
                &[blit],
                vk::Filter::NEAREST,
            );
        }
    } else {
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
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolveAction {
    Resolve,
    Copy,
}

fn classify_resolve_samples(
    dst_handle: ImageHandle,
    src_samples: vk::SampleCountFlags,
    dst_samples: vk::SampleCountFlags,
) -> Result<ResolveAction, VulkanError> {
    if dst_samples != vk::SampleCountFlags::TYPE_1 {
        return Err(VulkanError::from(GfxError::InvalidImageUsage {
            handle: dst_handle,
        }));
    }
    if src_samples == vk::SampleCountFlags::TYPE_1 {
        Ok(ResolveAction::Copy)
    } else {
        Ok(ResolveAction::Resolve)
    }
}

pub fn record_resolve_image(
    rec: &mut RecordState<'_>,
    resolve: ResolveImageOp,
) -> Result<(), VulkanError> {
    rec.close_render_pass();
    let src = rec.images.get(resolve.src_image)?;
    let dst = rec.images.get(resolve.dst_image)?;
    let action = classify_resolve_samples(resolve.dst_image, src.samples, dst.samples)?;
    if action == ResolveAction::Copy {
        return record_image_copy(
            rec,
            ImageCopyOp {
                src: resolve.src_image,
                src_mip: resolve.src_mip_level,
                src_layer: resolve.src_array_layer,
                src_offset: [0, 0, 0],
                dst: resolve.dst_image,
                dst_mip: resolve.dst_mip_level,
                dst_layer: resolve.dst_array_layer,
                dst_offset: [0, 0, 0],
                extent: [resolve.width, resolve.height, 1],
            },
        );
    }

    let src_img = src.image;
    let dst_img = dst.image;
    let src_vk_format = src.vk_format;
    let dst_vk_format = dst.vk_format;
    let dst_usage = dst.usage;
    let src_aspect = copy_aspect(src.aspect);
    let dst_aspect = copy_aspect(dst.aspect);
    let src_target = ImageCopyTarget::from_record(resolve.src_image, src, src_aspect)?;
    let dst_target = ImageCopyTarget::from_record(resolve.dst_image, dst, dst_aspect)?;
    let src_tickets = src.tickets;
    let dst_tickets = dst.tickets;

    if src_aspect != vk::ImageAspectFlags::COLOR {
        return Err(VulkanError::from(GfxError::InvalidImageUsage {
            handle: resolve.src_image,
        }));
    }
    if dst_aspect != vk::ImageAspectFlags::COLOR
        || src_vk_format != dst_vk_format
        || !dst_usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
    {
        return Err(VulkanError::from(GfxError::InvalidImageUsage {
            handle: resolve.dst_image,
        }));
    }

    rec.note_tickets(src_tickets)?;
    rec.note_tickets(dst_tickets)?;
    rec.touched_images.push(resolve.src_image);
    rec.touched_images.push(resolve.dst_image);

    if resolve.width == 0 || resolve.height == 0 {
        return Ok(());
    }
    let extent = [resolve.width, resolve.height, 1];
    let (_, src_extent) = validate_image_copy_bounds(
        src_target,
        resolve.src_mip_level,
        resolve.src_array_layer,
        [0, 0, 0],
        extent,
    )?;
    let (_, dst_extent) = validate_image_copy_bounds(
        dst_target,
        resolve.dst_mip_level,
        resolve.dst_array_layer,
        [0, 0, 0],
        extent,
    )?;
    if src_extent != dst_extent {
        return Err(VulkanError::from(GfxError::ImageCopyOutOfBounds {
            handle: resolve.dst_image,
        }));
    }
    rec.transition_image(resolve.src_image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
    rec.transition_image(resolve.dst_image, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;
    let region = vk::ImageResolve::default()
        .src_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(resolve.src_mip_level)
                .base_array_layer(resolve.src_array_layer)
                .layer_count(1),
        )
        .dst_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(resolve.dst_mip_level)
                .base_array_layer(resolve.dst_array_layer)
                .layer_count(1),
        )
        .extent(src_extent);
    // SAFETY: `rec.cmd_buf` is recording outside any render pass, `src_img` is multisampled and transitioned to `TRANSFER_SRC_OPTIMAL`, `dst_img` is single-sampled color-attachment-capable with matching `vk_format` and transitioned to `TRANSFER_DST_OPTIMAL`, and both use `COLOR` aspect within validated bounds.
    unsafe {
        rec.device.cmd_resolve_image(
            rec.cmd_buf,
            src_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }
    Ok(())
}

pub fn record_fill_buffer(
    rec: &mut RecordState<'_>,
    fill: FillBufferOp,
) -> Result<(), VulkanError> {
    rec.close_render_pass();
    if !fill.offset.is_multiple_of(4) || !fill.size.is_multiple_of(4) {
        return Err(VulkanError::from(GfxError::InvalidAlignment { value: 4 }));
    }
    let (vk_buf, tickets) = rec.buffers.copy_endpoint(
        fill.buffer,
        fill.offset,
        fill.size,
        BufferUsageFlags::TRANSFER_DST,
    )?;
    rec.note_tickets(tickets)?;
    rec.touched_buffers.push(fill.buffer);
    if fill.size == 0 {
        return Ok(());
    }
    // SAFETY: `rec.cmd_buf` is recording outside any render pass, `vk_buf` has `TRANSFER_DST` usage, and `offset`/`size` are 4-byte aligned within `buf.size`.
    unsafe {
        rec.device
            .cmd_fill_buffer(rec.cmd_buf, vk_buf, fill.offset, fill.size, fill.value);
    }
    Ok(())
}

#[cfg(test)]
#[forbid(unsafe_code)]
mod resolve_tests {
    use std::num::NonZeroU64;

    use ash::vk;
    use uvr_gfx_core::{GfxError, ImageHandle};

    use super::{ResolveAction, classify_resolve_samples};

    #[test]
    fn classify_resolve_samples_handles_msaa_single_and_rejects_msaa_dst() {
        let dst = ImageHandle::new(NonZeroU64::MIN);
        assert_eq!(
            classify_resolve_samples(
                dst,
                vk::SampleCountFlags::TYPE_4,
                vk::SampleCountFlags::TYPE_1
            )
            .ok(),
            Some(ResolveAction::Resolve)
        );
        assert_eq!(
            classify_resolve_samples(
                dst,
                vk::SampleCountFlags::TYPE_1,
                vk::SampleCountFlags::TYPE_1
            )
            .ok(),
            Some(ResolveAction::Copy)
        );
        assert_eq!(
            classify_resolve_samples(
                dst,
                vk::SampleCountFlags::TYPE_4,
                vk::SampleCountFlags::TYPE_4
            )
            .map_err(GfxError::from),
            Err(GfxError::InvalidImageUsage { handle: dst })
        );
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "command_transfer_tests.rs"]
mod tests;
