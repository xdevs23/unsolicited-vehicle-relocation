// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    BufferCopyOp, BufferImageCopyOp, BufferUsageFlags, GfxError, ImageCopyOp, ImageHandle,
    PixelFormat,
};

use crate::command_record::RecordState;
use crate::error::VulkanError;
use crate::image::ImageRecord;
use crate::image_format::copy_aspect_block_layout;

fn to_vk_offset3d(handle: ImageHandle, off: [u32; 3]) -> Result<vk::Offset3D, VulkanError> {
    let invalid = || VulkanError::from(GfxError::ImageCopyOutOfBounds { handle });
    Ok(vk::Offset3D {
        x: i32::try_from(off[0]).map_err(|_| invalid())?,
        y: i32::try_from(off[1]).map_err(|_| invalid())?,
        z: i32::try_from(off[2]).map_err(|_| invalid())?,
    })
}

#[derive(Clone, Copy)]
pub(crate) struct ImageCopyTarget {
    pub handle: ImageHandle,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub block_extent: (u32, u32),
}

impl ImageCopyTarget {
    fn from_record(
        handle: ImageHandle,
        img: &ImageRecord,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Self, VulkanError> {
        Ok(Self {
            handle,
            extent: img.extent,
            mip_levels: img.mip_levels,
            array_layers: img.array_layers,
            block_extent: block_extent_for_format(img.pixel_format, aspect)?,
        })
    }
}

fn block_extent_for_format(
    format: PixelFormat,
    aspect: vk::ImageAspectFlags,
) -> Result<(u32, u32), VulkanError> {
    let unsupported = || VulkanError::from(GfxError::UnsupportedImageFormat { format });
    let (_, bw, bh) = copy_aspect_block_layout(format, aspect).ok_or_else(unsupported)?;
    let block_w = u32::try_from(bw)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(unsupported)?;
    let block_h = u32::try_from(bh)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(unsupported)?;
    Ok((block_w, block_h))
}

fn validate_block_axis(offset: u32, extent: u32, mip_dim: u32, block_dim: u32) -> Option<u32> {
    if block_dim <= 1 {
        let end = offset.checked_add(extent)?;
        return (end <= mip_dim).then_some(extent);
    }
    if !offset.is_multiple_of(block_dim) || offset >= mip_dim {
        return None;
    }
    let end = offset.checked_add(extent)?;
    if end <= mip_dim {
        if end < mip_dim && !extent.is_multiple_of(block_dim) {
            return None;
        }
        return Some(extent);
    }
    let aligned_mip = mip_dim.checked_next_multiple_of(block_dim)?;
    if end == aligned_mip {
        return Some(mip_dim - offset);
    }
    None
}

fn validate_image_copy_bounds(
    target: ImageCopyTarget,
    mip: u32,
    layer: u32,
    offset: [u32; 3],
    extent: [u32; 3],
) -> Result<(vk::Offset3D, vk::Extent3D), VulkanError> {
    let oob = || {
        VulkanError::from(GfxError::ImageCopyOutOfBounds {
            handle: target.handle,
        })
    };
    if mip >= target.mip_levels || layer >= target.array_layers {
        return Err(oob());
    }
    let shift = mip.min(31);
    let mip_w = (target.extent.width >> shift).max(1);
    let mip_h = (target.extent.height >> shift).max(1);
    let mip_d = (target.extent.depth >> shift).max(1);
    let width =
        validate_block_axis(offset[0], extent[0], mip_w, target.block_extent.0).ok_or_else(oob)?;
    let height =
        validate_block_axis(offset[1], extent[1], mip_h, target.block_extent.1).ok_or_else(oob)?;
    let depth = validate_block_axis(offset[2], extent[2], mip_d, 1).ok_or_else(oob)?;
    let vk_offset = to_vk_offset3d(target.handle, offset)?;
    Ok((
        vk_offset,
        vk::Extent3D {
            width,
            height,
            depth,
        },
    ))
}

fn check_image_copy_overlap(
    same_image: bool,
    copy: ImageCopyOp,
    extent: [u32; 3],
) -> Result<(), VulkanError> {
    if same_image
        && copy.src_mip == copy.dst_mip
        && copy.src_layer == copy.dst_layer
        && image_boxes_overlap(copy.src_offset, copy.dst_offset, extent)
    {
        return Err(VulkanError::from(GfxError::OverlappingImageCopy {
            handle: copy.dst,
            mip_level: copy.dst_mip,
            array_layer: copy.dst_layer,
        }));
    }
    Ok(())
}

fn copy_ranges_overlap(src_offset: u64, dst_offset: u64, size: u64) -> bool {
    if size == 0 {
        return false;
    }
    let src_end = src_offset.saturating_add(size);
    let dst_end = dst_offset.saturating_add(size);
    src_offset < dst_end && dst_offset < src_end
}

fn image_boxes_overlap(src_off: [u32; 3], dst_off: [u32; 3], extent: [u32; 3]) -> bool {
    let axis = |a: u32, b: u32, len: u32| {
        let a_end = u64::from(a) + u64::from(len);
        let b_end = u64::from(b) + u64::from(len);
        u64::from(a) < b_end && u64::from(b) < a_end
    };
    axis(src_off[0], dst_off[0], extent[0])
        && axis(src_off[1], dst_off[1], extent[1])
        && axis(src_off[2], dst_off[2], extent[2])
}

fn validate_buffer_image_bounds(
    copy: BufferImageCopyOp,
    buffer_size: u64,
    format: PixelFormat,
    aspect: vk::ImageAspectFlags,
) -> Result<(), VulkanError> {
    let oob = |len: u64| {
        VulkanError::from(GfxError::UploadOutOfBounds {
            offset: copy.buffer_offset,
            len,
            buffer_size,
        })
    };
    if copy.image_extent[0] == 0 || copy.image_extent[1] == 0 || copy.image_extent[2] == 0 {
        return Ok(());
    }
    if (copy.row_length_texels != 0 && copy.row_length_texels < copy.image_extent[0])
        || (copy.image_height_texels != 0 && copy.image_height_texels < copy.image_extent[1])
    {
        return Err(VulkanError::from(GfxError::ImageCopyOutOfBounds {
            handle: copy.image,
        }));
    }
    let (bpe, block_w, block_h) = copy_aspect_block_layout(format, aspect)
        .ok_or_else(|| VulkanError::from(GfxError::UnsupportedImageFormat { format }))?;
    if (copy.row_length_texels != 0 && !u64::from(copy.row_length_texels).is_multiple_of(block_w))
        || (copy.image_height_texels != 0
            && !u64::from(copy.image_height_texels).is_multiple_of(block_h))
    {
        return Err(VulkanError::from(GfxError::ImageCopyOutOfBounds {
            handle: copy.image,
        }));
    }
    let row_texels = if copy.row_length_texels == 0 {
        copy.image_extent[0]
    } else {
        copy.row_length_texels
    };
    let img_height = if copy.image_height_texels == 0 {
        copy.image_extent[1]
    } else {
        copy.image_height_texels
    };
    let row_stride = u64::from(row_texels)
        .div_ceil(block_w)
        .checked_mul(bpe)
        .ok_or_else(|| oob(u64::MAX))?;
    let slice_stride = row_stride
        .checked_mul(u64::from(img_height).div_ceil(block_h))
        .ok_or_else(|| oob(u64::MAX))?;
    let copy_row_bytes = u64::from(copy.image_extent[0])
        .div_ceil(block_w)
        .checked_mul(bpe)
        .ok_or_else(|| oob(u64::MAX))?;
    let copy_rows = u64::from(copy.image_extent[1]).div_ceil(block_h);
    let last_slice = (u64::from(copy.image_extent[2]) - 1)
        .checked_mul(slice_stride)
        .ok_or_else(|| oob(u64::MAX))?;
    let last_row = (copy_rows - 1)
        .checked_mul(row_stride)
        .ok_or_else(|| oob(u64::MAX))?;
    let required = last_slice
        .checked_add(last_row)
        .and_then(|v| v.checked_add(copy_row_bytes))
        .ok_or_else(|| oob(u64::MAX))?;
    let end = copy
        .buffer_offset
        .checked_add(required)
        .ok_or_else(|| oob(required))?;
    if end > buffer_size {
        return Err(oob(required));
    }
    Ok(())
}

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
    let (src_buf, src_ticket) = rec.buffers.copy_endpoint(
        copy.src,
        copy.src_offset,
        copy.size,
        BufferUsageFlags::TRANSFER_SRC,
    )?;
    let (dst_buf, dst_ticket) = rec.buffers.copy_endpoint(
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
    rec.note_ticket(src_ticket)?;
    rec.note_ticket(dst_ticket)?;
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
    let buf_ticket = buf.last_ticket;
    let img = rec.images.get(copy.image)?;
    let vk_img = img.image;
    let img_format = img.pixel_format;
    let aspect = copy_aspect(img.aspect);
    let img_ticket = img.last_ticket;
    let target = ImageCopyTarget::from_record(copy.image, img, aspect)?;
    rec.note_ticket(buf_ticket)?;
    rec.note_ticket(img_ticket)?;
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
    validate_buffer_image_bounds(clamped_copy, buf_size, img_format, aspect)?;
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

fn build_image_copy_region(
    copy: ImageCopyOp,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
    src_offset: vk::Offset3D,
    dst_offset: vk::Offset3D,
    extent: vk::Extent3D,
) -> vk::ImageCopy {
    vk::ImageCopy::default()
        .src_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(src_aspect)
                .mip_level(copy.src_mip)
                .base_array_layer(copy.src_layer)
                .layer_count(1),
        )
        .src_offset(src_offset)
        .dst_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(dst_aspect)
                .mip_level(copy.dst_mip)
                .base_array_layer(copy.dst_layer)
                .layer_count(1),
        )
        .dst_offset(dst_offset)
        .extent(extent)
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
    let src_ticket = src.last_ticket;
    let dst_ticket = dst.last_ticket;
    rec.note_ticket(src_ticket)?;
    rec.note_ticket(dst_ticket)?;
    rec.touched_images.push(copy.src);
    rec.touched_images.push(copy.dst);

    if copy.extent[0] == 0 || copy.extent[1] == 0 || copy.extent[2] == 0 {
        return Ok(());
    }
    let (vk_src_offset, vk_src_extent) = validate_image_copy_bounds(
        src_target,
        copy.src_mip,
        copy.src_layer,
        copy.src_offset,
        copy.extent,
    )?;
    let (vk_dst_offset, vk_dst_extent) = validate_image_copy_bounds(
        dst_target,
        copy.dst_mip,
        copy.dst_layer,
        copy.dst_offset,
        copy.extent,
    )?;
    if vk_src_extent != vk_dst_extent {
        return Err(VulkanError::from(GfxError::ImageCopyOutOfBounds {
            handle: copy.dst,
        }));
    }
    check_image_copy_overlap(
        copy.src == copy.dst || src_img == dst_img,
        copy,
        [
            vk_src_extent.width,
            vk_src_extent.height,
            vk_src_extent.depth,
        ],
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
    let region = build_image_copy_region(
        copy,
        src_aspect,
        dst_aspect,
        vk_src_offset,
        vk_dst_offset,
        vk_src_extent,
    );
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
