// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{BufferImageCopyOp, GfxError, ImageCopyOp, ImageHandle, PixelFormat};

use crate::error::VulkanError;
use crate::image::ImageRecord;
use crate::image_format::vk_format_copy_block_layout;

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
    pub pixel_format: PixelFormat,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub block_bytes: u64,
    pub block_extent: (u32, u32),
}

impl ImageCopyTarget {
    pub(crate) fn from_record(
        handle: ImageHandle,
        img: &ImageRecord,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Self, VulkanError> {
        let (block_bytes, block_extent) =
            block_layout_for_vk_format(img.pixel_format, img.vk_format, aspect)?;
        Ok(Self {
            handle,
            pixel_format: img.pixel_format,
            extent: img.extent,
            mip_levels: img.mip_levels,
            array_layers: img.array_layers,
            block_bytes,
            block_extent,
        })
    }
}

pub(crate) fn block_layout_for_vk_format(
    pixel_format: PixelFormat,
    vk_format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> Result<(u64, (u32, u32)), VulkanError> {
    let unsupported = || {
        VulkanError::from(GfxError::UnsupportedImageFormat {
            format: pixel_format,
        })
    };
    let (bpe, bw, bh) = vk_format_copy_block_layout(vk_format, aspect).ok_or_else(unsupported)?;
    let block_w = u32::try_from(bw)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(unsupported)?;
    let block_h = u32::try_from(bh)
        .ok()
        .filter(|&v| v > 0)
        .ok_or_else(unsupported)?;
    Ok((bpe, (block_w, block_h)))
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

pub(crate) fn validate_image_copy_bounds(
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

pub(crate) fn check_image_copy_overlap(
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

pub(crate) fn copy_ranges_overlap(src_offset: u64, dst_offset: u64, size: u64) -> bool {
    if size == 0 {
        return false;
    }
    let src_end = src_offset.saturating_add(size);
    let dst_end = dst_offset.saturating_add(size);
    src_offset < dst_end && dst_offset < src_end
}

pub(crate) fn image_boxes_overlap(src_off: [u32; 3], dst_off: [u32; 3], extent: [u32; 3]) -> bool {
    let axis = |a: u32, b: u32, len: u32| {
        let a_end = u64::from(a) + u64::from(len);
        let b_end = u64::from(b) + u64::from(len);
        u64::from(a) < b_end && u64::from(b) < a_end
    };
    axis(src_off[0], dst_off[0], extent[0])
        && axis(src_off[1], dst_off[1], extent[1])
        && axis(src_off[2], dst_off[2], extent[2])
}

pub(crate) fn validate_buffer_image_bounds(
    copy: BufferImageCopyOp,
    buffer_size: u64,
    format: PixelFormat,
    vk_format: vk::Format,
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
    let (bpe, block_w, block_h) = vk_format_copy_block_layout(vk_format, aspect)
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

pub(crate) fn plan_image_copy_region(
    src_target: ImageCopyTarget,
    dst_target: ImageCopyTarget,
    copy: ImageCopyOp,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
    same_image: bool,
) -> Result<vk::ImageCopy, VulkanError> {
    let dst_oob = || VulkanError::from(GfxError::ImageCopyOutOfBounds { handle: copy.dst });
    let (vk_src_offset, vk_src_extent) = validate_image_copy_bounds(
        src_target,
        copy.src_mip,
        copy.src_layer,
        copy.src_offset,
        copy.extent,
    )?;
    if src_target.block_bytes != dst_target.block_bytes {
        return Err(VulkanError::from(GfxError::UnsupportedImageFormat {
            format: dst_target.pixel_format,
        }));
    }
    let vk_dst_offset = if src_target.block_extent == dst_target.block_extent {
        let dst_req = [
            vk_src_extent.width,
            vk_src_extent.height,
            vk_src_extent.depth,
        ];
        let (vk_dst_offset, vk_dst_extent) = validate_image_copy_bounds(
            dst_target,
            copy.dst_mip,
            copy.dst_layer,
            copy.dst_offset,
            dst_req,
        )?;
        if vk_src_extent != vk_dst_extent {
            return Err(dst_oob());
        }
        vk_dst_offset
    } else {
        let (src_block_width, src_block_height) = src_target.block_extent;
        let (dst_block_width, dst_block_height) = dst_target.block_extent;
        let blocks_x = vk_src_extent.width.div_ceil(src_block_width);
        let blocks_y = vk_src_extent.height.div_ceil(src_block_height);
        let raw_dst_w = blocks_x.checked_mul(dst_block_width).ok_or_else(dst_oob)?;
        let raw_dst_h = blocks_y.checked_mul(dst_block_height).ok_or_else(dst_oob)?;
        let raw_dst_d = vk_src_extent.depth;
        let (vk_dst_offset, vk_dst_extent) = validate_image_copy_bounds(
            dst_target,
            copy.dst_mip,
            copy.dst_layer,
            copy.dst_offset,
            [raw_dst_w, raw_dst_h, raw_dst_d],
        )?;
        if vk_dst_extent.width.div_ceil(dst_block_width) != blocks_x
            || vk_dst_extent.height.div_ceil(dst_block_height) != blocks_y
            || vk_dst_extent.depth != vk_src_extent.depth
        {
            return Err(dst_oob());
        }
        vk_dst_offset
    };
    check_image_copy_overlap(
        same_image,
        copy,
        [
            vk_src_extent.width,
            vk_src_extent.height,
            vk_src_extent.depth,
        ],
    )?;
    Ok(build_image_copy_region(
        copy,
        src_aspect,
        dst_aspect,
        vk_src_offset,
        vk_dst_offset,
        vk_src_extent,
    ))
}
