// SPDX-License-Identifier: MIT

use std::slice;

use ash::vk;
use uvr_gfx_core::{
    BarrierStage, ExportImageOp, GfxOperation, ImageSubresourceRange, MemoryBarrierOp,
};

use super::{ImageExportEndpoint, ImageExportIncompatibility, ImageExportPlan};
use crate::command_barrier::record_memory_barrier;
use crate::command_record::RecordState;
use crate::command_transfer::image_copy_wait_tickets;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::image_format::format_aspect_mask;
use crate::image_views::mip_extent_2d;
use crate::image_views_custom::resolve_subresource_range;

#[must_use]
pub(crate) fn is_stencil_export_pair(src: vk::Format, dst: vk::Format) -> bool {
    let src_stencil = format_aspect_mask(src).contains(vk::ImageAspectFlags::STENCIL);
    let dst_stencil = format_aspect_mask(dst).contains(vk::ImageAspectFlags::STENCIL);
    (src_stencil && dst == vk::Format::R8_UINT) || (src == vk::Format::R8_UINT && dst_stencil)
}

pub(super) fn plan_stencil_export(
    src: &ImageExportEndpoint,
    dst: &ImageExportEndpoint,
    resolved: ImageSubresourceRange,
) -> Result<ImageExportPlan, ImageExportIncompatibility> {
    if !src.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
        return Err(ImageExportIncompatibility::SourceNotSampleable);
    }
    if !dst.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        return Err(ImageExportIncompatibility::TargetNotRenderable);
    }
    Ok(ImageExportPlan {
        src_format: src.vk_format,
        dst_format: dst.vk_format,
        subresource: resolved,
    })
}

#[must_use]
pub(crate) fn required_stencil_export_bytes(images: &ImageTable, op: ExportImageOp) -> Option<u64> {
    if op.src == op.dst {
        return None;
    }
    let src = images.get(op.src).ok()?;
    let dst = images.get(op.dst).ok()?;
    if !is_stencil_export_pair(src.vk_format, dst.vk_format) {
        return None;
    }
    if src.image_type != vk::ImageType::TYPE_2D
        || dst.image_type != vk::ImageType::TYPE_2D
        || src.samples != vk::SampleCountFlags::TYPE_1
        || dst.samples != vk::SampleCountFlags::TYPE_1
        || src.extent != dst.extent
    {
        return None;
    }
    let resolved =
        resolve_subresource_range(op.src, src.mip_levels, src.array_layers, op.subresource).ok()?;
    if resolved
        != resolve_subresource_range(op.dst, dst.mip_levels, dst.array_layers, op.subresource)
            .ok()?
    {
        return None;
    }
    let mut max_bytes = 0u64;
    for mip in resolved.base_mip..resolved.base_mip + resolved.mip_count {
        let extent = mip_extent_2d(src.extent, mip);
        let mip_bytes = u64::from(extent.width)
            .checked_mul(u64::from(extent.height))?
            .checked_mul(u64::from(resolved.layer_count))?;
        let aligned = mip_bytes.checked_next_multiple_of(4)?.max(4);
        max_bytes = max_bytes.max(aligned);
    }
    Some(max_bytes)
}

fn stencil_copy_aspect(format: vk::Format) -> vk::ImageAspectFlags {
    if format_aspect_mask(format).contains(vk::ImageAspectFlags::STENCIL) {
        vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

struct StencilMipCopy {
    src_img: vk::Image,
    dst_img: vk::Image,
    scratch_buf: vk::Buffer,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
    base_extent: vk::Extent3D,
    base_layer: u32,
    layer_count: u32,
}

fn record_stencil_mip_copy(rec: &RecordState<'_>, copy: &StencilMipCopy, mip: u32) {
    let copy_barrier = MemoryBarrierOp {
        src_stage: BarrierStage::Copy,
        dst_stage: BarrierStage::Copy,
    };
    record_memory_barrier(
        rec.device,
        rec.cmd_buf,
        rec.use_sync2,
        rec.transfer_only,
        copy_barrier,
    );
    let mip_2d = mip_extent_2d(copy.base_extent, mip);
    let image_extent = vk::Extent3D {
        width: mip_2d.width,
        height: mip_2d.height,
        depth: 1,
    };
    let src_region = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: copy.src_aspect,
            mip_level: mip,
            base_array_layer: copy.base_layer,
            layer_count: copy.layer_count,
        })
        .image_offset(vk::Offset3D::default())
        .image_extent(image_extent);
    let dst_region = vk::BufferImageCopy {
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: copy.dst_aspect,
            ..src_region.image_subresource
        },
        ..src_region
    };
    // SAFETY: Unavoidable Vulkan FFI; `rec.cmd_buf` is recording outside any render pass, `src_img` is in `TRANSFER_SRC_OPTIMAL`, and `scratch_buf` was sized for the largest mip of the range.
    unsafe {
        rec.device.cmd_copy_image_to_buffer(
            rec.cmd_buf,
            copy.src_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            copy.scratch_buf,
            slice::from_ref(&src_region),
        );
    }
    record_memory_barrier(
        rec.device,
        rec.cmd_buf,
        rec.use_sync2,
        rec.transfer_only,
        copy_barrier,
    );
    // SAFETY: Unavoidable Vulkan FFI; `dst_img` is in `TRANSFER_DST_OPTIMAL`, the copy barrier above completed the write to `scratch_buf`, and `dst_region` matches `src_region`.
    unsafe {
        rec.device.cmd_copy_buffer_to_image(
            rec.cmd_buf,
            copy.scratch_buf,
            copy.dst_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            slice::from_ref(&dst_region),
        );
    }
}

pub(super) fn record_stencil_export(
    rec: &mut RecordState<'_>,
    op: ExportImageOp,
    plan: ImageExportPlan,
) -> Result<(), VulkanError> {
    let Some(scratch_handle) = rec.stencil_export_scratch else {
        return Err(VulkanError::driver(
            GfxOperation::RecordCommands,
            vk::Result::ERROR_INITIALIZATION_FAILED,
        ));
    };
    let (scratch_buf, scratch_tickets) = {
        let scratch = rec.buffers.get(scratch_handle)?;
        (scratch.buffer, scratch.tickets)
    };
    let (src_img, base_extent) = {
        let img = rec.images.get(op.src)?;
        (img.image, img.extent)
    };
    let dst_img = rec.images.get(op.dst)?.image;
    rec.note_tickets(scratch_tickets)?;
    rec.touched_buffers.push(scratch_handle);
    for handle in [op.src, op.dst] {
        let tickets = image_copy_wait_tickets(rec.images.get(handle)?, rec.resource_heaps);
        rec.note_tickets(tickets)?;
        rec.touched_images.push(handle);
    }
    rec.transition_image(op.src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
    rec.transition_image(op.dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;

    let range = plan.subresource;
    let copy = StencilMipCopy {
        src_img,
        dst_img,
        scratch_buf,
        src_aspect: stencil_copy_aspect(plan.src_format),
        dst_aspect: stencil_copy_aspect(plan.dst_format),
        base_extent,
        base_layer: range.base_layer,
        layer_count: range.layer_count,
    };
    for mip in range.base_mip..range.base_mip + range.mip_count {
        record_stencil_mip_copy(rec, &copy, mip);
    }
    record_memory_barrier(
        rec.device,
        rec.cmd_buf,
        rec.use_sync2,
        rec.transfer_only,
        MemoryBarrierOp {
            src_stage: BarrierStage::Copy,
            dst_stage: BarrierStage::All,
        },
    );
    Ok(())
}
