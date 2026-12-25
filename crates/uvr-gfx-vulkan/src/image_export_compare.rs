// SPDX-License-Identifier: MIT

use std::slice;

use ash::vk;
use uvr_gfx_core::{
    BarrierStage, DescriptorBindingKind, ExportImageOp, GfxOperation, ImageSubresourceRange,
    MemoryBarrierOp, PixelFormat,
};

use super::{
    ImageExportEndpoint, ImageExportIncompatibility, ImageExportPlan, normalized_red_format,
    single_subresource_key,
};
use crate::command_barrier::record_memory_barrier;
use crate::command_record::RecordState;
use crate::command_transfer::image_copy_wait_tickets;
use crate::descriptor_arena::{DESCRIPTOR_TYPE_COUNT, descriptor_kind_slot};
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::image_export_compare_shaders::{
    COMPARE_MIRROR_DST_BINDING, COMPARE_MIRROR_SET, COMPARE_MIRROR_SRC_BINDING,
    COMPARE_MIRROR_WORKGROUP_SIDE, CompareMirrorTarget,
};
use crate::image_export_pipelines::CompareMirrorLayouts;
use crate::image_views::mip_extent_2d;
use crate::image_views_custom::resolve_subresource_range;

#[must_use]
pub(crate) const fn compare_mirror_pixel_format(source: vk::Format) -> Option<PixelFormat> {
    match source {
        vk::Format::R8_UNORM
        | vk::Format::R8G8_UNORM
        | vk::Format::R8G8B8A8_UNORM
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::R16_UNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16B16A16_UNORM => Some(PixelFormat::D16Unorm),
        vk::Format::R16_SFLOAT
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R32_SFLOAT
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32B32A32_SFLOAT => Some(PixelFormat::D32Float),
        _ => None,
    }
}

#[must_use]
pub(crate) const fn compare_mirror_source_format(format: vk::Format) -> Option<vk::Format> {
    match format {
        vk::Format::R8_UNORM
        | vk::Format::R8G8_UNORM
        | vk::Format::R8G8B8A8_UNORM
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::R16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32B32A32_SFLOAT => Some(format),
        _ => normalized_red_format(format),
    }
}

const fn compare_mirror_target(
    dst_format: vk::Format,
    depth_range_unrestricted: bool,
) -> Option<CompareMirrorTarget> {
    match dst_format {
        vk::Format::D32_SFLOAT if depth_range_unrestricted => Some(CompareMirrorTarget::D32Float),
        vk::Format::D32_SFLOAT => Some(CompareMirrorTarget::D32FloatClamped),
        vk::Format::D16_UNORM => Some(CompareMirrorTarget::D16Unorm),
        _ => None,
    }
}

fn slice_row_words(width: u32, target: CompareMirrorTarget) -> u32 {
    match target {
        CompareMirrorTarget::D32Float | CompareMirrorTarget::D32FloatClamped => width,
        CompareMirrorTarget::D16Unorm => width.div_ceil(2),
    }
}

fn slice_buffer_bytes(extent: vk::Extent2D, target: CompareMirrorTarget) -> Option<u64> {
    let row_words = u64::from(slice_row_words(extent.width, target));
    row_words
        .checked_mul(u64::from(extent.height))?
        .checked_mul(4)
        .map(|bytes| bytes.max(4))
}

#[must_use]
pub(crate) fn required_compare_mirror_bytes(images: &ImageTable, op: ExportImageOp) -> Option<u64> {
    let src = images.get(op.src).ok()?;
    if src.compare_mirror_handle() != Some(op.dst) {
        return None;
    }
    let dst = images.get(op.dst).ok()?;
    let target = compare_mirror_target(dst.vk_format, true)?;
    let resolved =
        resolve_subresource_range(op.src, src.mip_levels, src.array_layers, op.subresource).ok()?;
    let mut max_bytes = 0u64;
    for mip in resolved.base_mip..resolved.base_mip + resolved.mip_count {
        let bytes = slice_buffer_bytes(mip_extent_2d(src.extent, mip), target)?;
        max_bytes = max_bytes.max(bytes);
    }
    Some(max_bytes)
}

pub(super) fn plan_compare_mirror_export(
    src: &ImageExportEndpoint,
    dst: &ImageExportEndpoint,
    resolved: ImageSubresourceRange,
    mut format_features: impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> Result<ImageExportPlan, ImageExportIncompatibility> {
    let src_format = src
        .value_format(vk::FormatFeatureFlags::SAMPLED_IMAGE, &mut format_features)
        .or_else(|| {
            compare_mirror_source_format(src.vk_format).filter(|&format| format == src.vk_format)
        })
        .ok_or(ImageExportIncompatibility::UnsupportedFormat)?;
    if compare_mirror_target(dst.vk_format, true).is_none() {
        return Err(ImageExportIncompatibility::UnsupportedFormat);
    }
    if !src.usage.contains(vk::ImageUsageFlags::SAMPLED) {
        return Err(ImageExportIncompatibility::SourceNotSampleable);
    }
    if !dst.usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        return Err(ImageExportIncompatibility::TargetNotRenderable);
    }
    Ok(ImageExportPlan {
        src_format,
        dst_format: dst.vk_format,
        subresource: resolved,
    })
}

fn bind_compare_mirror_descriptors(
    rec: &mut RecordState<'_>,
    layouts: CompareMirrorLayouts,
    src_view: vk::ImageView,
    scratch_buf: vk::Buffer,
    scratch_bytes: u64,
) -> Result<(), VulkanError> {
    let mut type_counts = [0u32; DESCRIPTOR_TYPE_COUNT];
    type_counts[descriptor_kind_slot(DescriptorBindingKind::SampledTexture)] = 1;
    type_counts[descriptor_kind_slot(DescriptorBindingKind::StorageBuffer)] = 1;
    let sets =
        rec.descriptor_arena
            .allocate_sets(rec.device, &[layouts.set_layout], type_counts)?;
    let Some(&set) = sets.first() else {
        return Err(VulkanError::driver(
            GfxOperation::AllocateDescriptorSets,
            vk::Result::ERROR_UNKNOWN,
        ));
    };
    let image_info = vk::DescriptorImageInfo::default()
        .image_view(src_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let buffer_info = vk::DescriptorBufferInfo::default()
        .buffer(scratch_buf)
        .offset(0)
        .range(scratch_bytes);
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(COMPARE_MIRROR_SRC_BINDING)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(slice::from_ref(&image_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(COMPARE_MIRROR_DST_BINDING)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(slice::from_ref(&buffer_info)),
    ];
    // SAFETY: Unavoidable Vulkan FFI; `set` was just allocated from `layouts.set_layout`, `src_view` and `scratch_buf` stay live for this submission, and `rec.cmd_buf` is recording.
    unsafe {
        rec.device.update_descriptor_sets(&writes, &[]);
        rec.device.cmd_bind_descriptor_sets(
            rec.cmd_buf,
            vk::PipelineBindPoint::COMPUTE,
            layouts.pipeline_layout,
            COMPARE_MIRROR_SET,
            &[set],
            &[],
        );
    }
    Ok(())
}

struct CompareSliceParams {
    layouts: CompareMirrorLayouts,
    scratch_buf: vk::Buffer,
    dst_img: vk::Image,
    src_format: vk::Format,
    extent: vk::Extent2D,
    buf_bytes: u64,
    row_texels: u32,
    groups: (u32, u32),
    push_bytes: [u8; 8],
}

fn record_compare_mirror_slice(
    rec: &mut RecordState<'_>,
    op: ExportImageOp,
    params: &CompareSliceParams,
    mip: u32,
    layer: u32,
) -> Result<(), VulkanError> {
    record_memory_barrier(
        rec.device,
        rec.cmd_buf,
        rec.use_sync2,
        rec.transfer_only,
        MemoryBarrierOp {
            src_stage: BarrierStage::All,
            dst_stage: BarrierStage::Compute,
        },
    );
    let src_view = rec.images.get_mut(op.src)?.get_or_create_resolved_view(
        rec.device,
        op.src,
        single_subresource_key(
            params.src_format,
            vk::ImageAspectFlags::COLOR,
            mip,
            layer,
            vk::ImageUsageFlags::SAMPLED,
        ),
    )?;
    bind_compare_mirror_descriptors(
        rec,
        params.layouts,
        src_view,
        params.scratch_buf,
        params.buf_bytes,
    )?;
    // SAFETY: Unavoidable Vulkan FFI; `layouts.pipeline_layout` declares an 8-byte compute push constant range and `rec.cmd_buf` has the matching compute pipeline and descriptor set bound.
    unsafe {
        rec.device.cmd_push_constants(
            rec.cmd_buf,
            params.layouts.pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            &params.push_bytes,
        );
        rec.device
            .cmd_dispatch(rec.cmd_buf, params.groups.0, params.groups.1, 1);
    }
    record_memory_barrier(
        rec.device,
        rec.cmd_buf,
        rec.use_sync2,
        rec.transfer_only,
        MemoryBarrierOp {
            src_stage: BarrierStage::Compute,
            dst_stage: BarrierStage::Copy,
        },
    );
    let region = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(params.row_texels)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            mip_level: mip,
            base_array_layer: layer,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D::default())
        .image_extent(vk::Extent3D {
            width: params.extent.width,
            height: params.extent.height,
            depth: 1,
        });
    // SAFETY: Unavoidable Vulkan FFI; `dst_img` is in `TRANSFER_DST_OPTIMAL`, `scratch_buf` was sized for `buf_bytes`, and the compute-to-copy barrier above completed the compute writes.
    unsafe {
        rec.device.cmd_copy_buffer_to_image(
            rec.cmd_buf,
            params.scratch_buf,
            params.dst_img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            slice::from_ref(&region),
        );
    }
    Ok(())
}

pub(super) fn record_compare_mirror_export(
    rec: &mut RecordState<'_>,
    op: ExportImageOp,
    plan: ImageExportPlan,
) -> Result<(), VulkanError> {
    let Some(target) = compare_mirror_target(
        plan.dst_format,
        rec.image_exports.depth_range_unrestricted(),
    ) else {
        return Err(VulkanError::driver(
            GfxOperation::RecordCommands,
            vk::Result::ERROR_FORMAT_NOT_SUPPORTED,
        ));
    };
    let Some(scratch_handle) = rec.compare_mirror_scratch else {
        return Err(VulkanError::driver(
            GfxOperation::RecordCommands,
            vk::Result::ERROR_INITIALIZATION_FAILED,
        ));
    };
    let (scratch_buf, scratch_tickets) = {
        let scratch = rec.buffers.get(scratch_handle)?;
        (scratch.buffer, scratch.tickets)
    };
    let (base_extent, dst_img) = {
        let dst = rec.images.get(op.dst)?;
        (dst.extent, dst.image)
    };
    rec.note_tickets(scratch_tickets)?;
    rec.touched_buffers.push(scratch_handle);
    for handle in [op.src, op.dst] {
        let tickets = image_copy_wait_tickets(rec.images.get(handle)?, rec.resource_heaps);
        rec.note_tickets(tickets)?;
        rec.touched_images.push(handle);
    }
    rec.transition_image(op.src, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
    rec.transition_image(op.dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL)?;

    let (layouts, pipeline) = rec
        .image_exports
        .get_or_create_compare_mirror(rec.device, target)?;
    // SAFETY: Unavoidable Vulkan FFI; `rec.cmd_buf` is recording outside any render pass and `pipeline` stays live until device teardown.
    unsafe {
        rec.device
            .cmd_bind_pipeline(rec.cmd_buf, vk::PipelineBindPoint::COMPUTE, pipeline);
    }

    let range = plan.subresource;
    for mip in range.base_mip..range.base_mip + range.mip_count {
        let extent = mip_extent_2d(base_extent, mip);
        let row_words = slice_row_words(extent.width, target);
        let Some(buf_bytes) = slice_buffer_bytes(extent, target) else {
            return Err(VulkanError::driver(
                GfxOperation::RecordCommands,
                vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            ));
        };
        let row_texels = match target {
            CompareMirrorTarget::D32Float | CompareMirrorTarget::D32FloatClamped => 0,
            CompareMirrorTarget::D16Unorm => row_words.saturating_mul(2),
        };
        let mut push_bytes = [0u8; 8];
        push_bytes[..4].copy_from_slice(&extent.width.to_le_bytes());
        push_bytes[4..].copy_from_slice(&extent.height.to_le_bytes());
        let params = CompareSliceParams {
            layouts,
            scratch_buf,
            dst_img,
            src_format: plan.src_format,
            extent,
            buf_bytes,
            row_texels,
            groups: (
                row_words.div_ceil(COMPARE_MIRROR_WORKGROUP_SIDE),
                extent.height.div_ceil(COMPARE_MIRROR_WORKGROUP_SIDE),
            ),
            push_bytes,
        };
        for layer in range.base_layer..range.base_layer + range.layer_count {
            record_compare_mirror_slice(rec, op, &params, mip, layer)?;
        }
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
    if let Some(prev_compute) = rec.bound_compute_pipeline {
        let bundle = rec.pipelines.lookup_pipeline_bundle(prev_compute)?;
        // SAFETY: Unavoidable Vulkan FFI; `rec.cmd_buf` is recording outside any render pass and `bundle.pipeline` is the previously bound live compute pipeline.
        unsafe {
            rec.device.cmd_bind_pipeline(
                rec.cmd_buf,
                vk::PipelineBindPoint::COMPUTE,
                bundle.pipeline,
            );
        }
    }
    Ok(())
}
