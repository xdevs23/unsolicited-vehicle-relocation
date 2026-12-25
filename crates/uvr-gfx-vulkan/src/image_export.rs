// SPDX-License-Identifier: MIT

#[path = "image_export_compare.rs"]
mod compare;
#[path = "image_export_stencil.rs"]
mod stencil;

use std::slice;

use ash::vk;
use uvr_gfx_core::{
    BarrierStage, DescriptorBindingKind, ExportImageOp, GfxOperation, ImageHandle,
    ImageSubresourceRange, MemoryBarrierOp,
};

pub(crate) use self::compare::{
    compare_mirror_pixel_format, compare_mirror_source_format, required_compare_mirror_bytes,
};
use self::compare::{
    plan_compare_mirror_export as plan_compare_export, record_compare_mirror_export,
};
pub(crate) use self::stencil::{is_stencil_export_pair, required_stencil_export_bytes};
use self::stencil::{plan_stencil_export, record_stencil_export};

use crate::command_barrier::record_memory_barrier;
use crate::command_record::RecordState;
use crate::command_transfer::image_copy_wait_tickets;
use crate::descriptor_arena::{DESCRIPTOR_TYPE_COUNT, descriptor_kind_slot};
use crate::error::VulkanError;
use crate::image_diagnostics::SkippedExport;
use crate::image_export_pipelines::ImageExportLayouts;
use crate::image_export_shaders::{
    EXPORT_SOURCE_BINDING, EXPORT_SOURCE_SET, FULLSCREEN_TRIANGLE_VERTICES,
};
use crate::image_format::{MutableViewPolicy, format_aspect_mask};
use crate::image_views::mip_extent_2d;
use crate::image_views_custom::{ResolvedImageViewKey, resolve_subresource_range};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ImageExportIncompatibility {
    SameImage,
    UnsupportedImageType,
    Multisampled,
    ExtentMismatch,
    SubresourceMismatch,
    UnsupportedFormat,
    SourceNotSampleable,
    TargetNotRenderable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageExportEndpoint {
    pub handle: ImageHandle,
    pub image_type: vk::ImageType,
    pub samples: vk::SampleCountFlags,
    pub vk_format: vk::Format,
    pub mutable_view_policy: MutableViewPolicy,
    pub usage: vk::ImageUsageFlags,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageExportPlan {
    pub src_format: vk::Format,
    pub dst_format: vk::Format,
    pub subresource: ImageSubresourceRange,
}

const fn normalized_red_format(format: vk::Format) -> Option<vk::Format> {
    match format {
        vk::Format::R16_UNORM | vk::Format::R16_UINT | vk::Format::R16_SINT => {
            Some(vk::Format::R16_UNORM)
        }
        vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT => {
            Some(vk::Format::R32_SFLOAT)
        }
        _ => None,
    }
}

const fn attachment_usage(aspect: vk::ImageAspectFlags) -> vk::ImageUsageFlags {
    if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
    } else {
        vk::ImageUsageFlags::COLOR_ATTACHMENT
    }
}

const fn attachment_layout(aspect: vk::ImageAspectFlags) -> vk::ImageLayout {
    if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    } else {
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    }
}

const fn sampled_layout(aspect: vk::ImageAspectFlags) -> vk::ImageLayout {
    if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    }
}

impl ImageExportEndpoint {
    fn value_format(
        &self,
        required: vk::FormatFeatureFlags,
        mut format_features: impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
    ) -> Option<vk::Format> {
        if format_aspect_mask(self.vk_format).contains(vk::ImageAspectFlags::DEPTH) {
            return Some(self.vk_format);
        }
        let normalized = normalized_red_format(self.vk_format)?;
        (normalized == self.vk_format
            || (self.mutable_view_policy.allows_format(normalized)
                && format_features(normalized).contains(required)))
        .then_some(normalized)
    }
}

pub(crate) fn plan_image_export(
    src: &ImageExportEndpoint,
    dst: &ImageExportEndpoint,
    subresource: ImageSubresourceRange,
    format_features: impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> Result<ImageExportPlan, ImageExportIncompatibility> {
    plan_export_between(
        src,
        dst,
        subresource,
        ExportPurpose::DepthAlias,
        format_features,
    )
}

fn plan_compare_mirror_export(
    src: &ImageExportEndpoint,
    dst: &ImageExportEndpoint,
    subresource: ImageSubresourceRange,
    format_features: impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> Result<ImageExportPlan, ImageExportIncompatibility> {
    plan_export_between(
        src,
        dst,
        subresource,
        ExportPurpose::CompareMirror,
        format_features,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportPurpose {
    DepthAlias,
    CompareMirror,
}

fn plan_export_between(
    src: &ImageExportEndpoint,
    dst: &ImageExportEndpoint,
    subresource: ImageSubresourceRange,
    purpose: ExportPurpose,
    mut format_features: impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> Result<ImageExportPlan, ImageExportIncompatibility> {
    if src.handle == dst.handle {
        return Err(ImageExportIncompatibility::SameImage);
    }
    if src.image_type != vk::ImageType::TYPE_2D || dst.image_type != vk::ImageType::TYPE_2D {
        return Err(ImageExportIncompatibility::UnsupportedImageType);
    }
    if src.samples != vk::SampleCountFlags::TYPE_1 || dst.samples != vk::SampleCountFlags::TYPE_1 {
        return Err(ImageExportIncompatibility::Multisampled);
    }
    if src.extent != dst.extent {
        return Err(ImageExportIncompatibility::ExtentMismatch);
    }
    let resolve = |endpoint: &ImageExportEndpoint| {
        resolve_subresource_range(
            endpoint.handle,
            endpoint.mip_levels,
            endpoint.array_layers,
            subresource,
        )
        .map_err(|_| ImageExportIncompatibility::SubresourceMismatch)
    };
    let resolved = resolve(src)?;
    if resolved != resolve(dst)? {
        return Err(ImageExportIncompatibility::SubresourceMismatch);
    }
    if is_stencil_export_pair(src.vk_format, dst.vk_format) {
        return plan_stencil_export(src, dst, resolved);
    }
    if purpose == ExportPurpose::CompareMirror {
        return plan_compare_export(src, dst, resolved, format_features);
    }
    let src_format = src
        .value_format(vk::FormatFeatureFlags::SAMPLED_IMAGE, &mut format_features)
        .ok_or(ImageExportIncompatibility::UnsupportedFormat)?;
    let dst_format = dst
        .value_format(
            vk::FormatFeatureFlags::COLOR_ATTACHMENT,
            &mut format_features,
        )
        .ok_or(ImageExportIncompatibility::UnsupportedFormat)?;
    if !src.usage.contains(vk::ImageUsageFlags::SAMPLED) {
        return Err(ImageExportIncompatibility::SourceNotSampleable);
    }
    if !dst
        .usage
        .contains(attachment_usage(format_aspect_mask(dst.vk_format)))
    {
        return Err(ImageExportIncompatibility::TargetNotRenderable);
    }
    Ok(ImageExportPlan {
        src_format,
        dst_format,
        subresource: resolved,
    })
}

fn single_subresource_key(
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    mip: u32,
    layer: u32,
    usage: vk::ImageUsageFlags,
) -> ResolvedImageViewKey {
    ResolvedImageViewKey::new(
        vk::ImageViewType::TYPE_2D,
        format,
        aspect,
        vk::ComponentMapping::default(),
        ImageSubresourceRange {
            base_mip: mip,
            mip_count: 1,
            base_layer: layer,
            layer_count: 1,
        },
        usage,
    )
}

fn bind_export_source(
    rec: &mut RecordState<'_>,
    layouts: ImageExportLayouts,
    view: vk::ImageView,
    layout: vk::ImageLayout,
) -> Result<(), VulkanError> {
    let mut type_counts = [0u32; DESCRIPTOR_TYPE_COUNT];
    type_counts[descriptor_kind_slot(DescriptorBindingKind::SampledTexture)] = 1;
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
        .image_view(view)
        .image_layout(layout);
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(EXPORT_SOURCE_BINDING)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .image_info(slice::from_ref(&image_info));
    // SAFETY: Unavoidable Vulkan FFI; `set` was just allocated from `layouts.set_layout` and is unused by the GPU, `view` is live for this submission, and `rec.cmd_buf` is recording.
    unsafe {
        rec.device
            .update_descriptor_sets(slice::from_ref(&write), &[]);
        rec.device.cmd_bind_descriptor_sets(
            rec.cmd_buf,
            vk::PipelineBindPoint::GRAPHICS,
            layouts.pipeline_layout,
            EXPORT_SOURCE_SET,
            &[set],
            &[],
        );
    }
    Ok(())
}

fn draw_export_target(
    rec: &RecordState<'_>,
    view: vk::ImageView,
    aspect: vk::ImageAspectFlags,
    extent: vk::Extent2D,
) {
    let overwritten = vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(attachment_layout(aspect))
        .load_op(vk::AttachmentLoadOp::DONT_CARE)
        .store_op(vk::AttachmentStoreOp::STORE);
    let preserved = overwritten.load_op(vk::AttachmentLoadOp::LOAD);
    let render_area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    };
    let mut rendering = vk::RenderingInfo::default()
        .render_area(render_area)
        .layer_count(1);
    if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        rendering = rendering.depth_attachment(&overwritten);
        if aspect.contains(vk::ImageAspectFlags::STENCIL) {
            rendering = rendering.stencil_attachment(&preserved);
        }
    } else {
        rendering = rendering.color_attachments(slice::from_ref(&overwritten));
    }
    let clip_extent = |texels: u32| f32::from(u16::try_from(texels).unwrap_or(u16::MAX));
    let viewport = vk::Viewport::default()
        .width(clip_extent(extent.width))
        .height(clip_extent(extent.height))
        .max_depth(1.0);
    // SAFETY: Unavoidable Vulkan FFI; `rec.cmd_buf` is recording outside any render pass with the export pipeline and its descriptor set bound, and `view` covers one mip and layer of `extent` in the layout named by `overwritten`.
    unsafe {
        rec.device.cmd_begin_rendering(rec.cmd_buf, &rendering);
        rec.device.cmd_set_viewport(rec.cmd_buf, 0, &[viewport]);
        rec.device.cmd_set_scissor(rec.cmd_buf, 0, &[render_area]);
        rec.device
            .cmd_draw(rec.cmd_buf, FULLSCREEN_TRIANGLE_VERTICES, 1, 0, 0);
        rec.device.cmd_end_rendering(rec.cmd_buf);
    }
}

fn plan_recorded_export(
    rec: &mut RecordState<'_>,
    op: ExportImageOp,
) -> Result<Option<(ImageExportPlan, bool)>, VulkanError> {
    let (src, src_pixel_format, is_compare_mirror) = {
        let img = rec.images.get(op.src)?;
        (
            img.export_endpoint(op.src),
            img.pixel_format,
            img.compare_mirror_handle() == Some(op.dst),
        )
    };
    let (dst, dst_pixel_format) = {
        let img = rec.images.get(op.dst)?;
        (img.export_endpoint(op.dst), img.pixel_format)
    };
    let alloc_ctx = rec.alloc_ctx;
    let features = |format| rec.images.optimal_features(alloc_ctx, format);
    let planned = if is_compare_mirror {
        plan_compare_mirror_export(&src, &dst, op.subresource, features)
    } else {
        plan_image_export(&src, &dst, op.subresource, features)
    };
    match planned {
        Ok(plan) => Ok(Some((plan, is_compare_mirror))),
        Err(reason) => {
            rec.images
                .diagnostics
                .log_skipped_export_once(SkippedExport {
                    src_format: src_pixel_format,
                    dst_format: dst_pixel_format,
                    reason,
                });
            Ok(None)
        }
    }
}

pub fn record_export_image(
    rec: &mut RecordState<'_>,
    op: ExportImageOp,
) -> Result<(), VulkanError> {
    rec.close_render_pass();
    let Some((plan, is_compare_mirror)) = plan_recorded_export(rec, op)? else {
        return Ok(());
    };
    if is_compare_mirror {
        return record_compare_mirror_export(rec, op, plan);
    }
    if is_stencil_export_pair(plan.src_format, plan.dst_format) {
        return record_stencil_export(rec, op, plan);
    }
    let src_aspect = format_aspect_mask(plan.src_format);
    let dst_aspect = format_aspect_mask(plan.dst_format);
    let src_view_aspect = if src_aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageAspectFlags::DEPTH
    } else {
        src_aspect
    };
    let base_extent = rec.images.get(op.dst)?.extent;
    for handle in [op.src, op.dst] {
        let tickets = image_copy_wait_tickets(rec.images.get(handle)?, rec.resource_heaps);
        rec.note_tickets(tickets)?;
        rec.touched_images.push(handle);
    }
    rec.transition_image(op.src, sampled_layout(src_aspect))?;
    rec.transition_image(op.dst, attachment_layout(dst_aspect))?;

    let (layouts, pipeline) = rec
        .image_exports
        .get_or_create(rec.device, plan.dst_format)?;
    // SAFETY: Unavoidable Vulkan FFI; `rec.cmd_buf` is recording and `pipeline` stays alive until device teardown.
    unsafe {
        rec.device
            .cmd_bind_pipeline(rec.cmd_buf, vk::PipelineBindPoint::GRAPHICS, pipeline);
    }
    rec.bound_graphics_pipeline = None;
    let range = plan.subresource;
    for mip in range.base_mip..range.base_mip + range.mip_count {
        let extent = mip_extent_2d(base_extent, mip);
        for layer in range.base_layer..range.base_layer + range.layer_count {
            let src_view = rec.images.get_mut(op.src)?.get_or_create_resolved_view(
                rec.device,
                op.src,
                single_subresource_key(
                    plan.src_format,
                    src_view_aspect,
                    mip,
                    layer,
                    vk::ImageUsageFlags::SAMPLED,
                ),
            )?;
            let dst_view = rec.images.get_mut(op.dst)?.get_or_create_resolved_view(
                rec.device,
                op.dst,
                single_subresource_key(
                    plan.dst_format,
                    dst_aspect,
                    mip,
                    layer,
                    attachment_usage(dst_aspect),
                ),
            )?;
            bind_export_source(rec, layouts, src_view, sampled_layout(src_aspect))?;
            draw_export_target(rec, dst_view, dst_aspect, extent);
        }
    }
    record_memory_barrier(
        rec.device,
        rec.cmd_buf,
        rec.use_sync2,
        rec.transfer_only,
        MemoryBarrierOp {
            src_stage: BarrierStage::Graphics,
            dst_stage: BarrierStage::All,
        },
    );
    Ok(())
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "image_export_tests.rs"]
mod tests;
