// SPDX-License-Identifier: MIT

use std::borrow::Cow;

use ash::vk;
use uvr_gfx_core::{
    BindDescriptorsOp, ImageHandle, PipelineHandle, PushConstantsOp, RecordedGpuOp,
    RenderingAttachment, RenderingPassOp, RenderingPassSubresourceOp, VertexBufferBind,
};

use crate::command_descriptors::{
    ResolvedDescriptorBinding, accumulate_descriptor_image_layouts,
    resolve_descriptor_bindings_for_images,
};
use crate::command_record::RecordState;
use crate::command_resource_heap::{
    collect_pass_resource_heaps, flush_resource_heap_image_layouts,
};
use crate::error::VulkanError;
use crate::image_views::mip_extent_2d;
use crate::pipeline_layout::push_constant_stage_flags;

pub(crate) fn collect_pass_descriptor_transitions(
    attachments: &[ImageHandle],
    upcoming: &[RecordedGpuOp],
    mut resolve_bind: impl FnMut(&BindDescriptorsOp) -> Option<Vec<ResolvedDescriptorBinding>>,
) -> Vec<(ImageHandle, vk::ImageLayout)> {
    let mut desired = Vec::new();
    for op in upcoming {
        match op {
            RecordedGpuOp::EndRendering
            | RecordedGpuOp::BeginRendering(_)
            | RecordedGpuOp::BeginRenderingSubresource(_)
            | RecordedGpuOp::CopyBuffer(_)
            | RecordedGpuOp::FillBuffer(_)
            | RecordedGpuOp::CopyBufferToImage(_)
            | RecordedGpuOp::CopyImageToBuffer(_)
            | RecordedGpuOp::CopyImage(_)
            | RecordedGpuOp::ResolveImage(_)
            | RecordedGpuOp::ExportImage(_)
            | RecordedGpuOp::ClearColorImage(_)
            | RecordedGpuOp::ClearColorSubresource(_)
            | RecordedGpuOp::ClearDepthStencilImage(_)
            | RecordedGpuOp::ClearDepthStencilSubresource(_)
            | RecordedGpuOp::BindComputePipeline(_)
            | RecordedGpuOp::Dispatch(_)
            | RecordedGpuOp::DispatchIndirect(_)
            | RecordedGpuOp::MemoryBarrier(_) => break,
            RecordedGpuOp::BindDescriptors(bind) if bind.is_compute => break,
            RecordedGpuOp::BindDescriptors(bind) => {
                let Some(resolved) = resolve_bind(bind) else {
                    continue;
                };
                accumulate_descriptor_image_layouts(&resolved, attachments, &mut desired);
            }
            _ => {}
        }
    }
    desired
}

fn resolve_pass_descriptor_transitions(
    rec: &RecordState<'_>,
    attachments: &[ImageHandle],
    upcoming: &[RecordedGpuOp],
) -> Vec<(ImageHandle, vk::ImageLayout)> {
    collect_pass_descriptor_transitions(attachments, upcoming, |bind| {
        rec.pipelines
            .lookup_pipeline_bundle(bind.pipeline)
            .ok()
            .map(|bundle| {
                resolve_descriptor_bindings_for_images(&bundle.bindings, &bind.writes, rec.images)
            })
    })
}

pub(crate) fn pass_writes_depth_stencil(
    initial_pipeline: Option<PipelineHandle>,
    upcoming: &[RecordedGpuOp],
    mut pipeline_writes_ds: impl FnMut(PipelineHandle) -> Option<bool>,
) -> bool {
    let mut current_pipe = initial_pipeline;
    let mut any_draw = false;
    for op in upcoming {
        match op {
            RecordedGpuOp::EndRendering
            | RecordedGpuOp::BeginRendering(_)
            | RecordedGpuOp::BeginRenderingSubresource(_)
            | RecordedGpuOp::CopyBuffer(_)
            | RecordedGpuOp::FillBuffer(_)
            | RecordedGpuOp::CopyBufferToImage(_)
            | RecordedGpuOp::CopyImageToBuffer(_)
            | RecordedGpuOp::CopyImage(_)
            | RecordedGpuOp::ResolveImage(_)
            | RecordedGpuOp::ExportImage(_)
            | RecordedGpuOp::ClearColorImage(_)
            | RecordedGpuOp::ClearColorSubresource(_)
            | RecordedGpuOp::ClearDepthStencilImage(_)
            | RecordedGpuOp::ClearDepthStencilSubresource(_)
            | RecordedGpuOp::BindComputePipeline(_)
            | RecordedGpuOp::Dispatch(_)
            | RecordedGpuOp::DispatchIndirect(_)
            | RecordedGpuOp::MemoryBarrier(_) => break,
            RecordedGpuOp::BindDescriptors(bind) if bind.is_compute => break,
            RecordedGpuOp::BindGraphicsPipeline(pipe) => {
                current_pipe = Some(*pipe);
            }
            RecordedGpuOp::Draw(_)
            | RecordedGpuOp::DrawIndexed(_)
            | RecordedGpuOp::DrawIndirect(_)
            | RecordedGpuOp::DrawIndexedIndirect(_)
            | RecordedGpuOp::DrawMeshTasks(_)
            | RecordedGpuOp::DrawMeshTasksIndirect(_) => {
                any_draw = true;
                if current_pipe
                    .and_then(&mut pipeline_writes_ds)
                    .unwrap_or(true)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    !any_draw
}

#[must_use]
pub(crate) const fn choose_depth_attachment_layout(
    in_fixed_descriptors: bool,
    has_pass_resource_heap: bool,
    resource_heap_sampled_refs: u32,
    resource_heap_storage_refs: u32,
    pass_writes_depth_stencil: bool,
) -> vk::ImageLayout {
    if in_fixed_descriptors || (has_pass_resource_heap && resource_heap_storage_refs > 0) {
        vk::ImageLayout::GENERAL
    } else if has_pass_resource_heap && resource_heap_sampled_refs > 0 && !pass_writes_depth_stencil
    {
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    }
}

pub fn record_begin_rendering(
    rec: &mut RecordState<'_>,
    pass: &RenderingPassOp,
    upcoming: &[RecordedGpuOp],
) -> Result<(), VulkanError> {
    let sub_pass = pass.to_subresource_pass();
    record_begin_rendering_subresource(rec, &sub_pass, upcoming)
}

struct PassAttachmentAccum {
    attachments: Vec<ImageHandle>,
    fallback_extent: Option<vk::Extent2D>,
    layer_count: Option<u32>,
}

fn null_color_attachment_info<'a>() -> vk::RenderingAttachmentInfo<'a> {
    vk::RenderingAttachmentInfo::default().image_view(vk::ImageView::null())
}

fn build_rendering_info<'a>(
    render_area: vk::Rect2D,
    layer_count: u32,
    color_infos: &'a [vk::RenderingAttachmentInfo<'a>],
    depth_info: Option<&'a vk::RenderingAttachmentInfo<'a>>,
    stencil_info: Option<&'a vk::RenderingAttachmentInfo<'a>>,
) -> vk::RenderingInfo<'a> {
    let mut rendering = vk::RenderingInfo::default()
        .render_area(render_area)
        .layer_count(layer_count.max(1));
    if !color_infos.is_empty() {
        rendering = rendering.color_attachments(color_infos);
    }
    if let Some(depth) = depth_info {
        rendering = rendering.depth_attachment(depth);
    }
    if let Some(stencil) = stencil_info {
        rendering = rendering.stencil_attachment(stencil);
    }
    rendering
}

fn prepare_color_attachments<'a>(
    rec: &mut RecordState<'_>,
    color_attachments: &[Option<RenderingAttachment>],
    pass_descriptors: &[(ImageHandle, vk::ImageLayout)],
    accum: &mut PassAttachmentAccum,
) -> Result<Vec<vk::RenderingAttachmentInfo<'a>>, VulkanError> {
    let mut color_infos = Vec::with_capacity(color_attachments.len());
    for att in color_attachments {
        let Some(att) = att else {
            color_infos.push(null_color_attachment_info());
            continue;
        };
        let (view, layer_count, img_extent, tickets) = {
            let img = rec.images.get_mut(att.image)?;
            let (view, _, layer_count) = img.get_or_create_color_attachment_view(
                rec.device,
                att.image,
                att.format,
                att.subresource,
            )?;
            (view, layer_count, img.extent, img.tickets)
        };
        if accum.fallback_extent.is_none() {
            accum.fallback_extent = Some(mip_extent_2d(img_extent, att.subresource.base_mip));
        }
        accum.layer_count = Some(
            accum
                .layer_count
                .map_or(layer_count, |cur| cur.min(layer_count)),
        );
        rec.note_tickets(tickets)?;
        rec.touched_images.push(att.image);
        accum.attachments.push(att.image);
        let att_layout = if pass_descriptors.iter().any(|&(img, _)| img == att.image) {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        };
        rec.transition_image(att.image, att_layout)?;
        color_infos.push(
            vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(att_layout)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE),
        );
    }
    Ok(color_infos)
}

type DepthStencilInfos<'a> = (
    Option<vk::RenderingAttachmentInfo<'a>>,
    Option<vk::RenderingAttachmentInfo<'a>>,
);

fn prepare_depth_stencil_attachment<'a>(
    rec: &mut RecordState<'_>,
    ds: RenderingAttachment,
    pass_descriptors: &[(ImageHandle, vk::ImageLayout)],
    has_pass_resource_heap: bool,
    upcoming: &[RecordedGpuOp],
    accum: &mut PassAttachmentAccum,
) -> Result<DepthStencilInfos<'a>, VulkanError> {
    let (view, layer_count, img_extent, aspect, tickets, sampled_refs, storage_refs) = {
        let img = rec.images.get_mut(ds.image)?;
        let (view, layer_count) = img.get_or_create_depth_attachment_view(
            rec.device,
            ds.image,
            ds.format,
            ds.subresource,
        )?;
        (
            view,
            layer_count,
            img.extent,
            img.aspect,
            img.tickets,
            img.resource_heap_sampled_refs,
            img.resource_heap_storage_refs,
        )
    };
    if accum.fallback_extent.is_none() {
        accum.fallback_extent = Some(mip_extent_2d(img_extent, ds.subresource.base_mip));
    }
    accum.layer_count = Some(
        accum
            .layer_count
            .map_or(layer_count, |cur| cur.min(layer_count)),
    );
    rec.note_tickets(tickets)?;
    rec.touched_images.push(ds.image);
    accum.attachments.push(ds.image);
    let writes_ds = pass_writes_depth_stencil(rec.bound_graphics_pipeline, upcoming, |handle| {
        rec.pipelines
            .lookup_pipeline_bundle(handle)
            .ok()
            .map(|bundle| bundle.writes_depth_stencil)
    });
    let ds_layout = choose_depth_attachment_layout(
        pass_descriptors.iter().any(|&(img, _)| img == ds.image),
        has_pass_resource_heap,
        sampled_refs,
        storage_refs,
        writes_ds,
    );
    rec.transition_image(ds.image, ds_layout)?;
    let attachment = vk::RenderingAttachmentInfo::default()
        .image_view(view)
        .image_layout(ds_layout)
        .load_op(vk::AttachmentLoadOp::LOAD)
        .store_op(vk::AttachmentStoreOp::STORE);
    let depth_info = aspect
        .contains(vk::ImageAspectFlags::DEPTH)
        .then_some(attachment);
    let stencil_info = aspect
        .contains(vk::ImageAspectFlags::STENCIL)
        .then_some(attachment);
    Ok((depth_info, stencil_info))
}

pub fn record_begin_rendering_subresource(
    rec: &mut RecordState<'_>,
    pass: &RenderingPassSubresourceOp,
    upcoming: &[RecordedGpuOp],
) -> Result<(), VulkanError> {
    rec.close_render_pass();

    let pass_descriptors = resolve_pass_descriptor_transitions(rec, &[], upcoming);
    let pass_resource_heaps = collect_pass_resource_heaps(upcoming);
    let mut accum = PassAttachmentAccum {
        attachments: Vec::with_capacity(
            pass.color_attachments.len() + usize::from(pass.depth_stencil.is_some()),
        ),
        fallback_extent: None,
        layer_count: None,
    };
    let color_infos =
        prepare_color_attachments(rec, &pass.color_attachments, &pass_descriptors, &mut accum)?;

    let (depth_info, stencil_info) = if let Some(ds) = pass.depth_stencil {
        prepare_depth_stencil_attachment(
            rec,
            ds,
            &pass_descriptors,
            !pass_resource_heaps.is_empty(),
            upcoming,
            &mut accum,
        )?
    } else {
        (None, None)
    };

    for (image, layout) in pass_descriptors {
        if !accum.attachments.contains(&image) {
            rec.transition_image(image, layout)?;
        }
    }
    for heap_handle in pass_resource_heaps {
        flush_resource_heap_image_layouts(rec, heap_handle, &accum.attachments)?;
    }

    let default_extent = accum.fallback_extent.unwrap_or(vk::Extent2D {
        width: 1,
        height: 1,
    });
    let extent = vk::Extent2D {
        width: if pass.width > 0 {
            pass.width
        } else {
            default_extent.width
        },
        height: if pass.height > 0 {
            pass.height
        } else {
            default_extent.height
        },
    };
    let render_area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent,
    };
    let rendering = build_rendering_info(
        render_area,
        accum.layer_count.unwrap_or(1),
        &color_infos,
        depth_info.as_ref(),
        stencil_info.as_ref(),
    );
    // SAFETY: `rec.cmd_buf` is recording outside any render pass and all attachment views and infos outlive this call.
    unsafe { rec.device.cmd_begin_rendering(rec.cmd_buf, &rendering) };
    rec.in_render_pass = true;
    Ok(())
}

pub fn record_bind_vertex_buffers(
    rec: &mut RecordState<'_>,
    first_binding: u32,
    binds: &[VertexBufferBind],
) -> Result<(), VulkanError> {
    if binds.is_empty() {
        return Ok(());
    }
    let mut vk_bufs = Vec::with_capacity(binds.len());
    let mut offsets = Vec::with_capacity(binds.len());
    for bind in binds {
        let record = rec.buffers.get(bind.buffer)?;
        let vk_buf = record.buffer;
        let tickets = record.tickets;
        rec.note_tickets(tickets)?;
        rec.touched_buffers.push(bind.buffer);
        vk_bufs.push(vk_buf);
        offsets.push(bind.offset);
    }
    // SAFETY: `rec.cmd_buf` is recording and `vk_bufs`/`offsets` have identical non-zero length.
    unsafe {
        rec.device
            .cmd_bind_vertex_buffers(rec.cmd_buf, first_binding, &vk_bufs, &offsets);
    }
    Ok(())
}

pub(crate) fn prepare_push_constant_payload(
    push_constant_bytes: u32,
    offset: u32,
    data: &[u8],
) -> Option<Cow<'_, [u8]>> {
    if push_constant_bytes == 0 || offset >= push_constant_bytes || !offset.is_multiple_of(4) {
        return None;
    }
    let avail = usize::try_from(push_constant_bytes - offset).ok()? & !3usize;
    if avail == 0 {
        return None;
    }
    if data.len() >= avail {
        return Some(Cow::Borrowed(&data[..avail]));
    }
    let copy_len = data.len() & !3usize;
    let mut padded = vec![0u8; avail];
    padded[..copy_len].copy_from_slice(&data[..copy_len]);
    Some(Cow::Owned(padded))
}

pub fn record_push_constants(
    rec: &mut RecordState<'_>,
    push: &PushConstantsOp,
) -> Result<(), VulkanError> {
    let bundle = rec.pipelines.lookup_pipeline_bundle(push.pipeline)?;
    let Some(payload) =
        prepare_push_constant_payload(bundle.push_constant_bytes, push.offset, &push.data)
    else {
        return Ok(());
    };
    rec.touched_pipelines.push(push.pipeline);
    let stage_flags = push_constant_stage_flags(rec.capabilities.features);
    // SAFETY: `rec.cmd_buf` is recording, `bundle.layout` is live, and `[offset, offset+payload.len())` is 4-byte aligned within declared range.
    unsafe {
        rec.device.cmd_push_constants(
            rec.cmd_buf,
            bundle.layout,
            stage_flags,
            push.offset,
            &payload,
        );
    }
    Ok(())
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "command_render_tests.rs"]
mod tests;
