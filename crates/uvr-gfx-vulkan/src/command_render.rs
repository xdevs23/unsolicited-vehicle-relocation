// SPDX-License-Identifier: MIT

use std::borrow::Cow;

use ash::vk;
use uvr_gfx_core::{
    BindDescriptorsOp, ImageHandle, PushConstantsOp, RecordedGpuOp, RenderingAttachment,
    RenderingPassOp, RenderingPassSubresourceOp, VertexBufferBind,
};

use crate::command_descriptors::{
    ResolvedDescriptorBinding, accumulate_descriptor_image_layouts,
    resolve_descriptor_bindings_for_images,
};
use crate::command_record::RecordState;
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

pub fn record_begin_rendering(
    rec: &mut RecordState<'_>,
    pass: &RenderingPassOp,
    upcoming: &[RecordedGpuOp],
) -> Result<(), VulkanError> {
    let sub_pass = pass.to_subresource_pass();
    record_begin_rendering_subresource(rec, &sub_pass, upcoming)
}

fn prepare_color_attachments<'a>(
    rec: &mut RecordState<'_>,
    color_attachments: &[RenderingAttachment],
    pass_descriptors: &[(ImageHandle, vk::ImageLayout)],
    attachments: &mut Vec<ImageHandle>,
    fallback_extent: &mut Option<vk::Extent2D>,
    pass_layer_count: &mut Option<u32>,
) -> Result<Vec<vk::RenderingAttachmentInfo<'a>>, VulkanError> {
    let mut color_infos = Vec::with_capacity(color_attachments.len());
    for att in color_attachments {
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
        if fallback_extent.is_none() {
            *fallback_extent = Some(mip_extent_2d(img_extent, att.subresource.base_mip));
        }
        *pass_layer_count = Some(pass_layer_count.map_or(layer_count, |cur| cur.min(layer_count)));
        rec.note_tickets(tickets)?;
        rec.touched_images.push(att.image);
        attachments.push(att.image);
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

pub fn record_begin_rendering_subresource(
    rec: &mut RecordState<'_>,
    pass: &RenderingPassSubresourceOp,
    upcoming: &[RecordedGpuOp],
) -> Result<(), VulkanError> {
    rec.close_render_pass();

    let pass_descriptors = resolve_pass_descriptor_transitions(rec, &[], upcoming);
    let mut attachments = Vec::with_capacity(
        pass.color_attachments.len() + usize::from(pass.depth_stencil.is_some()),
    );
    let mut fallback_extent: Option<vk::Extent2D> = None;
    let mut pass_layer_count: Option<u32> = None;
    let color_infos = prepare_color_attachments(
        rec,
        &pass.color_attachments,
        &pass_descriptors,
        &mut attachments,
        &mut fallback_extent,
        &mut pass_layer_count,
    )?;

    let mut depth_info: Option<vk::RenderingAttachmentInfo<'_>> = None;
    let mut stencil_info: Option<vk::RenderingAttachmentInfo<'_>> = None;
    if let Some(ds) = pass.depth_stencil {
        let (view, layer_count, img_extent, aspect, tickets) = {
            let img = rec.images.get_mut(ds.image)?;
            let (view, layer_count) = img.get_or_create_depth_attachment_view(
                rec.device,
                ds.image,
                ds.format,
                ds.subresource,
            )?;
            (view, layer_count, img.extent, img.aspect, img.tickets)
        };
        if fallback_extent.is_none() {
            fallback_extent = Some(mip_extent_2d(img_extent, ds.subresource.base_mip));
        }
        pass_layer_count = Some(pass_layer_count.map_or(layer_count, |cur| cur.min(layer_count)));
        rec.note_tickets(tickets)?;
        rec.touched_images.push(ds.image);
        attachments.push(ds.image);
        let ds_layout = if pass_descriptors.iter().any(|&(img, _)| img == ds.image) {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        };
        rec.transition_image(ds.image, ds_layout)?;
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(ds_layout)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            depth_info = Some(attachment);
        }
        if aspect.contains(vk::ImageAspectFlags::STENCIL) {
            stencil_info = Some(attachment);
        }
    }

    for (image, layout) in pass_descriptors {
        if !attachments.contains(&image) {
            rec.transition_image(image, layout)?;
        }
    }

    let default_extent = fallback_extent.unwrap_or(vk::Extent2D {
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
    let mut rendering = vk::RenderingInfo::default()
        .render_area(render_area)
        .layer_count(pass_layer_count.unwrap_or(1).max(1))
        .color_attachments(&color_infos);
    if let Some(ref depth) = depth_info {
        rendering = rendering.depth_attachment(depth);
    }
    if let Some(ref stencil) = stencil_info {
        rendering = rendering.stencil_attachment(stencil);
    }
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
mod tests {
    use std::num::NonZeroU64;

    use ash::vk;
    use uvr_gfx_core::{
        BarrierStage, BindDescriptorsOp, DescriptorBindingKind, DescriptorBindingShape,
        DescriptorBindingSpec, DescriptorBindingWrite, DescriptorResourceRef, DrawOp,
        ImageComponentType, ImageHandle, ImageViewKind, MemoryBarrierOp, PipelineHandle,
        PipelineStageMask, RecordedGpuOp,
    };

    use crate::command_descriptors::resolve_descriptor_bindings;
    use crate::command_render::collect_pass_descriptor_transitions;

    fn img(id: u64) -> ImageHandle {
        let Some(nz) = NonZeroU64::new(id) else {
            panic!("test image id must be non-zero");
        };
        ImageHandle::new(nz)
    }

    fn pipe(id: u64) -> PipelineHandle {
        let Some(nz) = NonZeroU64::new(id) else {
            panic!("test pipeline id must be non-zero");
        };
        PipelineHandle::new(nz)
    }

    fn tex_spec(set: u32, binding: u32, kind: DescriptorBindingKind) -> DescriptorBindingSpec {
        DescriptorBindingSpec {
            set,
            binding,
            kind,
            count: 1,
            stages: PipelineStageMask::FRAGMENT,
            shape: DescriptorBindingShape::Fixed,
            image_component_type: Some(ImageComponentType::Float),
            image_view_kind: Some(ImageViewKind::Dim2D),
        }
    }

    fn img_write(set: u32, binding: u32, image: ImageHandle) -> DescriptorBindingWrite {
        DescriptorBindingWrite {
            set,
            binding,
            resource: DescriptorResourceRef::Image { image, view: None },
        }
    }

    #[test]
    fn collects_pretransitions_across_batched_draws_skipping_attachments_and_honoring_general() {
        let att_color = img(1);
        let att_depth = img(2);
        let tex_a = img(10);
        let tex_b = img(11);
        let tex_c = img(12);
        let tex_after = img(13);
        let p_storage = pipe(1);
        let p_sampled = pipe(2);

        let storage_bindings = [
            tex_spec(3, 0, DescriptorBindingKind::StorageTexture),
            tex_spec(1, 0, DescriptorBindingKind::SampledTexture),
        ];
        let sampled_bindings = [
            tex_spec(1, 0, DescriptorBindingKind::SampledTexture),
            tex_spec(1, 1, DescriptorBindingKind::SampledTexture),
            tex_spec(1, 2, DescriptorBindingKind::SampledTexture),
        ];

        let upcoming = [
            RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
                pipeline: p_storage,
                is_compute: false,
                writes: vec![img_write(3, 0, tex_b), img_write(1, 0, tex_a)],
                sampler_heap: None,
            }),
            RecordedGpuOp::Draw(DrawOp {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }),
            RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
                pipeline: p_sampled,
                is_compute: false,
                writes: vec![
                    img_write(1, 0, tex_b),
                    img_write(1, 1, tex_c),
                    img_write(1, 2, att_color),
                ],
                sampler_heap: None,
            }),
            RecordedGpuOp::Draw(DrawOp {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }),
            RecordedGpuOp::EndRendering,
            RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
                pipeline: p_sampled,
                is_compute: false,
                writes: vec![img_write(1, 0, tex_after)],
                sampler_heap: None,
            }),
        ];

        let transitions =
            collect_pass_descriptor_transitions(&[att_color, att_depth], &upcoming, |bind| {
                let bindings = if bind.pipeline == p_storage {
                    storage_bindings.as_slice()
                } else if bind.pipeline == p_sampled {
                    sampled_bindings.as_slice()
                } else {
                    return None;
                };
                Some(resolve_descriptor_bindings(
                    bindings,
                    &bind.writes,
                    |_, _, _, _, _| true,
                ))
            });

        assert_eq!(
            transitions,
            vec![
                (tex_a, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                (tex_b, vk::ImageLayout::GENERAL),
                (tex_c, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            ]
        );
    }

    #[test]
    fn stops_pretransitions_at_memory_barrier() {
        let att_color = img(1);
        let tex_a = img(10);
        let tex_after = img(13);
        let p_sampled = pipe(2);
        let sampled_bindings = [tex_spec(1, 0, DescriptorBindingKind::SampledTexture)];
        let barrier_stopped = [
            RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
                pipeline: p_sampled,
                is_compute: false,
                writes: vec![img_write(1, 0, tex_a)],
                sampler_heap: None,
            }),
            RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
                src_stage: BarrierStage::Graphics,
                dst_stage: BarrierStage::Graphics,
            }),
            RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
                pipeline: p_sampled,
                is_compute: false,
                writes: vec![img_write(1, 0, tex_after)],
                sampler_heap: None,
            }),
        ];
        let stopped_transitions =
            collect_pass_descriptor_transitions(&[att_color], &barrier_stopped, |bind| {
                (bind.pipeline == p_sampled).then(|| {
                    resolve_descriptor_bindings(&sampled_bindings, &bind.writes, |_, _, _, _, _| {
                        true
                    })
                })
            });
        assert_eq!(
            stopped_transitions,
            vec![(tex_a, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]
        );
    }
}
