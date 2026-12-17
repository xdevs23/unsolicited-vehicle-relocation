// SPDX-License-Identifier: MIT

use std::slice;

use ash::vk;
use uvr_gfx_core::{
    BindDescriptorsOp, DescriptorBindingKind, DescriptorResourceRef, GfxOperation, ImageHandle,
    PushConstantsOp, RecordedGpuOp, RenderingAttachment, RenderingPassOp,
    RenderingPassSubresourceOp, VertexBufferBind,
};

use crate::command_descriptors::{
    ResolvedDescriptorBinding, resolve_descriptor_bindings, transition_resolved_descriptor_images,
};
use crate::command_record::RecordState;
use crate::error::VulkanError;
use crate::image_views::mip_extent_2d;
use crate::pipeline_formats::map_descriptor_type;

const DESCRIPTOR_POOL_TYPES: [vk::DescriptorType; 5] = [
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::SAMPLER,
];

const fn descriptor_kind_slot(kind: DescriptorBindingKind) -> usize {
    match kind {
        DescriptorBindingKind::UniformBuffer => 0,
        DescriptorBindingKind::StorageBuffer => 1,
        DescriptorBindingKind::SampledTexture => 2,
        DescriptorBindingKind::StorageTexture => 3,
        DescriptorBindingKind::Sampler => 4,
    }
}

fn pretransition_pass_descriptors(
    rec: &mut RecordState<'_>,
    attachments: &[ImageHandle],
    upcoming: &[RecordedGpuOp],
) -> Result<(), VulkanError> {
    for op in upcoming {
        match op {
            RecordedGpuOp::EndRendering
            | RecordedGpuOp::BeginRendering(_)
            | RecordedGpuOp::BeginRenderingSubresource(_)
            | RecordedGpuOp::CopyBuffer(_)
            | RecordedGpuOp::CopyBufferToImage(_)
            | RecordedGpuOp::CopyImageToBuffer(_)
            | RecordedGpuOp::CopyImage(_)
            | RecordedGpuOp::ClearColorImage(_)
            | RecordedGpuOp::ClearColorSubresource(_)
            | RecordedGpuOp::ClearDepthStencilImage(_)
            | RecordedGpuOp::ClearDepthStencilSubresource(_)
            | RecordedGpuOp::Dispatch(_)
            | RecordedGpuOp::MemoryBarrier(_) => break,
            RecordedGpuOp::BindDescriptors(bind) => {
                let Ok(bundle) = rec.pipelines.lookup_pipeline_bundle(bind.pipeline) else {
                    continue;
                };
                let resolved = resolve_descriptor_bindings(&bundle.bindings, &bind.writes);
                transition_resolved_descriptor_images(rec, &resolved, attachments)?;
            }
            _ => {}
        }
    }
    Ok(())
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
    attachments: &mut Vec<ImageHandle>,
    fallback_extent: &mut Option<vk::Extent2D>,
    pass_layer_count: &mut Option<u32>,
) -> Result<Vec<vk::RenderingAttachmentInfo<'a>>, VulkanError> {
    let mut color_infos = Vec::with_capacity(color_attachments.len());
    for att in color_attachments {
        let (view, layer_count, img_extent, ticket) = {
            let img = rec.images.get_mut(att.image)?;
            let (view, _, layer_count) = img.get_or_create_color_attachment_view(
                rec.device,
                att.image,
                att.format,
                att.subresource,
            )?;
            (view, layer_count, img.extent, img.last_ticket)
        };
        if fallback_extent.is_none() {
            *fallback_extent = Some(mip_extent_2d(img_extent, att.subresource.base_mip));
        }
        *pass_layer_count = Some(pass_layer_count.map_or(layer_count, |cur| cur.min(layer_count)));
        rec.note_ticket(ticket)?;
        rec.touched_images.push(att.image);
        attachments.push(att.image);
        rec.transition_image(att.image, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
        color_infos.push(
            vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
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

    let mut attachments = Vec::with_capacity(
        pass.color_attachments.len() + usize::from(pass.depth_stencil.is_some()),
    );
    let mut fallback_extent: Option<vk::Extent2D> = None;
    let mut pass_layer_count: Option<u32> = None;
    let color_infos = prepare_color_attachments(
        rec,
        &pass.color_attachments,
        &mut attachments,
        &mut fallback_extent,
        &mut pass_layer_count,
    )?;

    let mut depth_info: Option<vk::RenderingAttachmentInfo<'_>> = None;
    let mut stencil_info: Option<vk::RenderingAttachmentInfo<'_>> = None;
    if let Some(ds) = pass.depth_stencil {
        let (view, layer_count, img_extent, aspect, ticket) = {
            let img = rec.images.get_mut(ds.image)?;
            let (view, layer_count) = img.get_or_create_depth_attachment_view(
                rec.device,
                ds.image,
                ds.format,
                ds.subresource,
            )?;
            (view, layer_count, img.extent, img.aspect, img.last_ticket)
        };
        if fallback_extent.is_none() {
            fallback_extent = Some(mip_extent_2d(img_extent, ds.subresource.base_mip));
        }
        pass_layer_count = Some(pass_layer_count.map_or(layer_count, |cur| cur.min(layer_count)));
        rec.note_ticket(ticket)?;
        rec.touched_images.push(ds.image);
        attachments.push(ds.image);
        rec.transition_image(ds.image, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)?;
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            depth_info = Some(attachment);
        }
        if aspect.contains(vk::ImageAspectFlags::STENCIL) {
            stencil_info = Some(attachment);
        }
    }

    pretransition_pass_descriptors(rec, &attachments, upcoming)?;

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
        let ticket = record.last_ticket;
        rec.note_ticket(ticket)?;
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

pub fn record_push_constants(
    rec: &mut RecordState<'_>,
    push: &PushConstantsOp,
) -> Result<(), VulkanError> {
    let bundle = rec.pipelines.lookup_pipeline_bundle(push.pipeline)?;
    if push.data.is_empty()
        || bundle.push_constant_bytes == 0
        || push.offset >= bundle.push_constant_bytes
        || !push.offset.is_multiple_of(4)
    {
        return Ok(());
    }
    let avail = usize::try_from(bundle.push_constant_bytes - push.offset).unwrap_or(0);
    let len = (push.data.len().min(avail)) & !3usize;
    if len == 0 {
        return Ok(());
    }
    rec.touched_pipelines.push(push.pipeline);
    // SAFETY: `rec.cmd_buf` is recording, `bundle.layout` is live, and `[offset, offset+len)` is 4-byte aligned within declared range.
    unsafe {
        rec.device.cmd_push_constants(
            rec.cmd_buf,
            bundle.layout,
            vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE,
            push.offset,
            &push.data[..len],
        );
    }
    Ok(())
}

enum DescriptorPayload {
    Buffer(vk::DescriptorBufferInfo),
    Image(vk::DescriptorImageInfo),
}

fn collect_descriptor_payloads(
    rec: &mut RecordState<'_>,
    resolved: &[ResolvedDescriptorBinding],
    set_count: usize,
) -> Result<Vec<(usize, u32, vk::DescriptorType, DescriptorPayload)>, VulkanError> {
    let mut payloads = Vec::with_capacity(resolved.len());
    for entry in resolved {
        let Ok(set_idx) = usize::try_from(entry.set) else {
            continue;
        };
        if set_idx >= set_count {
            continue;
        }
        match (entry.resource, entry.kind) {
            (
                DescriptorResourceRef::Buffer {
                    buffer,
                    offset,
                    range,
                },
                DescriptorBindingKind::UniformBuffer | DescriptorBindingKind::StorageBuffer,
            ) => {
                let record = rec.buffers.get(buffer)?;
                let vk_buf = record.buffer;
                let buf_size = record.size;
                let ticket = record.last_ticket;
                rec.note_ticket(ticket)?;
                rec.touched_buffers.push(buffer);
                let eff_range = if range == 0 || offset >= buf_size {
                    vk::WHOLE_SIZE
                } else {
                    range.min(buf_size - offset)
                };
                payloads.push((
                    set_idx,
                    entry.binding,
                    map_descriptor_type(entry.kind),
                    DescriptorPayload::Buffer(
                        vk::DescriptorBufferInfo::default()
                            .buffer(vk_buf)
                            .offset(offset.min(buf_size))
                            .range(eff_range),
                    ),
                ));
            }
            (
                DescriptorResourceRef::Image {
                    image,
                    view: view_spec,
                },
                DescriptorBindingKind::SampledTexture | DescriptorBindingKind::StorageTexture,
            ) => {
                let (view, stored_layout, ticket) = {
                    let img = rec.images.get_mut(image)?;
                    let view = if entry.kind == DescriptorBindingKind::SampledTexture {
                        img.get_or_create_sampled_view(rec.device, image, view_spec)?
                    } else {
                        img.get_or_create_storage_view(rec.device, image, view_spec)?
                    };
                    (view, img.current_layout, img.last_ticket)
                };
                let cur = rec.current_layout(image, stored_layout);
                let image_layout = if cur == vk::ImageLayout::UNDEFINED {
                    vk::ImageLayout::GENERAL
                } else {
                    cur
                };
                rec.note_ticket(ticket)?;
                rec.touched_images.push(image);
                payloads.push((
                    set_idx,
                    entry.binding,
                    map_descriptor_type(entry.kind),
                    DescriptorPayload::Image(
                        vk::DescriptorImageInfo::default()
                            .image_view(view)
                            .image_layout(image_layout),
                    ),
                ));
            }
            (DescriptorResourceRef::Sampler(desc), DescriptorBindingKind::Sampler) => {
                let vk_sampler = rec
                    .samplers
                    .get_or_create(rec.device, rec.sampler_caps, desc)?;
                payloads.push((
                    set_idx,
                    entry.binding,
                    vk::DescriptorType::SAMPLER,
                    DescriptorPayload::Image(
                        vk::DescriptorImageInfo::default().sampler(vk_sampler),
                    ),
                ));
            }
            _ => {}
        }
    }
    Ok(payloads)
}

fn allocate_transient_sets(
    rec: &mut RecordState<'_>,
    set_layouts: &[vk::DescriptorSetLayout],
    type_counts: [u32; 5],
) -> Result<Vec<vk::DescriptorSet>, VulkanError> {
    let mut pool_sizes = [vk::DescriptorPoolSize::default(); 5];
    let mut pool_size_len = 0usize;
    for (ty, count) in DESCRIPTOR_POOL_TYPES.into_iter().zip(type_counts) {
        if count > 0 {
            pool_sizes[pool_size_len] = vk::DescriptorPoolSize {
                ty,
                descriptor_count: count,
            };
            pool_size_len += 1;
        }
    }
    if pool_size_len == 0 {
        pool_sizes[0] = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 1,
        };
        pool_size_len = 1;
    }
    let max_sets = u32::try_from(set_layouts.len()).unwrap_or(1);
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(max_sets)
        .pool_sizes(&pool_sizes[..pool_size_len]);
    // SAFETY: `rec.device` is live and `pool_sizes[..pool_size_len]` is non-empty and outlives `pool_info`.
    let pool = unsafe { rec.device.create_descriptor_pool(&pool_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateDescriptorPool, err))?;
    rec.descriptor_pools.push(pool);

    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(set_layouts);
    // SAFETY: `pool` was sized from `bundle.bindings` and `set_layouts` are live.
    unsafe { rec.device.allocate_descriptor_sets(&alloc_info) }
        .map_err(|err| VulkanError::driver(GfxOperation::AllocateDescriptorSets, err))
}

pub fn record_bind_descriptors(
    rec: &mut RecordState<'_>,
    bind: &BindDescriptorsOp,
) -> Result<(), VulkanError> {
    let bundle = rec.pipelines.lookup_pipeline_bundle(bind.pipeline)?;
    if bundle.set_layouts.is_empty() {
        return Ok(());
    }
    let set_count = bundle.set_layouts.len();
    let mut type_counts = [0u32; 5];
    for spec in &bundle.bindings {
        if usize::try_from(spec.set).is_ok_and(|s| s < set_count) {
            let slot = descriptor_kind_slot(spec.kind);
            type_counts[slot] = type_counts[slot].saturating_add(spec.count.max(1));
        }
    }

    let resolved = resolve_descriptor_bindings(&bundle.bindings, &bind.writes);
    if !rec.in_render_pass {
        transition_resolved_descriptor_images(rec, &resolved, &[])?;
    }

    let sets = allocate_transient_sets(rec, &bundle.set_layouts, type_counts)?;

    let mut payloads = collect_descriptor_payloads(rec, &resolved, sets.len())?;
    for spec in &bundle.bindings {
        if spec.kind == DescriptorBindingKind::Sampler
            && let Ok(set_idx) = usize::try_from(spec.set)
            && set_idx < sets.len()
            && !payloads.iter().any(|(s, b, ty, _)| {
                *s == set_idx && *b == spec.binding && *ty == vk::DescriptorType::SAMPLER
            })
        {
            payloads.push((
                set_idx,
                spec.binding,
                vk::DescriptorType::SAMPLER,
                DescriptorPayload::Image(
                    vk::DescriptorImageInfo::default().sampler(rec.default_sampler),
                ),
            ));
        }
    }

    if !payloads.is_empty() {
        let vk_writes: Vec<vk::WriteDescriptorSet<'_>> = payloads
            .iter()
            .map(|(set_idx, binding, ty, payload)| {
                let base = vk::WriteDescriptorSet::default()
                    .dst_set(sets[*set_idx])
                    .dst_binding(*binding)
                    .descriptor_type(*ty);
                match payload {
                    DescriptorPayload::Buffer(info) => base.buffer_info(slice::from_ref(info)),
                    DescriptorPayload::Image(info) => base.image_info(slice::from_ref(info)),
                }
            })
            .collect();
        // SAFETY: All descriptor sets, buffers, image views, and `payloads` outlive `update_descriptor_sets`.
        unsafe { rec.device.update_descriptor_sets(&vk_writes, &[]) };
    }

    let bind_point = if bind.is_compute {
        vk::PipelineBindPoint::COMPUTE
    } else {
        vk::PipelineBindPoint::GRAPHICS
    };
    rec.touched_pipelines.push(bind.pipeline);
    // SAFETY: `rec.cmd_buf` is recording and `bundle.layout` and `sets` are live for this submission.
    unsafe {
        rec.device
            .cmd_bind_descriptor_sets(rec.cmd_buf, bind_point, bundle.layout, 0, &sets, &[]);
    }
    Ok(())
}
