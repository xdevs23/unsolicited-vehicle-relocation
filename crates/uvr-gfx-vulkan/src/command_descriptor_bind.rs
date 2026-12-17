// SPDX-License-Identifier: MIT

use std::slice;

use ash::vk;
use uvr_gfx_core::{
    BindDescriptorsOp, DescriptorBindingKind, DescriptorBindingSpec, DescriptorResourceRef,
    GfxOperation,
};

use crate::command_descriptors::{
    ResolvedDescriptorBinding, resolve_descriptor_bindings, transition_resolved_descriptor_images,
};
use crate::command_record::{NullDescriptorSupport, RecordState};
use crate::error::VulkanError;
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

#[derive(Clone, Copy)]
enum DescriptorPayload {
    Buffer(vk::DescriptorBufferInfo),
    Image(vk::DescriptorImageInfo),
}

#[derive(Clone, Copy)]
struct DescriptorWriteEntry {
    set_idx: usize,
    binding: u32,
    array_element: u32,
    descriptor_type: vk::DescriptorType,
    payload: DescriptorPayload,
}

fn make_buffer_descriptor_info(
    vk_buf: vk::Buffer,
    buf_size: u64,
    offset: u64,
    range: u64,
    null_descriptor: NullDescriptorSupport,
) -> vk::DescriptorBufferInfo {
    if offset >= buf_size {
        let buffer = if null_descriptor == NullDescriptorSupport::Enabled {
            vk::Buffer::null()
        } else {
            vk_buf
        };
        return vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE);
    }
    let eff_range = if range == 0 {
        vk::WHOLE_SIZE
    } else {
        range.min(buf_size - offset)
    };
    vk::DescriptorBufferInfo::default()
        .buffer(vk_buf)
        .offset(offset)
        .range(eff_range)
}

fn collect_descriptor_payloads(
    rec: &mut RecordState<'_>,
    resolved: &[ResolvedDescriptorBinding],
    set_count: usize,
) -> Result<Vec<DescriptorWriteEntry>, VulkanError> {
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
                let buf_info = make_buffer_descriptor_info(
                    vk_buf,
                    buf_size,
                    offset,
                    range,
                    rec.null_descriptor,
                );
                payloads.push(DescriptorWriteEntry {
                    set_idx,
                    binding: entry.binding,
                    array_element: 0,
                    descriptor_type: map_descriptor_type(entry.kind),
                    payload: DescriptorPayload::Buffer(buf_info),
                });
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
                payloads.push(DescriptorWriteEntry {
                    set_idx,
                    binding: entry.binding,
                    array_element: 0,
                    descriptor_type: map_descriptor_type(entry.kind),
                    payload: DescriptorPayload::Image(
                        vk::DescriptorImageInfo::default()
                            .image_view(view)
                            .image_layout(image_layout),
                    ),
                });
            }
            (DescriptorResourceRef::Sampler(desc), DescriptorBindingKind::Sampler) => {
                let vk_sampler = rec
                    .samplers
                    .get_or_create(rec.device, rec.sampler_caps, desc)?;
                payloads.push(DescriptorWriteEntry {
                    set_idx,
                    binding: entry.binding,
                    array_element: 0,
                    descriptor_type: vk::DescriptorType::SAMPLER,
                    payload: DescriptorPayload::Image(
                        vk::DescriptorImageInfo::default().sampler(vk_sampler),
                    ),
                });
            }
            _ => {}
        }
    }
    Ok(payloads)
}

fn missing_descriptor_payload(
    kind: DescriptorBindingKind,
    default_sampler: vk::Sampler,
    null_descriptor_enabled: bool,
) -> Option<(vk::DescriptorType, DescriptorPayload)> {
    match kind {
        DescriptorBindingKind::Sampler => Some((
            vk::DescriptorType::SAMPLER,
            DescriptorPayload::Image(vk::DescriptorImageInfo::default().sampler(default_sampler)),
        )),
        DescriptorBindingKind::UniformBuffer | DescriptorBindingKind::StorageBuffer
            if null_descriptor_enabled =>
        {
            Some((
                map_descriptor_type(kind),
                DescriptorPayload::Buffer(
                    vk::DescriptorBufferInfo::default()
                        .buffer(vk::Buffer::null())
                        .offset(0)
                        .range(vk::WHOLE_SIZE),
                ),
            ))
        }
        DescriptorBindingKind::SampledTexture if null_descriptor_enabled => Some((
            vk::DescriptorType::SAMPLED_IMAGE,
            DescriptorPayload::Image(
                vk::DescriptorImageInfo::default()
                    .image_view(vk::ImageView::null())
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            ),
        )),
        DescriptorBindingKind::StorageTexture if null_descriptor_enabled => Some((
            vk::DescriptorType::STORAGE_IMAGE,
            DescriptorPayload::Image(
                vk::DescriptorImageInfo::default()
                    .image_view(vk::ImageView::null())
                    .image_layout(vk::ImageLayout::GENERAL),
            ),
        )),
        _ => None,
    }
}

fn backfill_missing_descriptors(
    bindings: &[DescriptorBindingSpec],
    set_count: usize,
    default_sampler: vk::Sampler,
    null_descriptor_enabled: bool,
    payloads: &mut Vec<DescriptorWriteEntry>,
) {
    for spec in bindings {
        let Ok(set_idx) = usize::try_from(spec.set) else {
            continue;
        };
        if set_idx >= set_count {
            continue;
        }
        let Some((descriptor_type, payload)) =
            missing_descriptor_payload(spec.kind, default_sampler, null_descriptor_enabled)
        else {
            continue;
        };
        for array_element in 0..spec.count.max(1) {
            let already_written = payloads.iter().any(|entry| {
                entry.set_idx == set_idx
                    && entry.binding == spec.binding
                    && entry.array_element == array_element
            });
            if !already_written {
                payloads.push(DescriptorWriteEntry {
                    set_idx,
                    binding: spec.binding,
                    array_element,
                    descriptor_type,
                    payload,
                });
            }
        }
    }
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
    let max_sets = u32::try_from(set_layouts.len()).map_err(|_| {
        VulkanError::driver(
            GfxOperation::CreateDescriptorPool,
            vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        )
    })?;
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
    // SAFETY: `pool` was sized from `type_counts` and `set_layouts` are live.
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
    backfill_missing_descriptors(
        &bundle.bindings,
        sets.len(),
        rec.default_sampler,
        rec.null_descriptor.is_enabled(),
        &mut payloads,
    );

    if !payloads.is_empty() {
        let vk_writes: Vec<vk::WriteDescriptorSet<'_>> = payloads
            .iter()
            .map(|entry| {
                let base = vk::WriteDescriptorSet::default()
                    .dst_set(sets[entry.set_idx])
                    .dst_binding(entry.binding)
                    .dst_array_element(entry.array_element)
                    .descriptor_type(entry.descriptor_type);
                match &entry.payload {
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

#[cfg(test)]
#[path = "command_descriptor_bind_tests.rs"]
mod tests;
