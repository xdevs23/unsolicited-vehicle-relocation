// SPDX-License-Identifier: MIT

use std::borrow::Cow;
use std::collections::HashSet;
use std::slice;

use ash::vk;
use uvr_gfx_core::{
    BindDescriptorsOp, DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec,
    DescriptorResourceRef, GLOBAL_VA_TABLE_DESCRIPTOR_SET, RESOURCE_HEAP_STRIDE_BINDING,
};

use crate::buffer::{BufferRecord, BufferTable};
use crate::command_descriptors::{
    ResolvedDescriptorBinding, resolve_descriptor_bindings_for_images_checked,
    transition_resolved_descriptor_images,
};
use crate::command_record::{NullDescriptorSupport, RecordState};
use crate::command_resource_heap::{
    classify_descriptor_sets, flush_resource_heap_image_layouts,
    needs_auto_resource_heap_stride_binding, resolve_auto_stride_descriptor,
    resolve_variable_descriptor_set,
};
use crate::error::VulkanError;
use crate::image_diagnostics::StorageViewLocation;
use crate::pipeline_formats::map_descriptor_type;
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_set::ResourceHeapSetPool;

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

pub(crate) fn make_buffer_descriptor_info(
    vk_buf: vk::Buffer,
    buf_size: u64,
    offset: u64,
    range: u64,
    min_offset_alignment: u64,
    max_buffer_range: u64,
    null_descriptor: NullDescriptorSupport,
) -> vk::DescriptorBufferInfo {
    if offset >= buf_size {
        let buffer = if null_descriptor == NullDescriptorSupport::Enabled {
            vk::Buffer::null()
        } else {
            vk_buf
        };
        let fallback_range = if buffer != vk::Buffer::null()
            && max_buffer_range > 0
            && buf_size > max_buffer_range
        {
            max_buffer_range
        } else {
            vk::WHOLE_SIZE
        };
        return vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(fallback_range);
    }
    let align = min_offset_alignment.max(1);
    let aligned_offset = offset - (offset % align);
    let shift = offset - aligned_offset;
    let avail = buf_size - aligned_offset;
    let limit = if max_buffer_range > 0 {
        avail.min(max_buffer_range)
    } else {
        avail
    };
    let eff_range = if range == 0 {
        if avail <= limit {
            vk::WHOLE_SIZE
        } else {
            limit
        }
    } else {
        range.saturating_add(shift).min(limit)
    };
    vk::DescriptorBufferInfo::default()
        .buffer(vk_buf)
        .offset(aligned_offset)
        .range(eff_range)
}

fn make_image_descriptor_info(
    rec: &mut RecordState<'_>,
    entry: ResolvedDescriptorBinding,
    image: uvr_gfx_core::ImageHandle,
    view_spec: Option<uvr_gfx_core::ImageViewSpec>,
) -> Result<Option<vk::DescriptorImageInfo>, VulkanError> {
    let expected_view_kind = entry
        .image_view_kind
        .or_else(|| view_spec.and_then(|v| v.view_kind));
    let view = if entry.kind == DescriptorBindingKind::SampledTexture {
        rec.images.get_mut(image)?.get_or_create_sampled_view(
            rec.device,
            image,
            view_spec,
            entry.image_component_type,
            expected_view_kind,
        )?
    } else {
        let loc = StorageViewLocation::FixedBinding {
            set: entry.set,
            binding: entry.binding,
        };
        rec.images.get_or_create_storage_view_logged(
            rec.device,
            loc,
            image,
            view_spec,
            entry.image_component_type,
            expected_view_kind,
        )?
    };
    let Some(view) = view else {
        return Ok(None);
    };
    let img = rec.images.get(image)?;
    let (stored_layout, tickets) = (img.current_layout, img.tickets);
    let cur = rec.current_layout(image, stored_layout);
    let image_layout = if cur == vk::ImageLayout::UNDEFINED {
        vk::ImageLayout::GENERAL
    } else {
        cur
    };
    rec.note_tickets(tickets)?;
    rec.touched_images.push(image);
    Ok(Some(
        vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(image_layout),
    ))
}

#[must_use]
pub(crate) fn buffer_descriptor_wait_tickets(
    record: &BufferRecord,
    kind: DescriptorBindingKind,
    resource_heaps: &ResourceHeapSetPool,
) -> QueueTicketSet {
    if kind == DescriptorBindingKind::StorageBuffer && record.resource_heap_refs > 0 {
        BufferTable::effective_tickets(record, resource_heaps.active_tickets())
    } else {
        record.tickets
    }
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
                let tickets =
                    buffer_descriptor_wait_tickets(record, entry.kind, rec.resource_heaps);
                rec.note_tickets(tickets)?;
                rec.touched_buffers.push(buffer);
                let Some((min_offset_alignment, max_buffer_range)) =
                    rec.buffer_descriptor_limits.for_kind(entry.kind)
                else {
                    continue;
                };
                let buf_info = make_buffer_descriptor_info(
                    vk_buf,
                    buf_size,
                    offset,
                    range,
                    min_offset_alignment,
                    max_buffer_range,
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
                if let Some(image_info) = make_image_descriptor_info(rec, *entry, image, view_spec)?
                {
                    payloads.push(DescriptorWriteEntry {
                        set_idx,
                        binding: entry.binding,
                        array_element: 0,
                        descriptor_type: map_descriptor_type(entry.kind),
                        payload: DescriptorPayload::Image(image_info),
                    });
                }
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

struct WrittenBindings {
    low_masks: Vec<u64>,
    overflow: HashSet<(usize, u32, u32)>,
}

impl WrittenBindings {
    fn from_payloads(set_count: usize, payloads: &[DescriptorWriteEntry]) -> Self {
        let mut written = Self {
            low_masks: vec![0u64; set_count],
            overflow: HashSet::new(),
        };
        for entry in payloads {
            written.mark_if_absent(entry.set_idx, entry.binding, entry.array_element, || {});
        }
        written
    }

    fn mark_if_absent(
        &mut self,
        set_idx: usize,
        binding: u32,
        array_element: u32,
        on_absent: impl FnOnce(),
    ) {
        let inserted = if array_element == 0
            && binding < u64::BITS
            && let Some(mask) = self.low_masks.get_mut(set_idx)
        {
            let bit = 1u64 << binding;
            let absent = (*mask & bit) == 0;
            *mask |= bit;
            absent
        } else {
            self.overflow.insert((set_idx, binding, array_element))
        };
        if inserted {
            on_absent();
        }
    }
}

fn backfill_missing_descriptors(
    bindings: &[DescriptorBindingSpec],
    set_count: usize,
    default_sampler: vk::Sampler,
    null_descriptor_enabled: bool,
    payloads: &mut Vec<DescriptorWriteEntry>,
) {
    let mut written = WrittenBindings::from_payloads(set_count, payloads);
    for spec in bindings {
        if spec.shape != DescriptorBindingShape::Fixed {
            continue;
        }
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
            written.mark_if_absent(set_idx, spec.binding, array_element, || {
                payloads.push(DescriptorWriteEntry {
                    set_idx,
                    binding: spec.binding,
                    array_element,
                    descriptor_type,
                    payload,
                });
            });
        }
    }
}

fn write_descriptor_payloads(
    device: &ash::Device,
    sets: &[vk::DescriptorSet],
    payloads: &[DescriptorWriteEntry],
) {
    if payloads.is_empty() {
        return;
    }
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
    unsafe { device.update_descriptor_sets(&vk_writes, &[]) };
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
    let (variable_routes, type_counts) = classify_descriptor_sets(&bundle.bindings, set_count)?;

    let auto_stride = needs_auto_resource_heap_stride_binding(&bundle.bindings, &bind.writes);
    let resolve_specs: Cow<'_, [DescriptorBindingSpec]> = if auto_stride {
        Cow::Owned(
            bundle
                .bindings
                .iter()
                .copied()
                .filter(|spec| {
                    !(spec.set == GLOBAL_VA_TABLE_DESCRIPTOR_SET
                        && spec.binding == RESOURCE_HEAP_STRIDE_BINDING)
                })
                .collect(),
        )
    } else {
        Cow::Borrowed(&bundle.bindings)
    };
    let resolved = resolve_descriptor_bindings_for_images_checked(
        resolve_specs.as_ref(),
        &bind.writes,
        rec.images,
    );
    if !rec.in_render_pass {
        transition_resolved_descriptor_images(rec, &resolved, &[])?;
        if let Some(heap_handle) = bind.resource_heap {
            flush_resource_heap_image_layouts(rec, heap_handle, &[])?;
        }
    }

    let mut fixed_indices = Vec::with_capacity(set_count);
    let mut fixed_layouts = Vec::with_capacity(set_count);
    for (set_idx, &layout) in bundle.set_layouts.iter().enumerate() {
        if variable_routes[set_idx].is_none() {
            fixed_indices.push(set_idx);
            fixed_layouts.push(layout);
        }
    }
    let fixed_sets = rec
        .descriptor_arena
        .allocate_sets(rec.device, &fixed_layouts, type_counts)?;

    let mut sets = vec![vk::DescriptorSet::null(); set_count];
    for (set_idx, set) in fixed_indices.into_iter().zip(fixed_sets) {
        sets[set_idx] = set;
    }
    let mut cached_resource_sets = None;
    for (set_idx, &route) in variable_routes.iter().enumerate() {
        if let Some(route) = route {
            sets[set_idx] =
                resolve_variable_descriptor_set(rec, bind, route, &mut cached_resource_sets)?;
        }
    }

    let mut payloads = collect_descriptor_payloads(rec, &resolved, sets.len())?;
    if auto_stride
        && let Ok(stride_set_idx) = usize::try_from(GLOBAL_VA_TABLE_DESCRIPTOR_SET)
        && stride_set_idx < sets.len()
    {
        let stride_info = resolve_auto_stride_descriptor(rec, bind, &mut cached_resource_sets)?;
        payloads.push(DescriptorWriteEntry {
            set_idx: stride_set_idx,
            binding: RESOURCE_HEAP_STRIDE_BINDING,
            array_element: 0,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            payload: DescriptorPayload::Buffer(stride_info),
        });
    }
    backfill_missing_descriptors(
        &bundle.bindings,
        sets.len(),
        rec.default_sampler,
        rec.null_descriptor.is_enabled(),
        &mut payloads,
    );
    write_descriptor_payloads(rec.device, &sets, &payloads);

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
