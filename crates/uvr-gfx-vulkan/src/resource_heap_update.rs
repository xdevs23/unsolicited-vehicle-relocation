// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, GfxError, ImageHandle, RESOURCE_HEAP_BINDING, RESOURCE_HEAP_META_STRIDE_BYTES,
    ResourceHeapSlot, ResourceHeapUpdate,
};

use crate::buffer::BufferTable;
use crate::command_descriptor_bind::make_buffer_descriptor_info;
use crate::command_record::{BufferDescriptorLimits, NullDescriptorSupport};
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::resource_heap_batch::{
    DescriptorWritePayload, HeapSetKind, PendingHeapWrite, coalesce_descriptor_write_runs,
    for_each_contiguous_meta_run,
};
use crate::resource_heap_raw::ResourceHeapSetEntry;
use crate::resource_heap_state::{
    SlotOccupancyChange, buffer_descriptor_offset_shift, collect_occupied_overwrite_wait_tickets,
    compute_meta_flush_span, decrement_refcount_pair, increment_refcount_pair,
    validate_resource_heap_index,
};
use crate::sync::CompletionEngine;

enum ResolvedSlotUpdate {
    Empty,
    Buffer {
        buffer: BufferHandle,
        info: vk::DescriptorBufferInfo,
        stride: u32,
        offset_shift: u32,
    },
    Image {
        image: ImageHandle,
        sampled_view: Option<vk::ImageView>,
        storage_view: Option<vk::ImageView>,
        target_layout: vk::ImageLayout,
        needs_layout_transition: bool,
    },
}

pub(crate) struct ResourceHeapUpdateContext<'a> {
    pub device: &'a ash::Device,
    pub completion: &'a CompletionEngine,
    pub buffers: &'a mut BufferTable,
    pub images: &'a mut ImageTable,
    pub buffer_limits: BufferDescriptorLimits,
    pub null_descriptor: NullDescriptorSupport,
    pub atom_size: u64,
}

pub(crate) fn decrement_image_refs(
    images: &mut ImageTable,
    handle: ImageHandle,
    sampled: bool,
    storage: bool,
) -> Result<(), VulkanError> {
    let record = images.get_mut(handle)?;
    decrement_refcount_pair(
        &mut record.resource_heap_sampled_refs,
        &mut record.resource_heap_storage_refs,
        sampled,
        storage,
    )
}

fn increment_image_refs(
    images: &mut ImageTable,
    handle: ImageHandle,
    sampled: bool,
    storage: bool,
) -> Result<(), VulkanError> {
    let record = images.get_mut(handle)?;
    increment_refcount_pair(
        &mut record.resource_heap_sampled_refs,
        &mut record.resource_heap_storage_refs,
        sampled,
        storage,
    )
}

fn resolve_optional_heap_view(
    result: Result<Option<vk::ImageView>, VulkanError>,
) -> Result<Option<vk::ImageView>, VulkanError> {
    match result {
        Ok(view) => Ok(view),
        Err(VulkanError::Domain(
            GfxError::UnsupportedImageFormat { .. }
            | GfxError::InvalidImageSubresource { .. }
            | GfxError::InvalidImageUsage { .. },
        )) => Ok(None),
        Err(err) => Err(err),
    }
}

fn resolve_slot_updates(
    ctx: &mut ResourceHeapUpdateContext<'_>,
    descriptor_count: u32,
    updates: &[ResourceHeapUpdate],
) -> Result<Vec<(u32, ResolvedSlotUpdate)>, VulkanError> {
    let mut resolved = Vec::with_capacity(updates.len());
    for update in updates {
        validate_resource_heap_index(update.index, descriptor_count)?;
        let item = match update.slot {
            ResourceHeapSlot::Empty => ResolvedSlotUpdate::Empty,
            ResourceHeapSlot::Buffer {
                buffer,
                offset,
                range,
                stride,
            } => {
                let record = ctx.buffers.get(buffer)?;
                let info = make_buffer_descriptor_info(
                    record.buffer,
                    record.size,
                    offset,
                    range,
                    ctx.buffer_limits.min_storage_offset_alignment,
                    ctx.buffer_limits.max_storage_buffer_range,
                    ctx.null_descriptor,
                );
                let offset_shift = buffer_descriptor_offset_shift(record.size, offset, &info)?;
                ResolvedSlotUpdate::Buffer {
                    buffer,
                    info,
                    stride,
                    offset_shift,
                }
            }
            ResourceHeapSlot::SampledImage { image, view } => {
                let img = ctx.images.get_mut(image)?;
                let expected_view_kind = view.and_then(|v| v.view_kind);
                let sampled_view = resolve_optional_heap_view(img.get_or_create_sampled_view(
                    ctx.device,
                    image,
                    view,
                    None,
                    expected_view_kind,
                ))?;
                let target_layout = img.heap_target_layout();
                let needs_layout_transition = img.current_layout != target_layout;
                ResolvedSlotUpdate::Image {
                    image,
                    sampled_view,
                    storage_view: None,
                    target_layout,
                    needs_layout_transition,
                }
            }
            ResourceHeapSlot::StorageImage { image, view } => {
                let img = ctx.images.get_mut(image)?;
                let expected_view_kind = view.and_then(|v| v.view_kind);
                let storage_view = resolve_optional_heap_view(img.get_or_create_storage_view(
                    ctx.device,
                    image,
                    view,
                    None,
                    expected_view_kind,
                ))?;
                let target_layout = img.heap_target_layout();
                let needs_layout_transition = img.current_layout != target_layout;
                ResolvedSlotUpdate::Image {
                    image,
                    sampled_view: None,
                    storage_view,
                    target_layout,
                    needs_layout_transition,
                }
            }
            ResourceHeapSlot::SampledAndStorageImage { image, view } => {
                let img = ctx.images.get_mut(image)?;
                let expected_view_kind = view.and_then(|v| v.view_kind);
                let sampled_view = resolve_optional_heap_view(img.get_or_create_sampled_view(
                    ctx.device,
                    image,
                    view,
                    None,
                    expected_view_kind,
                ))?;
                let storage_view = resolve_optional_heap_view(img.get_or_create_storage_view(
                    ctx.device,
                    image,
                    view,
                    None,
                    expected_view_kind,
                ))?;
                let target_layout = img.heap_target_layout();
                let needs_layout_transition = img.current_layout != target_layout;
                ResolvedSlotUpdate::Image {
                    image,
                    sampled_view,
                    storage_view,
                    target_layout,
                    needs_layout_transition,
                }
            }
        };
        resolved.push((update.index, item));
    }
    Ok(resolved)
}

fn queue_null_clear_writes(
    pending_writes: &mut BTreeMap<(HeapSetKind, u32), PendingHeapWrite>,
    index: u32,
    clear_buffer: bool,
    clear_sampled_image: bool,
    clear_storage_image: bool,
) {
    if clear_buffer {
        pending_writes.extend([(
            (HeapSetKind::StorageBuffer, index),
            PendingHeapWrite::Buffer(
                vk::DescriptorBufferInfo::default()
                    .buffer(vk::Buffer::null())
                    .offset(0)
                    .range(vk::WHOLE_SIZE),
            ),
        )]);
    }
    if clear_sampled_image {
        pending_writes.extend([(
            (HeapSetKind::SampledImage, index),
            PendingHeapWrite::Image(
                vk::DescriptorImageInfo::default()
                    .image_view(vk::ImageView::null())
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            ),
        )]);
    }
    if clear_storage_image {
        pending_writes.extend([(
            (HeapSetKind::StorageImage, index),
            PendingHeapWrite::Image(
                vk::DescriptorImageInfo::default()
                    .image_view(vk::ImageView::null())
                    .image_layout(vk::ImageLayout::GENERAL),
            ),
        )]);
    }
}

fn flush_pending_descriptor_writes(
    device: &ash::Device,
    entry: &ResourceHeapSetEntry,
    pending_writes: BTreeMap<(HeapSetKind, u32), PendingHeapWrite>,
) {
    if pending_writes.is_empty() {
        return;
    }
    let coalesced = coalesce_descriptor_write_runs(pending_writes);
    let vk_writes: Vec<vk::WriteDescriptorSet<'_>> = coalesced
        .runs
        .iter()
        .map(|run| {
            let (dst_set, descriptor_type) = match run.kind {
                HeapSetKind::StorageBuffer => {
                    (entry.buffers_set, vk::DescriptorType::STORAGE_BUFFER)
                }
                HeapSetKind::SampledImage => {
                    (entry.sampled_images_set, vk::DescriptorType::SAMPLED_IMAGE)
                }
                HeapSetKind::StorageImage => {
                    (entry.storage_images_set, vk::DescriptorType::STORAGE_IMAGE)
                }
            };
            let base = vk::WriteDescriptorSet::default()
                .dst_set(dst_set)
                .dst_binding(RESOURCE_HEAP_BINDING)
                .dst_array_element(run.start_index)
                .descriptor_type(descriptor_type);
            match run.payload {
                DescriptorWritePayload::Buffer { start, len } => {
                    base.buffer_info(&coalesced.buffer_infos[start..start + len])
                }
                DescriptorWritePayload::Image { start, len } => {
                    base.image_info(&coalesced.image_infos[start..start + len])
                }
            }
        })
        .collect();
    // SAFETY: Vulkan FFI (`vkUpdateDescriptorSets`) via `ash::Device`; all sets were allocated with `UPDATE_AFTER_BIND`, every index was bounds-checked against `entry.descriptor_count`, and all referenced buffers, image views, and `coalesced` backing slices outlive this call.
    unsafe { device.update_descriptor_sets(&vk_writes, &[]) };
}

fn flush_meta_writes(
    ctx: &ResourceHeapUpdateContext<'_>,
    entry: &ResourceHeapSetEntry,
    meta_writes: &BTreeMap<u32, [u32; 2]>,
) -> Result<(), VulkanError> {
    let Some((&first_index, _)) = meta_writes.first_key_value() else {
        return Ok(());
    };
    let Some((&last_index, _)) = meta_writes.last_key_value() else {
        return Ok(());
    };
    let stride_bytes = u64::from(RESOURCE_HEAP_META_STRIDE_BYTES);
    for_each_contiguous_meta_run(meta_writes, |start_index, bytes| {
        let offset = u64::from(start_index)
            .checked_mul(stride_bytes)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidBufferSize))?;
        entry.stride_allocation.write_mapped(offset, bytes)
    })?;
    let (min_off, span) = compute_meta_flush_span(first_index, last_index)?;
    entry
        .stride_allocation
        .flush_mapped_range(ctx.device, min_off, span, ctx.atom_size)
}

fn queue_resolved_slot_write(
    pending_writes: &mut BTreeMap<(HeapSetKind, u32), PendingHeapWrite>,
    index: u32,
    item: &ResolvedSlotUpdate,
) {
    match *item {
        ResolvedSlotUpdate::Empty => {}
        ResolvedSlotUpdate::Buffer { info, .. } => {
            pending_writes.extend([(
                (HeapSetKind::StorageBuffer, index),
                PendingHeapWrite::Buffer(info),
            )]);
        }
        ResolvedSlotUpdate::Image {
            sampled_view,
            storage_view,
            target_layout,
            ..
        } => {
            if let Some(view) = sampled_view {
                pending_writes.extend([(
                    (HeapSetKind::SampledImage, index),
                    PendingHeapWrite::Image(
                        vk::DescriptorImageInfo::default()
                            .image_view(view)
                            .image_layout(target_layout),
                    ),
                )]);
            }
            if let Some(view) = storage_view {
                pending_writes.extend([(
                    (HeapSetKind::StorageImage, index),
                    PendingHeapWrite::Image(
                        vk::DescriptorImageInfo::default()
                            .image_view(view)
                            .image_layout(target_layout),
                    ),
                )]);
            }
        }
    }
}

pub(crate) fn apply_resource_heap_updates(
    ctx: &mut ResourceHeapUpdateContext<'_>,
    entry: &mut ResourceHeapSetEntry,
    updates: &[ResourceHeapUpdate],
) -> Result<(), VulkanError> {
    let resolved = resolve_slot_updates(ctx, entry.descriptor_count, updates)?;
    let wait_tickets = collect_occupied_overwrite_wait_tickets(
        &entry.tracker,
        entry.tickets,
        resolved.iter().map(|(index, _)| *index),
        |ticket| ctx.completion.is_completed(ticket),
    )?;
    for ticket in wait_tickets {
        ctx.completion.wait_ticket(ticket)?;
    }

    let mut pending_writes: BTreeMap<(HeapSetKind, u32), PendingHeapWrite> = BTreeMap::new();
    let mut meta_writes: BTreeMap<u32, [u32; 2]> = BTreeMap::new();
    let null_enabled = ctx.null_descriptor.is_enabled();

    for (index, item) in resolved {
        let change = match item {
            ResolvedSlotUpdate::Empty => SlotOccupancyChange::Empty,
            ResolvedSlotUpdate::Buffer {
                buffer,
                stride,
                offset_shift,
                ..
            } => SlotOccupancyChange::Buffer {
                buffer,
                stride,
                offset_shift,
            },
            ResolvedSlotUpdate::Image {
                image,
                sampled_view,
                storage_view,
                needs_layout_transition,
                ..
            } => SlotOccupancyChange::Image {
                image,
                sampled: sampled_view.is_some(),
                storage: storage_view.is_some(),
                needs_layout_transition,
            },
        };
        let actions = entry.tracker.apply_slot_change(index, change);
        if let Some(old_buf) = actions.evicted_buffer {
            ctx.buffers.decrement_resource_heap_refs(old_buf, 1)?;
            ctx.buffers.record_tickets(old_buf, entry.tickets);
        }
        if let Some(new_buf) = actions.inserted_buffer {
            ctx.buffers.increment_resource_heap_refs(new_buf)?;
        }
        if let Some((old_img, old_sampled, old_storage)) = actions.refcount_decrement {
            ctx.images.record_tickets(old_img, entry.tickets);
            decrement_image_refs(ctx.images, old_img, old_sampled, old_storage)?;
        }
        if let Some((new_img, new_sampled, new_storage)) = actions.refcount_increment {
            increment_image_refs(ctx.images, new_img, new_sampled, new_storage)?;
        }
        if let Some(meta) = actions.meta_write {
            meta_writes.extend([(index, meta)]);
        }
        if null_enabled {
            queue_null_clear_writes(
                &mut pending_writes,
                index,
                actions.clear_buffer,
                actions.clear_sampled_image,
                actions.clear_storage_image,
            );
        }
        queue_resolved_slot_write(&mut pending_writes, index, &item);
    }

    flush_meta_writes(ctx, entry, &meta_writes)?;
    flush_pending_descriptor_writes(ctx.device, entry, pending_writes);
    Ok(())
}
