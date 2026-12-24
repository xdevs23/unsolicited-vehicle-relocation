// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use ash::vk;
use uvr_gfx_core::{
    BufferElement, BufferHandle, GfxError, ImageHandle, ImageViewSpec, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_META_STRIDE_BYTES, ResourceHeapSlot, ResourceHeapUpdate,
};

use crate::buffer::BufferTable;
use crate::command_descriptor_bind::make_buffer_descriptor_info;
use crate::command_record::{BufferDescriptorLimits, NullDescriptorSupport};
use crate::error::VulkanError;
use crate::image::{ImageRecord, ImageTable};
use crate::image_diagnostics::{ImageViewAccess, ImageViewLocation};
use crate::resource_heap_batch::{
    DescriptorWritePayload, HeapSetKind, PendingHeapWrite, coalesce_descriptor_write_runs,
    for_each_contiguous_meta_run,
};
use crate::resource_heap_commit::apply_slot_changes_atomically;
use crate::resource_heap_raw::ResourceHeapSetEntry;
use crate::resource_heap_slot_images::HeapSlotImages;
use crate::resource_heap_state::{
    SlotOccupancyChange, buffer_descriptor_offset_shift, collect_occupied_overwrite_wait_tickets,
    compute_meta_flush_span, validate_resource_heap_index,
};
use crate::sync::CompletionEngine;

enum ResolvedSlotUpdate {
    Empty,
    Buffer {
        buffer: BufferHandle,
        info: vk::DescriptorBufferInfo,
        element: BufferElement,
        offset_shift: u32,
    },
    Image {
        sampled: Option<ResolvedHeapImageView>,
        storage: Option<ResolvedHeapImageView>,
    },
}

#[derive(Clone, Copy)]
struct ResolvedHeapImageView {
    image: ImageHandle,
    view: vk::ImageView,
    layout: vk::ImageLayout,
    needs_layout_transition: bool,
}

impl ResolvedHeapImageView {
    const fn descriptor_info(self) -> vk::DescriptorImageInfo {
        vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: self.view,
            image_layout: self.layout,
        }
    }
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

fn resolved_to_occupancy_change(item: &ResolvedSlotUpdate) -> SlotOccupancyChange {
    match *item {
        ResolvedSlotUpdate::Empty => SlotOccupancyChange::Empty,
        ResolvedSlotUpdate::Buffer {
            buffer,
            element,
            offset_shift,
            ..
        } => SlotOccupancyChange::Buffer {
            buffer,
            element,
            offset_shift,
        },
        ResolvedSlotUpdate::Image { sampled, storage } => {
            let pending_image = |resolved: Option<ResolvedHeapImageView>| {
                resolved
                    .filter(|entry| entry.needs_layout_transition)
                    .map(|entry| entry.image)
            };
            SlotOccupancyChange::Image {
                images: HeapSlotImages {
                    sampled: sampled.map(|entry| entry.image),
                    storage: storage.map(|entry| entry.image),
                },
                pending_layouts: HeapSlotImages {
                    sampled: pending_image(sampled),
                    storage: pending_image(storage),
                },
            }
        }
    }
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

fn resolved_heap_image_view(
    record: &ImageRecord,
    image: ImageHandle,
    view: vk::ImageView,
) -> ResolvedHeapImageView {
    let layout = record.heap_target_layout();
    ResolvedHeapImageView {
        image,
        view,
        layout,
        needs_layout_transition: record.current_layout != layout,
    }
}

fn resolve_heap_sampled_view(
    ctx: &mut ResourceHeapUpdateContext<'_>,
    image: ImageHandle,
    view: Option<ImageViewSpec>,
) -> Result<Option<ResolvedHeapImageView>, VulkanError> {
    let expected_view_kind = view.and_then(|v| v.view_kind);
    let record = ctx.images.get_mut(image)?;
    let sampled_view = resolve_optional_heap_view(record.get_or_create_sampled_view(
        ctx.device,
        image,
        view,
        None,
        expected_view_kind,
    ))?;
    if let Some(vk_view) = sampled_view {
        return Ok(Some(resolved_heap_image_view(record, image, vk_view)));
    }
    ctx.images.note_dropped_image_view(
        ImageViewAccess::Sampled,
        ImageViewLocation::ResourceHeap,
        image,
        view,
        None,
        expected_view_kind,
    );
    Ok(None)
}

fn resolve_heap_storage_view(
    ctx: &mut ResourceHeapUpdateContext<'_>,
    image: ImageHandle,
    view: Option<ImageViewSpec>,
) -> Result<Option<ResolvedHeapImageView>, VulkanError> {
    let view = view.map(ImageViewSpec::with_identity_swizzle);
    let expected_view_kind = view.and_then(|v| v.view_kind);
    let storage_view = resolve_optional_heap_view(ctx.images.get_or_create_storage_view_logged(
        ctx.device,
        ImageViewLocation::ResourceHeap,
        image,
        view,
        None,
        expected_view_kind,
    ))?;
    if let Some(vk_view) = storage_view {
        Ok(Some(resolved_heap_image_view(
            ctx.images.get(image)?,
            image,
            vk_view,
        )))
    } else {
        ctx.images.note_dropped_image_view(
            ImageViewAccess::Storage,
            ImageViewLocation::ResourceHeap,
            image,
            view,
            None,
            expected_view_kind,
        );
        Ok(None)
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
                element,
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
                    element,
                    offset_shift,
                }
            }
            ResourceHeapSlot::SampledImage { image, view } => ResolvedSlotUpdate::Image {
                sampled: resolve_heap_sampled_view(ctx, image, view)?,
                storage: None,
            },
            ResourceHeapSlot::StorageImage { image, view } => ResolvedSlotUpdate::Image {
                sampled: None,
                storage: resolve_heap_storage_view(ctx, image, view)?,
            },
            ResourceHeapSlot::SampledAndStorageImage {
                image,
                storage_image,
                view,
            } => ResolvedSlotUpdate::Image {
                storage: resolve_heap_storage_view(ctx, storage_image, view)?,
                sampled: resolve_heap_sampled_view(ctx, image, view)?,
            },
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
        ResolvedSlotUpdate::Image { sampled, storage } => {
            let writes = [
                (HeapSetKind::SampledImage, sampled),
                (HeapSetKind::StorageImage, storage),
            ];
            pending_writes.extend(writes.into_iter().filter_map(|(kind, resolved)| {
                Some((
                    (kind, index),
                    PendingHeapWrite::Image(resolved?.descriptor_info()),
                ))
            }));
        }
    }
}

pub(crate) fn apply_resource_heap_updates(
    ctx: &mut ResourceHeapUpdateContext<'_>,
    entry: &mut ResourceHeapSetEntry,
    updates: &[ResourceHeapUpdate],
) -> Result<(), VulkanError> {
    let resolved = resolve_slot_updates(ctx, entry.descriptor_count, updates)?;
    let changes: Vec<(u32, SlotOccupancyChange)> = resolved
        .iter()
        .map(|(index, item)| (*index, resolved_to_occupancy_change(item)))
        .collect();
    let wait_tickets = collect_occupied_overwrite_wait_tickets(
        &entry.tracker,
        entry.tickets,
        resolved.iter().map(|(index, _)| *index),
        |ticket| ctx.completion.is_completed(ticket),
    )?;
    for ticket in wait_tickets {
        ctx.completion.wait_ticket(ticket)?;
    }

    let applied = apply_slot_changes_atomically(
        &mut entry.tracker,
        entry.tickets,
        ctx.buffers,
        ctx.images,
        &changes,
    )?;

    let mut pending_writes: BTreeMap<(HeapSetKind, u32), PendingHeapWrite> = BTreeMap::new();
    let mut meta_writes: BTreeMap<u32, [u32; 2]> = BTreeMap::new();
    let null_enabled = ctx.null_descriptor.is_enabled();

    for ((index, actions), (_, item)) in applied.into_iter().zip(resolved) {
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
