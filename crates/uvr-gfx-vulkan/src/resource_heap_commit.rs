// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use uvr_gfx_core::{BufferHandle, GfxError, ImageHandle};

use crate::buffer::BufferTable;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_state::{
    ResourceHeapSlotTracker, SlotOccupancyChange, SlotRefTarget, SlotTransitionActions,
    decrement_refcount_pair, increment_refcount_pair,
};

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

fn sim_buffer_refs<'a>(
    sim: &'a mut HashMap<BufferHandle, u32>,
    buffers: &BufferTable,
    handle: BufferHandle,
) -> Result<&'a mut u32, VulkanError> {
    match sim.entry(handle) {
        Entry::Occupied(entry) => Ok(entry.into_mut()),
        Entry::Vacant(entry) => Ok(entry.insert(buffers.get(handle)?.resource_heap_refs)),
    }
}

fn sim_image_refs<'a>(
    sim: &'a mut HashMap<ImageHandle, (u32, u32)>,
    images: &ImageTable,
    handle: ImageHandle,
) -> Result<&'a mut (u32, u32), VulkanError> {
    match sim.entry(handle) {
        Entry::Occupied(entry) => Ok(entry.into_mut()),
        Entry::Vacant(entry) => {
            let rec = images.get(handle)?;
            Ok(entry.insert((
                rec.resource_heap_sampled_refs,
                rec.resource_heap_storage_refs,
            )))
        }
    }
}

pub(crate) fn validate_slot_changes_refcounts(
    tracker: &ResourceHeapSlotTracker,
    buffers: &BufferTable,
    images: &ImageTable,
    changes: &[(u32, SlotOccupancyChange)],
) -> Result<(), VulkanError> {
    let mut sim_slots: HashMap<u32, Option<SlotRefTarget>> = HashMap::new();
    let mut sim_buf_refs: HashMap<BufferHandle, u32> = HashMap::new();
    let mut sim_img_refs: HashMap<ImageHandle, (u32, u32)> = HashMap::new();

    for &(index, change) in changes {
        let prev = sim_slots
            .get(&index)
            .copied()
            .unwrap_or_else(|| tracker.slot_ref_target(index));
        match prev {
            Some(SlotRefTarget::Buffer(old_buf)) => {
                let refs = sim_buffer_refs(&mut sim_buf_refs, buffers, old_buf)?;
                *refs = refs
                    .checked_sub(1)
                    .ok_or_else(|| VulkanError::from(GfxError::AllocatorStateCorrupted))?;
            }
            Some(SlotRefTarget::Image {
                image,
                sampled,
                storage,
            }) => {
                let (s, u) = sim_image_refs(&mut sim_img_refs, images, image)?;
                decrement_refcount_pair(s, u, sampled, storage)?;
            }
            None => {}
        }

        let next_slot = match change {
            SlotOccupancyChange::Buffer { buffer, .. } => {
                let refs = sim_buffer_refs(&mut sim_buf_refs, buffers, buffer)?;
                *refs = refs
                    .checked_add(1)
                    .ok_or_else(|| VulkanError::from(GfxError::AllocatorStateCorrupted))?;
                Some(SlotRefTarget::Buffer(buffer))
            }
            SlotOccupancyChange::Image {
                image,
                sampled,
                storage,
                ..
            } if sampled || storage => {
                let (s, u) = sim_image_refs(&mut sim_img_refs, images, image)?;
                increment_refcount_pair(s, u, sampled, storage)?;
                Some(SlotRefTarget::Image {
                    image,
                    sampled,
                    storage,
                })
            }
            SlotOccupancyChange::Empty | SlotOccupancyChange::Image { .. } => None,
        };
        sim_slots.extend([(index, next_slot)]);
    }
    Ok(())
}

pub(crate) fn apply_slot_changes_atomically(
    tracker: &mut ResourceHeapSlotTracker,
    heap_tickets: QueueTicketSet,
    buffers: &mut BufferTable,
    images: &mut ImageTable,
    changes: &[(u32, SlotOccupancyChange)],
) -> Result<Vec<(u32, SlotTransitionActions)>, VulkanError> {
    validate_slot_changes_refcounts(tracker, buffers, images, changes)?;
    let mut applied = Vec::with_capacity(changes.len());
    for &(index, change) in changes {
        let actions = tracker.apply_slot_change(index, change);
        if let Some(old_buf) = actions.evicted_buffer {
            buffers.decrement_resource_heap_refs(old_buf, 1)?;
            buffers.record_tickets(old_buf, heap_tickets);
        }
        if let Some(new_buf) = actions.inserted_buffer {
            buffers.increment_resource_heap_refs(new_buf)?;
        }
        if let Some((old_img, old_sampled, old_storage)) = actions.refcount_decrement {
            images.record_tickets(old_img, heap_tickets);
            decrement_image_refs(images, old_img, old_sampled, old_storage)?;
        }
        if let Some((new_img, new_sampled, new_storage)) = actions.refcount_increment {
            increment_image_refs(images, new_img, new_sampled, new_storage)?;
        }
        applied.push((index, actions));
    }
    Ok(applied)
}
