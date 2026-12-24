// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::{
    BufferHandle, GraphicsDevice, ImageHandle, ResourceHeapSetHandle, ResourceHeapSlot,
    ResourceHeapUpdate,
};

use super::scan::{RESOURCE_SLOT_BYTES, descriptor_resource_handle};
use crate::image_binding_resolve::packed_float_siblings_of;
use crate::state::{
    CbvSrvUavDescriptor, DescriptorHeapState, DeviceState, ImageDescriptorAccess, ObjectTables,
    ResourceState, evict_map_key, evict_set_key,
};
use crate::uma_image_sync::{is_cpu_dirty_image_resource, is_pending_uma_image_resource};

fn detach_synced_slot_reverse(heap: &mut DescriptorHeapState, index: u32, prev: ResourceHeapSlot) {
    match prev {
        ResourceHeapSlot::Empty => {}
        ResourceHeapSlot::Buffer { buffer, .. } => {
            if let Some(indices) = heap.buffer_to_synced_slots.get_mut(&buffer) {
                evict_set_key(indices, &index);
                if indices.is_empty() {
                    evict_map_key(&mut heap.buffer_to_synced_slots, &buffer);
                }
            }
        }
        ResourceHeapSlot::SampledImage { .. }
        | ResourceHeapSlot::StorageImage { .. }
        | ResourceHeapSlot::SampledAndStorageImage { .. } => {
            for image in [prev.sampled_image(), prev.storage_image()]
                .into_iter()
                .flatten()
            {
                if let Some(indices) = heap.image_to_synced_slots.get_mut(&image) {
                    evict_set_key(indices, &index);
                    if indices.is_empty() {
                        evict_map_key(&mut heap.image_to_synced_slots, &image);
                    }
                }
            }
        }
    }
}

pub(super) fn set_synced_slot(heap: &mut DescriptorHeapState, index: u32, slot: ResourceHeapSlot) {
    if let Some(prev) = heap.synced_resources.insert(index, slot) {
        if prev == slot {
            return;
        }
        detach_synced_slot_reverse(heap, index, prev);
    }
    match slot {
        ResourceHeapSlot::Empty => {}
        ResourceHeapSlot::Buffer { buffer, .. } => {
            heap.buffer_to_synced_slots
                .entry(buffer)
                .or_default()
                .extend([index]);
        }
        ResourceHeapSlot::SampledImage { .. }
        | ResourceHeapSlot::StorageImage { .. }
        | ResourceHeapSlot::SampledAndStorageImage { .. } => {
            for image in [slot.sampled_image(), slot.storage_image()]
                .into_iter()
                .flatten()
            {
                heap.image_to_synced_slots
                    .entry(image)
                    .or_default()
                    .extend([index]);
            }
        }
    }
}

pub(super) fn remove_synced_slot(heap: &mut DescriptorHeapState, index: u32) {
    if let Some(prev) = heap.synced_resources.remove(&index) {
        detach_synced_slot_reverse(heap, index, prev);
    }
}

pub(crate) fn mark_slots_for_reresolve(
    tables: &mut ObjectTables,
    dev_handle: u64,
    resource_handles: &[u64],
) {
    let ObjectTables {
        devices,
        descriptor_heaps,
        ..
    } = tables;
    let Some(dev) = devices.get(&dev_handle) else {
        return;
    };
    for &(heap_handle, slot_idx) in resource_handles
        .iter()
        .filter_map(|handle| dev.resource_to_heap_slots.get(handle))
        .flatten()
    {
        if let Some(heap) = descriptor_heaps.get_mut(&heap_handle) {
            heap.dirty_resource_slots.extend([slot_idx]);
        }
    }
}

pub(crate) fn mark_resource_heap_slots_dirty(
    tables: &mut ObjectTables,
    dev_handle: u64,
    resource_handle: u64,
) {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return;
    };
    let resource_handle = dev
        .storage_companions
        .owner_of(resource_handle)
        .unwrap_or(resource_handle);
    let resource = tables.resources.get(&resource_handle);
    let is_cpu_dirty =
        resource.is_some_and(|res| is_cpu_dirty_image_resource(res, &dev.image_sync));
    let packed_float_siblings =
        resource.map_or_else(Vec::new, |res| packed_float_siblings_of(tables, dev, res));
    mark_slots_for_reresolve(tables, dev_handle, &packed_float_siblings);
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return;
    };
    let Some(refs) = dev.resource_to_heap_slots.get(&resource_handle) else {
        return;
    };
    let targets: Vec<(u64, u32)> = refs.iter().copied().collect();
    for (heap_handle, slot_idx) in targets {
        if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
            heap.dirty_resource_slots.extend([slot_idx]);
            let queue_uma = match heap.decoded_guest_slots.get(&slot_idx) {
                Some(CbvSrvUavDescriptor::Image {
                    access: ImageDescriptorAccess::Srv | ImageDescriptorAccess::RawTSharp,
                    ..
                }) => true,
                Some(CbvSrvUavDescriptor::Image {
                    access: ImageDescriptorAccess::Uav,
                    ..
                }) => is_cpu_dirty,
                _ => false,
            };
            if queue_uma {
                heap.pending_uma_image_resources.extend([resource_handle]);
            }
        }
    }
}

pub(crate) fn track_resource_heap_storage_slots(
    tables: &mut ObjectTables,
    dev_handle: u64,
    resource_handle: u64,
) {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return;
    };
    let Some(refs) = dev.resource_to_heap_slots.get(&resource_handle) else {
        return;
    };
    let targets: Vec<(u64, u32)> = refs.iter().copied().collect();
    for (heap_handle, slot_idx) in targets {
        let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) else {
            continue;
        };
        heap.dirty_resource_slots.extend([slot_idx]);
        if heap.uav_image_slots.contains_key(&slot_idx) {
            heap.pending_storage_companion_slots.extend([slot_idx]);
        }
    }
}

pub(crate) fn evict_destroyed_resource_from_heaps(
    tables: &mut ObjectTables,
    resource_handle: u64,
    released: &ResourceState,
) {
    let dev_handle = released.device_handle;
    if let Some(img) = released.gpu_image
        && let Some(dev) = tables.devices.get_mut(&dev_handle)
    {
        dev.image_tracking.detach_resource(img, resource_handle);
    }
    if let Some(dev) = tables.devices.get(&dev_handle) {
        let siblings = packed_float_siblings_of(tables, dev, released);
        let pending_siblings: Vec<u64> = siblings
            .iter()
            .copied()
            .filter(|handle| {
                tables
                    .resources
                    .get(handle)
                    .is_some_and(|res| is_pending_uma_image_resource(res, &dev.image_sync))
            })
            .collect();
        mark_slots_for_reresolve(tables, dev_handle, &siblings);
        let requeue: Vec<(u64, u64)> = tables
            .devices
            .get(&dev_handle)
            .map(|dev| {
                pending_siblings
                    .iter()
                    .filter_map(|&sib| {
                        dev.resource_to_heap_slots
                            .get(&sib)
                            .map(|slots| slots.iter().map(move |&(heap_h, _)| (heap_h, sib)))
                    })
                    .flatten()
                    .collect()
            })
            .unwrap_or_default();
        for (heap_h, sib) in requeue {
            if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_h) {
                heap.pending_uma_image_resources.extend([sib]);
            }
        }
    }
    let Some(refs) = tables
        .devices
        .get_mut(&dev_handle)
        .and_then(|dev| dev.resource_to_heap_slots.remove(&resource_handle))
    else {
        return;
    };
    let mut invalidated_vas = Vec::new();
    let mut cleared_any_slot = false;
    for (heap_handle, slot_idx) in refs {
        let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) else {
            continue;
        };
        if heap.decoded_guest_slots.remove(&slot_idx).is_some() {
            cleared_any_slot = true;
            heap.note_decoded_guest_slots_changed();
        }
        clear_slot_secondary_indices(heap, slot_idx);
        evict_set_key(&mut heap.pending_uma_image_resources, &resource_handle);
        if let Some(off) = usize::try_from(slot_idx)
            .ok()
            .and_then(|idx| idx.checked_mul(RESOURCE_SLOT_BYTES))
            && let Some(shadow) = heap.raw_heap_shadow.get_mut(off..off + RESOURCE_SLOT_BYTES)
        {
            shadow.fill(0);
            if heap.raw_heap_wp_epoch.is_some()
                && let Ok(off_u64) = u64::try_from(off)
                && let Ok(slot_bytes_u64) = u64::try_from(RESOURCE_SLOT_BYTES)
                && let Some(va_start) = heap.cpu_start.checked_add(off_u64)
                && let Some(va_end) = va_start.checked_add(slot_bytes_u64)
            {
                invalidated_vas.push((va_start, va_end));
            }
        }
        heap.dirty_resource_slots.extend([slot_idx]);
    }
    if (cleared_any_slot || !invalidated_vas.is_empty())
        && let Some(dev) = tables.devices.get_mut(&dev_handle)
    {
        if cleared_any_slot {
            dev.bump_heap_topology_epoch();
        }
        if !invalidated_vas.is_empty() {
            dev.uma_dirty_tracker
                .record_dirty_va_ranges(&invalidated_vas);
        }
    }
}

pub(crate) fn collect_gpu_handle_heap_clears(
    tables: &ObjectTables,
    dev_handle: u64,
    destroy_buffer: Option<BufferHandle>,
    destroy_image: Option<ImageHandle>,
) -> Vec<(u64, ResourceHeapSetHandle, Vec<ResourceHeapUpdate>)> {
    if destroy_buffer.is_none() && destroy_image.is_none() {
        return Vec::new();
    }
    let mut clears = Vec::new();
    for (&heap_handle, heap) in &tables.descriptor_heaps {
        if heap.device_handle != dev_handle {
            continue;
        }
        let Some(set_handle) = heap.gpu_resource_heap_set else {
            continue;
        };
        let mut stale_indices = Vec::new();
        if let Some(buf) = destroy_buffer
            && let Some(indices) = heap.buffer_to_synced_slots.get(&buf)
        {
            stale_indices.extend(indices.iter().copied());
        }
        if let Some(img) = destroy_image
            && let Some(indices) = heap.image_to_synced_slots.get(&img)
        {
            stale_indices.extend(indices.iter().copied());
        }
        if stale_indices.is_empty() {
            continue;
        }
        stale_indices.sort_unstable();
        stale_indices.dedup();
        let updates = stale_indices
            .into_iter()
            .map(|index| ResourceHeapUpdate {
                index,
                slot: ResourceHeapSlot::Empty,
            })
            .collect();
        clears.push((heap_handle, set_handle, updates));
    }
    clears
}

pub(crate) fn commit_cleared_resource_heap_slots(
    tables: &mut ObjectTables,
    cleared: &[(u64, Vec<u32>)],
) {
    for (heap_handle, indices) in cleared {
        let Some(heap) = tables.descriptor_heaps.get_mut(heap_handle) else {
            continue;
        };
        for &idx in indices {
            if heap.explicit_null_slots.contains(&idx) {
                set_synced_slot(heap, idx, ResourceHeapSlot::Empty);
            } else {
                remove_synced_slot(heap, idx);
            }
        }
    }
}

pub(crate) fn retire_gpu_buffers_from_resource_heaps(
    tables: &mut ObjectTables,
    dev_handle: u64,
    gpu_dev: &dyn GraphicsDevice,
    destroy_buffers: &[BufferHandle],
) {
    if destroy_buffers.is_empty() {
        return;
    }
    let mut clears = Vec::new();
    for (&heap_handle, heap) in &tables.descriptor_heaps {
        if heap.device_handle != dev_handle {
            continue;
        }
        let Some(set_handle) = heap.gpu_resource_heap_set else {
            continue;
        };
        let mut stale_indices = Vec::new();
        for buf in destroy_buffers {
            if let Some(indices) = heap.buffer_to_synced_slots.get(buf) {
                stale_indices.extend(indices.iter().copied());
            }
        }
        if stale_indices.is_empty() {
            continue;
        }
        stale_indices.sort_unstable();
        stale_indices.dedup();
        let updates = stale_indices
            .into_iter()
            .map(|index| ResourceHeapUpdate {
                index,
                slot: ResourceHeapSlot::Empty,
            })
            .collect();
        clears.push((heap_handle, set_handle, updates));
    }
    apply_retired_heap_clears(tables, gpu_dev, clears);
}

fn apply_retired_heap_clears(
    tables: &mut ObjectTables,
    gpu_dev: &dyn GraphicsDevice,
    clears: Vec<(u64, ResourceHeapSetHandle, Vec<ResourceHeapUpdate>)>,
) {
    for (heap_handle, set_handle, updates) in clears {
        match gpu_dev.update_resource_heap_set(set_handle, &updates) {
            Ok(()) => {
                if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
                    for update in &updates {
                        if heap.explicit_null_slots.contains(&update.index) {
                            set_synced_slot(heap, update.index, ResourceHeapSlot::Empty);
                        } else {
                            remove_synced_slot(heap, update.index);
                        }
                    }
                }
            }
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: retire GPU resource heap slots failed: {err}");
                if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
                    heap.dirty_resource_slots
                        .extend(updates.iter().map(|u| u.index));
                }
            }
        }
    }
}

pub(crate) fn retire_gpu_handle_from_resource_heaps(
    tables: &mut ObjectTables,
    dev_handle: u64,
    gpu_dev: &dyn GraphicsDevice,
    destroy_buffer: Option<BufferHandle>,
    destroy_image: Option<ImageHandle>,
) {
    let clears = collect_gpu_handle_heap_clears(tables, dev_handle, destroy_buffer, destroy_image);
    apply_retired_heap_clears(tables, gpu_dev, clears);
}

pub(super) fn remove_resource_reverse_ref(
    reverse: &mut HashMap<u64, HashSet<(u64, u32)>>,
    res_h: u64,
    heap_handle: u64,
    slot_idx: u32,
) {
    if let Some(slots) = reverse.get_mut(&res_h) {
        evict_set_key(slots, &(heap_handle, slot_idx));
        if slots.is_empty() {
            evict_map_key(reverse, &res_h);
        }
    }
}

pub(super) fn clear_slot_secondary_indices(heap: &mut DescriptorHeapState, slot_idx: u32) {
    if let Some(res_h) = heap.uav_image_slots.remove(&slot_idx) {
        let is_stencil = heap.uav_image_stencil_slots.remove(&slot_idx);
        if let Some(count) = heap.uav_image_target_counts.get_mut(&(res_h, is_stencil)) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                let removed = heap
                    .uav_image_target_counts
                    .remove(&(res_h, is_stencil))
                    .is_some();
                debug_assert!(removed);
            }
        }
    }
    evict_set_key(&mut heap.pending_storage_companion_slots, &slot_idx);
    evict_set_key(&mut heap.uav_buffer_slots, &slot_idx);
    evict_map_key(&mut heap.buffer_slots, &slot_idx);
    evict_set_key(&mut heap.uncovered_raw_uma_slots, &slot_idx);
    evict_set_key(&mut heap.pending_unmaterialized_slots, &slot_idx);
    evict_map_key(&mut heap.imperfect_tsharp_slots, &slot_idx);
}

pub(super) fn clear_all_decoded_slots(
    heap_handle: u64,
    heap: &mut DescriptorHeapState,
    reverse: &mut HashMap<u64, HashSet<(u64, u32)>>,
    heap_topology_epoch: &mut u64,
) {
    if !heap.decoded_guest_slots.is_empty() {
        *heap_topology_epoch = heap_topology_epoch.wrapping_add(1);
        heap.note_decoded_guest_slots_changed();
    }
    for (slot_idx, desc) in heap.decoded_guest_slots.drain() {
        if let Some(res_h) = descriptor_resource_handle(desc) {
            remove_resource_reverse_ref(reverse, res_h, heap_handle, slot_idx);
        }
        heap.dirty_resource_slots.extend([slot_idx]);
    }
    for slot_idx in heap.explicit_null_slots.drain() {
        heap.dirty_resource_slots.extend([slot_idx]);
    }
    heap.uav_image_slots.clear();
    heap.uav_image_stencil_slots.clear();
    heap.uav_image_target_counts.clear();
    heap.pending_storage_companion_slots.clear();
    heap.uav_buffer_slots.clear();
    heap.buffer_slots.clear();
    heap.uncovered_raw_uma_slots.clear();
    heap.pending_uma_image_resources.clear();
    heap.pending_unmaterialized_slots.clear();
    heap.unresolved_guest_slots.clear();
    heap.imperfect_tsharp_slots.clear();
    heap.raw_heap_wp_epoch = None;
}

pub(crate) fn cleanup_removed_descriptor_heap_refs(
    dev: &mut DeviceState,
    heap_handle: u64,
    heap: &DescriptorHeapState,
) {
    dev.bump_heap_topology_epoch();
    for (&slot_idx, &desc) in &heap.decoded_guest_slots {
        if let Some(res_h) = descriptor_resource_handle(desc) {
            remove_resource_reverse_ref(
                &mut dev.resource_to_heap_slots,
                res_h,
                heap_handle,
                slot_idx,
            );
        }
    }
}
