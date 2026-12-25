// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use uvr_gfx_core::BufferHandle;

use super::{BoundSpanCap, EvictionCacheKey, RawUmaHeapBufferPool};
use crate::buffer_sync_state::BufferSyncState;
use crate::resource_heap_sync::retire_gpu_buffers_from_resource_heaps;
use crate::state::{
    CbvSrvUavDescriptor, DescriptorHeapState, DeviceState, ObjectTables, evict_map_key,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeapSpanRoom {
    pub(crate) cap: BoundSpanCap,
    pub(crate) incoming_bytes: u64,
}

impl HeapSpanRoom {
    const fn target_bytes(self) -> u64 {
        match self.cap {
            BoundSpanCap::KeepRecentFrames {
                vram_share_bytes, ..
            } => vram_share_bytes.saturating_sub(self.incoming_bytes),
            BoundSpanCap::KeepCurrentSubmit => 0,
        }
    }
}

pub(super) fn buffer_has_gpu_only_contents(
    buffer_sync: &HashMap<BufferHandle, BufferSyncState>,
    buffer: BufferHandle,
) -> bool {
    buffer_sync
        .get(&buffer)
        .is_some_and(|sync| !sync.gpu_diverged_pages.is_empty())
}

fn has_gpu_only_contents(dev: &DeviceState, buffer: BufferHandle) -> bool {
    buffer_has_gpu_only_contents(&dev.buffer_sync, buffer)
}

fn eviction_cache_key(tables: &ObjectTables, dev_handle: u64) -> Option<EvictionCacheKey> {
    let dev = tables.devices.get(&dev_handle)?;
    let pool = &dev.raw_uma_heap_buffers;
    Some(EvictionCacheKey {
        frame: pool.frame(),
        span_epoch: pool.span_epoch(),
        eviction_state_epoch: pool.eviction_state_epoch(),
        heap_topology_epoch: dev.heap_topology_epoch,
    })
}

fn referenced_heap_buffers(tables: &ObjectTables, dev_handle: u64) -> HashSet<BufferHandle> {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return HashSet::new();
    };
    let pool = &dev.raw_uma_heap_buffers;
    let bound_spans: HashSet<_> = tables
        .descriptor_heaps
        .iter()
        .filter(|&(&heap_handle, heap)| {
            heap.device_handle == dev_handle && pool.is_heap_recently_bound(heap_handle)
        })
        .flat_map(|(_, heap)| heap.decoded_guest_slots.values())
        .filter_map(|desc| match *desc {
            CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. } => {
                pool.resolve_span(gpu_va, size)
            }
            CbvSrvUavDescriptor::Buffer { .. } | CbvSrvUavDescriptor::Image { .. } => None,
        })
        .collect();
    bound_spans
        .iter()
        .map(|span| {
            pool.largest_enclosing_span(span)
                .filter(|_| !has_gpu_only_contents(dev, span.buffer))
                .map_or(span.buffer, |enclosing| enclosing.buffer)
        })
        .collect()
}

fn synced_slots_for(heap: &DescriptorHeapState, evicted: &[BufferHandle]) -> Vec<u32> {
    evicted
        .iter()
        .filter_map(|buffer| heap.buffer_to_synced_slots.get(buffer))
        .flatten()
        .copied()
        .collect()
}

fn requeue_dirty_slots(
    heap: &mut DescriptorHeapState,
    pool: &mut RawUmaHeapBufferPool,
    synced_slots: &[u32],
) {
    heap.dirty_resource_slots
        .extend(synced_slots.iter().copied());
    for &slot_idx in &heap.dirty_resource_slots {
        let Some(&CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, size, .. }) =
            heap.decoded_guest_slots.get(&slot_idx)
        else {
            continue;
        };
        if pool.mark_in_resource_heap(gpu_va, size).is_none() {
            heap.uncovered_raw_uma_slots.extend([slot_idx]);
        }
    }
}

pub(crate) fn release_raw_uma_spans_batch(
    tables: &mut ObjectTables,
    dev_handle: u64,
    evicted: &[BufferHandle],
) {
    if evicted.is_empty() {
        return;
    }
    let affected: Vec<(u64, Vec<u32>)> = tables
        .descriptor_heaps
        .iter()
        .filter(|(_, heap)| heap.device_handle == dev_handle)
        .map(|(&heap_handle, heap)| (heap_handle, synced_slots_for(heap, evicted)))
        .collect();
    if let Some(gpu_dev) = tables
        .devices
        .get(&dev_handle)
        .and_then(|dev| dev.gpu_device.as_ref().map(Arc::clone))
    {
        retire_gpu_buffers_from_resource_heaps(tables, dev_handle, gpu_dev.as_ref(), evicted);
    }
    let ObjectTables {
        devices,
        descriptor_heaps,
        ..
    } = tables;
    let Some(dev) = devices.get_mut(&dev_handle) else {
        return;
    };
    for (heap_handle, synced_slots) in &affected {
        if let Some(heap) = descriptor_heaps.get_mut(heap_handle) {
            requeue_dirty_slots(heap, &mut dev.raw_uma_heap_buffers, synced_slots);
        }
    }
    for buffer in evicted {
        evict_map_key(&mut dev.buffer_refcounts, buffer);
        evict_map_key(&mut dev.buffer_sync, buffer);
        dev.evict_buffer_bda(*buffer);
    }
}

pub(crate) fn filter_global_va_deferred(
    tables: &mut ObjectTables,
    dev_handle: u64,
    buffers: Vec<BufferHandle>,
) -> Vec<BufferHandle> {
    if buffers.is_empty() {
        return buffers;
    }
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return buffers;
    };
    let Some(gpu_dev) = dev.gpu_device.as_ref().map(Arc::clone) else {
        return buffers;
    };
    buffers
        .into_iter()
        .filter(|&buf| {
            !dev.global_va_table
                .maybe_defer_destroy(gpu_dev.as_ref(), buf)
        })
        .collect()
}

pub(crate) fn release_evicted_raw_uma_buffers(
    tables: &mut ObjectTables,
    dev_handle: u64,
    evicted: &[BufferHandle],
) {
    release_raw_uma_spans_batch(tables, dev_handle, evicted);
}

pub(crate) fn evict_heap_spans_for(
    tables: &mut ObjectTables,
    dev_handle: u64,
    room: HeapSpanRoom,
) -> Vec<BufferHandle> {
    let target_bytes = room.target_bytes();
    let Some(cache_key) = eviction_cache_key(tables, dev_handle) else {
        return Vec::new();
    };
    if tables.devices.get(&dev_handle).is_none_or(|dev| {
        dev.raw_uma_heap_buffers.resident_bytes() <= target_bytes
            || dev
                .raw_uma_heap_buffers
                .is_fruitless_eviction_cached(cache_key)
    }) {
        return Vec::new();
    }
    let referenced = referenced_heap_buffers(tables, dev_handle);
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return Vec::new();
    };
    let buffer_sync = &dev.buffer_sync;
    let (evicted, blocked_by_current_submit) = dev
        .raw_uma_heap_buffers
        .evict_unreferenced_heap_spans(&referenced, target_bytes, |buf| {
            !buffer_has_gpu_only_contents(buffer_sync, buf)
        });
    if evicted.is_empty() {
        dev.raw_uma_heap_buffers
            .record_fruitless_eviction(cache_key, blocked_by_current_submit);
        return Vec::new();
    }
    release_evicted_raw_uma_buffers(tables, dev_handle, &evicted);
    evicted
}

#[cfg(test)]
#[path = "tests_raw_uma_heap_release.rs"]
mod tests;
