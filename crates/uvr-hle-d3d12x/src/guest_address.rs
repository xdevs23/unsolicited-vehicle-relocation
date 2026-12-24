// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::Arc;

use uvr_gfx_core::GlobalVaTableEntry;

use crate::state::{CbvSrvUavDescriptor, HeapGuestAddressCache, ObjectTables};

#[must_use]
pub(crate) fn descriptor_guest_address(
    tables: &ObjectTables,
    desc: CbvSrvUavDescriptor,
) -> Option<u64> {
    match desc {
        CbvSrvUavDescriptor::Buffer {
            resource_handle,
            offset,
            ..
        } => tables
            .resources
            .get(&resource_handle)
            .map(|res| res.gpu_va)
            .filter(|&base| base != 0)?
            .checked_add(offset),
        CbvSrvUavDescriptor::RawUmaBuffer { gpu_va, .. } => Some(gpu_va),
        CbvSrvUavDescriptor::Image { .. } => None,
    }
}

pub(crate) fn cached_heap_slot_entries(
    tables: &mut ObjectTables,
    heap_handle: u64,
) -> Arc<[GlobalVaTableEntry]> {
    let Some(heap) = tables.descriptor_heaps.get(&heap_handle) else {
        return Arc::from([]);
    };
    let generation = heap.decoded_guest_slots_generation;
    if let Some(cache) = heap.guest_address_cache.as_ref()
        && cache.generation == generation
    {
        return Arc::clone(&cache.entries);
    }
    let mut pairs: Vec<(u32, u64)> = heap
        .decoded_guest_slots
        .iter()
        .filter_map(|(&slot, &desc)| Some((slot, descriptor_guest_address(tables, desc)?)))
        .collect();
    pairs.sort_unstable_by_key(|&(slot, _)| slot);
    let entries: Arc<[GlobalVaTableEntry]> = pairs
        .into_iter()
        .map(|(slot, address)| GlobalVaTableEntry::heap_slot(slot, address))
        .collect();
    if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
        let rebuilds = heap
            .guest_address_cache
            .as_ref()
            .map_or(0, |cache| cache.rebuilds)
            .saturating_add(1);
        heap.guest_address_cache = Some(HeapGuestAddressCache {
            generation,
            entries: Arc::clone(&entries),
            rebuilds,
        });
    }
    entries
}

#[cfg(test)]
#[path = "tests_guest_address.rs"]
pub(crate) mod tests;
