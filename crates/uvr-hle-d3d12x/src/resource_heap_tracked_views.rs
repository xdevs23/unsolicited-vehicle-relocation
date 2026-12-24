// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use super::SlotScanCtx;
use crate::abi::{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, descriptor_increment_size};
use crate::state::{CbvSrvUavDescriptor, DescriptorHeapState, DeviceState, ResourceState};

fn collect_tracked_view_slots(
    heap: &DescriptorHeapState,
    views: &HashMap<u64, CbvSrvUavDescriptor>,
    explicit_nulls: &HashSet<u64>,
    inc: u64,
    slot_limit: u32,
) -> (HashMap<u32, CbvSrvUavDescriptor>, HashSet<u32>) {
    let slot_for = |cpu_handle: u64| -> Option<u32> {
        if cpu_handle < heap.cpu_start || cpu_handle >= heap.cpu_end {
            return None;
        }
        let offset = cpu_handle - heap.cpu_start;
        offset
            .is_multiple_of(inc)
            .then(|| u32::try_from(offset / inc).ok())
            .flatten()
            .filter(|&s| s < slot_limit)
    };
    let mut desired_valid = HashMap::new();
    for (&cpu_handle, &desc) in views {
        if let Some(slot_idx) = slot_for(cpu_handle) {
            desired_valid.extend([(slot_idx, desc)]);
        }
    }
    let mut desired_nulls = HashSet::new();
    for &cpu_handle in explicit_nulls {
        if let Some(slot_idx) = slot_for(cpu_handle)
            && !desired_valid.contains_key(&slot_idx)
        {
            desired_nulls.extend([slot_idx]);
        }
    }
    (desired_valid, desired_nulls)
}

pub(in crate::resource_heap_sync) fn refresh_tracked_views_heap(
    heap_handle: u64,
    heap: &mut DescriptorHeapState,
    dev: &mut DeviceState,
    resources: &HashMap<u64, ResourceState>,
    slot_limit: u32,
) {
    if heap.synced_views_generation == Some(dev.cbv_srv_uav_views_generation) {
        return;
    }
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    if inc == 0 {
        return;
    }
    let DeviceState {
        va_map,
        cbv_srv_uav_views,
        explicit_null_cbv_srv_uav_views,
        cbv_srv_uav_views_generation,
        resource_to_heap_slots,
        raw_uma_heap_buffers,
        image_sync,
        storage_companions,
        heap_topology_epoch,
        ..
    } = dev;
    let (desired_valid, desired_nulls) = collect_tracked_view_slots(
        heap,
        cbv_srv_uav_views,
        explicit_null_cbv_srv_uav_views,
        inc,
        slot_limit,
    );
    let stale_slots: Vec<u32> = heap
        .decoded_guest_slots
        .keys()
        .chain(heap.explicit_null_slots.iter())
        .copied()
        .filter(|idx| !desired_valid.contains_key(idx) && !desired_nulls.contains(idx))
        .collect();
    let mut ctx = SlotScanCtx {
        heap_handle,
        heap,
        va_map,
        reverse: resource_to_heap_slots,
        resources,
        raw_uma_pool: raw_uma_heap_buffers,
        image_sync,
        companions: storage_companions,
        heap_topology_epoch,
    };
    for slot_idx in stale_slots {
        ctx.clear_decoded_slot(slot_idx, false, false);
    }
    for (slot_idx, desc) in desired_valid {
        ctx.set_decoded_slot(slot_idx, desc);
    }
    for slot_idx in desired_nulls {
        ctx.clear_decoded_slot(slot_idx, true, false);
    }
    ctx.heap.unresolved_guest_slots.clear();
    ctx.heap.imperfect_tsharp_slots.clear();
    ctx.heap.synced_views_generation = Some(*cbv_srv_uav_views_generation);
}
