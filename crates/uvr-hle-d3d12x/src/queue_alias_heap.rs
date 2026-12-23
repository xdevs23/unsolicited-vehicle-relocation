// SPDX-License-Identifier: MIT

use uvr_gfx_core::{ImageHandle, ResourceHeapSetHandle, ResourceHeapSlot};

use crate::depth_color_alias::DepthColorAliasTracker;
use crate::state::ObjectTables;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HeapScopeAccess {
    pub(super) set: ResourceHeapSetHandle,
    pub(super) reads_sampled: bool,
    pub(super) writes_storage: bool,
}

#[derive(Default)]
pub(super) struct HeapPairedImages {
    pub(super) sampled: Vec<ImageHandle>,
    pub(super) storage: Vec<ImageHandle>,
}

pub(super) fn collect_heap_images(
    tables: &ObjectTables,
    dev_handle: u64,
    tracker: &DepthColorAliasTracker,
    set: ResourceHeapSetHandle,
) -> HeapPairedImages {
    let Some(heap) = tables
        .descriptor_heaps
        .values()
        .find(|heap| heap.device_handle == dev_handle && heap.gpu_resource_heap_set == Some(set))
    else {
        return HeapPairedImages::default();
    };
    let mut out = HeapPairedImages::default();
    for image in tracker.paired_images() {
        let Some(slots) = heap.image_to_synced_slots.get(&image) else {
            continue;
        };
        let has_sampled = slots
            .iter()
            .filter_map(|slot_idx| heap.synced_resources.get(slot_idx).copied())
            .any(|slot| slot.sampled_image() == Some(image));
        let has_storage_writer = slots.iter().any(|slot_idx| {
            heap.uav_image_slots.contains_key(slot_idx)
                && heap
                    .synced_resources
                    .get(slot_idx)
                    .copied()
                    .and_then(ResourceHeapSlot::storage_image)
                    == Some(image)
        });
        if has_sampled {
            out.sampled.push(image);
        }
        if has_storage_writer {
            out.storage.push(image);
        }
    }
    out
}
