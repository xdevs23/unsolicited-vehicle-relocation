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
        let has = |pred: fn(&ResourceHeapSlot) -> bool| {
            slots
                .iter()
                .filter_map(|slot| heap.synced_resources.get(slot))
                .any(pred)
        };
        if has(|s| {
            matches!(
                s,
                ResourceHeapSlot::SampledImage { .. }
                    | ResourceHeapSlot::SampledAndStorageImage { .. }
            )
        }) {
            out.sampled.push(image);
        }
        if has(|s| {
            matches!(
                s,
                ResourceHeapSlot::StorageImage { .. }
                    | ResourceHeapSlot::SampledAndStorageImage { .. }
            )
        }) {
            out.storage.push(image);
        }
    }
    out
}
