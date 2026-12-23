// SPDX-License-Identifier: MIT

#[path = "resource_heap_retire.rs"]
mod retire;
#[path = "resource_heap_scan.rs"]
mod scan;

use std::collections::HashSet;
use std::sync::Arc;

use uvr_gfx_core::{
    GfxError, GpuFeatureFlags, ImageUsageFlags, ImageViewSpec, ResourceHeapSlot, ResourceHeapUpdate,
};
use uvr_runtime_core::PhysicalPageStore;

pub(crate) use self::retire::{
    cleanup_removed_descriptor_heap_refs, collect_gpu_handle_heap_clears,
    commit_cleared_resource_heap_slots, evict_destroyed_resource_from_heaps,
    mark_resource_heap_slots_dirty, retire_gpu_handle_from_resource_heaps,
    track_resource_heap_storage_slots,
};
use self::retire::{clear_all_decoded_slots, remove_synced_slot, set_synced_slot};
use self::scan::{
    descriptor_resource_handle, refresh_live_guest_heap, refresh_tracked_views_heap,
    resource_needs_materialization,
};
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
};
use crate::error::D3D12XError;
use crate::state::{
    CbvSrvUavDescriptor, DescriptorHeapState, ImageDescriptorAccess, ObjectTables, RecordedCmdOp,
    RecordedIndirectTarget,
};
use crate::storage_companion::{can_bind_as_storage, resolve_bound_image, storage_image_resource};
use crate::uma_mirror::UmaStagingView;

fn is_shader_visible_resource_heap(heap: &DescriptorHeapState, dev_handle: u64) -> bool {
    let shader_visible = (heap.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0;
    heap.device_handle == dev_handle
        && heap.desc.heap_type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        && shader_visible
}

fn validate_resource_heap_size(
    num_descriptors: u32,
    max_descriptors: u32,
) -> Result<(), D3D12XError> {
    if max_descriptors > 0 && num_descriptors > max_descriptors {
        return Err(D3D12XError::from(GfxError::InvalidResourceHeapSize {
            descriptor_count: num_descriptors,
            max_count: max_descriptors,
        }));
    }
    Ok(())
}

pub(crate) fn collect_resource_heap_handles(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
) -> Vec<u64> {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return Vec::new();
    };
    if dev.resource_heap_variants.is_empty() {
        return Vec::new();
    }
    let mut seen = HashSet::new();
    let mut ordered = Vec::new();
    for op in recorded_ops {
        let info = match op {
            RecordedCmdOp::Draw { state, .. }
            | RecordedCmdOp::DrawIndexed { state, .. }
            | RecordedCmdOp::DispatchMesh { state, .. } => Some((
                state.bound_resource_heap,
                state.pipeline_digest,
                &state.variant,
            )),
            RecordedCmdOp::Dispatch(state) => Some((
                state.bound_resource_heap,
                state.pipeline_digest,
                &state.variant,
            )),
            RecordedCmdOp::ExecuteIndirect(indirect) => match &indirect.target {
                RecordedIndirectTarget::Graphics(state) => Some((
                    state.bound_resource_heap,
                    state.pipeline_digest,
                    &state.variant,
                )),
                RecordedIndirectTarget::Compute(state) => Some((
                    state.bound_resource_heap,
                    state.pipeline_digest,
                    &state.variant,
                )),
            },
            _ => None,
        };
        let candidate = info.and_then(|(bound_heap, digest, variant)| {
            let heap_h = bound_heap?;
            if seen.contains(&heap_h) {
                return None;
            }
            if !dev.uses_resource_heap_pipeline(digest, variant) {
                return None;
            }
            let valid_heap = tables
                .descriptor_heaps
                .get(&heap_h)
                .is_some_and(|heap| is_shader_visible_resource_heap(heap, dev_handle));
            valid_heap.then_some(heap_h)
        });
        if let Some(heap_h) = candidate
            && seen.insert(heap_h)
        {
            ordered.push(heap_h);
        }
    }
    ordered
}

pub(crate) fn refresh_resource_heap_slots(
    tables: &mut ObjectTables,
    dev_handle: u64,
    heap_handle: u64,
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<(), D3D12XError> {
    let ObjectTables {
        devices,
        resources,
        descriptor_heaps,
        ..
    } = tables;
    let Some(dev) = devices.get_mut(&dev_handle) else {
        return Ok(());
    };
    let Some(heap) = descriptor_heaps.get_mut(&heap_handle) else {
        return Ok(());
    };
    if !is_shader_visible_resource_heap(heap, dev_handle) {
        return Ok(());
    }
    let max_slots = dev
        .gpu_device
        .as_ref()
        .map_or(heap.desc.num_descriptors, |g| {
            g.capabilities().max_resource_heap_descriptors()
        });
    validate_resource_heap_size(heap.desc.num_descriptors, max_slots)?;
    let slot_limit = heap.desc.num_descriptors.min(max_slots);
    if slot_limit == 0 {
        clear_all_decoded_slots(heap_handle, heap, &mut dev.resource_to_heap_slots);
        return Ok(());
    }
    if live_guest_mem && heap.host_alloc.is_some() {
        refresh_live_guest_heap(heap_handle, heap, dev, resources, slot_limit, page_store)?;
    } else {
        refresh_tracked_views_heap(heap_handle, heap, dev, resources, slot_limit);
    }
    Ok(())
}

pub(crate) fn refresh_bound_resource_heaps(
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Vec<u64>, D3D12XError> {
    let handles = collect_resource_heap_handles(tables, dev_handle, recorded_ops);
    for &heap_handle in &handles {
        refresh_resource_heap_slots(tables, dev_handle, heap_handle, live_guest_mem, page_store)?;
    }
    Ok(handles)
}

fn resolve_image_heap_slot(
    tables: &ObjectTables,
    dev_handle: u64,
    resource_handle: u64,
    access: ImageDescriptorAccess,
    view: Option<ImageViewSpec>,
) -> Option<ResourceHeapSlot> {
    let res = tables.resources.get(&resource_handle)?;
    match access {
        ImageDescriptorAccess::Srv => {
            let (image, view) = resolve_bound_image(tables, resource_handle, false, view)?;
            Some(ResourceHeapSlot::SampledImage { image, view })
        }
        ImageDescriptorAccess::Uav => {
            let (image, view) = resolve_bound_image(tables, resource_handle, true, view)?;
            let denies_sampling = (res.desc.flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != 0;
            Some(if denies_sampling {
                ResourceHeapSlot::StorageImage { image, view }
            } else {
                ResourceHeapSlot::SampledAndStorageImage {
                    image,
                    storage_image: image,
                    view,
                }
            })
        }
        ImageDescriptorAccess::RawTSharp => {
            let sampled = res
                .gpu_image
                .filter(|_| res.gpu_image_usage.contains(ImageUsageFlags::SAMPLED));
            let storage = tables
                .devices
                .get(&dev_handle)
                .filter(|dev| can_bind_as_storage(res, &dev.depth_aliases))
                .and_then(|_| resolve_bound_image(tables, resource_handle, true, view));
            match (sampled, storage) {
                (Some(image), Some((storage_image, _))) => {
                    Some(ResourceHeapSlot::SampledAndStorageImage {
                        image,
                        storage_image,
                        view,
                    })
                }
                (Some(image), None) => Some(ResourceHeapSlot::SampledImage { image, view }),
                (None, Some((image, view))) => Some(ResourceHeapSlot::StorageImage { image, view }),
                (None, None) => None,
            }
        }
    }
}

pub(crate) fn resolve_resource_heap_slot(
    tables: &ObjectTables,
    dev_handle: u64,
    uma_staging: Option<UmaStagingView<'_>>,
    desc: CbvSrvUavDescriptor,
) -> ResourceHeapSlot {
    match desc {
        CbvSrvUavDescriptor::Buffer {
            resource_handle,
            offset,
            size,
            element,
            ..
        } => {
            let Some(res) = tables.resources.get(&resource_handle) else {
                return ResourceHeapSlot::Empty;
            };
            let Some(buffer) = res.gpu_buffer else {
                return ResourceHeapSlot::Empty;
            };
            let remaining = res.byte_size.saturating_sub(offset).max(1);
            let range = if size == 0 {
                remaining
            } else {
                size.min(remaining).max(1)
            };
            ResourceHeapSlot::Buffer {
                buffer,
                offset,
                range,
                element,
            }
        }
        CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va,
            size,
            element,
            ..
        } => {
            let resolved = tables
                .devices
                .get(&dev_handle)
                .and_then(|dev| dev.raw_uma_heap_buffers.resolve(gpu_va, size))
                .or_else(|| uma_staging.and_then(|s| s.resolve(gpu_va, size)));
            let Some((buffer, offset)) = resolved else {
                return ResourceHeapSlot::Empty;
            };
            ResourceHeapSlot::Buffer {
                buffer,
                offset,
                range: size.max(1),
                element,
            }
        }
        CbvSrvUavDescriptor::Image {
            resource_handle,
            access,
            view,
        } => resolve_image_heap_slot(tables, dev_handle, resource_handle, access, view)
            .unwrap_or(ResourceHeapSlot::Empty),
    }
}

pub(crate) fn collect_resource_heap_diff(
    tables: &ObjectTables,
    dev_handle: u64,
    heap: &DescriptorHeapState,
    descriptor_count: u32,
    uma_staging: Option<UmaStagingView<'_>>,
) -> (Vec<ResourceHeapUpdate>, HashSet<u32>) {
    let mut candidates: Vec<u32> = Vec::with_capacity(
        heap.dirty_resource_slots.len()
            + heap.pending_unmaterialized_slots.len()
            + heap.uncovered_raw_uma_slots.len(),
    );
    candidates.extend(heap.dirty_resource_slots.iter().copied());
    candidates.extend(heap.pending_unmaterialized_slots.iter().copied());
    candidates.extend(heap.uncovered_raw_uma_slots.iter().copied());
    candidates.sort_unstable();
    candidates.dedup();

    let mut updates = Vec::new();
    let mut still_pending = HashSet::new();
    for slot_idx in candidates {
        if slot_idx >= descriptor_count {
            continue;
        }
        if let Some(&desc) = heap.decoded_guest_slots.get(&slot_idx) {
            let desired = resolve_resource_heap_slot(tables, dev_handle, uma_staging, desc);
            match desired {
                ResourceHeapSlot::Empty => {
                    if heap
                        .synced_resources
                        .get(&slot_idx)
                        .is_some_and(|s| *s != ResourceHeapSlot::Empty)
                    {
                        updates.push(ResourceHeapUpdate {
                            index: slot_idx,
                            slot: ResourceHeapSlot::Empty,
                        });
                    }
                    let target_res = match desc {
                        CbvSrvUavDescriptor::Image {
                            resource_handle,
                            access: ImageDescriptorAccess::Uav,
                            ..
                        } => Some(storage_image_resource(tables, resource_handle)),
                        _ => descriptor_resource_handle(desc),
                    };
                    if target_res
                        .and_then(|res_h| tables.resources.get(&res_h))
                        .is_some_and(resource_needs_materialization)
                    {
                        still_pending.extend([slot_idx]);
                    }
                }
                slot => {
                    if heap.synced_resources.get(&slot_idx) != Some(&slot) {
                        updates.push(ResourceHeapUpdate {
                            index: slot_idx,
                            slot,
                        });
                    }
                }
            }
        } else if heap.explicit_null_slots.contains(&slot_idx) {
            if heap.synced_resources.get(&slot_idx) != Some(&ResourceHeapSlot::Empty) {
                updates.push(ResourceHeapUpdate {
                    index: slot_idx,
                    slot: ResourceHeapSlot::Empty,
                });
            }
        } else if heap
            .synced_resources
            .get(&slot_idx)
            .is_some_and(|s| *s != ResourceHeapSlot::Empty)
        {
            updates.push(ResourceHeapUpdate {
                index: slot_idx,
                slot: ResourceHeapSlot::Empty,
            });
        }
    }
    (updates, still_pending)
}

fn ensure_heap_refreshed_for_sync(
    tables: &mut ObjectTables,
    dev_handle: u64,
    heap_handle: u64,
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<(), D3D12XError> {
    let needs_refresh = tables
        .descriptor_heaps
        .get(&heap_handle)
        .is_some_and(|heap| {
            if live_guest_mem && heap.host_alloc.is_some() {
                !heap.raw_heap_shadow_initialized
            } else {
                tables.devices.get(&dev_handle).is_some_and(|dev| {
                    heap.synced_views_generation != Some(dev.cbv_srv_uav_views_generation)
                })
            }
        });
    if needs_refresh {
        refresh_resource_heap_slots(tables, dev_handle, heap_handle, live_guest_mem, page_store)?;
    }
    Ok(())
}

pub(crate) fn sync_bound_resource_heaps(
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    uma_staging: Option<UmaStagingView<'_>>,
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<(), D3D12XError> {
    let Some(gpu_dev) = tables.gpu_device_for(dev_handle) else {
        return Ok(());
    };
    if !gpu_dev
        .capabilities()
        .features
        .contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING)
    {
        return Ok(());
    }
    let max_descriptors = gpu_dev.capabilities().max_resource_heap_descriptors();
    if max_descriptors == 0 {
        return Ok(());
    }
    let heap_handles = collect_resource_heap_handles(tables, dev_handle, recorded_ops);
    if heap_handles.is_empty() {
        return Ok(());
    }

    for heap_handle in heap_handles {
        let Some((num_descriptors, existing_set)) =
            tables.descriptor_heaps.get(&heap_handle).and_then(|heap| {
                is_shader_visible_resource_heap(heap, dev_handle)
                    .then_some((heap.desc.num_descriptors, heap.gpu_resource_heap_set))
            })
        else {
            continue;
        };
        validate_resource_heap_size(num_descriptors, max_descriptors)?;
        let descriptor_count = num_descriptors.max(1);

        let set_handle = if let Some(handle) = existing_set {
            handle
        } else {
            let created = gpu_dev
                .create_resource_heap_set(descriptor_count)
                .map_err(D3D12XError::from)?;
            if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
                heap.gpu_device = Some(Arc::clone(&gpu_dev));
                heap.gpu_resource_heap_set = Some(created);
                heap.dirty_resource_slots
                    .extend(heap.decoded_guest_slots.keys().copied());
                heap.dirty_resource_slots
                    .extend(heap.explicit_null_slots.iter().copied());
            }
            created
        };

        ensure_heap_refreshed_for_sync(
            tables,
            dev_handle,
            heap_handle,
            live_guest_mem,
            page_store,
        )?;
        let (updates, still_pending) = tables
            .descriptor_heaps
            .get(&heap_handle)
            .map(|heap| {
                collect_resource_heap_diff(tables, dev_handle, heap, descriptor_count, uma_staging)
            })
            .unwrap_or_default();

        if !updates.is_empty() {
            gpu_dev
                .update_resource_heap_set(set_handle, &updates)
                .map_err(D3D12XError::from)?;
            if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
                for update in updates {
                    if update.slot == ResourceHeapSlot::Empty {
                        if heap.explicit_null_slots.contains(&update.index) {
                            set_synced_slot(heap, update.index, ResourceHeapSlot::Empty);
                        } else {
                            remove_synced_slot(heap, update.index);
                        }
                    } else {
                        set_synced_slot(heap, update.index, update.slot);
                    }
                }
            }
        }
        if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_handle) {
            heap.dirty_resource_slots.clear();
            heap.pending_unmaterialized_slots = still_pending;
        }
    }
    Ok(())
}
