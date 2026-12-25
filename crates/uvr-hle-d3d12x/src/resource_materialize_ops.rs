// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::sync::Arc;

use uvr_runtime_core::{PhysicalPageStore, SubmitSubStage};

use crate::abi::D3D12_RESOURCE_DIMENSION_BUFFER;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::global_va_table::recorded_ops_use_global_va_table;
use crate::queue_ops_query::collect_copy_memory_unmaterialized;
use crate::raw_uma_bindings::{BoundRawUmaSlices, raw_descriptor_offset_align};
use crate::raw_uma_heap_buffers::{UncoveredHeapStaging, materialize_resource_heap_raw_uma_spans};
use crate::resource_heap_sync::{refresh_bound_resource_heaps, track_resource_heap_storage_slots};
use crate::resource_image_upgrade::resource_needs_image_upgrade;
use crate::resource_materialize::ensure_resource_backing_gpu;
use crate::resource_materialize_batch::materialize_resource_batch;
use crate::state::{
    BoundIndexBuffer, BufferSource, CbvSrvUavDescriptor, D3D12XInner, ImageDescriptorAccess,
    ObjectTables, RecordedCmdOp, RecordedDrawState, RecordedIndirectTarget, RootBindingView,
    RootViewSource,
};
use crate::state_services::D3D12XServices;
use crate::storage_companion::{
    CompanionPlane, ensure_storage_companion, needs_storage_companion, viewed_plane,
};
use crate::uma_readability::LiveUmaReadabilityMap;

pub(crate) fn mark_resource_attachment_usage(
    tables: &mut ObjectTables,
    resource_handle: u64,
    is_dsv: bool,
) {
    let newly_dsv = tables.resources.get_mut(&resource_handle).and_then(|res| {
        if is_dsv {
            let was_dsv = res.backing_flags.used_as_dsv();
            res.backing_flags.set_used_as_dsv();
            (!was_dsv).then_some(res.device_handle)
        } else {
            res.backing_flags.set_used_as_rtv();
            None
        }
    });
    if let Some(dev_handle) = newly_dsv {
        track_resource_heap_storage_slots(tables, dev_handle, resource_handle);
    }
}

pub(crate) struct UnmaterializedOps {
    pub(crate) resource_handles: Vec<u64>,
    pub(crate) uncovered_raw_slices: Vec<(u64, u64)>,
}

struct CollectedOpResources {
    handles: Vec<u64>,
    storage_images: Vec<(u64, CompanionPlane)>,
    raw_slices: BoundRawUmaSlices,
}

fn collect_root_binding_resources(
    tables: &ObjectTables,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    out: &mut CollectedOpResources,
) {
    out.raw_slices.push_root_views(bindings);
    for view in bindings.root_views {
        if let RootViewSource::Resource { handle, .. } = view.source {
            out.handles.push(handle);
        }
    }
    desc_cache.visit_resource_tables(tables, bindings, live_guest_mem, |desc| match desc {
        CbvSrvUavDescriptor::Buffer {
            resource_handle, ..
        } => out.handles.push(resource_handle),
        CbvSrvUavDescriptor::Image {
            resource_handle,
            access,
            view,
        } => {
            out.handles.push(resource_handle);
            if access == ImageDescriptorAccess::Uav {
                let plane = viewed_plane(tables, resource_handle, view.map(|spec| spec.format));
                out.storage_images.push((resource_handle, plane));
            }
        }
        CbvSrvUavDescriptor::RawUmaBuffer { .. } => out.raw_slices.push_descriptor(desc),
    });
}

fn push_unmaterialized_resource_heap_resources(
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
    handles: &mut Vec<u64>,
    storage_images: &mut Vec<(u64, CompanionPlane)>,
) -> Result<(), D3D12XError> {
    let heap_handles =
        refresh_bound_resource_heaps(tables, dev_handle, recorded_ops, live_guest_mem, page_store)?;
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        for &heap_h in &heap_handles {
            if dev.raw_uma_heap_buffers.note_heap_bound(heap_h) {
                dev.bump_heap_topology_epoch();
            }
        }
    }
    let mut stored_views = Vec::new();
    for heap_h in heap_handles {
        if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_h) {
            let pending_slots = std::mem::take(&mut heap.pending_storage_companion_slots);
            stored_views.extend(
                pending_slots
                    .into_iter()
                    .filter_map(|slot_idx| heap.uav_image_target(slot_idx)),
            );
            for &slot_idx in &heap.pending_unmaterialized_slots {
                if let Some(&desc) = heap.decoded_guest_slots.get(&slot_idx) {
                    match desc {
                        CbvSrvUavDescriptor::Buffer {
                            resource_handle, ..
                        }
                        | CbvSrvUavDescriptor::Image {
                            resource_handle, ..
                        } => handles.push(resource_handle),
                        CbvSrvUavDescriptor::RawUmaBuffer { .. } => {}
                    }
                }
            }
        }
    }
    storage_images.extend(
        stored_views
            .into_iter()
            .map(|(resource, format)| (resource, viewed_plane(tables, resource, format))),
    );
    Ok(())
}

fn push_unmaterialized_global_va_buffers(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    handles: &mut Vec<u64>,
) {
    if !recorded_ops_use_global_va_table(tables, dev_handle, recorded_ops) {
        return;
    }
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return;
    };
    for (entry, _) in dev.va_map.all_entries() {
        if entry.buffer.is_none()
            && tables
                .resources
                .get(&entry.resource_handle)
                .is_some_and(|r| r.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
        {
            handles.push(entry.resource_handle);
        }
    }
}

fn collect_draw_state_resources(
    tables: &mut ObjectTables,
    state: &RecordedDrawState,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    out: &mut CollectedOpResources,
) {
    for &res_h in state.rtv_resources.iter().flatten() {
        mark_resource_attachment_usage(tables, res_h, false);
        out.handles.push(res_h);
    }
    if let Some(dsv_h) = state.dsv_resource {
        mark_resource_attachment_usage(tables, dsv_h, true);
        out.handles.push(dsv_h);
    }
    out.raw_slices.push_draw_streams(state);
    for vb in state.vertex_buffers.iter().flatten() {
        if let BufferSource::Resource { handle, .. } = vb.source {
            out.handles.push(handle);
        }
    }
    if let Some(BoundIndexBuffer {
        source: BufferSource::Resource { handle, .. },
        ..
    }) = state.index_buffer
    {
        out.handles.push(handle);
    }
    collect_root_binding_resources(
        tables,
        state.root_bindings(),
        live_guest_mem,
        desc_cache,
        out,
    );
}

fn collect_indirect_resources(
    tables: &mut ObjectTables,
    indirect: &crate::state::RecordedIndirectState,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    out: &mut CollectedOpResources,
) {
    out.handles.push(indirect.arg_buffer_resource);
    if let Some(count_res) = indirect.count_buffer_resource {
        out.handles.push(count_res);
    }
    match &indirect.target {
        RecordedIndirectTarget::Graphics(state) => {
            collect_draw_state_resources(tables, state, live_guest_mem, desc_cache, out);
        }
        RecordedIndirectTarget::Compute(state) => {
            collect_root_binding_resources(
                tables,
                state.root_bindings(),
                live_guest_mem,
                desc_cache,
                out,
            );
        }
    }
}

fn collect_single_op_resources(
    tables: &mut ObjectTables,
    dev_handle: u64,
    op: &RecordedCmdOp,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    out: &mut CollectedOpResources,
) {
    match op {
        RecordedCmdOp::CopyBufferRegion {
            dst_resource,
            src_resource,
            ..
        }
        | RecordedCmdOp::CopyResource {
            dst_resource,
            src_resource,
        }
        | RecordedCmdOp::ResolveSubresource {
            dst_resource,
            src_resource,
            ..
        } => {
            out.handles.push(*src_resource);
            out.handles.push(*dst_resource);
        }
        RecordedCmdOp::CopyBufferToImage(copy) | RecordedCmdOp::CopyImageToBuffer(copy) => {
            out.handles.push(copy.buffer_resource);
            out.handles.push(copy.image_resource);
        }
        RecordedCmdOp::CopyImage {
            src_image,
            dst_image,
            ..
        } => {
            out.handles.push(*src_image);
            out.handles.push(*dst_image);
        }
        RecordedCmdOp::ClearColor {
            resource,
            view_format,
            ..
        } => {
            mark_resource_attachment_usage(tables, *resource, false);
            out.handles.push(*resource);
            let plane = viewed_plane(tables, *resource, Some(*view_format));
            out.storage_images.push((*resource, plane));
        }
        RecordedCmdOp::FillBuffer { resource, .. }
        | RecordedCmdOp::ResolveQueryData {
            dst_resource: resource,
            ..
        } => {
            out.handles.push(*resource);
        }
        RecordedCmdOp::ClearDepthStencil { resource, .. } => {
            mark_resource_attachment_usage(tables, *resource, true);
            out.handles.push(*resource);
        }
        RecordedCmdOp::Draw { state, .. }
        | RecordedCmdOp::DrawIndexed { state, .. }
        | RecordedCmdOp::DispatchMesh { state, .. } => {
            collect_draw_state_resources(tables, state, live_guest_mem, desc_cache, out);
        }
        RecordedCmdOp::Dispatch(state) => {
            collect_root_binding_resources(
                tables,
                state.root_bindings(),
                live_guest_mem,
                desc_cache,
                out,
            );
        }
        RecordedCmdOp::ExecuteIndirect(indirect) => {
            collect_indirect_resources(tables, indirect, live_guest_mem, desc_cache, out);
        }
        RecordedCmdOp::CopyMemoryVa { dst_va, src_va, .. } => {
            collect_copy_memory_unmaterialized(
                tables,
                dev_handle,
                *dst_va,
                *src_va,
                &mut out.handles,
            );
        }
        RecordedCmdOp::MemoryBarrier { .. }
        | RecordedCmdOp::WriteValue { .. }
        | RecordedCmdOp::WaitMemory { .. } => {}
    }
}

pub(crate) fn collect_unmaterialized_ops_resources(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
    mapped: Option<&uvr_guest_mem::ReadableVmaMap>,
) -> Result<UnmaterializedOps, D3D12XError> {
    let descriptor_align = tables
        .gpu_device_for(dev_handle)
        .map_or(1, |gpu| raw_descriptor_offset_align(gpu.capabilities()));
    let mut collected = CollectedOpResources {
        handles: Vec::new(),
        storage_images: Vec::new(),
        raw_slices: BoundRawUmaSlices::new(descriptor_align),
    };
    let mut desc_cache = DescriptorTableCache::new(tables, dev_handle);
    for op in recorded_ops {
        collect_single_op_resources(
            tables,
            dev_handle,
            op,
            live_guest_mem,
            &mut desc_cache,
            &mut collected,
        );
    }
    let CollectedOpResources {
        mut handles,
        mut storage_images,
        raw_slices,
    } = collected;
    push_unmaterialized_global_va_buffers(tables, dev_handle, recorded_ops, &mut handles);
    push_unmaterialized_resource_heap_resources(
        tables,
        dev_handle,
        recorded_ops,
        live_guest_mem,
        page_store,
        &mut handles,
        &mut storage_images,
    )?;
    let mut seen_storage = HashSet::new();
    storage_images.retain(|&(resource, plane)| {
        seen_storage.insert((resource, plane)) && needs_storage_companion(tables, resource, plane)
    });
    for (resource, plane) in storage_images {
        handles.extend(ensure_storage_companion(services, tables, resource, plane));
    }
    handles.retain(|h| {
        tables.resources.get(h).is_some_and(|r| {
            r.gpu_device.is_some()
                && !r.backing_flags.backing_failed()
                && ((r.gpu_buffer.is_none() && r.gpu_image.is_none())
                    || resource_needs_image_upgrade(r))
        })
    });
    handles.sort_unstable();
    handles.dedup();
    let uncovered_raw_slices = match tables.devices.get_mut(&dev_handle) {
        Some(dev) if live_guest_mem => {
            raw_slices.into_uncovered(&mut dev.raw_uma_heap_buffers, mapped, Some(&dev.va_map))
        }
        _ => Vec::new(),
    };
    Ok(UnmaterializedOps {
        resource_handles: handles,
        uncovered_raw_slices,
    })
}

pub(crate) fn materialize_recorded_ops_resources(
    inner: &D3D12XInner,
    dev_handle: u64,
    recorded_ops: Arc<[RecordedCmdOp]>,
    live_guest_mem: bool,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<UncoveredHeapStaging, D3D12XError> {
    let detail = readability.profile().detail();
    let UnmaterializedOps {
        resource_handles: pending,
        uncovered_raw_slices,
    } = detail.time(SubmitSubStage::MaterializeScanOps, || {
        inner.tables.collect_unmaterialized_ops(
            dev_handle,
            Arc::clone(&recorded_ops),
            live_guest_mem,
            readability.shared_page_store(inner),
            readability.page_store_map().cloned(),
        )
    })?;
    detail.time(SubmitSubStage::MaterializeAllocBuffers, || {
        match pending.as_slice() {
            [] => Ok(()),
            [handle] => ensure_resource_backing_gpu(inner, *handle),
            _ => materialize_resource_batch(inner, pending),
        }
    })?;
    if live_guest_mem {
        materialize_resource_heap_raw_uma_spans(
            inner,
            dev_handle,
            recorded_ops,
            uncovered_raw_slices,
            readability,
        )
    } else {
        Ok(UncoveredHeapStaging::Collect)
    }
}
