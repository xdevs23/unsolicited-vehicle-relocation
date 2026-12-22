// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_runtime_core::PhysicalPageStore;

use crate::abi::D3D12_RESOURCE_DIMENSION_BUFFER;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::global_va_table::recorded_ops_use_global_va_table;
use crate::queue_ops_query::collect_copy_memory_unmaterialized;
use crate::raw_uma_heap_buffers::{UncoveredHeapStaging, materialize_resource_heap_raw_uma_spans};
use crate::resource_heap_sync::refresh_bound_resource_heaps;
use crate::resource_image_upgrade::resource_needs_image_upgrade;
use crate::resource_materialize::{ensure_resource_backing_gpu, mark_resource_attachment_usage};
use crate::resource_materialize_batch::materialize_resource_batch;
use crate::state::{
    BoundIndexBuffer, BufferSource, CbvSrvUavDescriptor, D3D12XInner, ObjectTables, RecordedCmdOp,
    RecordedDrawState, RecordedIndirectTarget, RootBindingView, RootViewSource,
};

fn collect_root_binding_resources(
    tables: &ObjectTables,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    out: &mut Vec<u64>,
) {
    for view in bindings.root_views {
        if let RootViewSource::Resource { handle, .. } = view.source {
            out.push(handle);
        }
    }
    desc_cache.visit_resource_tables(tables, bindings, live_guest_mem, |desc| match desc {
        CbvSrvUavDescriptor::Buffer {
            resource_handle, ..
        }
        | CbvSrvUavDescriptor::Image {
            resource_handle, ..
        } => out.push(resource_handle),
        CbvSrvUavDescriptor::RawUmaBuffer { .. } => {}
    });
}

fn push_unmaterialized_resource_heap_resources(
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
    handles: &mut Vec<u64>,
) -> Result<(), D3D12XError> {
    let heap_handles =
        refresh_bound_resource_heaps(tables, dev_handle, recorded_ops, live_guest_mem, page_store)?;
    for heap_h in heap_handles {
        if let Some(heap) = tables.descriptor_heaps.get(&heap_h) {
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
    handles: &mut Vec<u64>,
) {
    for &res_h in state.rtv_resources.iter().flatten() {
        mark_resource_attachment_usage(tables, res_h, false);
        handles.push(res_h);
    }
    if let Some(dsv_h) = state.dsv_resource {
        mark_resource_attachment_usage(tables, dsv_h, true);
        handles.push(dsv_h);
    }
    for vb in state.vertex_buffers.iter().flatten() {
        if let BufferSource::Resource { handle, .. } = vb.source {
            handles.push(handle);
        }
    }
    if let Some(BoundIndexBuffer {
        source: BufferSource::Resource { handle, .. },
        ..
    }) = state.index_buffer
    {
        handles.push(handle);
    }
    collect_root_binding_resources(
        tables,
        state.root_bindings(),
        live_guest_mem,
        desc_cache,
        handles,
    );
}

fn collect_indirect_resources(
    tables: &mut ObjectTables,
    indirect: &crate::state::RecordedIndirectState,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    handles: &mut Vec<u64>,
) {
    handles.push(indirect.arg_buffer_resource);
    if let Some(count_res) = indirect.count_buffer_resource {
        handles.push(count_res);
    }
    match &indirect.target {
        RecordedIndirectTarget::Graphics(state) => {
            collect_draw_state_resources(tables, state, live_guest_mem, desc_cache, handles);
        }
        RecordedIndirectTarget::Compute(state) => {
            collect_root_binding_resources(
                tables,
                state.root_bindings(),
                live_guest_mem,
                desc_cache,
                handles,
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
    handles: &mut Vec<u64>,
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
            handles.push(*src_resource);
            handles.push(*dst_resource);
        }
        RecordedCmdOp::CopyBufferToImage(copy) | RecordedCmdOp::CopyImageToBuffer(copy) => {
            handles.push(copy.buffer_resource);
            handles.push(copy.image_resource);
        }
        RecordedCmdOp::CopyImage {
            src_image,
            dst_image,
            ..
        } => {
            handles.push(*src_image);
            handles.push(*dst_image);
        }
        RecordedCmdOp::ClearColor { resource, .. } => {
            mark_resource_attachment_usage(tables, *resource, false);
            handles.push(*resource);
        }
        RecordedCmdOp::FillBuffer { resource, .. }
        | RecordedCmdOp::ResolveQueryData {
            dst_resource: resource,
            ..
        } => {
            handles.push(*resource);
        }
        RecordedCmdOp::ClearDepthStencil { resource, .. } => {
            mark_resource_attachment_usage(tables, *resource, true);
            handles.push(*resource);
        }
        RecordedCmdOp::Draw { state, .. }
        | RecordedCmdOp::DrawIndexed { state, .. }
        | RecordedCmdOp::DispatchMesh { state, .. } => {
            collect_draw_state_resources(tables, state, live_guest_mem, desc_cache, handles);
        }
        RecordedCmdOp::Dispatch(state) => {
            collect_root_binding_resources(
                tables,
                state.root_bindings(),
                live_guest_mem,
                desc_cache,
                handles,
            );
        }
        RecordedCmdOp::ExecuteIndirect(indirect) => {
            collect_indirect_resources(tables, indirect, live_guest_mem, desc_cache, handles);
        }
        RecordedCmdOp::CopyMemoryVa { dst_va, src_va, .. } => {
            collect_copy_memory_unmaterialized(tables, dev_handle, *dst_va, *src_va, handles);
        }
        RecordedCmdOp::MemoryBarrier { .. } | RecordedCmdOp::WriteValue { .. } => {}
    }
}

pub(crate) fn collect_unmaterialized_ops_resources(
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Vec<u64>, D3D12XError> {
    let mut handles = Vec::new();
    let mut desc_cache = DescriptorTableCache::new(tables, dev_handle);
    for op in recorded_ops {
        collect_single_op_resources(
            tables,
            dev_handle,
            op,
            live_guest_mem,
            &mut desc_cache,
            &mut handles,
        );
    }
    push_unmaterialized_global_va_buffers(tables, dev_handle, recorded_ops, &mut handles);
    push_unmaterialized_resource_heap_resources(
        tables,
        dev_handle,
        recorded_ops,
        live_guest_mem,
        page_store,
        &mut handles,
    )?;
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
    Ok(handles)
}

pub(crate) fn materialize_recorded_ops_resources(
    inner: &D3D12XInner,
    dev_handle: u64,
    recorded_ops: Arc<[RecordedCmdOp]>,
    live_guest_mem: bool,
) -> Result<UncoveredHeapStaging, D3D12XError> {
    let pending = inner.tables.collect_unmaterialized_ops(
        dev_handle,
        Arc::clone(&recorded_ops),
        live_guest_mem,
    )?;
    match pending.as_slice() {
        [] => {}
        [handle] => ensure_resource_backing_gpu(inner, *handle)?,
        _ => materialize_resource_batch(inner, pending)?,
    }
    if live_guest_mem {
        materialize_resource_heap_raw_uma_spans(inner, dev_handle, recorded_ops)
    } else {
        Ok(UncoveredHeapStaging::Collect)
    }
}
