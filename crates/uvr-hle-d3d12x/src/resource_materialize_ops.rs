// SPDX-License-Identifier: MIT

use crate::descriptor_table_cache::DescriptorTableCache;
use crate::error::D3D12XError;
use crate::resource_image_upgrade::resource_needs_image_upgrade;
use crate::resource_materialize::{ensure_resource_backing_gpu, mark_resource_attachment_usage};
use crate::state::{
    BoundIndexBuffer, BufferSource, CbvSrvUavDescriptor, D3D12XInner, ObjectTables, RecordedCmdOp,
    RootBindingView, RootViewSource, TableScanLimit,
};

fn collect_root_binding_resources(
    tables: &ObjectTables,
    dev_handle: u64,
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
    let slot_limit = match tables.effective_table_slot_limit(
        dev_handle,
        bindings.pipeline_digest,
        bindings.variant,
    ) {
        TableScanLimit::Skip => return,
        TableScanLimit::Bounded(n) => Some(n),
        TableScanLimit::Unbounded => None,
    };
    for &(_, base_gpu_handle) in bindings.root_tables {
        let descriptors =
            desc_cache.get_or_scan(tables, base_gpu_handle, live_guest_mem, slot_limit);
        for &(_, desc) in descriptors.as_ref() {
            match desc {
                CbvSrvUavDescriptor::Buffer {
                    resource_handle, ..
                }
                | CbvSrvUavDescriptor::Image {
                    resource_handle, ..
                } => out.push(resource_handle),
                CbvSrvUavDescriptor::RawUmaBuffer { .. } => {}
            }
        }
    }
}

fn collect_unmaterialized_ops_resources(
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
) -> Vec<u64> {
    let mut handles = Vec::new();
    let mut desc_cache = DescriptorTableCache::new(tables, dev_handle);
    for op in recorded_ops {
        match op {
            RecordedCmdOp::CopyBufferRegion {
                dst_resource,
                src_resource,
                ..
            }
            | RecordedCmdOp::CopyResource {
                dst_resource,
                src_resource,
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
            RecordedCmdOp::ClearDepthStencil { resource, .. } => {
                mark_resource_attachment_usage(tables, *resource, true);
                handles.push(*resource);
            }
            RecordedCmdOp::Draw { state, .. } | RecordedCmdOp::DrawIndexed { state, .. } => {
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
                    dev_handle,
                    state.root_bindings(),
                    live_guest_mem,
                    &mut desc_cache,
                    &mut handles,
                );
            }
            RecordedCmdOp::Dispatch(state) => {
                collect_root_binding_resources(
                    tables,
                    dev_handle,
                    state.root_bindings(),
                    live_guest_mem,
                    &mut desc_cache,
                    &mut handles,
                );
            }
            RecordedCmdOp::MemoryBarrier { .. } | RecordedCmdOp::WriteValue { .. } => {}
        }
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
    handles
}

pub(crate) fn materialize_recorded_ops_resources(
    inner: &D3D12XInner,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
) -> Result<(), D3D12XError> {
    let pending = {
        let mut tables = inner.lock_tables()?;
        collect_unmaterialized_ops_resources(&mut tables, dev_handle, recorded_ops, live_guest_mem)
    };
    for handle in pending {
        ensure_resource_backing_gpu(inner, handle)?;
    }
    Ok(())
}
