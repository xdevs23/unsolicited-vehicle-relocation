// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use crate::descriptor_table_cache::DescriptorTableCache;
use crate::image_binding_resolve::is_redirected_to_r32_sibling;
use crate::resource_heap_sync::collect_resource_heap_handles;
use crate::state::{
    CbvSrvUavDescriptor, ImageDescriptorAccess, ObjectTables, RecordedCmdOp,
    RecordedIndirectTarget, RootBindingView, RootViewSource,
};
use crate::storage_companion::storage_image_resource;
use crate::uma_image_sync::is_cpu_dirty_image_resource;

fn is_cpu_dirty_handle(tables: &ObjectTables, dev_handle: u64, resource_handle: u64) -> bool {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return false;
    };
    tables
        .resources
        .get(&resource_handle)
        .is_some_and(|res| is_cpu_dirty_image_resource(res, &dev.image_sync))
}

fn collect_pipeline_source_images(
    tables: &ObjectTables,
    dev_handle: u64,
    bindings: RootBindingView<'_>,
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
    out: &mut Vec<u64>,
    uav_refs: &mut Vec<u64>,
) {
    for view in bindings.root_views {
        if let RootViewSource::Resource { handle, .. } = view.source
            && tables
                .resources
                .get(&handle)
                .is_some_and(|r| r.gpu_image.is_some())
        {
            out.push(handle);
        }
    }
    desc_cache.visit_resource_tables(tables, bindings, live_guest_mem, |desc| {
        if let CbvSrvUavDescriptor::Image {
            resource_handle,
            access,
            view,
        } = desc
        {
            if access == ImageDescriptorAccess::Uav {
                let target =
                    storage_image_resource(tables, resource_handle, view.map(|spec| spec.format));
                uav_refs.push(target);
                if is_cpu_dirty_handle(tables, dev_handle, resource_handle) {
                    out.push(resource_handle);
                }
                if target != resource_handle && is_cpu_dirty_handle(tables, dev_handle, target) {
                    out.push(target);
                }
            } else if is_cpu_dirty_handle(tables, dev_handle, resource_handle)
                || !is_redirected_to_r32_sibling(tables, resource_handle)
            {
                out.push(resource_handle);
            }
        }
    });
}

fn push_dirty_paired_siblings(
    tables: &ObjectTables,
    dev_handle: u64,
    live_guest_mem: bool,
    referenced_res: &[u64],
    bound_heaps: &[u64],
    out: &mut Vec<u64>,
) {
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return;
    };
    if !dev.depth_aliases.has_paired_groups() {
        return;
    }
    let mut referenced_images = HashSet::new();
    for &res_h in referenced_res {
        if let Some(img) = tables.resources.get(&res_h).and_then(|r| r.gpu_image)
            && dev.depth_aliases.is_in_paired_group(img)
        {
            referenced_images.extend([img]);
        }
    }
    for &heap_h in bound_heaps {
        if let Some(heap) = tables.descriptor_heaps.get(&heap_h) {
            for &img in heap.image_to_synced_slots.keys() {
                if dev.depth_aliases.is_in_paired_group(img) {
                    referenced_images.extend([img]);
                }
            }
        }
    }
    let mut checked_siblings = HashSet::new();
    for img in referenced_images {
        for sibling in dev.depth_aliases.paired_siblings(img) {
            if !checked_siblings.insert(sibling)
                || !dev
                    .image_sync
                    .get(&sibling)
                    .is_some_and(|s| s.cpu_image_dirty)
            {
                continue;
            }
            let Some(key) = dev.depth_aliases.group_key(sibling) else {
                continue;
            };
            let Some(res_handles) = dev.resources_by_gpu_va.get(&key.gpu_va) else {
                continue;
            };
            for &res_h in res_handles {
                if tables.resources.get(&res_h).is_some_and(|r| {
                    r.gpu_image == Some(sibling)
                        && (r.cpu_backing.is_some()
                            || (live_guest_mem && r.is_uma_backed && r.gpu_va != 0))
                }) {
                    out.push(res_h);
                }
            }
        }
    }
}

fn collect_op_source_images<'a>(
    tables: &ObjectTables,
    op: &'a RecordedCmdOp,
    track_paired: bool,
    explicit_handles: &mut Vec<u64>,
    paired_refs: &mut Vec<u64>,
) -> Option<RootBindingView<'a>> {
    match op {
        RecordedCmdOp::Draw { state, .. }
        | RecordedCmdOp::DrawIndexed { state, .. }
        | RecordedCmdOp::DispatchMesh { state, .. } => {
            if track_paired {
                paired_refs.extend(state.rtv_resources.iter().flatten().copied());
                paired_refs.extend(state.dsv_resource);
            }
            Some(state.root_bindings())
        }
        RecordedCmdOp::Dispatch(state) => Some(state.root_bindings()),
        RecordedCmdOp::ExecuteIndirect(indirect) => match &indirect.target {
            RecordedIndirectTarget::Graphics(state) => {
                if track_paired {
                    paired_refs.extend(state.rtv_resources.iter().flatten().copied());
                    paired_refs.extend(state.dsv_resource);
                }
                Some(state.root_bindings())
            }
            RecordedIndirectTarget::Compute(state) => Some(state.root_bindings()),
        },
        RecordedCmdOp::CopyImage {
            src_image,
            dst_image,
            ..
        } => {
            explicit_handles.push(*src_image);
            if track_paired {
                paired_refs.push(*dst_image);
            }
            None
        }
        RecordedCmdOp::CopyResource {
            src_resource,
            dst_resource,
        }
        | RecordedCmdOp::ResolveSubresource {
            src_resource,
            dst_resource,
            ..
        } => {
            if tables
                .resources
                .get(src_resource)
                .is_some_and(|r| r.gpu_image.is_some())
            {
                explicit_handles.push(*src_resource);
            }
            if track_paired {
                paired_refs.push(*dst_resource);
            }
            None
        }
        RecordedCmdOp::CopyImageToBuffer(copy) => {
            explicit_handles.push(copy.image_resource);
            None
        }
        RecordedCmdOp::CopyBufferToImage(copy) => {
            if track_paired {
                paired_refs.push(copy.image_resource);
            }
            None
        }
        RecordedCmdOp::ClearColor {
            resource,
            view_format,
            ..
        } => {
            if track_paired {
                paired_refs.push(*resource);
                paired_refs.push(storage_image_resource(
                    tables,
                    *resource,
                    Some(*view_format),
                ));
            }
            None
        }
        RecordedCmdOp::ClearDepthStencil { resource, .. } => {
            if track_paired {
                paired_refs.push(*resource);
            }
            None
        }
        RecordedCmdOp::CopyBufferRegion { .. }
        | RecordedCmdOp::FillBuffer { .. }
        | RecordedCmdOp::MemoryBarrier { .. }
        | RecordedCmdOp::WriteValue { .. }
        | RecordedCmdOp::WaitMemory { .. }
        | RecordedCmdOp::CopyMemoryVa { .. }
        | RecordedCmdOp::ResolveQueryData { .. } => None,
    }
}

fn collect_storage_image_write_heaps(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
) -> HashSet<u64> {
    let mut heaps = HashSet::new();
    let Some(dev) = tables.devices.get(&dev_handle) else {
        return heaps;
    };
    for op in recorded_ops {
        let bindings = match op {
            RecordedCmdOp::Draw { state, .. }
            | RecordedCmdOp::DrawIndexed { state, .. }
            | RecordedCmdOp::DispatchMesh { state, .. } => Some(state.root_bindings()),
            RecordedCmdOp::Dispatch(state) => Some(state.root_bindings()),
            RecordedCmdOp::ExecuteIndirect(indirect) => match &indirect.target {
                RecordedIndirectTarget::Graphics(state) => Some(state.root_bindings()),
                RecordedIndirectTarget::Compute(state) => Some(state.root_bindings()),
            },
            _ => None,
        };
        let Some(bindings) = bindings else {
            continue;
        };
        let Some(heap_h) = bindings.bound_resource_heap else {
            continue;
        };
        if !heaps.contains(&heap_h)
            && dev.uses_resource_heap_pipeline(bindings.pipeline_digest, bindings.variant)
            && dev
                .resolved_pipelines
                .get(&(bindings.pipeline_digest, bindings.variant.clone()))
                .and_then(|pipe| {
                    dev.pipeline_uses_resource_heap_storage_images
                        .get(pipe)
                        .copied()
                })
                .unwrap_or(false)
        {
            heaps.extend([heap_h]);
        }
    }
    heaps
}

pub(super) fn collect_source_image_handles(
    tables: &ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    live_guest_mem: bool,
    desc_cache: &mut DescriptorTableCache,
) -> (Vec<u64>, Vec<u64>) {
    let mut explicit_handles = Vec::new();
    let mut paired_refs = Vec::new();
    let track_paired = tables
        .devices
        .get(&dev_handle)
        .is_some_and(|dev| dev.depth_aliases.has_paired_groups());
    for op in recorded_ops {
        if let Some(bindings) = collect_op_source_images(
            tables,
            op,
            track_paired,
            &mut explicit_handles,
            &mut paired_refs,
        ) {
            collect_pipeline_source_images(
                tables,
                dev_handle,
                bindings,
                live_guest_mem,
                desc_cache,
                &mut explicit_handles,
                &mut paired_refs,
            );
        }
    }
    let bound_heaps = collect_resource_heap_handles(tables, dev_handle, recorded_ops);
    let storage_write_heaps = collect_storage_image_write_heaps(tables, dev_handle, recorded_ops);
    if track_paired {
        paired_refs.extend(explicit_handles.iter().copied());
        push_dirty_paired_siblings(
            tables,
            dev_handle,
            live_guest_mem,
            &paired_refs,
            &bound_heaps,
            &mut explicit_handles,
        );
    }

    let mut heap_handles = Vec::new();
    for heap_h in bound_heaps {
        if let Some(heap) = tables.descriptor_heaps.get(&heap_h) {
            let writes_storage = storage_write_heaps.contains(&heap_h);
            heap_handles.extend(heap.pending_uma_image_resources.iter().copied());
            for (res_handle, view_format) in heap.uav_image_targets() {
                let dest = if writes_storage {
                    &mut explicit_handles
                } else {
                    &mut heap_handles
                };
                if is_cpu_dirty_handle(tables, dev_handle, res_handle) {
                    dest.push(res_handle);
                }
                let target = storage_image_resource(tables, res_handle, view_format);
                if target != res_handle && is_cpu_dirty_handle(tables, dev_handle, target) {
                    dest.push(target);
                }
            }
        }
    }
    explicit_handles.sort_unstable();
    explicit_handles.dedup();
    heap_handles.sort_unstable();
    heap_handles.dedup();
    (explicit_handles, heap_handles)
}
