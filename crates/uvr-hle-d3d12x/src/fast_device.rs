// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{ComCallOutcome, ComInvokeContext, ComInvokeOutcome};

use crate::abi::D3D12DescriptorHeapDesc;
use crate::device_descriptors::{
    SamplerDescAbi, decode_rtv_or_dsv_args, decode_sampler_args, decode_srv_or_uav_args,
    resolve_srv_or_uav_view, resolve_view_format, write_sampler_guest_mem,
    write_srv_or_uav_guest_mem,
};
use crate::device_views::{try_invoke_stateless_device_slot, write_adapter_luid_sret};
use crate::error::{D3D12XError, HRESULT_S_OK};
use crate::fast_cmd_ops::PipelinedDeviceOp;
use crate::object_com::{com_err, com_ok, write_sret};
use crate::resource_com::{
    write_resource_desc_sret, write_resource_desc1_sret, write_resource_heap_properties,
};
use crate::state::{DsvDescriptor, RtvDescriptor};
use crate::tables_handle::D3D12TablesHandle;
use crate::tables_msg::TablesMsg;

fn fast_create_rtv_or_dsv(
    tables: &D3D12TablesHandle,
    device_handle: u64,
    args: &[u64],
    is_dsv: bool,
) -> ComCallOutcome {
    let Some((res_handle, desc_format, subresource, dest_cpu_handle)) =
        decode_rtv_or_dsv_args(args, is_dsv)
    else {
        return com_ok(HRESULT_S_OK);
    };
    let views = tables.fast_views();
    let resource_format = res_handle
        .and_then(|h| views.resource(h))
        .map(|r| r.desc.format);
    let format = resolve_view_format(desc_format, resource_format);
    if views.device(device_handle).is_some() {
        if is_dsv {
            views.set_dsv_view(
                device_handle,
                dest_cpu_handle,
                DsvDescriptor {
                    resource_handle: res_handle,
                    format,
                    subresource,
                },
            );
        } else {
            views.set_rtv_view(
                device_handle,
                dest_cpu_handle,
                RtvDescriptor {
                    resource_handle: res_handle,
                    format,
                    subresource,
                },
            );
        }
    }
    let Some(resource_handle) = res_handle else {
        return com_ok(HRESULT_S_OK);
    };
    match tables.tell(TablesMsg::PipelinedDevice(
        PipelinedDeviceOp::MarkAttachmentUsage {
            resource_handle,
            is_dsv,
        },
    )) {
        Ok(()) => com_ok(HRESULT_S_OK),
        Err(err) => com_err(&err),
    }
}

fn fast_create_srv_or_uav(
    tables: &D3D12TablesHandle,
    device_handle: u64,
    args: &[u64],
    is_uav: bool,
    live_guest_mem: bool,
) -> Option<ComCallOutcome> {
    let Some(decoded) = decode_srv_or_uav_args(args, is_uav) else {
        return Some(com_ok(HRESULT_S_OK));
    };
    if decoded.acceleration_structure_va().is_some() {
        return None;
    }
    let views = tables.fast_views();
    let resource_meta = decoded.res_handle.and_then(|h| {
        views
            .resource(h)
            .map(|r| (h, r.desc.dimension, r.byte_size))
    });
    let view = match resolve_srv_or_uav_view(&decoded, resource_meta, is_uav) {
        Ok(view) => view,
        Err(outcome) => return Some(outcome),
    };
    if views.device(device_handle).is_none() {
        return Some(com_ok(HRESULT_S_OK));
    }
    write_srv_or_uav_guest_mem(live_guest_mem, decoded.dest_cpu_handle, view);
    let told = tables.tell(TablesMsg::PipelinedDevice(PipelinedDeviceOp::CbvSrvUav {
        device_handle,
        dest_cpu_handle: decoded.dest_cpu_handle,
        view,
    }));
    Some(match told {
        Ok(()) => com_ok(HRESULT_S_OK),
        Err(err) => com_err(&err),
    })
}

fn fast_create_sampler(
    tables: &D3D12TablesHandle,
    device_handle: u64,
    args: &[u64],
    abi: SamplerDescAbi,
    live_guest_mem: bool,
) -> ComCallOutcome {
    let Some((dest_cpu_handle, sampler)) = (match decode_sampler_args(args, abi) {
        Ok(decoded) => decoded,
        Err(outcome) => return outcome,
    }) else {
        return com_ok(HRESULT_S_OK);
    };
    if tables.fast_views().device(device_handle).is_none() {
        return com_ok(HRESULT_S_OK);
    }
    write_sampler_guest_mem(live_guest_mem, dest_cpu_handle, sampler);
    match tables.tell(TablesMsg::PipelinedDevice(PipelinedDeviceOp::Sampler {
        device_handle,
        dest_cpu_handle,
        sampler,
    })) {
        Ok(()) => com_ok(HRESULT_S_OK),
        Err(err) => com_err(&err),
    }
}

pub(crate) fn try_fast_device(
    tables: &D3D12TablesHandle,
    handle: u64,
    slot: u16,
    args: &[u64],
    ctx: ComInvokeContext,
) -> Option<ComInvokeOutcome> {
    if let Some(outcome) = try_invoke_stateless_device_slot(tables.services(), slot, args) {
        return Some(ComInvokeOutcome::Completed(outcome));
    }
    let outcome = match slot {
        18 => fast_create_srv_or_uav(tables, handle, args, false, ctx.has_host_allocator)?,
        19 => fast_create_srv_or_uav(tables, handle, args, true, ctx.has_host_allocator)?,
        20 => fast_create_rtv_or_dsv(tables, handle, args, false),
        21 => fast_create_rtv_or_dsv(tables, handle, args, true),
        22 | 61 => fast_create_sampler(
            tables,
            handle,
            args,
            if slot == 61 {
                SamplerDescAbi::Console
            } else {
                SamplerDescAbi::Pc
            },
            ctx.has_host_allocator,
        ),
        43 => write_adapter_luid_sret(args, tables.fast_views().device(handle).map(|dev| dev.luid)),
        _ => return None,
    };
    Some(ComInvokeOutcome::Completed(outcome))
}

pub(crate) fn try_fast_simple(
    tables: &D3D12TablesHandle,
    iface: ComInterfaceId,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> Option<ComCallOutcome> {
    match (iface, slot) {
        (ComInterfaceId::D3D12DescriptorHeap, 8) => {
            let ret_ptr = args.first().copied().unwrap_or(0);
            let desc = tables
                .fast_views()
                .descriptor_heap(handle)
                .map_or_else(D3D12DescriptorHeapDesc::default, |dh| dh.desc);
            // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_DESCRIPTOR_HEAP_DESC` via MSVC x64 `sret` ABI.
            Some(unsafe { write_sret(ret_ptr, desc) })
        }
        (ComInterfaceId::D3D12DescriptorHeap, 9) => Some(com_ok(
            tables
                .fast_views()
                .descriptor_heap(handle)
                .map_or(0, |dh| dh.cpu_start),
        )),
        (ComInterfaceId::D3D12DescriptorHeap, 10) => Some(com_ok(
            tables
                .fast_views()
                .descriptor_heap(handle)
                .map_or(0, |dh| dh.gpu_start),
        )),
        (ComInterfaceId::D3D12Heap, 8) => {
            let ret_ptr = args.first().copied().unwrap_or(0);
            let desc = tables.fast_views().heap_desc(handle).unwrap_or_default();
            // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_HEAP_DESC` via MSVC x64 `sret` ABI.
            Some(unsafe { write_sret(ret_ptr, desc) })
        }
        (ComInterfaceId::D3D12CommandAllocator, 8 | 9) => {
            if tables.fast_views().has_command_allocator(handle) {
                Some(com_ok(HRESULT_S_OK))
            } else {
                Some(com_err(&D3D12XError::UnknownHandle { handle }))
            }
        }
        _ => None,
    }
}

pub(crate) fn try_fast_resource(
    tables: &D3D12TablesHandle,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> Option<ComCallOutcome> {
    match slot {
        10 => Some(write_resource_desc_sret(
            args,
            tables.fast_views().resource(handle).map(|res| res.desc),
        )),
        11 => Some(com_ok(
            tables.fast_views().resource(handle).map_or(0, |r| r.gpu_va),
        )),
        14 => {
            let Some(res) = tables.fast_views().resource(handle) else {
                return Some(com_err(&D3D12XError::UnknownHandle { handle }));
            };
            Some(write_resource_heap_properties(
                args,
                res.heap_props,
                res.heap_flags,
            ))
        }
        16 => Some(write_resource_desc1_sret(
            args,
            tables.fast_views().resource(handle).map(|res| res.desc),
        )),
        _ => None,
    }
}
