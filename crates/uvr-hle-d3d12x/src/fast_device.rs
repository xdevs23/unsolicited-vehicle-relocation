// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{read_com_proxy_handle, read_unaligned, write_u32, write_unaligned};
use uvr_runtime_core::{ComCallOutcome, ComInvokeContext, ComInvokeOutcome};

use crate::abi::{D3D12DescriptorHeapDesc, D3D12Luid, D3D12ResourceDesc, D3D12ResourceDesc1};
use crate::descriptor_mem::{write_guest_descriptor, write_guest_sampler_descriptor};
use crate::device_descriptors::{
    SamplerDescAbi, build_srv_or_uav_descriptor, decode_rtv_or_dsv_args, decode_sampler_arg,
};
use crate::device_views::{
    handle_get_copyable_footprints, handle_get_custom_heap_properties,
    handle_get_descriptor_increment_size, handle_get_frame_statistics_x,
    handle_get_resource_allocation_info,
};
use crate::error::{
    D3D12XError, HRESULT_D3D12_ERROR_DRIVER_VERSION_MISMATCH, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::fast_cmd_ops::PipelinedDeviceOp;
use crate::object_com::{com_err, com_ok, write_sret};
use crate::pso_enums::decode_dxgi_format;
use crate::srv_decode::{D3D12ShaderResourceViewDescRaw, D3D12UnorderedAccessViewDescRaw};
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
    let raw_format = if desc_format != 0 {
        desc_format
    } else {
        res_handle
            .and_then(|h| views.resource(h))
            .map_or(0, |r| r.desc.format)
    };
    let format = decode_dxgi_format(raw_format);
    let has_device = views.device(device_handle).is_some();
    let op = if is_dsv {
        let view = DsvDescriptor {
            resource_handle: res_handle,
            format,
            subresource,
        };
        if has_device {
            views.set_dsv_view(device_handle, dest_cpu_handle, view);
        }
        PipelinedDeviceOp::Dsv {
            device_handle,
            dest_cpu_handle,
            view,
        }
    } else {
        let view = RtvDescriptor {
            resource_handle: res_handle,
            format,
            subresource,
        };
        if has_device {
            views.set_rtv_view(device_handle, dest_cpu_handle, view);
        }
        PipelinedDeviceOp::Rtv {
            device_handle,
            dest_cpu_handle,
            view,
        }
    };
    if !has_device && res_handle.is_none() {
        return com_ok(HRESULT_S_OK);
    }
    match tables.tell(TablesMsg::PipelinedDevice(op)) {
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
) -> ComCallOutcome {
    let res_ptr = args.first().copied().unwrap_or(0);
    let desc_ptr = args.get(if is_uav { 2 } else { 1 }).copied().unwrap_or(0);
    let dest_cpu_handle = args.get(if is_uav { 3 } else { 2 }).copied().unwrap_or(0);
    if dest_cpu_handle == 0 {
        return com_ok(HRESULT_S_OK);
    }
    // SAFETY: Caller passed optional `pResource` as an `ID3D12Resource *` COM proxy.
    let res_handle = unsafe { read_com_proxy_handle(res_ptr, ComInterfaceId::D3D12Resource) }.ok();
    let srv_desc = if !is_uav && desc_ptr != 0 {
        // SAFETY: Caller passed `pDesc` as `const D3D12_SHADER_RESOURCE_VIEW_DESC *`.
        unsafe { read_unaligned::<D3D12ShaderResourceViewDescRaw>(desc_ptr) }.ok()
    } else {
        None
    };
    let uav_desc = if is_uav && desc_ptr != 0 {
        // SAFETY: Caller passed `pDesc` as `const D3D12_UNORDERED_ACCESS_VIEW_DESC *`.
        unsafe { read_unaligned::<D3D12UnorderedAccessViewDescRaw>(desc_ptr) }.ok()
    } else {
        None
    };

    let views = tables.fast_views();
    let view = match res_handle.and_then(|h| {
        views
            .resource(h)
            .map(|r| (h, r.desc.dimension, r.byte_size))
    }) {
        Some((resource_handle, dimension, byte_size)) => match build_srv_or_uav_descriptor(
            resource_handle,
            dimension,
            byte_size,
            is_uav,
            srv_desc,
            uav_desc,
        ) {
            Ok(desc) => Some(desc),
            Err(outcome) => return outcome,
        },
        None => None,
    };
    if views.device(device_handle).is_none() {
        return com_ok(HRESULT_S_OK);
    }
    if live_guest_mem {
        // SAFETY: When `live_guest_mem` is true, `dest_cpu_handle` is a non-null guest `D3D12_CPU_DESCRIPTOR_HANDLE` addressing 32 writable bytes of descriptor storage.
        if let Err(err) = unsafe { write_guest_descriptor(dest_cpu_handle, view) } {
            return com_err(&err);
        }
    }
    match tables.tell(TablesMsg::PipelinedDevice(PipelinedDeviceOp::CbvSrvUav {
        device_handle,
        dest_cpu_handle,
        view,
    })) {
        Ok(()) => com_ok(HRESULT_S_OK),
        Err(err) => com_err(&err),
    }
}

fn fast_create_sampler(
    tables: &D3D12TablesHandle,
    device_handle: u64,
    args: &[u64],
    abi: SamplerDescAbi,
    live_guest_mem: bool,
) -> ComCallOutcome {
    let desc_ptr = args.first().copied().unwrap_or(0);
    let dest_cpu_handle = args.get(1).copied().unwrap_or(0);
    if dest_cpu_handle == 0 {
        return com_ok(HRESULT_S_OK);
    }
    let sampler = match decode_sampler_arg(desc_ptr, abi) {
        Ok(s) => s,
        Err(outcome) => return outcome,
    };
    if tables.fast_views().device(device_handle).is_none() {
        return com_ok(HRESULT_S_OK);
    }
    if live_guest_mem {
        // SAFETY: When `live_guest_mem` is true, `dest_cpu_handle` is a non-null guest `D3D12_CPU_DESCRIPTOR_HANDLE` addressing 16 writable bytes of sampler descriptor storage.
        unsafe { write_guest_sampler_descriptor(dest_cpu_handle, sampler) };
    }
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
    let outcome = match slot {
        7 => com_ok(1),
        15 => handle_get_descriptor_increment_size(args),
        18 => fast_create_srv_or_uav(tables, handle, args, false, ctx.has_host_allocator),
        19 => fast_create_srv_or_uav(tables, handle, args, true, ctx.has_host_allocator),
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
        25 | 56 | 68 | 108 => {
            let calc = tables.services().surface_layout_calculator();
            handle_get_resource_allocation_info(
                args,
                slot != 25,
                matches!(slot, 68 | 108),
                calc.as_deref(),
            )
        }
        26 => handle_get_custom_heap_properties(args),
        34 | 35 | 37 | 40 | 46 | 50 | 65 | 71 | 74 | 78 | 79 | 111 | 130 => com_ok(HRESULT_S_OK),
        38 | 72 | 112 => handle_get_copyable_footprints(args),
        43 => {
            let ret_ptr = args.first().copied().unwrap_or(0);
            let luid = tables
                .fast_views()
                .device(handle)
                .map_or_else(D3D12Luid::default, |dev| dev.luid);
            // SAFETY: Caller passed hidden return pointer `ret_ptr` for `LUID` via MSVC x64 `sret` ABI.
            unsafe { write_sret(ret_ptr, luid) }
        }
        57 | 67 => com_ok(HRESULT_D3D12_ERROR_DRIVER_VERSION_MISMATCH),
        81 => handle_get_frame_statistics_x(args),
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
        10 => {
            let desc = tables
                .fast_views()
                .resource(handle)
                .map_or_else(D3D12ResourceDesc::default, |res| res.desc);
            // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_RESOURCE_DESC` via MSVC x64 `sret` ABI.
            Some(unsafe { write_sret(args.first().copied().unwrap_or(0), desc) })
        }
        11 => Some(com_ok(
            tables.fast_views().resource(handle).map_or(0, |r| r.gpu_va),
        )),
        14 => {
            let Some(res) = tables.fast_views().resource(handle) else {
                return Some(com_err(&D3D12XError::UnknownHandle { handle }));
            };
            let props_ptr = args.first().copied().unwrap_or(0);
            let flags_ptr = args.get(1).copied().unwrap_or(0);
            if props_ptr != 0 {
                // SAFETY: Caller passed non-null `pHeapProperties` (`D3D12_HEAP_PROPERTIES *`).
                if unsafe { write_unaligned(props_ptr, res.heap_props) }.is_err() {
                    return Some(com_ok(HRESULT_E_POINTER));
                }
            }
            if flags_ptr != 0 {
                // SAFETY: Caller passed non-null `pHeapFlags` (`D3D12_HEAP_FLAGS *`).
                if unsafe { write_u32(flags_ptr, res.heap_flags) }.is_err() {
                    return Some(com_ok(HRESULT_E_POINTER));
                }
            }
            Some(com_ok(HRESULT_S_OK))
        }
        16 => {
            let desc = tables
                .fast_views()
                .resource(handle)
                .map_or_else(D3D12ResourceDesc::default, |res| res.desc);
            // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_RESOURCE_DESC1` via MSVC x64 `sret` ABI.
            Some(unsafe {
                write_sret(
                    args.first().copied().unwrap_or(0),
                    D3D12ResourceDesc1::from_desc(desc),
                )
            })
        }
        _ => None,
    }
}
