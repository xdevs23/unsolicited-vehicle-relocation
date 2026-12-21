// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::PixelFormat;
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, read_u64};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, descriptor_increment_size};
use crate::cmdlist_apply_ops::{
    apply_bind_root_view_va, apply_clear_depth_stencil_view, apply_depth_bounds,
    apply_descriptor_heaps, apply_pipeline_state, apply_render_targets,
    apply_root_descriptor_table, apply_root_signature,
};
use crate::cmdlist_render::read_clear_rects;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG};
use crate::fast_cmd_ops::{ClearDepthStencilOp, PipelinedRenderTargets};
use crate::object_com::{com_err, com_ok};
use crate::pso_abi::D3D12_MAX_RENDER_TARGETS;
use crate::state::ObjectTables;
use crate::state_services::D3D12XServices;

pub(crate) fn cmd_set_pipeline_state(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let pso_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed `pPipelineState` as an `ID3D12PipelineState *` COM proxy.
    let pso_handle =
        unsafe { read_com_proxy_handle(pso_ptr, ComInterfaceId::D3D12PipelineState) }.ok();
    apply_pipeline_state(tables, handle, pso_handle)
}

pub(crate) fn decode_descriptor_heaps(args: &[u64]) -> Result<Vec<u64>, ComCallOutcome> {
    let Some(count) = arg_u32_at(args, 0) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let heaps_ptr = args.get(1).copied().unwrap_or(0);
    if count > 0 && heaps_ptr == 0 {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    let mut handles = Vec::new();
    for idx in 0..count {
        let Some(elem_addr) = u64::from(idx)
            .checked_mul(8)
            .and_then(|off| heaps_ptr.checked_add(off))
        else {
            return Err(com_err(&D3D12XError::InvalidArgument));
        };
        // SAFETY: Caller passed `ppDescriptorHeaps` with `count` `ID3D12DescriptorHeap *` elements.
        let Ok(ptr) = (unsafe { read_u64(elem_addr) }) else {
            return Err(com_err(&D3D12XError::InvalidArgument));
        };
        // SAFETY: Non-null element is a guest `ID3D12DescriptorHeap` COM proxy.
        let Ok(h) = (unsafe { read_com_proxy_handle(ptr, ComInterfaceId::D3D12DescriptorHeap) })
        else {
            return Err(com_err(&D3D12XError::InvalidArgument));
        };
        if handles.try_reserve(1).is_err() {
            return Err(com_err(&D3D12XError::OutOfMemory));
        }
        handles.push(h);
    }
    Ok(handles)
}

pub(crate) fn cmd_set_descriptor_heaps(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let handles = match decode_descriptor_heaps(args) {
        Ok(h) => h,
        Err(outcome) => return outcome,
    };
    apply_descriptor_heaps(tables, handle, handles)
}

pub(crate) fn cmd_set_root_signature(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
    graphics: bool,
) -> ComCallOutcome {
    let rs_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed `pRootSignature` as an `ID3D12RootSignature *` COM proxy.
    let rs_handle =
        unsafe { read_com_proxy_handle(rs_ptr, ComInterfaceId::D3D12RootSignature) }.ok();
    apply_root_signature(tables, handle, rs_handle, graphics)
}

pub(crate) fn cmd_set_root_descriptor_table(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
    graphics: bool,
) -> ComCallOutcome {
    let Some(param_u32) = arg_u32_at(args, 0) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let base_gpu_handle = args.get(1).copied().unwrap_or(0);
    apply_root_descriptor_table(tables, handle, param_u32, base_gpu_handle, graphics)
}

pub(crate) fn cmd_clear_depth_stencil_view(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let dsv_cpu_handle = args.first().copied().unwrap_or(0);
    let flags = arg_u32_at(args, 1).unwrap_or(0);
    let Some(depth_bits) = arg_u32_at(args, 2) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let depth_val = f32::from_bits(depth_bits);
    let stencil_val = u8::try_from(arg_u32_at(args, 3).unwrap_or(0) & 0xFF).unwrap_or(0);
    let num_rects = arg_u32_at(args, 4).unwrap_or(0);
    let rects_ptr = args.get(5).copied().unwrap_or(0);
    let target = match read_clear_rects(num_rects, rects_ptr) {
        Ok(t) => t,
        Err(D3D12XError::InvalidArgument) => return com_ok(HRESULT_E_INVALIDARG),
        Err(err) => return com_err(&err),
    };
    let Some(device_handle) = tables.command_lists.get(&handle).map(|c| c.device_handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    let dsv_target = tables
        .devices
        .get(&device_handle)
        .and_then(|dev| dev.dsv_views.get(&dsv_cpu_handle))
        .and_then(|view| view.resource_handle.map(|res| (res, view.subresource)));
    apply_clear_depth_stencil_view(
        services,
        tables,
        handle,
        ClearDepthStencilOp {
            target: dsv_target,
            flags,
            depth: depth_val,
            stencil: stencil_val,
            rects: target.into_rects(),
        },
    )
}

pub(crate) fn cmd_om_set_depth_bounds(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let Some(min_bits) = arg_u32_at(args, 0) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(max_bits) = arg_u32_at(args, 1) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    apply_depth_bounds(tables, handle, min_bits, max_bits)
}

pub(crate) fn cmd_bind_root_view_va(
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let Some(param_u32) = arg_u32_at(args, 0) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let gpu_va = args.get(1).copied().unwrap_or(0);
    apply_bind_root_view_va(tables, handle, slot, param_u32, gpu_va)
}

pub(crate) fn read_rtv_handles(
    num_rtvs_u32: u32,
    rtv_ptr: u64,
    single_range: bool,
) -> Result<Vec<u64>, ComCallOutcome> {
    let Ok(num_rtvs) = usize::try_from(num_rtvs_u32) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    if num_rtvs > D3D12_MAX_RENDER_TARGETS {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    let mut rtv_handles = Vec::with_capacity(num_rtvs);
    if num_rtvs > 0 && rtv_ptr != 0 {
        if single_range {
            // SAFETY: Caller passed `pRenderTargetDescriptors` pointing to a base `D3D12_CPU_DESCRIPTOR_HANDLE`.
            let Ok(base) = (unsafe { read_u64(rtv_ptr) }) else {
                return Err(com_ok(HRESULT_E_INVALIDARG));
            };
            let inc = u64::from(descriptor_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_RTV));
            for idx in 0..num_rtvs_u32 {
                let Some(h) = u64::from(idx)
                    .checked_mul(inc)
                    .and_then(|off| base.checked_add(off))
                else {
                    return Err(com_ok(HRESULT_E_INVALIDARG));
                };
                rtv_handles.push(h);
            }
        } else {
            for idx in 0..num_rtvs_u32 {
                let Some(addr) = u64::from(idx)
                    .checked_mul(8)
                    .and_then(|off| rtv_ptr.checked_add(off))
                else {
                    return Err(com_ok(HRESULT_E_INVALIDARG));
                };
                // SAFETY: Caller guarantees `pRenderTargetDescriptors` holds `num_rtvs` `D3D12_CPU_DESCRIPTOR_HANDLE` entries.
                let Ok(h) = (unsafe { read_u64(addr) }) else {
                    return Err(com_ok(HRESULT_E_INVALIDARG));
                };
                rtv_handles.push(h);
            }
        }
    }
    Ok(rtv_handles)
}

pub(crate) fn cmd_om_set_render_targets(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let num_rtvs_u32 = arg_u32_at(args, 0).unwrap_or(0);
    let rtv_ptr = args.get(1).copied().unwrap_or(0);
    let single_range = arg_u32_at(args, 2).unwrap_or(0) != 0;
    let dsv_ptr = args.get(3).copied().unwrap_or(0);
    let rtv_handles = match read_rtv_handles(num_rtvs_u32, rtv_ptr, single_range) {
        Ok(handles) => handles,
        Err(outcome) => return outcome,
    };
    let dsv_handle = if dsv_ptr != 0 {
        // SAFETY: Caller passed non-null `pDepthStencilDescriptor` (`const D3D12_CPU_DESCRIPTOR_HANDLE *`).
        unsafe { read_u64(dsv_ptr) }.ok()
    } else {
        None
    };

    let Some(device_handle) = tables.command_lists.get(&handle).map(|c| c.device_handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    let (rtv_formats, rtv_resources, rtv_subresources, dsv_format, dsv_resource, dsv_subresource) =
        match tables.devices.get(&device_handle) {
            Some(dev) => {
                let mut formats = Vec::with_capacity(rtv_handles.len());
                let mut resources = Vec::with_capacity(rtv_handles.len());
                let mut subresources = Vec::with_capacity(rtv_handles.len());
                for h in &rtv_handles {
                    if let Some(view) = dev.rtv_views.get(h).copied() {
                        formats.push(view.format);
                        resources.push(view.resource_handle);
                        subresources.push(view.subresource);
                    } else {
                        formats.push(PixelFormat::Unknown);
                        resources.push(None);
                        subresources.push(None);
                    }
                }
                let (dsv_fmt, dsv_res, dsv_sub) = dsv_handle
                    .and_then(|h| dev.dsv_views.get(&h).copied())
                    .map_or((PixelFormat::Unknown, None, None), |v| {
                        (v.format, v.resource_handle, v.subresource)
                    });
                (formats, resources, subresources, dsv_fmt, dsv_res, dsv_sub)
            }
            None => (
                vec![PixelFormat::Unknown; rtv_handles.len()],
                vec![None; rtv_handles.len()],
                vec![None; rtv_handles.len()],
                PixelFormat::Unknown,
                None,
                None,
            ),
        };
    apply_render_targets(
        tables,
        handle,
        PipelinedRenderTargets {
            rtv_formats,
            rtv_resources,
            rtv_subresources,
            dsv_format,
            dsv_resource,
            dsv_subresource,
        },
    )
}
