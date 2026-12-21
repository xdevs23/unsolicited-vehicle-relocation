// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::PixelFormat;
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, read_u64};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::abi::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    descriptor_increment_size,
};
use crate::cmdlist_com::require_open_cmd;
use crate::cmdlist_render::read_clear_rects;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::pso_abi::D3D12_MAX_RENDER_TARGETS;
use crate::resource_materialize::mark_resource_attachment_usage;
use crate::state::{BoundRootView, D3D12XInner, RecordedCmdOp, RootViewSource};

pub(crate) fn cmd_set_pipeline_state(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let pso_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed `pPipelineState` as an `ID3D12PipelineState *` COM proxy.
    let pso_handle =
        unsafe { read_com_proxy_handle(pso_ptr, ComInterfaceId::D3D12PipelineState) }.ok();
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let descriptor = pso_handle.and_then(|h| tables.pso_descriptor(h));
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.bound_pso = descriptor;
    cmd.pso_set = true;
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_set_descriptor_heaps(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let Some(count) = arg_u32_at(args, 0) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let heaps_ptr = args.get(1).copied().unwrap_or(0);
    if count > 0 && heaps_ptr == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let mut handles = Vec::new();
    for idx in 0..count {
        let Some(elem_addr) = u64::from(idx)
            .checked_mul(8)
            .and_then(|off| heaps_ptr.checked_add(off))
        else {
            return com_err(&D3D12XError::InvalidArgument);
        };
        // SAFETY: Caller passed `ppDescriptorHeaps` with `count` `ID3D12DescriptorHeap *` elements.
        let Ok(ptr) = (unsafe { read_u64(elem_addr) }) else {
            return com_err(&D3D12XError::InvalidArgument);
        };
        // SAFETY: Non-null element is a guest `ID3D12DescriptorHeap` COM proxy.
        let Ok(h) = (unsafe { read_com_proxy_handle(ptr, ComInterfaceId::D3D12DescriptorHeap) })
        else {
            return com_err(&D3D12XError::InvalidArgument);
        };
        if handles.try_reserve(1).is_err() {
            return com_err(&D3D12XError::OutOfMemory);
        }
        handles.push(h);
    }
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.bound_descriptor_heaps = handles;
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_set_root_signature(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
    graphics: bool,
) -> ComCallOutcome {
    let rs_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed `pRootSignature` as an `ID3D12RootSignature *` COM proxy.
    let rs_handle =
        unsafe { read_com_proxy_handle(rs_ptr, ComInterfaceId::D3D12RootSignature) }.ok();
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    if graphics {
        if cmd.bound_graphics_root_sig != rs_handle {
            cmd.graphics_root_views.clear();
            cmd.graphics_root_tables.clear();
            cmd.graphics_root_constants.clear();
            cmd.graphics_root_constant_overlay.clear();
            cmd.bound_graphics_root_sig = rs_handle;
        }
    } else if cmd.bound_compute_root_sig != rs_handle {
        cmd.compute_root_views.clear();
        cmd.compute_root_tables.clear();
        cmd.compute_root_constants.clear();
        cmd.compute_root_constant_overlay.clear();
        cmd.bound_compute_root_sig = rs_handle;
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_set_root_descriptor_table(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
    graphics: bool,
) -> ComCallOutcome {
    let Some(param_u32) = arg_u32_at(args, 0) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let base_gpu_handle = args.get(1).copied().unwrap_or(0);
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    let root_tables = if graphics {
        &mut cmd.graphics_root_tables
    } else {
        &mut cmd.compute_root_tables
    };
    root_tables.retain(|&(existing_param, _)| existing_param != param_u32);
    if base_gpu_handle != 0 {
        root_tables.push((param_u32, base_gpu_handle));
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_clear_depth_stencil_view(
    inner: &D3D12XInner,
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
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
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
    if let Some((res_h, _)) = dsv_target {
        mark_resource_attachment_usage(&mut tables, res_h, true);
    }
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.last_clear_depth = Some(depth_val);
    let Some(rects) = target.into_rects() else {
        return com_ok(HRESULT_S_OK);
    };
    if let Some((resource, subresource)) = dsv_target {
        let depth = ((flags & D3D12_CLEAR_FLAG_DEPTH) != 0).then_some(depth_val);
        let stencil = ((flags & D3D12_CLEAR_FLAG_STENCIL) != 0).then_some(stencil_val);
        if depth.is_some() || stencil.is_some() {
            cmd.recorded_ops.push(RecordedCmdOp::ClearDepthStencil {
                resource,
                depth,
                stencil,
                rects,
                subresource,
            });
        }
    }
    inner.record_dx_metric(DxMetricKind::Clear, 1);
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_om_set_depth_bounds(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let Some(min_bits) = arg_u32_at(args, 0) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(max_bits) = arg_u32_at(args, 1) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    let min = f32::from_bits(min_bits);
    let max = f32::from_bits(max_bits);
    cmd.last_depth_bounds = Some((
        if min.is_nan() { 0.0 } else { min },
        if max.is_nan() { 0.0 } else { max },
    ));
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_bind_root_view_va(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let Some(param_u32) = arg_u32_at(args, 0) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Ok(param_idx) = usize::try_from(param_u32) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let gpu_va = args.get(1).copied().unwrap_or(0);
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some((device_handle, closed, bound_graphics_rs, bound_compute_rs)) =
        tables.command_lists.get(&handle).map(|c| {
            (
                c.device_handle,
                c.closed,
                c.bound_graphics_root_sig,
                c.bound_compute_root_sig,
            )
        })
    else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if closed {
        return com_err(&D3D12XError::InvalidArgument);
    }
    let is_graphics = matches!(slot, 42 | 44 | 46);
    let rs_handle = if is_graphics {
        bound_graphics_rs
    } else {
        bound_compute_rs
    };
    if let Some(rs_h) = rs_handle
        && let Some(rs) = tables.root_signatures.get(&rs_h)
        && param_idx >= rs.parameter_count
    {
        eprintln!(
            "uvr-hle-d3d12x: root param index {param_idx} >= {} on slot {slot}",
            rs.parameter_count
        );
    }
    let source = (gpu_va != 0).then(|| {
        tables
            .devices
            .get(&device_handle)
            .and_then(|dev| dev.va_map.resolve(gpu_va))
            .map_or(RootViewSource::RawUma { gpu_va }, |(entry, offset)| {
                RootViewSource::Resource {
                    handle: entry.resource_handle,
                    offset,
                }
            })
    });
    if let Some(cmd) = tables.command_lists.get_mut(&handle) {
        let views = if is_graphics {
            &mut cmd.graphics_root_views
        } else {
            &mut cmd.compute_root_views
        };
        views.retain(|existing| existing.param_index != param_u32);
        if let Some(source) = source {
            views.push(BoundRootView {
                param_index: param_u32,
                source,
            });
        }
    }
    com_ok(HRESULT_S_OK)
}

fn read_rtv_handles(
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
    inner: &D3D12XInner,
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

    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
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
    for &res_h in rtv_resources.iter().flatten() {
        mark_resource_attachment_usage(&mut tables, res_h, false);
    }
    if let Some(dsv_h) = dsv_resource {
        mark_resource_attachment_usage(&mut tables, dsv_h, true);
    }
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.bound_rtv_formats = rtv_formats;
    cmd.bound_rtv_resources = rtv_resources;
    cmd.bound_rtv_subresources = rtv_subresources;
    cmd.bound_dsv_format = dsv_format;
    cmd.bound_dsv_resource = dsv_resource;
    cmd.bound_dsv_subresource = dsv_subresource;
    com_ok(HRESULT_S_OK)
}
