// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::PixelFormat;
use uvr_guest_mem::{
    arg_u32, arg_u32_at, read_com_proxy_handle, read_f32_slice, read_slice, read_u64,
};
use uvr_runtime_core::ComCallOutcome;

use crate::cmdlist_bind::read_rtv_handles;
use crate::cmdlist_com::{
    D3D12X_WRITE_VALUE_FLAG_GPU_TIMESTAMP, D3D12X_WRITE_VALUE_FLAG_SYSTEM_TIMESTAMP,
    D3D12X_WRITE_VALUE_TIMESTAMP_MASK,
};
use crate::cmdlist_copy::{build_copy_texture_op, decode_copy_texture_inputs};
use crate::cmdlist_render::{D3D12_MAX_ROOT_SIGNATURE_DWORDS, read_clear_rects};
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fast_cmd_ops::{
    ClearDepthStencilOp, CopyBufferRegionOp, PipelinedClearRtv, PipelinedCmdOp,
    PipelinedCopyTexture, PipelinedRenderTargets, RootConstantValues,
};
use crate::fast_cmdlist::{LocalCmdAction, require_fast_open};
use crate::fast_views::{CommandListFastState, FastTableViews};
use crate::object_com::{com_err, com_ok};
use crate::state_ops::RecordedWriteValue;

fn validate_fast_root_constant_target(
    views: &FastTableViews,
    handle: u64,
    graphics: bool,
    root_param_index: u32,
    dest_offset: u32,
    count: u32,
) -> Result<Arc<CommandListFastState>, ComCallOutcome> {
    let cmd = require_fast_open(views, handle)?;
    let Some(rs_handle) = cmd.bound_root_sig(graphics) else {
        let max_dwords = views
            .device(cmd.device_handle)
            .map_or(D3D12_MAX_ROOT_SIGNATURE_DWORDS, |d| {
                d.max_push_constant_dwords
            });
        if dest_offset
            .checked_add(count)
            .is_none_or(|end| end > max_dwords)
        {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        }
        return Ok(cmd);
    };
    let Some(layout) = views.root_signature(rs_handle) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let (Some(push_offset), Some(param_count)) = (
        layout.push_offset_dwords(root_param_index),
        layout.constant_count(root_param_index),
    ) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    if dest_offset
        .checked_add(count)
        .is_none_or(|end| end > param_count)
    {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    if push_offset
        .checked_add(dest_offset)
        .and_then(|off| usize::try_from(off).ok())
        .is_none()
    {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    Ok(cmd)
}

pub(crate) fn decode_local_render_targets(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
) -> LocalCmdAction {
    let num_rtvs_u32 = arg_u32_at(args, 0).unwrap_or(0);
    let rtv_ptr = args.get(1).copied().unwrap_or(0);
    let single_range = arg_u32_at(args, 2).unwrap_or(0) != 0;
    let dsv_ptr = args.get(3).copied().unwrap_or(0);
    let rtv_handles = match read_rtv_handles(num_rtvs_u32, rtv_ptr, single_range) {
        Ok(handles) => handles,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let dsv_handle = if dsv_ptr != 0 {
        // SAFETY: Caller passed non-null `pDepthStencilDescriptor` (`const D3D12_CPU_DESCRIPTOR_HANDLE *`).
        unsafe { read_u64(dsv_ptr) }.ok()
    } else {
        None
    };
    let cmd = match require_fast_open(views, handle) {
        Ok(cmd) => cmd,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let dev_h = cmd.device_handle;
    let mut rtv_formats = Vec::with_capacity(rtv_handles.len());
    let mut rtv_resources = Vec::with_capacity(rtv_handles.len());
    let mut rtv_subresources = Vec::with_capacity(rtv_handles.len());
    for h in rtv_handles {
        if let Some(view) = views.rtv_view(dev_h, h) {
            rtv_formats.push(view.format);
            rtv_resources.push(view.resource_handle);
            rtv_subresources.push(view.subresource);
        } else {
            rtv_formats.push(PixelFormat::Unknown);
            rtv_resources.push(None);
            rtv_subresources.push(None);
        }
    }
    let (dsv_format, dsv_resource, dsv_subresource) = dsv_handle
        .and_then(|h| views.dsv_view(dev_h, h))
        .map_or((PixelFormat::Unknown, None, None), |v| {
            (v.format, v.resource_handle, v.subresource)
        });
    LocalCmdAction::Enqueue(
        cmd,
        PipelinedCmdOp::SetRenderTargets(Box::new(PipelinedRenderTargets {
            rtv_formats,
            rtv_resources,
            rtv_subresources,
            dsv_format,
            dsv_resource,
            dsv_subresource,
        })),
    )
}

pub(crate) fn decode_local_clear_dsv(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
) -> LocalCmdAction {
    let dsv_cpu_handle = args.first().copied().unwrap_or(0);
    let flags = arg_u32_at(args, 1).unwrap_or(0);
    let Some(depth_bits) = arg_u32_at(args, 2) else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    let depth = f32::from_bits(depth_bits);
    let stencil = u8::try_from(arg_u32_at(args, 3).unwrap_or(0) & 0xFF).unwrap_or(0);
    let num_rects = arg_u32_at(args, 4).unwrap_or(0);
    let rects_ptr = args.get(5).copied().unwrap_or(0);
    let target = match read_clear_rects(num_rects, rects_ptr) {
        Ok(t) => t,
        Err(D3D12XError::InvalidArgument) => {
            return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
        }
        Err(err) => return LocalCmdAction::Immediate(com_err(&err)),
    };
    let cmd = match require_fast_open(views, handle) {
        Ok(cmd) => cmd,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let dsv_target = views
        .dsv_view(cmd.device_handle, dsv_cpu_handle)
        .and_then(|v| v.resource_handle.map(|res| (res, v.subresource)));
    LocalCmdAction::Enqueue(
        cmd,
        PipelinedCmdOp::ClearDepthStencilView(Box::new(ClearDepthStencilOp {
            target: dsv_target,
            flags,
            depth,
            stencil,
            rects: target.into_rects(),
        })),
    )
}

pub(crate) fn decode_local_clear_rtv(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
) -> LocalCmdAction {
    let rtv_cpu_handle = args.first().copied().unwrap_or(0);
    let color_ptr = args.get(1).copied().unwrap_or(0);
    let num_rects = arg_u32_at(args, 2).unwrap_or(0);
    let rects_ptr = args.get(3).copied().unwrap_or(0);
    if color_ptr == 0 {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    }
    // SAFETY: Caller passed `ColorRGBA` (`const FLOAT[4]`) for `ClearRenderTargetView`.
    let Ok(color_vec) = (unsafe { read_f32_slice(color_ptr, 4) }) else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    let color = [color_vec[0], color_vec[1], color_vec[2], color_vec[3]];
    let target = match read_clear_rects(num_rects, rects_ptr) {
        Ok(t) => t,
        Err(D3D12XError::InvalidArgument) => {
            return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
        }
        Err(err) => return LocalCmdAction::Immediate(com_err(&err)),
    };
    let cmd = match require_fast_open(views, handle) {
        Ok(cmd) => cmd,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let rtv_target = views
        .rtv_view(cmd.device_handle, rtv_cpu_handle)
        .and_then(|v| v.resource_handle.map(|res| (res, v.format, v.subresource)));
    LocalCmdAction::Enqueue(
        cmd,
        PipelinedCmdOp::ClearRenderTargetView(Box::new(PipelinedClearRtv {
            target: rtv_target,
            color,
            rects: target.into_rects(),
        })),
    )
}

pub(crate) fn decode_local_root_constants(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
    graphics: bool,
    single: bool,
) -> LocalCmdAction {
    if single {
        let (Some(root_param_index), Some(src_data), Some(dest_offset)) = (
            arg_u32_at(args, 0),
            arg_u32_at(args, 1),
            arg_u32_at(args, 2),
        ) else {
            return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
        };
        let cmd = match validate_fast_root_constant_target(
            views,
            handle,
            graphics,
            root_param_index,
            dest_offset,
            1,
        ) {
            Ok(cmd) => cmd,
            Err(outcome) => return LocalCmdAction::Immediate(outcome),
        };
        return LocalCmdAction::Enqueue(
            cmd,
            PipelinedCmdOp::SetRoot32BitConstants {
                graphics,
                root_param_index,
                dest_offset,
                values: RootConstantValues::single(src_data),
            },
        );
    }
    let (Some(root_param_index), Some(count), Some(&src_ptr), Some(dest_offset)) = (
        arg_u32_at(args, 0),
        arg_u32_at(args, 1),
        args.get(2),
        arg_u32_at(args, 3),
    ) else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    if count > 0 && src_ptr == 0 {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    }
    let cmd = match validate_fast_root_constant_target(
        views,
        handle,
        graphics,
        root_param_index,
        dest_offset,
        count,
    ) {
        Ok(cmd) => cmd,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    if count == 0 {
        return LocalCmdAction::Immediate(com_ok(HRESULT_S_OK));
    }
    let Some(byte_len) = usize::try_from(count).ok().and_then(|c| c.checked_mul(4)) else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pSrcData` with `count` readable 32-bit constants, bounds-checked above.
    let Ok(bytes) = (unsafe { read_slice(src_ptr, byte_len) }) else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    let values: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_le_bytes(chunk))
        .collect();
    LocalCmdAction::Enqueue(
        cmd,
        PipelinedCmdOp::SetRoot32BitConstants {
            graphics,
            root_param_index,
            dest_offset,
            values: RootConstantValues::from_slice(&values),
        },
    )
}

pub(crate) fn decode_local_copy_buffer(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
) -> LocalCmdAction {
    let [dst_ptr, dst_offset, src_ptr, src_offset, num_bytes, ..] = *args else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pDstBuffer` as an `ID3D12Resource *` COM proxy.
    let Ok(dst_resource) =
        (unsafe { read_com_proxy_handle(dst_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pSrcBuffer` as an `ID3D12Resource *` COM proxy.
    let Ok(src_resource) =
        (unsafe { read_com_proxy_handle(src_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    match require_fast_open(views, handle) {
        Ok(cmd) => LocalCmdAction::Enqueue(
            cmd,
            PipelinedCmdOp::CopyBufferRegion(CopyBufferRegionOp {
                dst_resource,
                dst_offset,
                src_resource,
                src_offset,
                num_bytes,
            }),
        ),
        Err(outcome) => LocalCmdAction::Immediate(outcome),
    }
}

pub(crate) fn decode_local_copy_texture(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
) -> LocalCmdAction {
    let input = match decode_copy_texture_inputs(args) {
        Ok(input) => input,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let dst_desc = views.resource(input.dst_res).map(|r| r.desc);
    let src_desc = views.resource(input.src_res).map(|r| r.desc);
    let op = match build_copy_texture_op(&input, src_desc.as_ref(), dst_desc.as_ref()) {
        Ok(op) => op,
        Err(err) => return LocalCmdAction::Immediate(com_err(&err)),
    };
    match require_fast_open(views, handle) {
        Ok(cmd) => LocalCmdAction::Enqueue(
            cmd,
            PipelinedCmdOp::CopyTextureRegion(Box::new(PipelinedCopyTexture {
                dst_res: input.dst_res,
                src_res: input.src_res,
                op,
            })),
        ),
        Err(outcome) => LocalCmdAction::Immediate(outcome),
    }
}

pub(crate) fn decode_local_copy_resource(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
) -> LocalCmdAction {
    let [dst_ptr, src_ptr, ..] = *args else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pDstResource` as an `ID3D12Resource *` COM proxy.
    let Ok(dst_resource) =
        (unsafe { read_com_proxy_handle(dst_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pSrcResource` as an `ID3D12Resource *` COM proxy.
    let Ok(src_resource) =
        (unsafe { read_com_proxy_handle(src_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
    };
    match require_fast_open(views, handle) {
        Ok(cmd) => LocalCmdAction::Enqueue(
            cmd,
            PipelinedCmdOp::CopyResource {
                dst_resource,
                src_resource,
            },
        ),
        Err(outcome) => LocalCmdAction::Immediate(outcome),
    }
}

pub(crate) fn decode_local_write_value(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
    is_64: bool,
) -> LocalCmdAction {
    let (address, kind) = if is_64 {
        let [address, value, _, flags_raw, ..] = *args else {
            return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
        };
        if !address.is_multiple_of(8) {
            return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
        }
        let kind = match arg_u32(flags_raw) & D3D12X_WRITE_VALUE_TIMESTAMP_MASK {
            0 => RecordedWriteValue::Value64(value),
            D3D12X_WRITE_VALUE_FLAG_GPU_TIMESTAMP => RecordedWriteValue::GpuTimestamp,
            D3D12X_WRITE_VALUE_FLAG_SYSTEM_TIMESTAMP => RecordedWriteValue::SystemTimestamp,
            _ => return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG)),
        };
        (address, kind)
    } else {
        let [address, value_raw, ..] = *args else {
            return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
        };
        if !address.is_multiple_of(4) {
            return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
        }
        (address, RecordedWriteValue::Value32(arg_u32(value_raw)))
    };
    match require_fast_open(views, handle) {
        Ok(cmd) => LocalCmdAction::Enqueue(cmd, PipelinedCmdOp::WriteValue { address, kind }),
        Err(outcome) => LocalCmdAction::Immediate(outcome),
    }
}
