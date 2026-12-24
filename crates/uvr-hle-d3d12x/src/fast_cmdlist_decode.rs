// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_guest_mem::arg_u32_at;
use uvr_runtime_core::ComCallOutcome;

use crate::cmdlist_copy::{build_copy_texture_op, decode_copy_texture_inputs};
use crate::cmdlist_decode::{
    decode_clear_dsv_args, decode_clear_rtv_args, decode_copy_buffer_region_args,
    decode_copy_resource_args, decode_render_targets_args, decode_wait_memory_args,
    decode_write_value_args, read_root_32bit_constants, resolve_render_targets,
    validate_root_constant_target,
};
use crate::cmdlist_render::D3D12_MAX_ROOT_SIGNATURE_DWORDS;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fast_cmd_ops::{
    ClearDepthStencilOp, PipelinedClearRtv, PipelinedCmdOp, PipelinedCopyTexture,
    RootConstantValues,
};
use crate::fast_cmdlist::{LocalCmdAction, require_fast_open};
use crate::fast_views::{CommandListFastState, FastTableViews};
use crate::object_com::{com_err, com_ok};

fn validate_fast_root_constant_target(
    views: &FastTableViews,
    handle: u64,
    graphics: bool,
    root_param_index: u32,
    dest_offset: u32,
    count: u32,
) -> Result<Arc<CommandListFastState>, ComCallOutcome> {
    let cmd = require_fast_open(views, handle)?;
    let bound_rs = cmd.bound_root_sig(graphics);
    let max_dwords = views
        .device(cmd.device_handle)
        .map_or(D3D12_MAX_ROOT_SIGNATURE_DWORDS, |d| {
            d.max_push_constant_dwords
        });
    let layout = bound_rs.and_then(|rs_handle| views.root_signature(rs_handle));
    validate_root_constant_target(
        bound_rs,
        max_dwords,
        layout.as_deref(),
        root_param_index,
        dest_offset,
        count,
    )
    .map(|_| cmd)
}

pub(crate) fn decode_local_render_targets(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
) -> LocalCmdAction {
    let (rtv_handles, dsv_handle) = match decode_render_targets_args(args) {
        Ok(decoded) => decoded,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let cmd = match require_fast_open(views, handle) {
        Ok(cmd) => cmd,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let rt = resolve_render_targets(views, cmd.device_handle, &rtv_handles, dsv_handle);
    LocalCmdAction::Enqueue(cmd, PipelinedCmdOp::SetRenderTargets(Box::new(rt)))
}

pub(crate) fn decode_local_clear_dsv(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
) -> LocalCmdAction {
    let decoded = match decode_clear_dsv_args(args) {
        Ok(decoded) => decoded,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let cmd = match require_fast_open(views, handle) {
        Ok(cmd) => cmd,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let dsv_target = views
        .dsv_view(cmd.device_handle, decoded.dsv_cpu_handle)
        .and_then(|v| v.resource_handle.map(|res| (res, v.subresource)));
    LocalCmdAction::Enqueue(
        cmd,
        PipelinedCmdOp::ClearDepthStencilView(Box::new(ClearDepthStencilOp {
            target: dsv_target,
            flags: decoded.flags,
            depth: decoded.depth,
            stencil: decoded.stencil,
            rects: decoded.rects,
        })),
    )
}

pub(crate) fn decode_local_clear_rtv(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
) -> LocalCmdAction {
    let decoded = match decode_clear_rtv_args(args) {
        Ok(decoded) => decoded,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let cmd = match require_fast_open(views, handle) {
        Ok(cmd) => cmd,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    let rtv_target = views
        .rtv_view(cmd.device_handle, decoded.rtv_cpu_handle)
        .and_then(|v| v.resource_handle.map(|res| (res, v.format, v.subresource)));
    LocalCmdAction::Enqueue(
        cmd,
        PipelinedCmdOp::ClearRenderTargetView(Box::new(PipelinedClearRtv {
            target: rtv_target,
            color: decoded.color,
            rects: decoded.rects,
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
    let values = match read_root_32bit_constants(src_ptr, count) {
        Ok(values) => values,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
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
    let op = match decode_copy_buffer_region_args(args) {
        Ok(op) => op,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    match require_fast_open(views, handle) {
        Ok(cmd) => LocalCmdAction::Enqueue(cmd, PipelinedCmdOp::CopyBufferRegion(op)),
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
    let (dst_resource, src_resource) = match decode_copy_resource_args(args) {
        Ok(pair) => pair,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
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
    let (address, kind) = match decode_write_value_args(args, is_64) {
        Ok(pair) => pair,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    match require_fast_open(views, handle) {
        Ok(cmd) => LocalCmdAction::Enqueue(cmd, PipelinedCmdOp::WriteValue { address, kind }),
        Err(outcome) => LocalCmdAction::Immediate(outcome),
    }
}

pub(crate) fn decode_local_wait_memory(
    views: &FastTableViews,
    handle: u64,
    args: &[u64],
    is_64bit: bool,
) -> LocalCmdAction {
    let wait = match decode_wait_memory_args(args, is_64bit) {
        Ok(wait) => wait,
        Err(outcome) => return LocalCmdAction::Immediate(outcome),
    };
    match require_fast_open(views, handle) {
        Ok(cmd) => LocalCmdAction::Enqueue(cmd, PipelinedCmdOp::WaitMemory(wait)),
        Err(outcome) => LocalCmdAction::Immediate(outcome),
    }
}
