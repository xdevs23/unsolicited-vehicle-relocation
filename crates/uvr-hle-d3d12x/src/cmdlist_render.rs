// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_gfx_core::{ScissorOp, ViewportOp};
use uvr_guest_mem::{arg_u32_at, read_f32_slice, read_unaligned, validate_range};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12Rect, D3D12Viewport};
use crate::cmdlist_apply_ops::{
    apply_blend_factor, apply_clear_render_target_view, apply_scissor_rects, apply_stencil_ref,
    apply_viewports,
};
use crate::cmdlist_com::require_open_cmd;
use crate::cmdlist_decode::{
    RootConstantTarget, decode_clear_rtv_args, max_push_constant_dwords, read_root_32bit_constants,
    validate_root_constant_target,
};
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::state::ObjectTables;
use crate::state_services::D3D12XServices;

pub(crate) const D3D12_MAX_ROOT_SIGNATURE_DWORDS: u32 = 64;
pub(crate) const D3D12_MAX_VIEWPORTS_AND_SCISSORS: u32 = 16;

pub(crate) enum ClearRectTarget {
    Full,
    Rects(Vec<ScissorOp>),
    Skip,
}

impl ClearRectTarget {
    pub(crate) fn into_rects(self) -> Option<Vec<ScissorOp>> {
        match self {
            Self::Full => Some(Vec::new()),
            Self::Rects(rects) => Some(rects),
            Self::Skip => None,
        }
    }
}

pub(crate) fn read_validated_array<T: Copy>(count: u32, ptr: u64) -> Result<Vec<T>, D3D12XError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if ptr == 0 {
        return Err(D3D12XError::InvalidArgument);
    }
    let stride = size_of::<T>();
    let byte_len = usize::try_from(count)
        .ok()
        .and_then(|c| c.checked_mul(stride))
        .ok_or(D3D12XError::InvalidArgument)?;
    let base_raw = validate_range(ptr, byte_len).map_err(|_| D3D12XError::InvalidArgument)?;
    let base_addr = u64::try_from(base_raw).map_err(|_| D3D12XError::InvalidArgument)?;
    let stride_u64 = u64::try_from(stride).map_err(|_| D3D12XError::InvalidArgument)?;
    let mut items = Vec::new();
    for idx in 0..count {
        let addr = u64::from(idx)
            .checked_mul(stride_u64)
            .and_then(|off| base_addr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: Caller passed a pointer to at least `count` readable `T` entries; total byte range was validated above.
        let item =
            unsafe { read_unaligned::<T>(addr) }.map_err(|_| D3D12XError::InvalidArgument)?;
        items.try_reserve(1).map_err(|_| D3D12XError::OutOfMemory)?;
        items.push(item);
    }
    Ok(items)
}

pub(crate) fn read_clear_rects(
    num_rects: u32,
    rects_ptr: u64,
) -> Result<ClearRectTarget, D3D12XError> {
    if num_rects == 0 {
        return Ok(ClearRectTarget::Full);
    }
    let raw_rects = read_validated_array::<D3D12Rect>(num_rects, rects_ptr)?;
    let mut rects = Vec::new();
    for rect in raw_rects {
        if rect.right > rect.left && rect.bottom > rect.top {
            rects.try_reserve(1).map_err(|_| D3D12XError::OutOfMemory)?;
            rects.push(ScissorOp {
                x: rect.left,
                y: rect.top,
                width: rect.right.abs_diff(rect.left),
                height: rect.bottom.abs_diff(rect.top),
            });
        }
    }
    if rects.is_empty() {
        Ok(ClearRectTarget::Skip)
    } else {
        Ok(ClearRectTarget::Rects(rects))
    }
}

pub(crate) fn decode_viewports(args: &[u64]) -> Result<Vec<ViewportOp>, ComCallOutcome> {
    let num = arg_u32_at(args, 0).unwrap_or(0);
    if num > D3D12_MAX_VIEWPORTS_AND_SCISSORS {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    let ptr = args.get(1).copied().unwrap_or(0);
    let Ok(raw_viewports) = read_validated_array::<D3D12Viewport>(num, ptr) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok(raw_viewports
        .into_iter()
        .map(|vp| ViewportOp {
            x: vp.top_left_x,
            y: vp.top_left_y,
            width: vp.width,
            height: vp.height,
            min_depth: vp.min_depth,
            max_depth: vp.max_depth,
        })
        .collect())
}

pub(crate) fn cmd_rs_set_viewports(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let viewports = match decode_viewports(args) {
        Ok(vps) => vps,
        Err(outcome) => return outcome,
    };
    apply_viewports(tables, handle, viewports)
}

pub(crate) fn decode_scissor_rects(args: &[u64]) -> Result<Vec<ScissorOp>, ComCallOutcome> {
    let num = arg_u32_at(args, 0).unwrap_or(0);
    if num > D3D12_MAX_VIEWPORTS_AND_SCISSORS {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    let ptr = args.get(1).copied().unwrap_or(0);
    let Ok(raw_rects) = read_validated_array::<D3D12Rect>(num, ptr) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok(raw_rects
        .into_iter()
        .map(|rect| ScissorOp {
            x: rect.left,
            y: rect.top,
            width: u32::try_from(rect.right.saturating_sub(rect.left).max(0)).unwrap_or(0),
            height: u32::try_from(rect.bottom.saturating_sub(rect.top).max(0)).unwrap_or(0),
        })
        .collect())
}

pub(crate) fn cmd_rs_set_scissor_rects(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let scissors = match decode_scissor_rects(args) {
        Ok(rects) => rects,
        Err(outcome) => return outcome,
    };
    apply_scissor_rects(tables, handle, scissors)
}

pub(crate) fn decode_blend_factor(args: &[u64]) -> Result<[f32; 4], ComCallOutcome> {
    let ptr = args.first().copied().unwrap_or(0);
    if ptr == 0 {
        return Ok([1.0, 1.0, 1.0, 1.0]);
    }
    // SAFETY: Caller passed `BlendFactor` (`const FLOAT[4]`) for `OMSetBlendFactor`.
    let Ok(values) = (unsafe { read_f32_slice(ptr, 4) }) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let [r, g, b, a] = values.as_slice() else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok([*r, *g, *b, *a])
}

pub(crate) fn cmd_om_set_blend_factor(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let factor = match decode_blend_factor(args) {
        Ok(f) => f,
        Err(outcome) => return outcome,
    };
    apply_blend_factor(tables, handle, factor)
}

pub(crate) fn cmd_om_set_stencil_ref(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    apply_stencil_ref(tables, handle, arg_u32_at(args, 0).unwrap_or(0))
}

fn write_root_constants(
    target: &mut Vec<u32>,
    dest_offset: usize,
    values: &[u32],
) -> Result<(), D3D12XError> {
    let Some(end) = dest_offset.checked_add(values.len()) else {
        return Err(D3D12XError::InvalidArgument);
    };
    if target.len() < end {
        target
            .try_reserve(end - target.len())
            .map_err(|_| D3D12XError::OutOfMemory)?;
        target.resize(end, 0);
    }
    target[dest_offset..end].copy_from_slice(values);
    Ok(())
}

fn resolve_root_constant_target(
    tables: &ObjectTables,
    handle: u64,
    graphics: bool,
    root_param_index: u32,
    dest_offset: u32,
    count: u32,
) -> Result<RootConstantTarget, ComCallOutcome> {
    let Some(cmd) = tables.command_lists.get(&handle) else {
        return Err(com_err(&D3D12XError::UnknownHandle { handle }));
    };
    if cmd.closed {
        return Err(com_err(&D3D12XError::InvalidArgument));
    }
    let bound_rs = if graphics {
        cmd.bound_graphics_root_sig
    } else {
        cmd.bound_compute_root_sig
    };
    let max_dwords = max_push_constant_dwords(
        tables
            .devices
            .get(&cmd.device_handle)
            .and_then(|dev| dev.gpu_device.as_ref()),
    );
    let layout = bound_rs
        .and_then(|rs_handle| tables.root_signatures.get(&rs_handle))
        .map(|rs| &rs.root_argument_layout);
    validate_root_constant_target(
        bound_rs,
        max_dwords,
        layout,
        root_param_index,
        dest_offset,
        count,
    )
}

pub(crate) fn record_root_constant_values(
    tables: &mut ObjectTables,
    handle: u64,
    graphics: bool,
    root_param_index: u32,
    dest_offset: u32,
    values: &[u32],
) -> ComCallOutcome {
    let Ok(count) = u32::try_from(values.len()) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let target = match resolve_root_constant_target(
        tables,
        handle,
        graphics,
        root_param_index,
        dest_offset,
        count,
    ) {
        Ok(t) => t,
        Err(outcome) => return outcome,
    };
    if values.is_empty() {
        return com_ok(HRESULT_S_OK);
    }
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    let is_bundle = cmd.list_type == D3D12_COMMAND_LIST_TYPE_BUNDLE;
    let (constants, overlay) = if graphics {
        (
            &mut cmd.graphics_root_constants,
            &mut cmd.graphics_root_constant_overlay,
        )
    } else {
        (
            &mut cmd.compute_root_constants,
            &mut cmd.compute_root_constant_overlay,
        )
    };
    match target {
        RootConstantTarget::Bound { flat_offset } => {
            if let Err(err) = write_root_constants(constants, flat_offset, values) {
                return com_err(&err);
            }
            if is_bundle {
                overlay.record_written(flat_offset, values);
            }
            com_ok(HRESULT_S_OK)
        }
        RootConstantTarget::Deferred => {
            overlay.record_deferred(root_param_index, dest_offset, values);
            com_ok(HRESULT_S_OK)
        }
    }
}

pub(crate) fn cmd_set_root_32bit_constant(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
    graphics: bool,
) -> ComCallOutcome {
    let (Some(root_param_index), Some(src_data), Some(dest_offset)) = (
        arg_u32_at(args, 0),
        arg_u32_at(args, 1),
        arg_u32_at(args, 2),
    ) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    record_root_constant_values(
        tables,
        handle,
        graphics,
        root_param_index,
        dest_offset,
        &[src_data],
    )
}

pub(crate) fn cmd_set_root_32bit_constants(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
    graphics: bool,
) -> ComCallOutcome {
    let (Some(root_param_index), Some(count), Some(&src_ptr), Some(dest_offset)) = (
        arg_u32_at(args, 0),
        arg_u32_at(args, 1),
        args.get(2),
        arg_u32_at(args, 3),
    ) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if count > 0 && src_ptr == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    if let Err(outcome) = resolve_root_constant_target(
        tables,
        handle,
        graphics,
        root_param_index,
        dest_offset,
        count,
    ) {
        return outcome;
    }
    if count == 0 {
        return com_ok(HRESULT_S_OK);
    }
    let values = match read_root_32bit_constants(src_ptr, count) {
        Ok(values) => values,
        Err(outcome) => return outcome,
    };
    record_root_constant_values(
        tables,
        handle,
        graphics,
        root_param_index,
        dest_offset,
        &values,
    )
}

pub(crate) fn cmd_clear_render_target_view(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let decoded = match decode_clear_rtv_args(args) {
        Ok(decoded) => decoded,
        Err(outcome) => return outcome,
    };
    let Some(device_handle) = tables.command_lists.get(&handle).map(|c| c.device_handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    let rtv_target = tables
        .fast_views
        .rtv_view(device_handle, decoded.rtv_cpu_handle)
        .and_then(|view| {
            view.resource_handle
                .map(|res| (res, view.format, view.subresource))
        });
    apply_clear_render_target_view(
        services,
        tables,
        handle,
        rtv_target,
        decoded.color,
        decoded.rects,
    )
}
