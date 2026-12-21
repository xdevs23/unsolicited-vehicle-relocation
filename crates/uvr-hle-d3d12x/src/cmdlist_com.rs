// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::BarrierStage;
use uvr_guest_mem::{arg_u32, arg_u32_at, read_com_proxy_handle, read_unaligned};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComInvokeContext, ComInvokeOutcome, DxMetricKind,
};

use crate::abi::{
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_DEPTH_READ,
    D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_INDEX_BUFFER,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_RESOLVE_DEST,
    D3D12_RESOURCE_STATE_RESOLVE_SOURCE, D3D12_RESOURCE_STATE_STREAM_OUT,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
    D3D12ResourceBarrierRaw,
};
#[path = "cmdlist_clear_uav.rs"]
mod clear_uav;

use crate::cmdlist_bind::{
    cmd_bind_root_view_va, cmd_clear_depth_stencil_view, cmd_om_set_depth_bounds,
    cmd_om_set_render_targets, cmd_set_descriptor_heaps, cmd_set_pipeline_state,
    cmd_set_root_descriptor_table, cmd_set_root_signature,
};
use crate::cmdlist_bundle::cmd_execute_bundle;
use crate::cmdlist_copy::{cmd_copy_texture_region, cmd_resolve_subresource};
use crate::cmdlist_draw::{
    DrawTouchMode, cmd_execute_indirect, cmd_ia_set_index_buffer, cmd_ia_set_primitive_topology,
    cmd_ia_set_vertex_buffers, cmd_record_draw_touch,
};
use crate::cmdlist_render::{
    cmd_clear_render_target_view, cmd_om_set_blend_factor, cmd_om_set_stencil_ref,
    cmd_rs_set_scissor_rects, cmd_rs_set_viewports, cmd_set_root_32bit_constant,
    cmd_set_root_32bit_constants,
};
use crate::cmdlist_upload::cmd_allocate_upload;
use crate::error::{D3D12XError, HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::guids::CMDLIST_IIDS;
use crate::object_com::{ObjectSlotTarget, com_err, com_ok, handle_object_slot, log_trap_slot};
use crate::state::{CommandListState, D3D12XInner, RecordedCmdOp};
use crate::state_ops::RecordedWriteValue;

pub(crate) fn map_resource_state_to_stage(state: u32) -> BarrierStage {
    const COPY_MASK: u32 = D3D12_RESOURCE_STATE_COPY_DEST | D3D12_RESOURCE_STATE_COPY_SOURCE;
    const SHARED_SHADER_MASK: u32 = D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const GRAPHICS_MASK: u32 = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
        | D3D12_RESOURCE_STATE_INDEX_BUFFER
        | D3D12_RESOURCE_STATE_RENDER_TARGET
        | D3D12_RESOURCE_STATE_DEPTH_WRITE
        | D3D12_RESOURCE_STATE_DEPTH_READ
        | D3D12_RESOURCE_STATE_STREAM_OUT
        | D3D12_RESOURCE_STATE_RESOLVE_DEST
        | D3D12_RESOURCE_STATE_RESOLVE_SOURCE;

    if state != 0 && (state & COPY_MASK) == state {
        BarrierStage::Copy
    } else if (state & SHARED_SHADER_MASK) != 0 {
        BarrierStage::All
    } else if state != 0 && (state & GRAPHICS_MASK) == state {
        BarrierStage::Graphics
    } else {
        BarrierStage::All
    }
}

pub(crate) fn require_open_cmd(
    cmd: Option<&mut CommandListState>,
    handle: u64,
) -> Result<&mut CommandListState, ComCallOutcome> {
    let Some(cmd) = cmd else {
        return Err(com_err(&D3D12XError::UnknownHandle { handle }));
    };
    if cmd.closed {
        return Err(com_err(&D3D12XError::InvalidArgument));
    }
    Ok(cmd)
}

const D3D12X_DISPATCH_FLAG_USE_THREAD_DIMENSIONS: u32 = 0x20;
const D3D12X_WRITE_VALUE_FLAG_GPU_TIMESTAMP: u32 = 1;
const D3D12X_WRITE_VALUE_FLAG_SYSTEM_TIMESTAMP: u32 = 2;
const D3D12X_WRITE_VALUE_TIMESTAMP_MASK: u32 =
    D3D12X_WRITE_VALUE_FLAG_GPU_TIMESTAMP | D3D12X_WRITE_VALUE_FLAG_SYSTEM_TIMESTAMP;

pub fn invoke_command_list(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
    ctx: ComInvokeContext,
) -> ComInvokeOutcome {
    if slot == 148 {
        return cmd_allocate_upload(inner, handle, args, ctx);
    }
    if ctx.host_alloc_result.is_some() {
        return ComInvokeOutcome::Completed(ComCallOutcome {
            status: ApiStatus::InvalidArgument,
            return_value: 0,
            created_object: None,
        });
    }
    if matches!(slot, 0 | 3..=7) {
        let mut tables = match inner.lock_tables() {
            Ok(guard) => guard,
            Err(err) => return ComInvokeOutcome::Completed(com_err(&err)),
        };
        let Some(cmd) = tables.command_lists.get_mut(&handle) else {
            return ComInvokeOutcome::Completed(com_err(&D3D12XError::UnknownHandle { handle }));
        };
        if let Some(outcome) = handle_object_slot(
            inner,
            &mut cmd.meta,
            &ObjectSlotTarget {
                iface: ComInterfaceId::D3D12GraphicsCommandList,
                handle,
                supported_iids: CMDLIST_IIDS,
                parent_device_handle: Some(cmd.device_handle),
            },
            slot,
            args,
        ) {
            return ComInvokeOutcome::Completed(outcome);
        }
    }

    let outcome = match slot {
        8 => cmd_get_type(inner, handle),
        9 => cmd_close(inner, handle),
        10 | 139 => cmd_reset(inner, handle, args),
        11 => cmd_clear_state(inner, handle, args),
        12 => cmd_record_draw_touch(inner, handle, DrawTouchMode::GraphicsNonIndexed, args),
        13 => cmd_record_draw_touch(inner, handle, DrawTouchMode::GraphicsIndexed, args),
        14 => cmd_record_draw_touch(
            inner,
            handle,
            DrawTouchMode::Compute {
                use_thread_dimensions: false,
            },
            args,
        ),
        15 => cmd_copy_buffer_region(inner, handle, args),
        16 | 85 => cmd_copy_texture_region(inner, handle, args),
        17 | 86 => cmd_copy_resource(inner, handle, args),
        19 => cmd_resolve_subresource(inner, handle, args),
        20 => cmd_ia_set_primitive_topology(inner, handle, args),
        21 => cmd_rs_set_viewports(inner, handle, args),
        22 => cmd_rs_set_scissor_rects(inner, handle, args),
        23 => cmd_om_set_blend_factor(inner, handle, args),
        24 => cmd_om_set_stencil_ref(inner, handle, args),
        25 => cmd_set_pipeline_state(inner, handle, args),
        26 => cmd_resource_barrier(inner, handle, args),
        27 => cmd_execute_bundle(inner, handle, args),
        32 => cmd_set_descriptor_heaps(inner, handle, args),
        33 => cmd_set_root_signature(inner, handle, args, false),
        34 => cmd_set_root_signature(inner, handle, args, true),
        35 => cmd_set_root_descriptor_table(inner, handle, args, false),
        36 => cmd_set_root_descriptor_table(inner, handle, args, true),
        37 => cmd_set_root_32bit_constant(inner, handle, args, false),
        38 => cmd_set_root_32bit_constant(inner, handle, args, true),
        39 => cmd_set_root_32bit_constants(inner, handle, args, false),
        40 => cmd_set_root_32bit_constants(inner, handle, args, true),
        41..=46 => cmd_bind_root_view_va(inner, handle, slot, args),
        47 => cmd_ia_set_index_buffer(inner, handle, args),
        48 => cmd_ia_set_vertex_buffers(inner, handle, args),
        50 => cmd_om_set_render_targets(inner, handle, args),
        51 => cmd_clear_depth_stencil_view(inner, handle, args),
        52 => cmd_clear_render_target_view(inner, handle, args),
        53 => clear_uav::cmd_clear_unordered_access_view_uint(inner, handle, args),
        54 => clear_uav::cmd_clear_unordered_access_view_float(inner, handle, args),
        61 => cmd_execute_indirect(inner, handle, args),
        66 | 70 => cmd_om_set_depth_bounds(inner, handle, args),
        71 => cmd_write_value_32(inner, handle, args),
        72 => cmd_write_value_64(inner, handle, args),
        73 | 74 | 129 | 131 | 132 | 146 => cmd_pipeline_flush_barrier(inner, handle),
        80 => cmd_dispatch_x(inner, handle, args),
        83 => cmd_record_draw_touch(inner, handle, DrawTouchMode::Mesh, args),
        101 => com_ok(HRESULT_S_OK),
        18 | 28..=31 | 49 | 55..=60 | 62..=65 | 67..=69 | 75..=79 | 81..=82 | 126 | 142 => {
            com_ok(HRESULT_S_OK)
        }
        _ => log_trap_slot(inner, "ID3D12GraphicsCommandList", slot, args),
    };
    ComInvokeOutcome::Completed(outcome)
}

fn cmd_dispatch_x(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let use_thread_dimensions =
        (arg_u32_at(args, 3).unwrap_or(0) & D3D12X_DISPATCH_FLAG_USE_THREAD_DIMENSIONS) != 0;
    cmd_record_draw_touch(
        inner,
        handle,
        DrawTouchMode::Compute {
            use_thread_dimensions,
        },
        args,
    )
}

fn cmd_get_type(inner: &D3D12XInner, handle: u64) -> ComCallOutcome {
    let tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(cmd) = tables.command_lists.get(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    com_ok(u64::from(cmd.list_type))
}

fn cmd_close(inner: &D3D12XInner, handle: u64) -> ComCallOutcome {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(cmd) = tables.command_lists.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if cmd.closed {
        return com_ok(HRESULT_E_FAIL);
    }
    cmd.closed = true;
    com_ok(HRESULT_S_OK)
}

fn cmd_reset(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let Some(&alloc_ptr) = args.first() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let pso_ptr = args.get(1).copied().unwrap_or(0);
    // SAFETY: Caller passed `pAllocator` as an `ID3D12CommandAllocator *` COM proxy.
    let Ok(alloc_handle) =
        (unsafe { read_com_proxy_handle(alloc_ptr, ComInterfaceId::D3D12CommandAllocator) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed optional `pInitialState` as an `ID3D12PipelineState *` COM proxy.
    let pso_handle =
        unsafe { read_com_proxy_handle(pso_ptr, ComInterfaceId::D3D12PipelineState) }.ok();

    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(alloc_type) = tables
        .command_allocators
        .get(&alloc_handle)
        .map(|a| a.list_type)
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let bound_pso = pso_handle.and_then(|h| tables.pso_descriptor(h));
    let Some(cmd) = tables.command_lists.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if cmd.list_type != alloc_type {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let pso_set = bound_pso.is_some();
    cmd.allocator_handle = alloc_handle;
    cmd.closed = false;
    cmd.recorded_ops.clear();
    cmd.recorded_touches.clear();
    if let Some(arena) = cmd.upload_arena.as_mut() {
        arena.cursor = 0;
    }
    cmd.clear_dynamic_state(bound_pso, pso_set);
    com_ok(HRESULT_S_OK)
}

fn cmd_clear_state(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let pso_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed optional `pPipelineState` as an `ID3D12PipelineState *` COM proxy.
    let pso_handle =
        unsafe { read_com_proxy_handle(pso_ptr, ComInterfaceId::D3D12PipelineState) }.ok();
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let bound_pso = pso_handle.and_then(|h| tables.pso_descriptor(h));
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.clear_dynamic_state(bound_pso, true);
    com_ok(HRESULT_S_OK)
}

fn cmd_copy_buffer_region(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let [dst_ptr, dst_offset, src_ptr, src_offset, num_bytes, ..] = *args else {
        return com_ok(HRESULT_E_INVALIDARG);
    };

    // SAFETY: Caller passed `pDstBuffer` as an `ID3D12Resource *` COM proxy.
    let Ok(dst_resource) =
        (unsafe { read_com_proxy_handle(dst_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed `pSrcBuffer` as an `ID3D12Resource *` COM proxy.
    let Ok(src_resource) =
        (unsafe { read_com_proxy_handle(src_ptr, ComInterfaceId::D3D12Resource) })
    else {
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
    cmd.recorded_ops.push(RecordedCmdOp::CopyBufferRegion {
        dst_resource,
        dst_offset,
        src_resource,
        src_offset,
        num_bytes,
    });
    drop(tables);
    inner.record_dx_metric(DxMetricKind::CopyBuffer, 1);
    inner.record_dx_trace(
        "CopyBufferRegion",
        handle,
        dst_resource,
        src_resource,
        num_bytes,
    );
    com_ok(HRESULT_S_OK)
}

fn cmd_copy_resource(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let [dst_ptr, src_ptr, ..] = *args else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed `pDstResource` as an `ID3D12Resource *` COM proxy.
    let Ok(dst_resource) =
        (unsafe { read_com_proxy_handle(dst_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed `pSrcResource` as an `ID3D12Resource *` COM proxy.
    let Ok(src_resource) =
        (unsafe { read_com_proxy_handle(src_ptr, ComInterfaceId::D3D12Resource) })
    else {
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
    cmd.recorded_ops.push(RecordedCmdOp::CopyResource {
        dst_resource,
        src_resource,
    });
    com_ok(HRESULT_S_OK)
}

fn cmd_resource_barrier(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let Some(count) = arg_u32_at(args, 0) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let barriers_ptr = args.get(1).copied().unwrap_or(0);
    if count == 0 {
        return com_ok(HRESULT_S_OK);
    }
    if barriers_ptr == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }

    let Ok(stride) = u64::try_from(size_of::<D3D12ResourceBarrierRaw>()) else {
        return com_err(&D3D12XError::InvalidArgument);
    };
    let mut ops = Vec::new();
    for idx in 0..count {
        let Some(addr) = u64::from(idx)
            .checked_mul(stride)
            .and_then(|off| barriers_ptr.checked_add(off))
        else {
            return com_err(&D3D12XError::InvalidArgument);
        };
        // SAFETY: Caller guarantees `pBarriers` points to `count` readable `D3D12_RESOURCE_BARRIER` items.
        let Ok(raw) = (unsafe { read_unaligned::<D3D12ResourceBarrierRaw>(addr) }) else {
            return com_err(&D3D12XError::InvalidArgument);
        };
        let (src_stage, dst_stage) = if raw.barrier_type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
            let Ok(state_before) = u32::try_from(raw.payload[1] >> 32) else {
                return com_err(&D3D12XError::InvalidArgument);
            };
            let Ok(state_after) = u32::try_from(raw.payload[2] & u64::from(u32::MAX)) else {
                return com_err(&D3D12XError::InvalidArgument);
            };
            (
                map_resource_state_to_stage(state_before),
                map_resource_state_to_stage(state_after),
            )
        } else {
            (BarrierStage::All, BarrierStage::All)
        };
        if ops.try_reserve(1).is_err() {
            return com_err(&D3D12XError::OutOfMemory);
        }
        ops.push(RecordedCmdOp::MemoryBarrier {
            src_stage,
            dst_stage,
        });
    }

    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.recorded_ops.extend(ops);
    com_ok(HRESULT_S_OK)
}

fn cmd_pipeline_flush_barrier(inner: &D3D12XInner, handle: u64) -> ComCallOutcome {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.recorded_ops.push(RecordedCmdOp::MemoryBarrier {
        src_stage: BarrierStage::All,
        dst_stage: BarrierStage::All,
    });
    com_ok(HRESULT_S_OK)
}

fn cmd_record_write_value(
    inner: &D3D12XInner,
    handle: u64,
    address: u64,
    kind: RecordedWriteValue,
) -> ComCallOutcome {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    if address != 0 {
        cmd.recorded_ops
            .push(RecordedCmdOp::WriteValue { address, kind });
    }
    com_ok(HRESULT_S_OK)
}

fn cmd_write_value_32(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let [address, value_raw, ..] = *args else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if !address.is_multiple_of(4) {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let value = arg_u32(value_raw);
    cmd_record_write_value(inner, handle, address, RecordedWriteValue::Value32(value))
}

fn cmd_write_value_64(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let [address, value, _, flags_raw, ..] = *args else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if !address.is_multiple_of(8) {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let flags = arg_u32(flags_raw);
    let kind = match flags & D3D12X_WRITE_VALUE_TIMESTAMP_MASK {
        0 => RecordedWriteValue::Value64(value),
        D3D12X_WRITE_VALUE_FLAG_GPU_TIMESTAMP => RecordedWriteValue::GpuTimestamp,
        D3D12X_WRITE_VALUE_FLAG_SYSTEM_TIMESTAMP => RecordedWriteValue::SystemTimestamp,
        _ => return com_ok(HRESULT_E_INVALIDARG),
    };
    cmd_record_write_value(inner, handle, address, kind)
}
