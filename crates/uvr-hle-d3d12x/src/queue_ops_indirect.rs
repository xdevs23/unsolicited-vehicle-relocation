// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    BufferHandle, DispatchIndirectOp, DrawIndexedIndirectOp, DrawIndirectOp,
    DrawMeshTasksIndirectOp, GpuFeatureFlags, PrimitiveTopology, RecordedGpuOp,
};

use crate::buffer_stride_table::BufferStrideBatch;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::global_va_table::GlobalVaTableBindings;
use crate::pso_resolve::PendingAsyncPipelines;
use crate::queue_ops::{
    ActiveRenderPass, WrittenResources, close_active_pass, collect_draw_written_resources,
    collect_uav_writes,
};
use crate::queue_ops_draw::{DrawEmitOut, DrawTranslateCtx, emit_dispatch_bindings, emit_draw_ops};
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::state::{
    IndirectActionKind, ObjectTables, RecordedIndirectState, RecordedIndirectTarget,
};
use crate::uma_mirror::UmaStagingView;

const INDIRECT_ALIGN: u64 = 4;
const DISPATCH_INDIRECT_BYTES: u64 = 12;
const DRAW_INDIRECT_BYTES: u64 = 16;
const DRAW_INDEXED_INDIRECT_BYTES: u64 = 20;
const MESH_INDIRECT_BYTES: u64 = 12;

#[derive(Clone, Copy)]
pub(super) struct IndirectTranslateTarget<'a> {
    pub dev_handle: u64,
    pub op_index: usize,
    pub uma_staging: Option<UmaStagingView<'a>>,
    pub pooled_raw_uma: &'a PooledRawUmaBindings,
    pub global_va_table: Option<&'a GlobalVaTableBindings>,
    pub live_guest_mem: bool,
    pub pending_async: &'a PendingAsyncPipelines,
}

pub(super) struct IndirectEmitOut<'a> {
    pub desc_cache: &'a mut DescriptorTableCache,
    pub active_pass: &'a mut Option<ActiveRenderPass>,
    pub stride_batch: &'a mut BufferStrideBatch,
    pub gpu_ops: &'a mut Vec<RecordedGpuOp>,
    pub written: &'a mut WrittenResources,
    pub deferred_draws: &'a mut u64,
}

#[derive(Clone, Copy)]
struct ComputeIndirectPlan {
    arg_buffer: BufferHandle,
    arg_buffer_size: u64,
    byte_stride: u32,
    has_count_buffer: bool,
}

#[derive(Clone, Copy)]
struct GraphicsIndirectPlan {
    action_kind: IndirectActionKind,
    byte_stride: u32,
    arg_buffer: BufferHandle,
    arg_buffer_size: u64,
    count_buffer: Option<(BufferHandle, u64)>,
}

fn validate_indirect_span(
    offset: u64,
    count: u32,
    stride: u32,
    cmd_bytes: u64,
    buffer_size: u64,
    counted: bool,
) -> bool {
    if count == 0 || !offset.is_multiple_of(INDIRECT_ALIGN) {
        return false;
    }
    let stride_u64 = u64::from(stride);
    if (count > 1 || counted)
        && (!stride_u64.is_multiple_of(INDIRECT_ALIGN) || stride_u64 < cmd_bytes)
    {
        return false;
    }
    let Some(span) = u64::from(count - 1)
        .checked_mul(stride_u64)
        .and_then(|s| s.checked_add(cmd_bytes))
    else {
        return false;
    };
    offset
        .checked_add(span)
        .is_some_and(|end| end <= buffer_size)
}

fn emit_indirect_compute(
    tables: &mut ObjectTables,
    target: IndirectTranslateTarget<'_>,
    indirect: &RecordedIndirectState,
    plan: ComputeIndirectPlan,
    out: &mut IndirectEmitOut<'_>,
) {
    let RecordedIndirectTarget::Compute(state) = &indirect.target else {
        return;
    };
    if plan.has_count_buffer {
        if let Some(dev) = tables.devices.get_mut(&target.dev_handle)
            && !dev.indirect_diagnostics.dispatch_count_buffer
        {
            dev.indirect_diagnostics.dispatch_count_buffer = true;
            eprintln!(
                "uvr-hle-d3d12x: ExecuteIndirect Dispatch with count buffer has no Vulkan count-indirect equivalent (max_command_count={})",
                indirect.max_command_count
            );
        }
        if indirect.max_command_count != 1 {
            return;
        }
    }
    let requested = if plan.has_count_buffer {
        1
    } else {
        indirect.max_command_count
    };
    if requested == 0
        || !indirect.arg_buffer_offset.is_multiple_of(INDIRECT_ALIGN)
        || indirect
            .arg_buffer_offset
            .saturating_add(DISPATCH_INDIRECT_BYTES)
            > plan.arg_buffer_size
    {
        return;
    }
    let stride_u64 = u64::from(plan.byte_stride);
    let max_in_buf = if requested == 1 || stride_u64 == 0 {
        1
    } else {
        let avail = plan
            .arg_buffer_size
            .saturating_sub(indirect.arg_buffer_offset)
            .saturating_sub(DISPATCH_INDIRECT_BYTES);
        u32::try_from((avail / stride_u64).saturating_add(1)).unwrap_or(u32::MAX)
    };
    let dispatch_count = requested.min(max_in_buf);
    let Some(pipeline) = tables.devices.get(&target.dev_handle).and_then(|dev| {
        dev.resolved_pipelines
            .get(&(state.pipeline_digest, state.variant.clone()))
            .copied()
    }) else {
        return;
    };
    close_active_pass(out.active_pass, out.gpu_ops);
    let ctx = DrawTranslateCtx {
        tables,
        dev_handle: target.dev_handle,
        uma_staging: target.uma_staging,
        pooled_raw_uma: target.pooled_raw_uma,
        global_va_table: target.global_va_table,
        live_guest_mem: target.live_guest_mem,
        write_overlay: Some(out.written.write_overlay()),
    };
    if !emit_dispatch_bindings(
        ctx,
        out.desc_cache,
        pipeline,
        state,
        out.stride_batch,
        out.gpu_ops,
    ) {
        return;
    }
    for idx in 0..dispatch_count {
        let Some(offset) = u64::from(idx)
            .checked_mul(stride_u64)
            .and_then(|delta| indirect.arg_buffer_offset.checked_add(delta))
        else {
            break;
        };
        if !offset.is_multiple_of(INDIRECT_ALIGN) {
            break;
        }
        out.gpu_ops
            .push(RecordedGpuOp::DispatchIndirect(DispatchIndirectOp {
                buffer: plan.arg_buffer,
                offset,
            }));
    }
    collect_uav_writes(
        tables,
        target.dev_handle,
        out.desc_cache,
        target.pooled_raw_uma,
        state.root_bindings(),
        target.live_guest_mem,
        out.written,
    );
}

fn emit_indirect_graphics(
    tables: &mut ObjectTables,
    target: IndirectTranslateTarget<'_>,
    indirect: &RecordedIndirectState,
    plan: GraphicsIndirectPlan,
    out: &mut IndirectEmitOut<'_>,
) {
    let RecordedIndirectTarget::Graphics(state) = &indirect.target else {
        return;
    };
    let gpu_features = tables
        .devices
        .get(&target.dev_handle)
        .and_then(|d| d.gpu_device.as_ref())
        .map_or(GpuFeatureFlags::empty(), |gpu| gpu.capabilities().features);
    if state.variant.primitive_topology == PrimitiveTopology::RectList
        && !gpu_features.contains(GpuFeatureFlags::GEOMETRY_SHADER)
    {
        return;
    }
    if plan.count_buffer.is_some() && !gpu_features.contains(GpuFeatureFlags::DRAW_INDIRECT_COUNT) {
        return;
    }
    let cmd_bytes = match plan.action_kind {
        IndirectActionKind::Draw => DRAW_INDIRECT_BYTES,
        IndirectActionKind::DrawIndexed => DRAW_INDEXED_INDIRECT_BYTES,
        IndirectActionKind::DispatchMesh => MESH_INDIRECT_BYTES,
        IndirectActionKind::Dispatch
        | IndirectActionKind::DispatchRays
        | IndirectActionKind::ConsoleExtended { .. } => return,
    };
    if !validate_indirect_span(
        indirect.arg_buffer_offset,
        indirect.max_command_count,
        plan.byte_stride,
        cmd_bytes,
        plan.arg_buffer_size,
        plan.count_buffer.is_some(),
    ) {
        return;
    }
    let draw_cmd = match plan.action_kind {
        IndirectActionKind::Draw => RecordedGpuOp::DrawIndirect(DrawIndirectOp {
            buffer: plan.arg_buffer,
            offset: indirect.arg_buffer_offset,
            draw_count: indirect.max_command_count,
            stride: plan.byte_stride,
            count_buffer: plan.count_buffer,
        }),
        IndirectActionKind::DrawIndexed => {
            RecordedGpuOp::DrawIndexedIndirect(DrawIndexedIndirectOp {
                buffer: plan.arg_buffer,
                offset: indirect.arg_buffer_offset,
                draw_count: indirect.max_command_count,
                stride: plan.byte_stride,
                count_buffer: plan.count_buffer,
            })
        }
        IndirectActionKind::DispatchMesh => {
            RecordedGpuOp::DrawMeshTasksIndirect(DrawMeshTasksIndirectOp {
                buffer: plan.arg_buffer,
                offset: indirect.arg_buffer_offset,
                draw_count: indirect.max_command_count,
                stride: plan.byte_stride,
                count_buffer: plan.count_buffer,
            })
        }
        IndirectActionKind::Dispatch
        | IndirectActionKind::DispatchRays
        | IndirectActionKind::ConsoleExtended { .. } => return,
    };
    let ctx = DrawTranslateCtx {
        tables,
        dev_handle: target.dev_handle,
        uma_staging: target.uma_staging,
        pooled_raw_uma: target.pooled_raw_uma,
        global_va_table: target.global_va_table,
        live_guest_mem: target.live_guest_mem,
        write_overlay: Some(out.written.write_overlay()),
    };
    let mut draw_out = DrawEmitOut {
        desc_cache: out.desc_cache,
        active_pass: out.active_pass,
        stride_batch: out.stride_batch,
        gpu_ops: out.gpu_ops,
    };
    if emit_draw_ops(ctx, target.op_index, state, draw_cmd, &mut draw_out) {
        collect_draw_written_resources(
            tables,
            target.dev_handle,
            out.desc_cache,
            target.pooled_raw_uma,
            state,
            target.live_guest_mem,
            out.written,
        );
    } else if target
        .pending_async
        .contains(state.pipeline_digest, &state.variant)
    {
        *out.deferred_draws = out.deferred_draws.saturating_add(1);
    }
}

pub(super) fn translate_execute_indirect(
    tables: &mut ObjectTables,
    target: IndirectTranslateTarget<'_>,
    indirect: &RecordedIndirectState,
    out: &mut IndirectEmitOut<'_>,
) {
    let Some((byte_stride, action_kind, has_prefix_args)) = tables
        .command_signatures
        .get(&indirect.command_signature)
        .map(|sig| (sig.byte_stride, sig.action_kind, sig.arguments.len() > 1))
    else {
        return;
    };
    if has_prefix_args {
        let should_log = tables
            .devices
            .get_mut(&target.dev_handle)
            .is_some_and(|dev| {
                dev.indirect_diagnostics
                    .prefix_signatures
                    .insert(indirect.command_signature)
            });
        if should_log && let Some(sig) = tables.command_signatures.get(&indirect.command_signature)
        {
            eprintln!(
                "uvr-hle-d3d12x: skipping ExecuteIndirect with prefix arguments: sig=0x{:x} stride={} args={:?}",
                indirect.command_signature, byte_stride, sig.arguments
            );
        }
        return;
    }
    let Some((arg_buffer, arg_buffer_size)) = tables
        .resources
        .get(&indirect.arg_buffer_resource)
        .and_then(|r| r.gpu_buffer.map(|b| (b, r.byte_size)))
    else {
        return;
    };
    let count_buffer = match indirect.count_buffer_resource {
        Some(count_res) => {
            let Some((buf, size)) = tables
                .resources
                .get(&count_res)
                .and_then(|r| r.gpu_buffer.map(|b| (b, r.byte_size)))
            else {
                return;
            };
            if !indirect.count_buffer_offset.is_multiple_of(INDIRECT_ALIGN)
                || indirect
                    .count_buffer_offset
                    .checked_add(4)
                    .is_none_or(|end| end > size)
            {
                return;
            }
            Some((buf, indirect.count_buffer_offset))
        }
        None => None,
    };

    if matches!(action_kind, IndirectActionKind::Dispatch) {
        emit_indirect_compute(
            tables,
            target,
            indirect,
            ComputeIndirectPlan {
                arg_buffer,
                arg_buffer_size,
                byte_stride,
                has_count_buffer: count_buffer.is_some(),
            },
            out,
        );
        return;
    }
    emit_indirect_graphics(
        tables,
        target,
        indirect,
        GraphicsIndirectPlan {
            action_kind,
            byte_stride,
            arg_buffer,
            arg_buffer_size,
            count_buffer,
        },
        out,
    );
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "tests_indirect_mesh.rs"]
pub(crate) mod tests;
