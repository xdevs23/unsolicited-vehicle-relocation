// SPDX-License-Identifier: MIT

use std::borrow::Cow;

use uvr_gfx_core::{
    BindDescriptorsOp, BufferHandle, BufferStrideTableEntry, DepthStencilFlags,
    DescriptorBindingWrite, DispatchOp, IndexBufferBind, PipelineHandle, PushConstantsOp,
    RecordedGpuOp, ResourceHeapSetHandle, RootArgumentLayout, SamplerHeapSetHandle, ScissorOp,
    VertexBufferBind, ViewportOp,
};

use crate::buffer_stride_table::BufferStrideBatch;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::queue_ops::{ActiveRenderPass, build_rendering_pass};
use crate::queue_ops_descriptors::{DescriptorWriteInputs, build_descriptor_writes};
use crate::state::{
    BoundRootView, BoundVertexBuffer, BufferSource, BundleRootConstantOverlay, ObjectTables,
    RecordedDispatchState, RecordedDrawState, apply_root_constant_overlay,
};
use crate::uma_mirror::UmaStagingView;

#[derive(Clone, Copy)]
pub(crate) struct DrawTranslateCtx<'a> {
    pub tables: &'a ObjectTables,
    pub dev_handle: u64,
    pub uma_staging: Option<UmaStagingView<'a>>,
    pub global_va_table: Option<(BufferHandle, u64)>,
    pub live_guest_mem: bool,
}

fn push_constants_bytes(constants: &[u32], total_dwords: usize) -> Vec<u8> {
    let target_bytes = total_dwords.saturating_mul(4);
    let mut bytes = Vec::with_capacity(target_bytes);
    for &word in constants {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    if bytes.len() < target_bytes {
        bytes.resize(target_bytes, 0);
    }
    bytes
}

fn resolve_buffer_source(
    tables: &ObjectTables,
    uma_staging: Option<UmaStagingView<'_>>,
    source: BufferSource,
) -> Option<(BufferHandle, u64)> {
    match source {
        BufferSource::Resource { handle, offset } => {
            let buffer = tables.resources.get(&handle)?.gpu_buffer?;
            Some((buffer, offset))
        }
        BufferSource::RawUma { gpu_va, size } => uma_staging?.resolve(gpu_va, size),
    }
}

fn emit_vertex_buffer_binds(
    tables: &ObjectTables,
    uma_staging: Option<UmaStagingView<'_>>,
    vertex_buffers: &[Option<BoundVertexBuffer>],
    slot0_override: Option<(BufferHandle, u64)>,
    gpu_ops: &mut Vec<RecordedGpuOp>,
) {
    let resolve = |slot: usize, vb: BoundVertexBuffer| {
        slot0_override
            .filter(|_| slot == 0)
            .or_else(|| resolve_buffer_source(tables, uma_staging, vb.source))
    };
    let mut idx = 0;
    while idx < vertex_buffers.len() {
        let Some(vb) = vertex_buffers[idx] else {
            idx += 1;
            continue;
        };
        let Some((buffer, offset)) = resolve(idx, vb) else {
            idx += 1;
            continue;
        };
        let Ok(first_binding) = u32::try_from(idx) else {
            break;
        };
        let mut buffers = vec![VertexBufferBind {
            buffer,
            offset,
            stride: vb.stride,
        }];
        idx += 1;
        while idx < vertex_buffers.len() {
            let Some(next_vb) = vertex_buffers[idx] else {
                break;
            };
            let Some((next_buf, next_off)) = resolve(idx, next_vb) else {
                break;
            };
            buffers.push(VertexBufferBind {
                buffer: next_buf,
                offset: next_off,
                stride: next_vb.stride,
            });
            idx += 1;
        }
        gpu_ops.push(RecordedGpuOp::BindVertexBuffers {
            first_binding,
            buffers,
        });
    }
}

struct RootBindingInputs<'a> {
    pipeline: PipelineHandle,
    is_compute: bool,
    root_constants: &'a [u32],
    declared_push_dwords: usize,
    root_views: &'a [BoundRootView],
    root_tables: &'a [(u32, u64)],
    root_signature: Option<u64>,
    pso_root_layout: Option<&'a RootArgumentLayout>,
    bound_sampler_heap: Option<u64>,
    bound_resource_heap: Option<u64>,
}

struct BuiltRootBindings {
    writes: Vec<DescriptorBindingWrite>,
    sampler_heap: Option<SamplerHeapSetHandle>,
    resource_heap: Option<ResourceHeapSetHandle>,
    stride_entries: Option<Vec<BufferStrideTableEntry>>,
}

fn build_root_descriptor_writes(
    ctx: DrawTranslateCtx<'_>,
    desc_cache: &mut DescriptorTableCache,
    inputs: &RootBindingInputs<'_>,
) -> BuiltRootBindings {
    let dev = ctx.tables.devices.get(&ctx.dev_handle);
    let p = inputs.pipeline;
    let flag =
        |m: fn(&crate::state::DeviceState) -> &std::collections::HashMap<PipelineHandle, bool>| {
            dev.and_then(|d| m(d).get(&p).copied()).unwrap_or(false)
        };
    let uses_sampler_heap = flag(|d| &d.pipeline_uses_sampler_heap);
    let uses_resource_heap = flag(|d| &d.pipeline_uses_resource_heap);
    let global_va_table = flag(|d| &d.pipeline_uses_global_va_table)
        .then_some(ctx.global_va_table)
        .flatten();
    let uses_buffer_stride_table = flag(|d| &d.pipeline_uses_buffer_stride_table);
    let (writes, strides) = build_descriptor_writes(
        ctx,
        desc_cache,
        &DescriptorWriteInputs {
            inline_samplers: dev
                .and_then(|d| d.pipeline_inline_samplers.get(&p))
                .map_or(&[][..], Vec::as_slice),
            root_views: inputs.root_views,
            root_tables: inputs.root_tables,
            root_signature: inputs.root_signature,
            pso_root_layout: inputs.pso_root_layout,
            bound_sampler_heap: inputs.bound_sampler_heap,
            resource_slot_limit: dev.and_then(|d| d.pipeline_descriptor_slots.get(&p).copied()),
            sampler_slot_limit: dev.and_then(|d| d.pipeline_sampler_slots.get(&p).copied()),
            table_slot_limits: dev
                .and_then(|d| d.pipeline_table_slot_limits.get(&p))
                .map(Vec::as_slice),
            sampler_table_slot_limits: dev
                .and_then(|d| d.pipeline_sampler_table_slot_limits.get(&p))
                .map(Vec::as_slice),
            uses_sampler_heap,
            global_va_table,
            uses_buffer_stride_table,
        },
    );
    let heap_for = |on: bool, h: Option<u64>| {
        on.then_some(h)
            .flatten()
            .and_then(|id| ctx.tables.descriptor_heaps.get(&id))
    };
    BuiltRootBindings {
        writes,
        sampler_heap: heap_for(uses_sampler_heap, inputs.bound_sampler_heap)
            .and_then(|h| h.gpu_sampler_heap_set),
        resource_heap: heap_for(uses_resource_heap, inputs.bound_resource_heap)
            .and_then(|h| h.gpu_resource_heap_set),
        stride_entries: uses_buffer_stride_table.then_some(strides),
    }
}

fn emit_root_bindings_with_writes(
    inputs: &RootBindingInputs<'_>,
    built: BuiltRootBindings,
    stride_batch: &mut BufferStrideBatch,
    gpu_ops: &mut Vec<RecordedGpuOp>,
) {
    let total_dwords = inputs.root_constants.len().max(inputs.declared_push_dwords);
    if total_dwords > 0 {
        gpu_ops.push(RecordedGpuOp::PushConstants(PushConstantsOp {
            pipeline: inputs.pipeline,
            offset: 0,
            data: push_constants_bytes(inputs.root_constants, total_dwords),
        }));
    }
    let bind_idx = gpu_ops.len();
    gpu_ops.push(RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
        pipeline: inputs.pipeline,
        is_compute: inputs.is_compute,
        writes: built.writes,
        sampler_heap: built.sampler_heap,
        resource_heap: built.resource_heap,
    }));
    if let Some(entries) = built.stride_entries.as_deref() {
        stride_batch.record_bind(bind_idx, entries);
    }
}

fn resolve_push_constants<'a>(
    tables: &ObjectTables,
    root_signature: Option<u64>,
    pso_layout: Option<&RootArgumentLayout>,
    base: &'a [u32],
    overlay: &BundleRootConstantOverlay,
) -> Option<Cow<'a, [u32]>> {
    if overlay.is_empty() {
        return Some(Cow::Borrowed(base));
    }
    let layout = tables.resolve_root_argument_layout(root_signature, pso_layout);
    let mut merged = base.to_vec();
    match apply_root_constant_overlay(&mut merged, overlay, layout) {
        Ok(()) => Some(Cow::Owned(merged)),
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: failed to resolve deferred root constants: {err}");
            None
        }
    }
}

fn declared_push_constant_dwords(
    tables: &ObjectTables,
    root_signature: Option<u64>,
    pso_layout: Option<&RootArgumentLayout>,
) -> usize {
    tables
        .resolve_root_argument_layout(root_signature, pso_layout)
        .and_then(RootArgumentLayout::total_push_constant_dwords)
        .and_then(|dwords| usize::try_from(dwords).ok())
        .unwrap_or(0)
}

fn resolve_rectlist_draw(
    uma_staging: Option<UmaStagingView<'_>>,
    op_index: usize,
    mut draw_cmd: RecordedGpuOp,
) -> (Option<(BufferHandle, u64)>, RecordedGpuOp) {
    let slot0_override = if let RecordedGpuOp::Draw(draw) = &mut draw_cmd
        && let Some(staging) = uma_staging.and_then(|s| s.resolve_rectlist(op_index))
        && let Some(count) = draw.vertex_count.checked_mul(2)
    {
        draw.vertex_count = count;
        draw.first_vertex = 0;
        Some(staging)
    } else {
        None
    };
    (slot0_override, draw_cmd)
}

fn emit_draw_dynamic_state(
    state: &RecordedDrawState,
    width: u32,
    height: u32,
    gpu_ops: &mut Vec<RecordedGpuOp>,
) {
    let default_vp = ViewportOp {
        x: 0.0,
        y: 0.0,
        width: f32::from(u16::try_from(width).unwrap_or(u16::MAX)),
        height: f32::from(u16::try_from(height).unwrap_or(u16::MAX)),
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let default_sc = ScissorOp {
        x: 0,
        y: 0,
        width,
        height,
    };
    let empty_sc = ScissorOp {
        x: 0,
        y: 0,
        width: 0,
        height: 0,
    };
    let count = state.viewports.len().max(state.scissors.len()).max(1);
    if count == 1 {
        gpu_ops.push(RecordedGpuOp::SetViewport(
            state.viewports.first().copied().unwrap_or(default_vp),
        ));
        gpu_ops.push(RecordedGpuOp::SetScissor(
            state.scissors.first().copied().unwrap_or(default_sc),
        ));
    } else {
        let mut vps = state.viewports.clone();
        vps.resize(count, default_vp);
        let mut scs = state.scissors.clone();
        let pad_sc = if state.scissors.is_empty() {
            default_sc
        } else {
            empty_sc
        };
        scs.resize(count, pad_sc);
        gpu_ops.push(RecordedGpuOp::SetViewports(vps));
        gpu_ops.push(RecordedGpuOp::SetScissors(scs));
    }
    gpu_ops.push(RecordedGpuOp::SetStencilReference(
        state.stencil_ref.unwrap_or(0),
    ));
    gpu_ops.push(RecordedGpuOp::SetBlendConstants(
        state.blend_factor.unwrap_or([1.0; 4]),
    ));
    let depth_bounds_enabled = state
        .pso_descriptor
        .depth_stencil
        .flags
        .contains(DepthStencilFlags::DEPTH_BOUNDS_TEST_ENABLE);
    if let Some((min, max)) = state
        .depth_bounds
        .or_else(|| depth_bounds_enabled.then_some((0.0, 1.0)))
    {
        gpu_ops.push(RecordedGpuOp::SetDepthBounds { min, max });
    }
}

pub(crate) struct DrawEmitOut<'a> {
    pub desc_cache: &'a mut DescriptorTableCache,
    pub active_pass: &'a mut Option<ActiveRenderPass>,
    pub stride_batch: &'a mut BufferStrideBatch,
    pub gpu_ops: &'a mut Vec<RecordedGpuOp>,
}

pub(crate) fn emit_draw_ops(
    ctx: DrawTranslateCtx<'_>,
    op_index: usize,
    state: &RecordedDrawState,
    draw_cmd: RecordedGpuOp,
    out: &mut DrawEmitOut<'_>,
) -> bool {
    let Some(pipeline) = ctx.tables.devices.get(&ctx.dev_handle).and_then(|dev| {
        dev.resolved_pipelines
            .get(&(state.pipeline_digest, state.variant.clone()))
            .copied()
    }) else {
        return false;
    };
    let Some(pass) = build_rendering_pass(ctx.tables, ctx.dev_handle, state) else {
        return false;
    };
    let (width, height) = pass.extent();
    let declared_push_dwords = declared_push_constant_dwords(
        ctx.tables,
        state.root_signature,
        state.pso_descriptor.root_argument_layout.as_ref(),
    );
    let Some(resolved_constants) = resolve_push_constants(
        ctx.tables,
        state.root_signature,
        state.pso_descriptor.root_argument_layout.as_ref(),
        &state.root_constants,
        &state.root_constant_overlay,
    ) else {
        return false;
    };
    let root_inputs = RootBindingInputs {
        pipeline,
        is_compute: false,
        root_constants: resolved_constants.as_ref(),
        declared_push_dwords,
        root_views: &state.root_views,
        root_tables: &state.root_tables,
        root_signature: state.root_signature,
        pso_root_layout: state.pso_descriptor.root_argument_layout.as_ref(),
        bound_sampler_heap: state.bound_sampler_heap,
        bound_resource_heap: state.bound_resource_heap,
    };
    let built = build_root_descriptor_writes(ctx, out.desc_cache, &root_inputs);
    let can_continue =
        out.active_pass.as_ref() == Some(&pass) && !pass.overlaps_descriptors(&built.writes);
    if !can_continue {
        if out.active_pass.take().is_some() {
            out.gpu_ops.push(RecordedGpuOp::EndRendering);
        }
        out.gpu_ops.push(pass.clone().into_begin_op());
        *out.active_pass = Some(pass);
    }
    out.gpu_ops
        .push(RecordedGpuOp::BindGraphicsPipeline(pipeline));
    emit_draw_dynamic_state(state, width, height, out.gpu_ops);
    let (slot0_override, draw_cmd) = resolve_rectlist_draw(ctx.uma_staging, op_index, draw_cmd);
    emit_vertex_buffer_binds(
        ctx.tables,
        ctx.uma_staging,
        &state.vertex_buffers,
        slot0_override,
        out.gpu_ops,
    );
    if let Some(ib) = state.index_buffer
        && let Some((buffer, offset)) =
            resolve_buffer_source(ctx.tables, ctx.uma_staging, ib.source)
    {
        out.gpu_ops
            .push(RecordedGpuOp::BindIndexBuffer(IndexBufferBind {
                buffer,
                offset,
                index_32bit: ib.index_32bit,
            }));
    }
    emit_root_bindings_with_writes(&root_inputs, built, out.stride_batch, out.gpu_ops);
    out.gpu_ops.push(draw_cmd);
    true
}

pub(crate) fn emit_dispatch_bindings(
    ctx: DrawTranslateCtx<'_>,
    desc_cache: &mut DescriptorTableCache,
    pipeline: PipelineHandle,
    state: &RecordedDispatchState,
    stride_batch: &mut BufferStrideBatch,
    gpu_ops: &mut Vec<RecordedGpuOp>,
) -> bool {
    let declared_push_dwords = declared_push_constant_dwords(
        ctx.tables,
        state.root_signature,
        state.pso_root_layout.as_ref(),
    );
    let Some(resolved_constants) = resolve_push_constants(
        ctx.tables,
        state.root_signature,
        state.pso_root_layout.as_ref(),
        &state.root_constants,
        &state.root_constant_overlay,
    ) else {
        return false;
    };
    gpu_ops.push(RecordedGpuOp::BindComputePipeline(pipeline));
    let root_inputs = RootBindingInputs {
        pipeline,
        is_compute: true,
        root_constants: resolved_constants.as_ref(),
        declared_push_dwords,
        root_views: &state.root_views,
        root_tables: &state.root_tables,
        root_signature: state.root_signature,
        pso_root_layout: state.pso_root_layout.as_ref(),
        bound_sampler_heap: state.bound_sampler_heap,
        bound_resource_heap: state.bound_resource_heap,
    };
    let built = build_root_descriptor_writes(ctx, desc_cache, &root_inputs);
    emit_root_bindings_with_writes(&root_inputs, built, stride_batch, gpu_ops);
    true
}

pub(crate) fn emit_dispatch_ops(
    ctx: DrawTranslateCtx<'_>,
    desc_cache: &mut DescriptorTableCache,
    state: &RecordedDispatchState,
    stride_batch: &mut BufferStrideBatch,
    gpu_ops: &mut Vec<RecordedGpuOp>,
) -> bool {
    let Some(dev) = ctx.tables.devices.get(&ctx.dev_handle) else {
        return false;
    };
    let Some(&pipeline) = dev
        .resolved_pipelines
        .get(&(state.pipeline_digest, state.variant.clone()))
    else {
        return false;
    };
    let [group_x, group_y, group_z] = if state.use_thread_dimensions {
        let Some(&[wx, wy, wz]) = dev.pipeline_workgroup_sizes.get(&pipeline) else {
            return false;
        };
        [
            state.group_x.div_ceil(wx.max(1)),
            state.group_y.div_ceil(wy.max(1)),
            state.group_z.div_ceil(wz.max(1)),
        ]
    } else {
        [state.group_x, state.group_y, state.group_z]
    };
    if emit_dispatch_bindings(ctx, desc_cache, pipeline, state, stride_batch, gpu_ops) {
        gpu_ops.push(RecordedGpuOp::Dispatch(DispatchOp {
            group_x,
            group_y,
            group_z,
        }));
        true
    } else {
        false
    }
}
