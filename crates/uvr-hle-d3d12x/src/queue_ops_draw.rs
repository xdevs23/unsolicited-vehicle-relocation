// SPDX-License-Identifier: MIT

use std::borrow::Cow;

use uvr_gfx_core::{
    BindDescriptorsOp, BufferHandle, DescriptorBindingWrite, DescriptorResourceRef, DispatchOp,
    ImageHandle, IndexBufferBind, PipelineHandle, PixelFormat, PushConstantsOp, RecordedGpuOp,
    RenderingPassOp, RootArgumentLayout, SamplerHeapSetHandle, ScissorOp, VertexBufferBind,
    ViewportOp,
};

use crate::descriptor_table_cache::DescriptorTableCache;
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

impl<'a> DrawTranslateCtx<'a> {
    pub(crate) const fn new(
        tables: &'a ObjectTables,
        dev_handle: u64,
        uma_staging: Option<UmaStagingView<'a>>,
        global_va_table: Option<(BufferHandle, u64)>,
        live_guest_mem: bool,
    ) -> Self {
        Self {
            tables,
            dev_handle,
            uma_staging,
            global_va_table,
            live_guest_mem,
        }
    }
}

fn push_constants_bytes(constants: &[u32], total_dwords: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(total_dwords.saturating_mul(4));
    for &word in constants {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    let target_bytes = total_dwords.saturating_mul(4);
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
    pso_root_layout: Option<&'a uvr_gfx_core::RootArgumentLayout>,
    bound_sampler_heap: Option<u64>,
}

fn build_root_descriptor_writes(
    ctx: DrawTranslateCtx<'_>,
    desc_cache: &mut DescriptorTableCache,
    inputs: &RootBindingInputs<'_>,
) -> (Vec<DescriptorBindingWrite>, Option<SamplerHeapSetHandle>) {
    let dev = ctx.tables.devices.get(&ctx.dev_handle);
    let uses_sampler_heap = dev
        .and_then(|d| d.pipeline_uses_sampler_heap.get(&inputs.pipeline).copied())
        .unwrap_or(false);
    let global_va_table = dev
        .filter(|d| {
            d.pipeline_uses_global_va_table
                .get(&inputs.pipeline)
                .copied()
                .unwrap_or(false)
        })
        .and(ctx.global_va_table);
    let writes = build_descriptor_writes(
        ctx,
        desc_cache,
        &DescriptorWriteInputs {
            inline_samplers: dev
                .and_then(|d| d.pipeline_inline_samplers.get(&inputs.pipeline))
                .map_or(&[][..], Vec::as_slice),
            root_views: inputs.root_views,
            root_tables: inputs.root_tables,
            root_signature: inputs.root_signature,
            pso_root_layout: inputs.pso_root_layout,
            bound_sampler_heap: inputs.bound_sampler_heap,
            resource_slot_limit: dev
                .and_then(|d| d.pipeline_descriptor_slots.get(&inputs.pipeline).copied()),
            sampler_slot_limit: dev
                .and_then(|d| d.pipeline_sampler_slots.get(&inputs.pipeline).copied()),
            table_slot_limits: dev
                .and_then(|d| d.pipeline_table_slot_limits.get(&inputs.pipeline))
                .map(Vec::as_slice),
            sampler_table_slot_limits: dev
                .and_then(|d| d.pipeline_sampler_table_slot_limits.get(&inputs.pipeline))
                .map(Vec::as_slice),
            uses_sampler_heap,
            global_va_table,
        },
    );
    let sampler_heap = uses_sampler_heap
        .then_some(inputs.bound_sampler_heap)
        .flatten()
        .and_then(|h| ctx.tables.descriptor_heaps.get(&h))
        .and_then(|heap| heap.gpu_sampler_heap_set);
    (writes, sampler_heap)
}

fn emit_root_bindings_with_writes(
    inputs: &RootBindingInputs<'_>,
    writes: Vec<DescriptorBindingWrite>,
    sampler_heap: Option<SamplerHeapSetHandle>,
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
    gpu_ops.push(RecordedGpuOp::BindDescriptors(BindDescriptorsOp {
        pipeline: inputs.pipeline,
        is_compute: inputs.is_compute,
        writes,
        sampler_heap,
    }));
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
    pso_layout: Option<&uvr_gfx_core::RootArgumentLayout>,
) -> usize {
    tables
        .resolve_root_argument_layout(root_signature, pso_layout)
        .and_then(uvr_gfx_core::RootArgumentLayout::total_push_constant_dwords)
        .and_then(|dwords| usize::try_from(dwords).ok())
        .unwrap_or(0)
}

fn descriptors_overlap_pass_attachments(
    pass: &RenderingPassOp,
    writes: &[DescriptorBindingWrite],
) -> bool {
    writes.iter().any(|write| {
        let DescriptorResourceRef::Image { image, .. } = write.resource else {
            return false;
        };
        pass.color_attachments.contains(&image) || pass.depth_stencil == Some(image)
    })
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

fn build_rendering_pass(
    tables: &ObjectTables,
    state: &RecordedDrawState,
) -> Option<RenderingPassOp> {
    let mut color_attachments: Vec<ImageHandle> = Vec::with_capacity(state.rtv_resources.len());
    let mut color_attachment_formats: Vec<PixelFormat> =
        Vec::with_capacity(state.rtv_resources.len());
    let mut extent: Option<(u32, u32)> = None;
    for (idx, res_h) in state.rtv_resources.iter().enumerate() {
        if let Some(res_h) = res_h
            && let Some(res) = tables.resources.get(res_h)
            && let Some(img) = res.gpu_image
        {
            color_attachments.push(img);
            let fmt = state
                .pso_descriptor
                .color_formats
                .get(idx)
                .copied()
                .filter(|&f| f != PixelFormat::Unknown)
                .or_else(|| state.variant.bound_rtv_formats.get(idx).copied())
                .unwrap_or(PixelFormat::Unknown);
            color_attachment_formats.push(fmt);
            if extent.is_none() {
                let w = u32::try_from(res.desc.width).unwrap_or(1).max(1);
                let h = res.desc.height.max(1);
                extent = Some((w, h));
            }
        }
    }
    let depth_stencil = state
        .dsv_resource
        .and_then(|res_h| tables.resources.get(&res_h))
        .and_then(|res| {
            res.gpu_image.inspect(|_| {
                if extent.is_none() {
                    let w = u32::try_from(res.desc.width).unwrap_or(1).max(1);
                    let h = res.desc.height.max(1);
                    extent = Some((w, h));
                }
            })
        });
    if color_attachments.is_empty() && depth_stencil.is_none() {
        return None;
    }
    let (width, height) = extent.unwrap_or((1, 1));
    Some(RenderingPassOp {
        color_attachments,
        color_attachment_formats,
        depth_stencil,
        width,
        height,
    })
}

pub(crate) fn emit_draw_ops(
    ctx: DrawTranslateCtx<'_>,
    desc_cache: &mut DescriptorTableCache,
    op_index: usize,
    state: &RecordedDrawState,
    draw_cmd: RecordedGpuOp,
    active_pass: &mut Option<RenderingPassOp>,
    gpu_ops: &mut Vec<RecordedGpuOp>,
) -> bool {
    let Some(pipeline) = ctx.tables.devices.get(&ctx.dev_handle).and_then(|dev| {
        dev.resolved_pipelines
            .get(&(state.pipeline_digest, state.variant.clone()))
            .copied()
    }) else {
        return false;
    };
    let Some(pass) = build_rendering_pass(ctx.tables, state) else {
        return false;
    };
    let (width, height) = (pass.width, pass.height);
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
    };
    let (writes, sampler_heap) = build_root_descriptor_writes(ctx, desc_cache, &root_inputs);
    let can_continue = active_pass.as_ref() == Some(&pass)
        && !descriptors_overlap_pass_attachments(&pass, &writes);
    if !can_continue {
        if active_pass.take().is_some() {
            gpu_ops.push(RecordedGpuOp::EndRendering);
        }
        gpu_ops.push(RecordedGpuOp::BeginRendering(pass.clone()));
        *active_pass = Some(pass);
    }
    gpu_ops.push(RecordedGpuOp::BindGraphicsPipeline(pipeline));
    let viewport = state.viewport.unwrap_or_else(|| ViewportOp {
        x: 0.0,
        y: 0.0,
        width: f32::from(u16::try_from(width).unwrap_or(u16::MAX)),
        height: f32::from(u16::try_from(height).unwrap_or(u16::MAX)),
        min_depth: 0.0,
        max_depth: 1.0,
    });
    gpu_ops.push(RecordedGpuOp::SetViewport(viewport));
    let scissor = state.scissor.unwrap_or(ScissorOp {
        x: 0,
        y: 0,
        width,
        height,
    });
    gpu_ops.push(RecordedGpuOp::SetScissor(scissor));
    let stencil_ref = state.stencil_ref.unwrap_or(0);
    let blend_factor = state.blend_factor.unwrap_or([1.0; 4]);
    gpu_ops.push(RecordedGpuOp::SetStencilReference(stencil_ref));
    gpu_ops.push(RecordedGpuOp::SetBlendConstants(blend_factor));
    let (slot0_override, draw_cmd) = resolve_rectlist_draw(ctx.uma_staging, op_index, draw_cmd);
    emit_vertex_buffer_binds(
        ctx.tables,
        ctx.uma_staging,
        &state.vertex_buffers,
        slot0_override,
        gpu_ops,
    );
    if let Some(ib) = state.index_buffer
        && let Some((buffer, offset)) =
            resolve_buffer_source(ctx.tables, ctx.uma_staging, ib.source)
    {
        gpu_ops.push(RecordedGpuOp::BindIndexBuffer(IndexBufferBind {
            buffer,
            offset,
            index_32bit: ib.index_32bit,
        }));
    }
    emit_root_bindings_with_writes(&root_inputs, writes, sampler_heap, gpu_ops);
    gpu_ops.push(draw_cmd);
    true
}

pub(crate) fn emit_dispatch_ops(
    ctx: DrawTranslateCtx<'_>,
    desc_cache: &mut DescriptorTableCache,
    state: &RecordedDispatchState,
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
    gpu_ops.push(RecordedGpuOp::BindComputePipeline(pipeline));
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
    };
    let (writes, sampler_heap) = build_root_descriptor_writes(ctx, desc_cache, &root_inputs);
    emit_root_bindings_with_writes(&root_inputs, writes, sampler_heap, gpu_ops);
    gpu_ops.push(RecordedGpuOp::Dispatch(DispatchOp {
        group_x,
        group_y,
        group_z,
    }));
    true
}
