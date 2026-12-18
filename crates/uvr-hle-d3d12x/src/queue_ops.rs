// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use uvr_gfx_core::{
    ClearColorOp, ClearDepthStencilOp, DrawIndexedOp, DrawOp, ImageHandle, MemoryBarrierOp,
    RecordedGpuOp, RenderingPassOp,
};

use crate::queue_ops_copy::translate_copy_op;
use crate::queue_ops_descriptors::collect_table_descriptors;
use crate::queue_ops_draw::{DrawTranslateCtx, emit_dispatch_ops, emit_draw_ops};
use crate::state::{CbvSrvUavDescriptor, ObjectTables, RecordedCmdOp, RecordedDrawState};
use crate::uma_mirror::UmaStagingView;

pub(crate) struct TranslatedOps {
    pub gpu_ops: Vec<RecordedGpuOp>,
    pub gpu_written_images: Vec<ImageHandle>,
}

#[derive(Default)]
pub(crate) struct WrittenImages {
    seen: HashSet<ImageHandle>,
    list: Vec<ImageHandle>,
}

impl WrittenImages {
    pub(crate) fn push(&mut self, img: ImageHandle) {
        if self.seen.insert(img) {
            self.list.push(img);
        }
    }
}

fn push_written_resource_image(tables: &ObjectTables, res_handle: u64, out: &mut WrittenImages) {
    if let Some(img) = tables.resources.get(&res_handle).and_then(|r| r.gpu_image) {
        out.push(img);
    }
}

fn translate_clear_or_barrier_op(
    tables: &ObjectTables,
    op: &RecordedCmdOp,
    gpu_ops: &mut Vec<RecordedGpuOp>,
    gpu_written_images: &mut WrittenImages,
) {
    match op {
        RecordedCmdOp::ClearColor {
            resource,
            view_format,
            color,
            rects,
        } => {
            if let Some(image) = tables.resources.get(resource).and_then(|r| r.gpu_image) {
                gpu_written_images.push(image);
                gpu_ops.push(RecordedGpuOp::ClearColorImage(ClearColorOp {
                    image,
                    view_format: *view_format,
                    color: *color,
                    rects: rects.clone(),
                }));
            }
        }
        RecordedCmdOp::ClearDepthStencil {
            resource,
            depth,
            stencil,
            rects,
        } => {
            if let Some(image) = tables.resources.get(resource).and_then(|r| r.gpu_image) {
                gpu_written_images.push(image);
                gpu_ops.push(RecordedGpuOp::ClearDepthStencilImage(ClearDepthStencilOp {
                    image,
                    depth: *depth,
                    stencil: *stencil,
                    rects: rects.clone(),
                }));
            }
        }
        RecordedCmdOp::MemoryBarrier {
            src_stage,
            dst_stage,
        } => {
            gpu_ops.push(RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
                src_stage: *src_stage,
                dst_stage: *dst_stage,
            }));
        }
        _ => {}
    }
}

fn collect_uav_table_writes(
    tables: &ObjectTables,
    dev_handle: u64,
    root_tables: &[(u32, u64)],
    live_guest_mem: bool,
    slot_limit: Option<u32>,
    gpu_written_images: &mut WrittenImages,
) {
    for &(_, base_gpu_handle) in root_tables {
        for (_, desc) in collect_table_descriptors(
            tables,
            dev_handle,
            base_gpu_handle,
            live_guest_mem,
            slot_limit,
        ) {
            if let CbvSrvUavDescriptor::Image {
                resource_handle,
                is_uav: true,
                ..
            } = desc
            {
                push_written_resource_image(tables, resource_handle, gpu_written_images);
            }
        }
    }
}

fn collect_draw_written_images(
    tables: &ObjectTables,
    dev_handle: u64,
    state: &RecordedDrawState,
    live_guest_mem: bool,
    gpu_written_images: &mut WrittenImages,
) {
    for res_h in state.rtv_resources.iter().flatten() {
        push_written_resource_image(tables, *res_h, gpu_written_images);
    }
    if let Some(dsv_h) = state.dsv_resource {
        push_written_resource_image(tables, dsv_h, gpu_written_images);
    }
    let slot_limit =
        tables.resolved_pipeline_slot_limit(dev_handle, state.pipeline_digest, &state.variant);
    collect_uav_table_writes(
        tables,
        dev_handle,
        &state.root_tables,
        live_guest_mem,
        slot_limit,
        gpu_written_images,
    );
}

fn close_active_pass(active_pass: &mut Option<RenderingPassOp>, gpu_ops: &mut Vec<RecordedGpuOp>) {
    if active_pass.take().is_some() {
        gpu_ops.push(RecordedGpuOp::EndRendering);
    }
}

fn extract_draw_cmd(op: &RecordedCmdOp) -> Option<(&RecordedDrawState, RecordedGpuOp)> {
    match op {
        RecordedCmdOp::Draw {
            state,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => Some((
            state,
            RecordedGpuOp::Draw(DrawOp {
                vertex_count: *vertex_count,
                instance_count: *instance_count,
                first_vertex: *first_vertex,
                first_instance: *first_instance,
            }),
        )),
        RecordedCmdOp::DrawIndexed {
            state,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        } => Some((
            state,
            RecordedGpuOp::DrawIndexed(DrawIndexedOp {
                index_count: *index_count,
                instance_count: *instance_count,
                first_index: *first_index,
                vertex_offset: *vertex_offset,
                first_instance: *first_instance,
            }),
        )),
        _ => None,
    }
}

pub(crate) fn translate_recorded_ops(
    tables: &mut ObjectTables,
    dev_handle: u64,
    recorded_ops: &[RecordedCmdOp],
    uma_staging: Option<UmaStagingView<'_>>,
    live_guest_mem: bool,
) -> TranslatedOps {
    let mut gpu_ops = Vec::with_capacity(recorded_ops.len());
    let mut gpu_written_images = WrittenImages::default();
    let mut active_pass: Option<RenderingPassOp> = None;
    for (op_index, op) in recorded_ops.iter().enumerate() {
        if matches!(op, RecordedCmdOp::WriteValue { .. }) {
            continue;
        }
        if let Some((state, draw_cmd)) = extract_draw_cmd(op) {
            let ctx = DrawTranslateCtx::new(tables, dev_handle, uma_staging, live_guest_mem);
            if emit_draw_ops(
                ctx,
                op_index,
                state,
                draw_cmd,
                &mut active_pass,
                &mut gpu_ops,
            ) {
                collect_draw_written_images(
                    tables,
                    dev_handle,
                    state,
                    live_guest_mem,
                    &mut gpu_written_images,
                );
            }
            continue;
        }
        close_active_pass(&mut active_pass, &mut gpu_ops);
        match op {
            RecordedCmdOp::Dispatch(state) => {
                let ctx = DrawTranslateCtx::new(tables, dev_handle, uma_staging, live_guest_mem);
                if emit_dispatch_ops(ctx, state, &mut gpu_ops) {
                    let slot_limit = tables.resolved_pipeline_slot_limit(
                        dev_handle,
                        state.pipeline_digest,
                        &state.variant,
                    );
                    collect_uav_table_writes(
                        tables,
                        dev_handle,
                        &state.root_tables,
                        live_guest_mem,
                        slot_limit,
                        &mut gpu_written_images,
                    );
                }
            }
            RecordedCmdOp::ClearColor { .. }
            | RecordedCmdOp::ClearDepthStencil { .. }
            | RecordedCmdOp::MemoryBarrier { .. } => {
                translate_clear_or_barrier_op(tables, op, &mut gpu_ops, &mut gpu_written_images);
            }
            _ => translate_copy_op(tables, op, &mut gpu_ops, &mut gpu_written_images),
        }
    }
    close_active_pass(&mut active_pass, &mut gpu_ops);
    TranslatedOps {
        gpu_ops,
        gpu_written_images: gpu_written_images.list,
    }
}
