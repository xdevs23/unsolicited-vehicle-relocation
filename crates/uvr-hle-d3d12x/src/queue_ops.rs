// SPDX-License-Identifier: MIT

#[path = "queue_ops_indirect.rs"]
pub(crate) mod indirect;
#[path = "queue_ops_pass.rs"]
mod pass;
#[path = "queue_ops_written.rs"]
#[forbid(unsafe_code)]
mod written;

use uvr_gfx_core::{
    BarrierStage, DrawIndexedOp, DrawMeshTasksOp, DrawOp, ImageHandle, MemoryBarrierOp,
    RecordedGpuOp,
};
use uvr_runtime_core::PhysicalPageStore;

use self::indirect::{IndirectEmitOut, IndirectTranslateTarget, translate_execute_indirect};
pub(crate) use self::pass::{ActiveRenderPass, build_rendering_pass};
pub(crate) use self::written::{
    TranslatedOps, WrittenResources, collect_draw_written_resources, collect_uav_writes,
};
use crate::buffer_stride_table::BufferStrideBatch;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::global_va_table::GlobalVaTableBindings;
use crate::image_binding_resolve::ImageWriteOverlay;
use crate::pso_resolve::PendingAsyncPipelines;
use crate::queue_ops_clear::translate_clear_or_barrier_op;
use crate::queue_ops_copy::translate_copy_op;
use crate::queue_ops_draw::{DrawEmitOut, DrawTranslateCtx, emit_dispatch_ops, emit_draw_ops};
use crate::queue_ops_query::QueryStagingView;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::state::{ObjectTables, RecordedCmdOp, RecordedDrawState};
use crate::state_services::D3D12XServices;
use crate::uma_mirror::UmaStagingView;

pub(crate) fn close_active_pass(
    active_pass: &mut Option<ActiveRenderPass>,
    gpu_ops: &mut Vec<RecordedGpuOp>,
) {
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
        RecordedCmdOp::DispatchMesh {
            state,
            group_x,
            group_y,
            group_z,
        } => Some((
            state,
            RecordedGpuOp::DrawMeshTasks(DrawMeshTasksOp {
                group_x: *group_x,
                group_y: *group_y,
                group_z: *group_z,
            }),
        )),
        _ => None,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TranslateOpsCtx<'a> {
    pub dev_handle: u64,
    pub services: &'a D3D12XServices,
    pub page_store: Option<&'a dyn PhysicalPageStore>,
    pub uma_staging: Option<UmaStagingView<'a>>,
    pub pooled_raw_uma: &'a PooledRawUmaBindings,
    pub query_staging: Option<QueryStagingView<'a>>,
    pub global_va_table: Option<&'a GlobalVaTableBindings>,
    pub uploaded_images: &'a [ImageHandle],
    pub live_guest_mem: bool,
    pub pending_async: &'a PendingAsyncPipelines,
}

impl<'a> TranslateOpsCtx<'a> {
    fn draw_ctx(
        self,
        tables: &'a ObjectTables,
        write_overlay: Option<&'a ImageWriteOverlay>,
    ) -> DrawTranslateCtx<'a> {
        DrawTranslateCtx {
            tables,
            dev_handle: self.dev_handle,
            uma_staging: self.uma_staging,
            pooled_raw_uma: self.pooled_raw_uma,
            global_va_table: self.global_va_table,
            live_guest_mem: self.live_guest_mem,
            write_overlay,
        }
    }

    fn is_pending_async(self, state: &RecordedDrawState) -> bool {
        self.pending_async
            .contains(state.pipeline_digest, &state.variant)
    }
}

pub(crate) fn translate_recorded_ops(
    tables: &mut ObjectTables,
    tctx: TranslateOpsCtx<'_>,
    recorded_ops: &[RecordedCmdOp],
    desc_cache: &mut DescriptorTableCache,
    stride_batch: &mut BufferStrideBatch,
) -> TranslatedOps {
    let mut gpu_ops = Vec::with_capacity(recorded_ops.len());
    let mut written = WrittenResources::with_overlay(tables, tctx.dev_handle, tctx.uploaded_images);
    let mut active_pass: Option<ActiveRenderPass> = None;
    let mut deferred_draws = 0u64;
    for (op_index, op) in recorded_ops.iter().enumerate() {
        if matches!(op, RecordedCmdOp::WriteValue { .. }) {
            continue;
        }
        if let Some((state, draw_cmd)) = extract_draw_cmd(op) {
            let mut draw_out = DrawEmitOut {
                desc_cache,
                active_pass: &mut active_pass,
                stride_batch,
                gpu_ops: &mut gpu_ops,
            };
            if emit_draw_ops(
                tctx.draw_ctx(tables, Some(written.write_overlay())),
                op_index,
                state,
                draw_cmd,
                &mut draw_out,
            ) {
                collect_draw_written_resources(
                    tables,
                    tctx.dev_handle,
                    desc_cache,
                    tctx.pooled_raw_uma,
                    state,
                    tctx.live_guest_mem,
                    &mut written,
                );
            } else if tctx.is_pending_async(state) {
                deferred_draws = deferred_draws.saturating_add(1);
            }
            continue;
        }
        if let RecordedCmdOp::ExecuteIndirect(indirect) = op {
            let mut ind_out = IndirectEmitOut {
                desc_cache,
                active_pass: &mut active_pass,
                stride_batch,
                gpu_ops: &mut gpu_ops,
                written: &mut written,
                deferred_draws: &mut deferred_draws,
            };
            translate_execute_indirect(
                tables,
                IndirectTranslateTarget {
                    dev_handle: tctx.dev_handle,
                    op_index,
                    uma_staging: tctx.uma_staging,
                    pooled_raw_uma: tctx.pooled_raw_uma,
                    global_va_table: tctx.global_va_table,
                    live_guest_mem: tctx.live_guest_mem,
                    pending_async: tctx.pending_async,
                },
                indirect,
                &mut ind_out,
            );
            continue;
        }
        close_active_pass(&mut active_pass, &mut gpu_ops);
        match op {
            RecordedCmdOp::Dispatch(state) => {
                if emit_dispatch_ops(
                    tctx.draw_ctx(tables, Some(written.write_overlay())),
                    desc_cache,
                    state,
                    stride_batch,
                    &mut gpu_ops,
                ) {
                    collect_uav_writes(
                        tables,
                        tctx.dev_handle,
                        desc_cache,
                        tctx.pooled_raw_uma,
                        state.root_bindings(),
                        tctx.live_guest_mem,
                        &mut written,
                    );
                }
            }
            RecordedCmdOp::WaitMemory { .. } => {
                gpu_ops.push(RecordedGpuOp::MemoryBarrier(MemoryBarrierOp {
                    src_stage: BarrierStage::All,
                    dst_stage: BarrierStage::All,
                }));
            }
            RecordedCmdOp::ClearColor { .. }
            | RecordedCmdOp::FillBuffer { .. }
            | RecordedCmdOp::ClearDepthStencil { .. }
            | RecordedCmdOp::MemoryBarrier { .. } => {
                translate_clear_or_barrier_op(tables, op, &mut gpu_ops, &mut written);
            }
            _ => translate_copy_op(tables, tctx, op_index, op, &mut gpu_ops, &mut written),
        }
    }
    close_active_pass(&mut active_pass, &mut gpu_ops);
    written.flush_resource_heap_uav_writes(tables, tctx.dev_handle);
    written.into_translated(gpu_ops, deferred_draws, tctx.global_va_table.is_some())
}
