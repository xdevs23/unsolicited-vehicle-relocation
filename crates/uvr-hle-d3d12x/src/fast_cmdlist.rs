// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::DrainPushError;
use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::BarrierStage;
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle};
use uvr_runtime_core::{ComCallOutcome, ComInvokeContext, ComInvokeOutcome};

use crate::cmdlist_bind::decode_descriptor_heaps;
use crate::cmdlist_com::{
    D3D12X_DISPATCH_FLAG_USE_THREAD_DIMENSIONS, decode_resource_barriers,
    is_noop_command_list_slot, is_pipeline_flush_barrier_slot,
};
use crate::cmdlist_decode::{decode_index_buffer_view, decode_vertex_buffers};
use crate::cmdlist_draw::decode_indirect_args;
use crate::cmdlist_render::{decode_blend_factor, decode_scissor_rects, decode_viewports};
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fast_cmd_ops::{BoundDescriptorHeaps, PipelinedCmdOp, PipelinedDrawOp};
use crate::fast_cmdlist_decode::{
    decode_local_clear_dsv, decode_local_clear_rtv, decode_local_copy_buffer,
    decode_local_copy_resource, decode_local_copy_texture, decode_local_render_targets,
    decode_local_root_constants, decode_local_wait_memory, decode_local_write_value,
};
use crate::fast_views::{CommandListFastState, FastTableViews};
use crate::object_com::{com_err, com_ok};
use crate::pso_enums::decode_primitive_topology;
use crate::tables_handle::D3D12TablesHandle;

pub(crate) enum LocalCmdAction {
    Fallback,
    Immediate(ComCallOutcome),
    Enqueue(Arc<CommandListFastState>, PipelinedCmdOp),
}

pub(crate) fn require_fast_open(
    views: &FastTableViews,
    handle: u64,
) -> Result<Arc<CommandListFastState>, ComCallOutcome> {
    let Some(cmd) = views.command_list(handle) else {
        return Err(com_err(&D3D12XError::UnknownHandle { handle }));
    };
    if cmd.is_closed() {
        return Err(com_err(&D3D12XError::InvalidArgument));
    }
    Ok(cmd)
}

fn enqueue_if_open(views: &FastTableViews, handle: u64, op: PipelinedCmdOp) -> LocalCmdAction {
    match require_fast_open(views, handle) {
        Ok(cmd) => LocalCmdAction::Enqueue(cmd, op),
        Err(outcome) => LocalCmdAction::Immediate(outcome),
    }
}

fn decode_local_action_cmd(
    views: &FastTableViews,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> LocalCmdAction {
    if is_pipeline_flush_barrier_slot(slot) {
        return enqueue_if_open(
            views,
            handle,
            PipelinedCmdOp::MemoryBarrier {
                src_stage: BarrierStage::All,
                dst_stage: BarrierStage::All,
            },
        );
    }
    match slot {
        11 => {
            let pso_ptr = args.first().copied().unwrap_or(0);
            // SAFETY: Caller passed optional `pPipelineState` as an `ID3D12PipelineState *` COM proxy.
            let pso_handle =
                unsafe { read_com_proxy_handle(pso_ptr, ComInterfaceId::D3D12PipelineState) }.ok();
            let bound_pso = pso_handle.and_then(|h| views.pipeline_state(h));
            let cmd = match require_fast_open(views, handle) {
                Ok(cmd) => cmd,
                Err(outcome) => return LocalCmdAction::Immediate(outcome),
            };
            cmd.sync_root_sigs(None, None);
            LocalCmdAction::Enqueue(cmd, PipelinedCmdOp::ClearState { bound_pso })
        }
        12 => enqueue_if_open(
            views,
            handle,
            PipelinedCmdOp::Draw(PipelinedDrawOp::DrawInstanced {
                vertex_count: arg_u32_at(args, 0).unwrap_or(0),
                instance_count: arg_u32_at(args, 1).unwrap_or(0),
                first_vertex: arg_u32_at(args, 2).unwrap_or(0),
                first_instance: arg_u32_at(args, 3).unwrap_or(0),
            }),
        ),
        13 => enqueue_if_open(
            views,
            handle,
            PipelinedCmdOp::Draw(PipelinedDrawOp::DrawIndexedInstanced {
                index_count: arg_u32_at(args, 0).unwrap_or(0),
                instance_count: arg_u32_at(args, 1).unwrap_or(0),
                first_index: arg_u32_at(args, 2).unwrap_or(0),
                vertex_offset: arg_u32_at(args, 3).unwrap_or(0),
                first_instance: arg_u32_at(args, 4).unwrap_or(0),
            }),
        ),
        14 | 80 => {
            let use_thread_dimensions = slot == 80
                && (arg_u32_at(args, 3).unwrap_or(0) & D3D12X_DISPATCH_FLAG_USE_THREAD_DIMENSIONS)
                    != 0;
            enqueue_if_open(
                views,
                handle,
                PipelinedCmdOp::Draw(PipelinedDrawOp::Dispatch {
                    groups: [
                        arg_u32_at(args, 0).unwrap_or(0),
                        arg_u32_at(args, 1).unwrap_or(0),
                        arg_u32_at(args, 2).unwrap_or(0),
                    ],
                    use_thread_dimensions,
                }),
            )
        }
        129 => enqueue_if_open(
            views,
            handle,
            PipelinedCmdOp::Draw(PipelinedDrawOp::DispatchMesh {
                group_x: arg_u32_at(args, 0).unwrap_or(0),
                group_y: arg_u32_at(args, 1).unwrap_or(0),
                group_z: arg_u32_at(args, 2).unwrap_or(0),
            }),
        ),
        15 => decode_local_copy_buffer(views, handle, args),
        16 | 85 => decode_local_copy_texture(views, handle, args),
        17 | 86 => decode_local_copy_resource(views, handle, args),
        50 => decode_local_render_targets(views, handle, args),
        51 => decode_local_clear_dsv(views, handle, args),
        52 => decode_local_clear_rtv(views, handle, args),
        61 => match decode_indirect_args(args) {
            Ok(None) => LocalCmdAction::Immediate(com_ok(HRESULT_S_OK)),
            Ok(Some(decoded)) => {
                if !views.has_command_signature(decoded.command_signature) {
                    return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
                }
                enqueue_if_open(
                    views,
                    handle,
                    PipelinedCmdOp::ExecuteIndirect(Box::new(decoded)),
                )
            }
            Err(outcome) => LocalCmdAction::Immediate(outcome),
        },
        71 | 72 => decode_local_write_value(views, handle, args, slot == 72),
        73 | 74 => decode_local_wait_memory(views, handle, args, slot == 74),
        _ => LocalCmdAction::Fallback,
    }
}

fn decode_local_root_and_ia_cmd(
    views: &FastTableViews,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> LocalCmdAction {
    match slot {
        33 | 34 => {
            let graphics = slot == 34;
            let rs_ptr = args.first().copied().unwrap_or(0);
            // SAFETY: Caller passed `pRootSignature` as an `ID3D12RootSignature *` COM proxy.
            let rs_handle =
                unsafe { read_com_proxy_handle(rs_ptr, ComInterfaceId::D3D12RootSignature) }.ok();
            let cmd = match require_fast_open(views, handle) {
                Ok(cmd) => cmd,
                Err(outcome) => return LocalCmdAction::Immediate(outcome),
            };
            cmd.set_bound_root_sig(graphics, rs_handle);
            LocalCmdAction::Enqueue(
                cmd,
                PipelinedCmdOp::SetRootSignature {
                    graphics,
                    rs_handle,
                },
            )
        }
        35 | 36 => {
            let Some(param_index) = arg_u32_at(args, 0) else {
                return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
            };
            enqueue_if_open(
                views,
                handle,
                PipelinedCmdOp::SetRootDescriptorTable {
                    graphics: slot == 36,
                    param_index,
                    base_gpu_handle: args.get(1).copied().unwrap_or(0),
                },
            )
        }
        37..=40 => {
            decode_local_root_constants(views, handle, args, matches!(slot, 38 | 40), slot <= 38)
        }
        41..=46 => {
            let Some(param_index) = arg_u32_at(args, 0) else {
                return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
            };
            if usize::try_from(param_index).is_err() {
                return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
            }
            enqueue_if_open(
                views,
                handle,
                PipelinedCmdOp::BindRootViewVa {
                    slot,
                    param_index,
                    gpu_va: args.get(1).copied().unwrap_or(0),
                },
            )
        }
        47 => match decode_index_buffer_view(args) {
            Ok(view) => enqueue_if_open(views, handle, PipelinedCmdOp::SetIndexBuffer(view)),
            Err(outcome) => LocalCmdAction::Immediate(outcome),
        },
        48 => match decode_vertex_buffers(args) {
            Ok(None) => LocalCmdAction::Immediate(com_ok(HRESULT_S_OK)),
            Ok(Some(decoded)) => enqueue_if_open(
                views,
                handle,
                PipelinedCmdOp::SetVertexBuffers {
                    start_slot: decoded.start_slot,
                    end_slot: decoded.end_slot,
                    views: decoded.views,
                },
            ),
            Err(outcome) => LocalCmdAction::Immediate(outcome),
        },
        66 | 70 => {
            let (Some(min_bits), Some(max_bits)) = (arg_u32_at(args, 0), arg_u32_at(args, 1))
            else {
                return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
            };
            enqueue_if_open(
                views,
                handle,
                PipelinedCmdOp::SetDepthBounds { min_bits, max_bits },
            )
        }
        _ => decode_local_action_cmd(views, handle, slot, args),
    }
}

fn decode_local_bind_cmd(
    views: &FastTableViews,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> LocalCmdAction {
    match slot {
        20 => enqueue_if_open(
            views,
            handle,
            PipelinedCmdOp::SetPrimitiveTopology(decode_primitive_topology(
                arg_u32_at(args, 0).unwrap_or(0),
            )),
        ),
        21 => match decode_viewports(args) {
            Ok(vps) => enqueue_if_open(views, handle, PipelinedCmdOp::SetViewports(vps)),
            Err(outcome) => LocalCmdAction::Immediate(outcome),
        },
        22 => match decode_scissor_rects(args) {
            Ok(rects) => enqueue_if_open(views, handle, PipelinedCmdOp::SetScissorRects(rects)),
            Err(outcome) => LocalCmdAction::Immediate(outcome),
        },
        23 => match decode_blend_factor(args) {
            Ok(factor) => enqueue_if_open(views, handle, PipelinedCmdOp::SetBlendFactor(factor)),
            Err(outcome) => LocalCmdAction::Immediate(outcome),
        },
        24 => enqueue_if_open(
            views,
            handle,
            PipelinedCmdOp::SetStencilRef(arg_u32_at(args, 0).unwrap_or(0)),
        ),
        25 => {
            let pso_ptr = args.first().copied().unwrap_or(0);
            // SAFETY: Caller passed `pPipelineState` as an `ID3D12PipelineState *` COM proxy.
            let pso_handle =
                unsafe { read_com_proxy_handle(pso_ptr, ComInterfaceId::D3D12PipelineState) }.ok();
            let bound_pso = pso_handle.and_then(|h| views.pipeline_state(h));
            enqueue_if_open(views, handle, PipelinedCmdOp::SetPipelineState(bound_pso))
        }
        26 => {
            let Some(count) = arg_u32_at(args, 0) else {
                return LocalCmdAction::Immediate(com_ok(HRESULT_E_INVALIDARG));
            };
            if count == 0 {
                return LocalCmdAction::Immediate(com_ok(HRESULT_S_OK));
            }
            let ops = match decode_resource_barriers(count, args.get(1).copied().unwrap_or(0)) {
                Ok(ops) => ops,
                Err(outcome) => return LocalCmdAction::Immediate(outcome),
            };
            let op = match ops.as_slice() {
                &[(src_stage, dst_stage)] => PipelinedCmdOp::MemoryBarrier {
                    src_stage,
                    dst_stage,
                },
                _ => PipelinedCmdOp::MemoryBarriers(ops),
            };
            enqueue_if_open(views, handle, op)
        }
        32 => match decode_descriptor_heaps(args) {
            Ok(handles) => enqueue_if_open(
                views,
                handle,
                PipelinedCmdOp::SetDescriptorHeaps(BoundDescriptorHeaps::from_vec(handles)),
            ),
            Err(outcome) => LocalCmdAction::Immediate(outcome),
        },
        _ => decode_local_root_and_ia_cmd(views, handle, slot, args),
    }
}

pub(crate) fn try_fast_command_list(
    tables: &D3D12TablesHandle,
    handle: u64,
    slot: u16,
    args: &[u64],
    ctx: ComInvokeContext,
) -> Option<ComInvokeOutcome> {
    if slot == 148 || ctx.host_alloc_result.is_some() {
        return None;
    }
    if slot == 8 {
        let outcome = match tables.fast_views().command_list(handle) {
            Some(cmd) => com_ok(u64::from(cmd.list_type)),
            None => com_err(&D3D12XError::UnknownHandle { handle }),
        };
        return Some(ComInvokeOutcome::Completed(outcome));
    }
    if is_noop_command_list_slot(slot) {
        return Some(ComInvokeOutcome::Completed(com_ok(HRESULT_S_OK)));
    }
    match decode_local_bind_cmd(tables.fast_views(), handle, slot, args) {
        LocalCmdAction::Fallback => None,
        LocalCmdAction::Immediate(outcome) => Some(ComInvokeOutcome::Completed(outcome)),
        LocalCmdAction::Enqueue(cmd, op) => match cmd.push_local(op) {
            Ok(()) => Some(ComInvokeOutcome::Completed(com_ok(HRESULT_S_OK))),
            Err(DrainPushError::Full(op)) => {
                let outcome = tables
                    .flush_command_list(handle, op)
                    .unwrap_or_else(|err| com_err(&err));
                Some(ComInvokeOutcome::Completed(outcome))
            }
            Err(DrainPushError::Disconnected(_)) => Some(ComInvokeOutcome::Completed(com_err(
                &D3D12XError::UnknownHandle { handle },
            ))),
        },
    }
}
