// SPDX-License-Identifier: MIT

use uvr_runtime_core::ComCallOutcome;

use crate::cmdlist_apply_ops::{
    apply_bind_root_view_va, apply_blend_factor, apply_clear_depth_stencil_view,
    apply_clear_render_target_view, apply_clear_state, apply_copy_buffer_region,
    apply_copy_resource, apply_depth_bounds, apply_descriptor_heaps, apply_memory_barriers,
    apply_pipeline_state, apply_primitive_topology, apply_render_targets,
    apply_root_descriptor_table, apply_root_signature, apply_scissor_rects, apply_stencil_ref,
    apply_viewports, apply_write_value,
};
use crate::cmdlist_copy::apply_copy_texture_op;
use crate::cmdlist_draw::{
    DrawTouchMode, apply_execute_indirect, apply_index_buffer, apply_vertex_buffers,
    cmd_record_draw_touch,
};
use crate::cmdlist_render::record_root_constant_values;
use crate::device_descriptors::set_tracked_view;
use crate::fast_cmd_ops::{PipelinedCmdOp, PipelinedDeviceOp};
use crate::resource_materialize::mark_resource_attachment_usage;
use crate::state::ObjectTables;
use crate::state_services::D3D12XServices;

fn apply_pipelined_action_op(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    op: PipelinedCmdOp,
) -> ComCallOutcome {
    match op {
        PipelinedCmdOp::DrawInstanced {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => cmd_record_draw_touch(
            services,
            tables,
            handle,
            DrawTouchMode::GraphicsNonIndexed,
            &[
                u64::from(vertex_count),
                u64::from(instance_count),
                u64::from(first_vertex),
                u64::from(first_instance),
            ],
        ),
        PipelinedCmdOp::DrawIndexedInstanced {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        } => cmd_record_draw_touch(
            services,
            tables,
            handle,
            DrawTouchMode::GraphicsIndexed,
            &[
                u64::from(index_count),
                u64::from(instance_count),
                u64::from(first_index),
                u64::from(vertex_offset),
                u64::from(first_instance),
            ],
        ),
        PipelinedCmdOp::Dispatch {
            groups,
            use_thread_dimensions,
        } => cmd_record_draw_touch(
            services,
            tables,
            handle,
            DrawTouchMode::Compute {
                use_thread_dimensions,
            },
            &[
                u64::from(groups[0]),
                u64::from(groups[1]),
                u64::from(groups[2]),
            ],
        ),
        PipelinedCmdOp::DispatchMesh {
            group_x,
            group_y,
            group_z,
        } => cmd_record_draw_touch(
            services,
            tables,
            handle,
            DrawTouchMode::Mesh,
            &[u64::from(group_x), u64::from(group_y), u64::from(group_z)],
        ),
        PipelinedCmdOp::CopyBufferRegion(copy) => {
            apply_copy_buffer_region(services, tables, handle, copy)
        }
        PipelinedCmdOp::CopyTextureRegion(copy) => apply_copy_texture_op(
            services,
            tables,
            handle,
            copy.dst_res,
            copy.src_res,
            copy.op,
        ),
        PipelinedCmdOp::CopyResource {
            dst_resource,
            src_resource,
        } => apply_copy_resource(tables, handle, dst_resource, src_resource),
        PipelinedCmdOp::ClearDepthStencilView(clear) => {
            apply_clear_depth_stencil_view(services, tables, handle, *clear)
        }
        PipelinedCmdOp::ClearRenderTargetView(clear) => apply_clear_render_target_view(
            services,
            tables,
            handle,
            clear.target,
            clear.color,
            clear.rects,
        ),
        PipelinedCmdOp::ExecuteIndirect(decoded) => {
            apply_execute_indirect(services, tables, handle, *decoded)
        }
        PipelinedCmdOp::WriteValue { address, kind } => {
            apply_write_value(tables, handle, address, kind)
        }
        other => apply_pipelined_bind_op(tables, handle, other),
    }
}

fn apply_pipelined_bind_op(
    tables: &mut ObjectTables,
    handle: u64,
    op: PipelinedCmdOp,
) -> ComCallOutcome {
    match op {
        PipelinedCmdOp::ClearState { pso_handle } => apply_clear_state(tables, handle, pso_handle),
        PipelinedCmdOp::SetPrimitiveTopology(topo) => {
            apply_primitive_topology(tables, handle, topo)
        }
        PipelinedCmdOp::SetViewports(vps) => apply_viewports(tables, handle, vps),
        PipelinedCmdOp::SetScissorRects(rects) => apply_scissor_rects(tables, handle, rects),
        PipelinedCmdOp::SetBlendFactor(factor) => apply_blend_factor(tables, handle, factor),
        PipelinedCmdOp::SetStencilRef(val) => apply_stencil_ref(tables, handle, val),
        PipelinedCmdOp::SetPipelineState(pso) => apply_pipeline_state(tables, handle, pso),
        PipelinedCmdOp::MemoryBarrier {
            src_stage,
            dst_stage,
        } => apply_memory_barriers(tables, handle, &[(src_stage, dst_stage)]),
        PipelinedCmdOp::MemoryBarriers(barriers) => {
            apply_memory_barriers(tables, handle, &barriers)
        }
        PipelinedCmdOp::SetDescriptorHeaps(heaps) => {
            apply_descriptor_heaps(tables, handle, heaps.into_vec())
        }
        PipelinedCmdOp::SetRootSignature {
            graphics,
            rs_handle,
        } => apply_root_signature(tables, handle, rs_handle, graphics),
        PipelinedCmdOp::SetRootDescriptorTable {
            graphics,
            param_index,
            base_gpu_handle,
        } => apply_root_descriptor_table(tables, handle, param_index, base_gpu_handle, graphics),
        PipelinedCmdOp::SetRoot32BitConstants {
            graphics,
            root_param_index,
            dest_offset,
            values,
        } => record_root_constant_values(
            tables,
            handle,
            graphics,
            root_param_index,
            dest_offset,
            values.as_slice(),
        ),
        PipelinedCmdOp::BindRootViewVa {
            slot,
            param_index,
            gpu_va,
        } => apply_bind_root_view_va(tables, handle, slot, param_index, gpu_va),
        PipelinedCmdOp::SetIndexBuffer(view) => apply_index_buffer(tables, handle, view),
        PipelinedCmdOp::SetVertexBuffers {
            start_slot,
            end_slot,
            views,
        } => apply_vertex_buffers(tables, handle, start_slot, end_slot, views.as_deref()),
        PipelinedCmdOp::SetRenderTargets(rt) => apply_render_targets(tables, handle, *rt),
        PipelinedCmdOp::SetDepthBounds { min_bits, max_bits } => {
            apply_depth_bounds(tables, handle, min_bits, max_bits)
        }
        _ => crate::object_com::com_ok(crate::error::HRESULT_S_OK),
    }
}

pub(crate) fn apply_pipelined_cmd_op(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    op: PipelinedCmdOp,
) -> ComCallOutcome {
    apply_pipelined_action_op(services, tables, handle, op)
}

pub(crate) fn apply_pipelined_device_op(tables: &mut ObjectTables, op: PipelinedDeviceOp) {
    match op {
        PipelinedDeviceOp::Rtv {
            device_handle,
            dest_cpu_handle,
            view,
        } => {
            if let Some(res_h) = view.resource_handle {
                mark_resource_attachment_usage(tables, res_h, false);
            }
            if let Some(dev) = tables.devices.get_mut(&device_handle) {
                set_tracked_view(&mut dev.rtv_views, dest_cpu_handle, Some(view));
            }
        }
        PipelinedDeviceOp::Dsv {
            device_handle,
            dest_cpu_handle,
            view,
        } => {
            if let Some(res_h) = view.resource_handle {
                mark_resource_attachment_usage(tables, res_h, true);
            }
            if let Some(dev) = tables.devices.get_mut(&device_handle) {
                set_tracked_view(&mut dev.dsv_views, dest_cpu_handle, Some(view));
            }
        }
        PipelinedDeviceOp::CbvSrvUav {
            device_handle,
            dest_cpu_handle,
            view,
        } => {
            if let Some(dev) = tables.devices.get_mut(&device_handle) {
                set_tracked_view(&mut dev.cbv_srv_uav_views, dest_cpu_handle, view);
            }
        }
        PipelinedDeviceOp::Sampler {
            device_handle,
            dest_cpu_handle,
            sampler,
        } => {
            if let Some(dev) = tables.devices.get_mut(&device_handle) {
                set_tracked_view(&mut dev.sampler_views, dest_cpu_handle, sampler);
            }
        }
    }
}
