// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    BarrierStage, ImageSubresourceRange, PipelineStateDescriptor, PixelFormat, PrimitiveTopology,
    ScissorOp, ViewportOp,
};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::abi::{D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL};
use crate::clear_color::float_to_clear_color;
use crate::cmdlist_com::require_open_cmd;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fast_cmd_ops::{ClearDepthStencilOp, CopyBufferRegionOp, PipelinedRenderTargets};
use crate::memory_value::{MemoryWait, RecordedWriteValue};
use crate::object_com::{com_err, com_ok};
use crate::pso_enums::decode_dxgi_format;
use crate::resource_materialize::mark_resource_attachment_usage;
use crate::state::{BoundRootView, ObjectTables, RecordedCmdOp, RootViewKind, RootViewSource};
use crate::state_services::D3D12XServices;

pub(crate) fn apply_clear_state(
    tables: &mut ObjectTables,
    handle: u64,
    bound_pso: Option<Arc<PipelineStateDescriptor>>,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.clear_dynamic_state(bound_pso, true);
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_copy_buffer_region(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    op: CopyBufferRegionOp,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.recorded_ops.push(RecordedCmdOp::CopyBufferRegion {
        dst_resource: op.dst_resource,
        dst_offset: op.dst_offset,
        src_resource: op.src_resource,
        src_offset: op.src_offset,
        num_bytes: op.num_bytes,
    });
    services.record_dx_metric(DxMetricKind::CopyBuffer, 1);
    services.record_dx_trace(
        "CopyBufferRegion",
        handle,
        op.dst_resource,
        op.src_resource,
        op.num_bytes,
    );
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_copy_resource(
    tables: &mut ObjectTables,
    handle: u64,
    dst_resource: u64,
    src_resource: u64,
) -> ComCallOutcome {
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

pub(crate) fn apply_memory_barriers(
    tables: &mut ObjectTables,
    handle: u64,
    barriers: &[(BarrierStage, BarrierStage)],
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.recorded_ops
        .extend(
            barriers
                .iter()
                .map(|&(src_stage, dst_stage)| RecordedCmdOp::MemoryBarrier {
                    src_stage,
                    dst_stage,
                }),
        );
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_write_value(
    tables: &mut ObjectTables,
    handle: u64,
    address: u64,
    kind: RecordedWriteValue,
) -> ComCallOutcome {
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

pub(crate) fn apply_wait_memory(
    tables: &mut ObjectTables,
    handle: u64,
    wait: MemoryWait,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    if wait.address != 0 {
        cmd.recorded_ops.push(RecordedCmdOp::WaitMemory {
            address: wait.address,
            compare: wait.compare,
            value: wait.value,
            is_64bit: wait.is_64bit,
        });
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_primitive_topology(
    tables: &mut ObjectTables,
    handle: u64,
    topology: PrimitiveTopology,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.primitive_topology = Some(topology);
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_pipeline_state(
    tables: &mut ObjectTables,
    handle: u64,
    bound_pso: Option<Arc<PipelineStateDescriptor>>,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.bound_pso = bound_pso;
    cmd.pso_set = true;
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_descriptor_heaps(
    tables: &mut ObjectTables,
    handle: u64,
    handles: Vec<u64>,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.bound_descriptor_heaps = handles;
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_root_signature(
    tables: &mut ObjectTables,
    handle: u64,
    rs_handle: Option<u64>,
    graphics: bool,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    if graphics {
        if cmd.bound_graphics_root_sig != rs_handle {
            cmd.graphics_root_views.clear();
            cmd.graphics_root_tables.clear();
            cmd.graphics_root_constants.clear();
            cmd.graphics_root_constant_overlay.clear();
            cmd.bound_graphics_root_sig = rs_handle;
        }
    } else if cmd.bound_compute_root_sig != rs_handle {
        cmd.compute_root_views.clear();
        cmd.compute_root_tables.clear();
        cmd.compute_root_constants.clear();
        cmd.compute_root_constant_overlay.clear();
        cmd.bound_compute_root_sig = rs_handle;
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_root_descriptor_table(
    tables: &mut ObjectTables,
    handle: u64,
    param_u32: u32,
    base_gpu_handle: u64,
    graphics: bool,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    let root_tables = if graphics {
        &mut cmd.graphics_root_tables
    } else {
        &mut cmd.compute_root_tables
    };
    root_tables.retain(|&(existing_param, _)| existing_param != param_u32);
    if base_gpu_handle != 0 {
        root_tables.push((param_u32, base_gpu_handle));
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_clear_depth_stencil_view(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    op: ClearDepthStencilOp,
) -> ComCallOutcome {
    if let Some((res_h, _)) = op.target {
        mark_resource_attachment_usage(tables, res_h, true);
    }
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.last_clear_depth = Some(op.depth);
    let Some(rects) = op.rects else {
        return com_ok(HRESULT_S_OK);
    };
    if let Some((resource, subresource)) = op.target {
        let depth = ((op.flags & D3D12_CLEAR_FLAG_DEPTH) != 0).then_some(op.depth);
        let stencil = ((op.flags & D3D12_CLEAR_FLAG_STENCIL) != 0).then_some(op.stencil);
        if depth.is_some() || stencil.is_some() {
            cmd.recorded_ops.push(RecordedCmdOp::ClearDepthStencil {
                resource,
                depth,
                stencil,
                rects,
                subresource,
            });
        }
    }
    services.record_dx_metric(DxMetricKind::Clear, 1);
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_depth_bounds(
    tables: &mut ObjectTables,
    handle: u64,
    min_bits: u32,
    max_bits: u32,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    let min = f32::from_bits(min_bits);
    let max = f32::from_bits(max_bits);
    cmd.last_depth_bounds = Some((
        if min.is_nan() { 0.0 } else { min },
        if max.is_nan() { 0.0 } else { max },
    ));
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_bind_root_view_va(
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    param_u32: u32,
    gpu_va: u64,
) -> ComCallOutcome {
    let Ok(param_idx) = usize::try_from(param_u32) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some((device_handle, closed, bound_graphics_rs, bound_compute_rs)) =
        tables.command_lists.get(&handle).map(|c| {
            (
                c.device_handle,
                c.closed,
                c.bound_graphics_root_sig,
                c.bound_compute_root_sig,
            )
        })
    else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if closed {
        return com_err(&D3D12XError::InvalidArgument);
    }
    let is_graphics = matches!(slot, 42 | 44 | 46);
    let rs_handle = if is_graphics {
        bound_graphics_rs
    } else {
        bound_compute_rs
    };
    if let Some(rs_h) = rs_handle
        && let Some(rs) = tables.root_signatures.get(&rs_h)
        && param_idx >= rs.parameter_count
    {
        eprintln!(
            "uvr-hle-d3d12x: root param index {param_idx} >= {} on slot {slot}",
            rs.parameter_count
        );
    }
    let source = (gpu_va != 0).then(|| {
        tables
            .devices
            .get(&device_handle)
            .and_then(|dev| dev.va_map.resolve(gpu_va))
            .map_or(RootViewSource::RawUma { gpu_va }, |(entry, offset)| {
                RootViewSource::Resource {
                    handle: entry.resource_handle,
                    offset,
                }
            })
    });
    let kind = match slot {
        41 | 42 => RootViewKind::Cbv,
        43 | 44 => RootViewKind::Srv,
        _ => RootViewKind::Uav,
    };
    if let Some(cmd) = tables.command_lists.get_mut(&handle) {
        let views = if is_graphics {
            &mut cmd.graphics_root_views
        } else {
            &mut cmd.compute_root_views
        };
        views.retain(|existing| existing.param_index != param_u32);
        if let Some(source) = source {
            views.push(BoundRootView {
                param_index: param_u32,
                kind,
                source,
            });
        }
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_render_targets(
    tables: &mut ObjectTables,
    handle: u64,
    rt: PipelinedRenderTargets,
) -> ComCallOutcome {
    for &res_h in rt.rtv_resources.iter().flatten() {
        mark_resource_attachment_usage(tables, res_h, false);
    }
    if let Some(dsv_h) = rt.dsv_resource {
        mark_resource_attachment_usage(tables, dsv_h, true);
    }
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.bound_rtv_formats = rt.rtv_formats;
    cmd.bound_rtv_resources = rt.rtv_resources;
    cmd.bound_rtv_subresources = rt.rtv_subresources;
    cmd.bound_dsv_format = rt.dsv_format;
    cmd.bound_dsv_resource = rt.dsv_resource;
    cmd.bound_dsv_subresource = rt.dsv_subresource;
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_viewports(
    tables: &mut ObjectTables,
    handle: u64,
    viewports: Vec<ViewportOp>,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.viewports = viewports;
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_scissor_rects(
    tables: &mut ObjectTables,
    handle: u64,
    scissors: Vec<ScissorOp>,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.scissors = scissors;
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_blend_factor(
    tables: &mut ObjectTables,
    handle: u64,
    factor: [f32; 4],
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.blend_factor = Some(factor);
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_stencil_ref(
    tables: &mut ObjectTables,
    handle: u64,
    stencil_ref: u32,
) -> ComCallOutcome {
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.stencil_ref = Some(stencil_ref);
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_clear_render_target_view(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    rtv_target: Option<(u64, PixelFormat, Option<ImageSubresourceRange>)>,
    color: [f32; 4],
    rects: Option<Vec<ScissorOp>>,
) -> ComCallOutcome {
    let rtv_target = rtv_target.map(|(res_h, view_format, subresource)| {
        mark_resource_attachment_usage(tables, res_h, false);
        let target_format = match (view_format, tables.resources.get(&res_h)) {
            (PixelFormat::Unknown, Some(res)) => decode_dxgi_format(res.desc.format),
            _ => view_format,
        };
        (res_h, target_format, subresource)
    });
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    let Some(rects) = rects else {
        return com_ok(HRESULT_S_OK);
    };
    if let Some((resource, view_format, subresource)) = rtv_target {
        cmd.recorded_ops.push(RecordedCmdOp::ClearColor {
            resource,
            view_format,
            color: float_to_clear_color(view_format, color),
            rects,
            subresource,
        });
    }
    services.record_dx_metric(DxMetricKind::Clear, 1);
    com_ok(HRESULT_S_OK)
}
