// SPDX-License-Identifier: MIT

#[path = "cmdlist_indirect.rs"]
mod indirect;

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::{
    DrawVariantKey, PipelineKind, PipelineStateDescriptor, PixelFormat, PrimitiveTopology,
};
use uvr_guest_mem::arg_u32_at;
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12IndexBufferView, D3D12VertexBufferView, raw_vertex_stream_bytes,
};
use crate::cmdlist_apply_ops::apply_primitive_topology;
use crate::cmdlist_com::require_open_cmd;
use crate::cmdlist_decode::{decode_index_buffer_view, decode_vertex_buffers};
use crate::error::{D3D12XError, HRESULT_S_OK};
use crate::fast_cmd_ops::DecodedIndirectArgs;
use crate::object_com::{com_err, com_ok};
use crate::pso_enums::{decode_dxgi_format, decode_primitive_topology};
use crate::state::{
    BoundIndexBuffer, BoundVertexBuffer, BufferSource, CommandListState, DescriptorHeapState,
    ObjectTables, RecordedCmdOp, RecordedTouch,
};
use crate::state_services::D3D12XServices;
use crate::va_map::GpuVaMap;

fn resolve_buffer_source(
    va_map: &GpuVaMap,
    buffer_location: u64,
    size_in_bytes: u32,
    raw_view_bytes: Option<u64>,
) -> Option<BufferSource> {
    if buffer_location == 0 || size_in_bytes == 0 {
        return None;
    }
    if let Some((entry, offset)) = va_map.resolve(buffer_location) {
        Some(BufferSource::Resource {
            handle: entry.resource_handle,
            offset,
        })
    } else {
        raw_view_bytes.map(|size| BufferSource::RawUma {
            gpu_va: buffer_location,
            size,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum DrawTouchMode {
    GraphicsNonIndexed,
    GraphicsIndexed,
    Mesh,
    Compute { use_thread_dimensions: bool },
}

const MAX_MESH_GROUPS_PER_AXIS: u32 = 65_535;
const MAX_MESH_GROUPS_TOTAL: u64 = 1 << 22;

pub(crate) fn trim_trailing_zeros(strides: &mut Vec<u32>) {
    let len = strides
        .iter()
        .rposition(|&s| s != 0)
        .map_or(0, |last| last + 1);
    strides.truncate(len);
}

pub(crate) fn normalize_vertex_strides(strides: &[u32]) -> Vec<u32> {
    let len = strides
        .iter()
        .rposition(|&s| s != 0)
        .map_or(0, |last| last + 1);
    strides[..len].to_vec()
}

pub(crate) fn cmd_ia_set_primitive_topology(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    apply_primitive_topology(
        tables,
        handle,
        decode_primitive_topology(arg_u32_at(args, 0).unwrap_or(0)),
    )
}

#[derive(Clone, Copy, Default)]
pub(crate) struct BoundDescriptorHeaps {
    pub sampler: Option<u64>,
    pub resource: Option<u64>,
}

fn find_bound_heap(
    heaps: &HashMap<u64, DescriptorHeapState>,
    bound: &[u64],
    heap_type: u32,
) -> Option<u64> {
    bound
        .iter()
        .copied()
        .find(|h| heaps.get(h).is_some_and(|d| d.desc.heap_type == heap_type))
}

pub(crate) fn find_bound_descriptor_heaps(
    heaps: &HashMap<u64, DescriptorHeapState>,
    bound: &[u64],
) -> BoundDescriptorHeaps {
    BoundDescriptorHeaps {
        sampler: find_bound_heap(heaps, bound, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER),
        resource: find_bound_heap(heaps, bound, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
    }
}

pub(crate) fn build_draw_variant(
    cmd: &CommandListState,
    kind: PipelineKind,
    uses_index_buffer: bool,
) -> DrawVariantKey {
    match kind {
        PipelineKind::Compute => DrawVariantKey::default(),
        PipelineKind::Mesh => DrawVariantKey {
            primitive_topology: PrimitiveTopology::Undefined,
            vertex_strides: Vec::new(),
            index_format: PixelFormat::Unknown,
            bound_rtv_formats: cmd.bound_rtv_formats.clone(),
            bound_dsv_format: cmd.bound_dsv_format,
        },
        PipelineKind::Graphics => DrawVariantKey {
            primitive_topology: cmd
                .primitive_topology
                .unwrap_or(PrimitiveTopology::Undefined),
            vertex_strides: normalize_vertex_strides(&cmd.vertex_strides),
            index_format: if uses_index_buffer {
                cmd.index_format.unwrap_or(PixelFormat::Unknown)
            } else {
                PixelFormat::Unknown
            },
            bound_rtv_formats: cmd.bound_rtv_formats.clone(),
            bound_dsv_format: cmd.bound_dsv_format,
        },
    }
}

fn push_recorded_draw_op(
    cmd: &mut CommandListState,
    mode: DrawTouchMode,
    pso_descriptor: Arc<PipelineStateDescriptor>,
    variant: DrawVariantKey,
    bound_heaps: BoundDescriptorHeaps,
    args: &[u64],
) {
    match mode {
        DrawTouchMode::GraphicsNonIndexed => {
            let state = indirect::build_recorded_draw_state(
                cmd,
                pso_descriptor,
                variant,
                bound_heaps,
                indirect::DrawInputBindings::VertexOnly,
            );
            cmd.recorded_ops.push(RecordedCmdOp::Draw {
                state,
                vertex_count: arg_u32_at(args, 0).unwrap_or(0),
                instance_count: arg_u32_at(args, 1).unwrap_or(0),
                first_vertex: arg_u32_at(args, 2).unwrap_or(0),
                first_instance: arg_u32_at(args, 3).unwrap_or(0),
            });
        }
        DrawTouchMode::GraphicsIndexed => {
            let state = indirect::build_recorded_draw_state(
                cmd,
                pso_descriptor,
                variant,
                bound_heaps,
                indirect::DrawInputBindings::VertexAndIndex,
            );
            let vertex_offset = i32::from_le_bytes(arg_u32_at(args, 3).unwrap_or(0).to_le_bytes());
            cmd.recorded_ops.push(RecordedCmdOp::DrawIndexed {
                state,
                index_count: arg_u32_at(args, 0).unwrap_or(0),
                instance_count: arg_u32_at(args, 1).unwrap_or(0),
                first_index: arg_u32_at(args, 2).unwrap_or(0),
                vertex_offset,
                first_instance: arg_u32_at(args, 4).unwrap_or(0),
            });
        }
        DrawTouchMode::Compute {
            use_thread_dimensions,
        } => {
            let groups = [
                arg_u32_at(args, 0).unwrap_or(0),
                arg_u32_at(args, 1).unwrap_or(0),
                arg_u32_at(args, 2).unwrap_or(0),
            ];
            let dispatch_state = indirect::build_recorded_dispatch_state(
                cmd,
                &pso_descriptor,
                variant,
                bound_heaps,
                groups,
                use_thread_dimensions,
            );
            cmd.recorded_ops
                .push(RecordedCmdOp::Dispatch(dispatch_state));
        }
        DrawTouchMode::Mesh => {
            let group_x = arg_u32_at(args, 0).unwrap_or(0);
            let group_y = arg_u32_at(args, 1).unwrap_or(0);
            let group_z = arg_u32_at(args, 2).unwrap_or(0);
            let total = u64::from(group_x)
                .saturating_mul(u64::from(group_y))
                .saturating_mul(u64::from(group_z));
            if total == 0
                || group_x > MAX_MESH_GROUPS_PER_AXIS
                || group_y > MAX_MESH_GROUPS_PER_AXIS
                || group_z > MAX_MESH_GROUPS_PER_AXIS
                || total > MAX_MESH_GROUPS_TOTAL
            {
                return;
            }
            let state = indirect::build_recorded_draw_state(
                cmd,
                pso_descriptor,
                variant,
                bound_heaps,
                indirect::DrawInputBindings::None,
            );
            cmd.recorded_ops.push(RecordedCmdOp::DispatchMesh {
                state,
                group_x,
                group_y,
                group_z,
            });
        }
    }
}

pub(crate) fn decode_indirect_args(
    args: &[u64],
) -> Result<Option<DecodedIndirectArgs>, ComCallOutcome> {
    indirect::decode_indirect_args(args)
}

pub(crate) fn apply_execute_indirect(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    decoded: DecodedIndirectArgs,
) -> ComCallOutcome {
    indirect::apply_execute_indirect(services, tables, handle, decoded)
}

pub(crate) fn cmd_execute_indirect(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    indirect::cmd_execute_indirect(services, tables, handle, args)
}

pub(crate) fn cmd_record_draw_touch(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    mode: DrawTouchMode,
    args: &[u64],
) -> ComCallOutcome {
    let ObjectTables {
        command_lists,
        descriptor_heaps,
        ..
    } = tables;
    let cmd = match require_open_cmd(command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    if let Some(descriptor) = cmd.bound_pso.as_ref().map(Arc::clone) {
        let allowed = match mode {
            DrawTouchMode::GraphicsNonIndexed | DrawTouchMode::GraphicsIndexed => {
                descriptor.kind == PipelineKind::Graphics
            }
            DrawTouchMode::Compute { .. } => descriptor.kind == PipelineKind::Compute,
            DrawTouchMode::Mesh => descriptor.kind == PipelineKind::Mesh,
        };
        if !allowed {
            return com_ok(HRESULT_S_OK);
        }
        let uses_index_buffer = matches!(mode, DrawTouchMode::GraphicsIndexed);
        let variant = build_draw_variant(cmd, descriptor.kind, uses_index_buffer);
        let bound_heaps =
            find_bound_descriptor_heaps(descriptor_heaps, &cmd.bound_descriptor_heaps);
        let draw_descriptor = Arc::clone(&descriptor);
        cmd.recorded_touches.push(RecordedTouch {
            descriptor,
            variant: variant.clone(),
            uses_index_buffer,
            topology_set: cmd.primitive_topology.is_some(),
            vertex_slot_ranges_set: cmd.vertex_slot_ranges_set.clone(),
            index_format_set: cmd.index_format.is_some(),
        });
        push_recorded_draw_op(cmd, mode, draw_descriptor, variant, bound_heaps, args);
    }
    let (metric, trace_op) = match mode {
        DrawTouchMode::GraphicsNonIndexed => (DxMetricKind::Draw, "DrawInstanced"),
        DrawTouchMode::GraphicsIndexed => (DxMetricKind::DrawIndexed, "DrawIndexedInstanced"),
        DrawTouchMode::Compute { .. } => (DxMetricKind::Dispatch, "Dispatch"),
        DrawTouchMode::Mesh => (DxMetricKind::DispatchMesh, "DispatchMesh"),
    };
    services.record_dx_metric(metric, 1);
    services.record_dx_trace(
        trace_op,
        handle,
        args.first().copied().unwrap_or(0),
        args.get(1).copied().unwrap_or(0),
        args.get(2).copied().unwrap_or(0),
    );
    com_ok(HRESULT_S_OK)
}

pub(crate) fn apply_index_buffer(
    tables: &mut ObjectTables,
    handle: u64,
    view: Option<D3D12IndexBufferView>,
) -> ComCallOutcome {
    let device_handle = {
        let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
            Ok(c) => c,
            Err(outcome) => return outcome,
        };
        cmd.index_format =
            Some(view.map_or(PixelFormat::Unknown, |v| decode_dxgi_format(v.format)));
        cmd.device_handle
    };
    let bound_ib = view.and_then(|v| {
        let dev = tables.devices.get(&device_handle)?;
        let format = decode_dxgi_format(v.format);
        let raw_view_bytes = matches!(format, PixelFormat::R16Uint | PixelFormat::R32Uint)
            .then(|| u64::from(v.size_in_bytes));
        let source = resolve_buffer_source(
            &dev.va_map,
            v.buffer_location,
            v.size_in_bytes,
            raw_view_bytes,
        )?;
        let index_32bit = format == PixelFormat::R32Uint;
        Some(BoundIndexBuffer {
            source,
            size: u64::from(v.size_in_bytes),
            index_32bit,
        })
    });
    if let Some(cmd) = tables.command_lists.get_mut(&handle) {
        cmd.bound_index_buffer = bound_ib;
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_ia_set_index_buffer(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let view = match decode_index_buffer_view(args) {
        Ok(v) => v,
        Err(outcome) => return outcome,
    };
    apply_index_buffer(tables, handle, view)
}

fn apply_vertex_buffer_views(
    cmd: &mut CommandListState,
    start_slot_usize: usize,
    end_slot_usize: usize,
    views: &[D3D12VertexBufferView],
    resolved_vbs: &[Option<BoundVertexBuffer>],
    clear_range: bool,
) -> Result<(), D3D12XError> {
    if clear_range {
        let zero_end = end_slot_usize.min(cmd.vertex_strides.len());
        if start_slot_usize < zero_end {
            cmd.vertex_strides[start_slot_usize..zero_end].fill(0);
        }
        let vb_end = end_slot_usize.min(cmd.bound_vertex_buffers.len());
        if start_slot_usize < vb_end {
            cmd.bound_vertex_buffers[start_slot_usize..vb_end].fill(None);
        }
    } else {
        for (idx, view) in views.iter().enumerate() {
            let slot = start_slot_usize
                .checked_add(idx)
                .ok_or(D3D12XError::InvalidArgument)?;
            if view.stride_in_bytes != 0 {
                if cmd.vertex_strides.len() <= slot {
                    cmd.vertex_strides
                        .try_reserve(slot + 1 - cmd.vertex_strides.len())
                        .map_err(|_| D3D12XError::OutOfMemory)?;
                    cmd.vertex_strides.resize(slot + 1, 0);
                }
                cmd.vertex_strides[slot] = view.stride_in_bytes;
            } else if slot < cmd.vertex_strides.len() {
                cmd.vertex_strides[slot] = 0;
            }
            let bound = resolved_vbs.get(idx).copied().flatten();
            if bound.is_some() {
                if cmd.bound_vertex_buffers.len() <= slot {
                    cmd.bound_vertex_buffers
                        .try_reserve(slot + 1 - cmd.bound_vertex_buffers.len())
                        .map_err(|_| D3D12XError::OutOfMemory)?;
                    cmd.bound_vertex_buffers.resize(slot + 1, None);
                }
                cmd.bound_vertex_buffers[slot] = bound;
            } else if slot < cmd.bound_vertex_buffers.len() {
                cmd.bound_vertex_buffers[slot] = None;
            }
        }
    }
    trim_trailing_zeros(&mut cmd.vertex_strides);
    cmd.vertex_slot_ranges_set
        .push((start_slot_usize, end_slot_usize));
    Ok(())
}

pub(crate) fn apply_vertex_buffers(
    tables: &mut ObjectTables,
    handle: u64,
    start_slot_usize: usize,
    end_slot_usize: usize,
    views: Option<&[D3D12VertexBufferView]>,
) -> ComCallOutcome {
    let Some(device_handle) = tables.command_lists.get(&handle).map(|c| c.device_handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    let views_slice = views.unwrap_or(&[]);
    let resolved_vbs: Vec<Option<BoundVertexBuffer>> = match tables.devices.get(&device_handle) {
        Some(dev) => views_slice
            .iter()
            .map(|view| {
                resolve_buffer_source(
                    &dev.va_map,
                    view.buffer_location,
                    view.size_in_bytes,
                    raw_vertex_stream_bytes(view.size_in_bytes, view.stride_in_bytes),
                )
                .map(|source| BoundVertexBuffer {
                    source,
                    size: u64::from(view.size_in_bytes),
                    stride: view.stride_in_bytes,
                })
            })
            .collect(),
        None => vec![None; views_slice.len()],
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    match apply_vertex_buffer_views(
        cmd,
        start_slot_usize,
        end_slot_usize,
        views_slice,
        &resolved_vbs,
        views.is_none(),
    ) {
        Ok(()) => com_ok(HRESULT_S_OK),
        Err(err) => com_err(&err),
    }
}

pub(crate) fn cmd_ia_set_vertex_buffers(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    match decode_vertex_buffers(args) {
        Ok(Some(decoded)) => apply_vertex_buffers(
            tables,
            handle,
            decoded.start_slot,
            decoded.end_slot,
            decoded.views.as_deref(),
        ),
        Ok(None) => com_ok(HRESULT_S_OK),
        Err(outcome) => outcome,
    }
}
