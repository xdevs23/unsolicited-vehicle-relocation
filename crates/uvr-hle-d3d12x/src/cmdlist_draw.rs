// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::mem::size_of;
use std::sync::Arc;

use uvr_gfx_core::{
    DrawVariantKey, PipelineKind, PipelineStateDescriptor, PixelFormat, PrimitiveTopology,
};
use uvr_guest_mem::{arg_u32_at, read_unaligned};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::abi::{
    D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12IndexBufferView,
    D3D12VertexBufferView,
};
use crate::cmdlist_com::require_open_cmd;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::pso_enums::{decode_dxgi_format, decode_primitive_topology};
use crate::state::{
    BoundIndexBuffer, BoundVertexBuffer, BufferSource, BundleRootConstantOverlay, CommandListState,
    D3D12XInner, DescriptorHeapState, ObjectTables, RecordedCmdOp, RecordedDispatchState,
    RecordedDrawState, RecordedTouch,
};
use crate::va_map::GpuVaMap;

fn resolve_buffer_source(
    va_map: &GpuVaMap,
    buffer_location: u64,
    size_in_bytes: u32,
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
        Some(BufferSource::RawUma {
            gpu_va: buffer_location,
            size: u64::from(size_in_bytes),
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) enum DrawTouchMode {
    GraphicsNonIndexed,
    GraphicsIndexed,
    Mesh,
    Compute { use_thread_dimensions: bool },
    Indirect,
}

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
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let topology = decode_primitive_topology(arg_u32_at(args, 0).unwrap_or(0));
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    cmd.primitive_topology = Some(topology);
    com_ok(HRESULT_S_OK)
}

pub(crate) fn find_bound_sampler_heap(
    descriptor_heaps: &HashMap<u64, DescriptorHeapState>,
    bound_heaps: &[u64],
) -> Option<u64> {
    bound_heaps.iter().copied().find(|h| {
        descriptor_heaps
            .get(h)
            .is_some_and(|heap| heap.desc.heap_type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
    })
}

fn push_recorded_draw_op(
    cmd: &mut CommandListState,
    mode: DrawTouchMode,
    pso_descriptor: Arc<PipelineStateDescriptor>,
    variant: DrawVariantKey,
    bound_sampler_heap: Option<u64>,
    args: &[u64],
) {
    let pipeline_digest = pso_descriptor.pipeline_digest;
    let is_bundle = cmd.list_type == D3D12_COMMAND_LIST_TYPE_BUNDLE;
    let gfx_overlay = if is_bundle {
        cmd.graphics_root_constant_overlay.clone()
    } else {
        BundleRootConstantOverlay::default()
    };
    match mode {
        DrawTouchMode::GraphicsNonIndexed => {
            let draw_state = Box::new(RecordedDrawState {
                pipeline_digest,
                variant,
                pso_descriptor,
                rtv_resources: cmd.bound_rtv_resources.clone(),
                dsv_resource: cmd.bound_dsv_resource,
                viewport: cmd.viewport,
                scissor: cmd.scissor,
                stencil_ref: cmd.stencil_ref,
                blend_factor: cmd.blend_factor,
                vertex_buffers: cmd.bound_vertex_buffers.clone(),
                index_buffer: None,
                root_constants: cmd.graphics_root_constants.clone(),
                root_constant_overlay: gfx_overlay,
                root_views: cmd.graphics_root_views.clone(),
                root_tables: cmd.graphics_root_tables.clone(),
                root_signature: cmd.bound_graphics_root_sig,
                bound_sampler_heap,
            });
            cmd.recorded_ops.push(RecordedCmdOp::Draw {
                state: draw_state,
                vertex_count: arg_u32_at(args, 0).unwrap_or(0),
                instance_count: arg_u32_at(args, 1).unwrap_or(0),
                first_vertex: arg_u32_at(args, 2).unwrap_or(0),
                first_instance: arg_u32_at(args, 3).unwrap_or(0),
            });
        }
        DrawTouchMode::GraphicsIndexed => {
            let draw_state = Box::new(RecordedDrawState {
                pipeline_digest,
                variant,
                pso_descriptor,
                rtv_resources: cmd.bound_rtv_resources.clone(),
                dsv_resource: cmd.bound_dsv_resource,
                viewport: cmd.viewport,
                scissor: cmd.scissor,
                stencil_ref: cmd.stencil_ref,
                blend_factor: cmd.blend_factor,
                vertex_buffers: cmd.bound_vertex_buffers.clone(),
                index_buffer: cmd.bound_index_buffer,
                root_constants: cmd.graphics_root_constants.clone(),
                root_constant_overlay: gfx_overlay,
                root_views: cmd.graphics_root_views.clone(),
                root_tables: cmd.graphics_root_tables.clone(),
                root_signature: cmd.bound_graphics_root_sig,
                bound_sampler_heap,
            });
            let vertex_offset = i32::from_le_bytes(arg_u32_at(args, 3).unwrap_or(0).to_le_bytes());
            cmd.recorded_ops.push(RecordedCmdOp::DrawIndexed {
                state: draw_state,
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
            let comp_overlay = if is_bundle {
                cmd.compute_root_constant_overlay.clone()
            } else {
                BundleRootConstantOverlay::default()
            };
            let dispatch_state = Box::new(RecordedDispatchState {
                pipeline_digest,
                variant,
                pso_root_layout: pso_descriptor.root_argument_layout.clone(),
                root_constants: cmd.compute_root_constants.clone(),
                root_constant_overlay: comp_overlay,
                root_views: cmd.compute_root_views.clone(),
                root_tables: cmd.compute_root_tables.clone(),
                root_signature: cmd.bound_compute_root_sig,
                bound_sampler_heap,
                group_x: arg_u32_at(args, 0).unwrap_or(0),
                group_y: arg_u32_at(args, 1).unwrap_or(0),
                group_z: arg_u32_at(args, 2).unwrap_or(0),
                use_thread_dimensions,
            });
            cmd.recorded_ops
                .push(RecordedCmdOp::Dispatch(dispatch_state));
        }
        DrawTouchMode::Mesh | DrawTouchMode::Indirect => {}
    }
}

pub(crate) fn cmd_record_draw_touch(
    inner: &D3D12XInner,
    handle: u64,
    mode: DrawTouchMode,
    args: &[u64],
) -> ComCallOutcome {
    if matches!(mode, DrawTouchMode::Indirect) && arg_u32_at(args, 1).unwrap_or(0) == 0 {
        return com_ok(HRESULT_S_OK);
    }
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let ObjectTables {
        command_lists,
        descriptor_heaps,
        ..
    } = &mut *tables;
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
            DrawTouchMode::Indirect => true,
        };
        if !allowed {
            return com_ok(HRESULT_S_OK);
        }
        let uses_index_buffer = !matches!(mode, DrawTouchMode::GraphicsNonIndexed);
        let variant = match descriptor.kind {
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
        };
        let bound_sampler_heap =
            find_bound_sampler_heap(descriptor_heaps, &cmd.bound_descriptor_heaps);
        let draw_descriptor = Arc::clone(&descriptor);
        cmd.recorded_touches.push(RecordedTouch {
            descriptor,
            variant: variant.clone(),
            uses_index_buffer,
            topology_set: cmd.primitive_topology.is_some(),
            vertex_slot_ranges_set: cmd.vertex_slot_ranges_set.clone(),
            index_format_set: cmd.index_format.is_some(),
        });
        push_recorded_draw_op(
            cmd,
            mode,
            draw_descriptor,
            variant,
            bound_sampler_heap,
            args,
        );
    }
    drop(tables);
    let (metric, trace_op) = match mode {
        DrawTouchMode::GraphicsNonIndexed => (DxMetricKind::Draw, "DrawInstanced"),
        DrawTouchMode::GraphicsIndexed => (DxMetricKind::DrawIndexed, "DrawIndexedInstanced"),
        DrawTouchMode::Compute { .. } => (DxMetricKind::Dispatch, "Dispatch"),
        DrawTouchMode::Indirect => (DxMetricKind::ExecuteIndirect, "ExecuteIndirect"),
        DrawTouchMode::Mesh => (DxMetricKind::DispatchMesh, "DispatchMesh"),
    };
    inner.record_dx_metric(metric, 1);
    inner.record_dx_trace(
        trace_op,
        handle,
        args.first().copied().unwrap_or(0),
        args.get(1).copied().unwrap_or(0),
        args.get(2).copied().unwrap_or(0),
    );
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_ia_set_index_buffer(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let view_ptr = args.first().copied().unwrap_or(0);
    let view = if view_ptr == 0 {
        None
    } else {
        // SAFETY: Caller passed `pView` as `const D3D12_INDEX_BUFFER_VIEW *`.
        let Ok(v) = (unsafe { read_unaligned::<D3D12IndexBufferView>(view_ptr) }) else {
            return com_ok(HRESULT_E_INVALIDARG);
        };
        Some(v)
    };
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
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
        let source = resolve_buffer_source(&dev.va_map, v.buffer_location, v.size_in_bytes)?;
        let index_32bit = decode_dxgi_format(v.format) == PixelFormat::R32Uint;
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

pub(crate) fn cmd_ia_set_vertex_buffers(
    inner: &D3D12XInner,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let start_slot = arg_u32_at(args, 0).unwrap_or(0);
    let Some(num_views) = arg_u32_at(args, 1) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if num_views == 0 {
        return com_ok(HRESULT_S_OK);
    }
    let Some(end_slot_u32) = start_slot.checked_add(num_views) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let (Ok(start_slot_usize), Ok(end_slot_usize)) =
        (usize::try_from(start_slot), usize::try_from(end_slot_u32))
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let views_ptr = args.get(2).copied().unwrap_or(0);
    let mut views = Vec::new();
    if views_ptr != 0 {
        let Ok(stride) = u64::try_from(size_of::<D3D12VertexBufferView>()) else {
            return com_err(&D3D12XError::InvalidArgument);
        };
        for idx in 0..num_views {
            let Some(addr) = u64::from(idx)
                .checked_mul(stride)
                .and_then(|off| views_ptr.checked_add(off))
            else {
                return com_err(&D3D12XError::InvalidArgument);
            };
            // SAFETY: Caller guarantees `pViews` points to `num_views` readable `D3D12_VERTEX_BUFFER_VIEW` items.
            let Ok(view) = (unsafe { read_unaligned::<D3D12VertexBufferView>(addr) }) else {
                return com_err(&D3D12XError::InvalidArgument);
            };
            if views.try_reserve(1).is_err() {
                return com_err(&D3D12XError::OutOfMemory);
            }
            views.push(view);
        }
    }

    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(device_handle) = tables.command_lists.get(&handle).map(|c| c.device_handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    let resolved_vbs: Vec<Option<BoundVertexBuffer>> = match tables.devices.get(&device_handle) {
        Some(dev) => views
            .iter()
            .map(|view| {
                resolve_buffer_source(&dev.va_map, view.buffer_location, view.size_in_bytes).map(
                    |source| BoundVertexBuffer {
                        source,
                        size: u64::from(view.size_in_bytes),
                        stride: view.stride_in_bytes,
                    },
                )
            })
            .collect(),
        None => vec![None; views.len()],
    };
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    match apply_vertex_buffer_views(
        cmd,
        start_slot_usize,
        end_slot_usize,
        &views,
        &resolved_vbs,
        views_ptr == 0,
    ) {
        Ok(()) => com_ok(HRESULT_S_OK),
        Err(err) => com_err(&err),
    }
}
