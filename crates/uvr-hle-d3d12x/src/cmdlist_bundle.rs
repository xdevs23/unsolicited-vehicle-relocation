// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{PipelineKind, PipelineStateDescriptor, PixelFormat, PrimitiveTopology};
use uvr_guest_mem::read_com_proxy_handle;
use uvr_runtime_core::ComCallOutcome;

use crate::cmdlist_com::require_open_cmd;
use crate::cmdlist_draw::{find_bound_sampler_heap, trim_trailing_zeros};
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::state::{
    CommandListState, D3D12XInner, ObjectTables, RecordedCmdOp, RecordedDrawState, RecordedTouch,
};

struct BundleSnapshot {
    ops: Vec<RecordedCmdOp>,
    touches: Vec<RecordedTouch>,
    bound_pso: Option<Arc<PipelineStateDescriptor>>,
    pso_set: bool,
    primitive_topology: Option<PrimitiveTopology>,
    vertex_strides: Vec<u32>,
    vertex_slot_ranges_set: Vec<(usize, usize)>,
    index_format: Option<PixelFormat>,
    stencil_ref: Option<u32>,
    blend_factor: Option<[f32; 4]>,
}

fn inherit_caller_state_into_touch(touch: &mut RecordedTouch, cmd: &CommandListState) {
    if touch.descriptor.kind != PipelineKind::Compute {
        if touch.variant.bound_rtv_formats.is_empty() && !cmd.bound_rtv_formats.is_empty() {
            touch
                .variant
                .bound_rtv_formats
                .clone_from(&cmd.bound_rtv_formats);
        }
        if touch.variant.bound_dsv_format == PixelFormat::Unknown
            && cmd.bound_dsv_format != PixelFormat::Unknown
        {
            touch.variant.bound_dsv_format = cmd.bound_dsv_format;
        }
    }
    if touch.descriptor.kind != PipelineKind::Graphics {
        return;
    }
    if !touch.topology_set
        && let Some(topo) = cmd.primitive_topology
    {
        touch.variant.primitive_topology = topo;
        touch.topology_set = true;
    }
    if touch.uses_index_buffer
        && !touch.index_format_set
        && let Some(fmt) = cmd.index_format
    {
        touch.variant.index_format = fmt;
        touch.index_format_set = true;
    }
    for (slot, &stride) in cmd.vertex_strides.iter().enumerate() {
        let overridden = touch
            .vertex_slot_ranges_set
            .iter()
            .any(|&(lo, hi)| slot >= lo && slot < hi);
        if stride != 0 && !overridden {
            if touch.variant.vertex_strides.len() <= slot {
                touch.variant.vertex_strides.resize(slot + 1, 0);
            }
            touch.variant.vertex_strides[slot] = stride;
        }
    }
    trim_trailing_zeros(&mut touch.variant.vertex_strides);
}

fn inherit_caller_state_into_draw(
    state: &mut RecordedDrawState,
    cmd: &CommandListState,
    caller_sampler_heap: Option<u64>,
) {
    if state.rtv_resources.is_empty() && !cmd.bound_rtv_resources.is_empty() {
        state.rtv_resources.clone_from(&cmd.bound_rtv_resources);
        state
            .variant
            .bound_rtv_formats
            .clone_from(&cmd.bound_rtv_formats);
    }
    if state.dsv_resource.is_none() && cmd.bound_dsv_resource.is_some() {
        state.dsv_resource = cmd.bound_dsv_resource;
        state.variant.bound_dsv_format = cmd.bound_dsv_format;
    }
    if state.viewport.is_none() {
        state.viewport = cmd.viewport;
    }
    if state.scissor.is_none() {
        state.scissor = cmd.scissor;
    }
    if state.stencil_ref.is_none() {
        state.stencil_ref = cmd.stencil_ref;
    }
    if state.blend_factor.is_none() {
        state.blend_factor = cmd.blend_factor;
    }
    if state.bound_sampler_heap.is_none() {
        state.bound_sampler_heap = caller_sampler_heap;
    }
}

fn apply_bundle_final_state(
    cmd: &mut CommandListState,
    caller_sampler_heap: Option<u64>,
    snap: BundleSnapshot,
) -> Result<(), D3D12XError> {
    for mut op in snap.ops {
        match &mut op {
            RecordedCmdOp::Draw { state, .. } | RecordedCmdOp::DrawIndexed { state, .. } => {
                inherit_caller_state_into_draw(state, cmd, caller_sampler_heap);
            }
            RecordedCmdOp::Dispatch(state) if state.bound_sampler_heap.is_none() => {
                state.bound_sampler_heap = caller_sampler_heap;
            }
            _ => {}
        }
        cmd.recorded_ops.push(op);
    }
    for mut touch in snap.touches {
        inherit_caller_state_into_touch(&mut touch, cmd);
        cmd.recorded_touches.push(touch);
    }
    if snap.pso_set {
        cmd.bound_pso = snap.bound_pso;
        cmd.pso_set = true;
    }
    if let Some(topo) = snap.primitive_topology {
        cmd.primitive_topology = Some(topo);
    }
    if let Some(fmt) = snap.index_format {
        cmd.index_format = Some(fmt);
    }
    if let Some(stencil_ref) = snap.stencil_ref {
        cmd.stencil_ref = Some(stencil_ref);
    }
    if let Some(blend_factor) = snap.blend_factor {
        cmd.blend_factor = Some(blend_factor);
    }
    for (lo, hi) in snap.vertex_slot_ranges_set {
        let zero_end = hi.min(cmd.vertex_strides.len());
        if lo < zero_end {
            cmd.vertex_strides[lo..zero_end].fill(0);
        }
        cmd.vertex_slot_ranges_set.push((lo, hi));
    }
    for (slot, &stride) in snap.vertex_strides.iter().enumerate() {
        if stride != 0 {
            if cmd.vertex_strides.len() <= slot {
                cmd.vertex_strides
                    .try_reserve(slot + 1 - cmd.vertex_strides.len())
                    .map_err(|_| D3D12XError::OutOfMemory)?;
                cmd.vertex_strides.resize(slot + 1, 0);
            }
            cmd.vertex_strides[slot] = stride;
        }
    }
    trim_trailing_zeros(&mut cmd.vertex_strides);
    Ok(())
}

pub(crate) fn cmd_execute_bundle(inner: &D3D12XInner, handle: u64, args: &[u64]) -> ComCallOutcome {
    let Some(&bundle_ptr) = args.first() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed `pCommandList` as an `ID3D12GraphicsCommandList *` COM proxy.
    let Ok(bundle_handle) =
        (unsafe { read_com_proxy_handle(bundle_ptr, ComInterfaceId::D3D12GraphicsCommandList) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if bundle_handle == handle {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(bundle) = tables.command_lists.get(&bundle_handle) else {
        return com_err(&D3D12XError::UnknownHandle {
            handle: bundle_handle,
        });
    };
    if !bundle.closed {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let snap = BundleSnapshot {
        ops: bundle.recorded_ops.clone(),
        touches: bundle.recorded_touches.clone(),
        bound_pso: bundle.bound_pso.clone(),
        pso_set: bundle.pso_set,
        primitive_topology: bundle.primitive_topology,
        vertex_strides: bundle.vertex_strides.clone(),
        vertex_slot_ranges_set: bundle.vertex_slot_ranges_set.clone(),
        index_format: bundle.index_format,
        stencil_ref: bundle.stencil_ref,
        blend_factor: bundle.blend_factor,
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
    let caller_sampler_heap =
        find_bound_sampler_heap(descriptor_heaps, &cmd.bound_descriptor_heaps);
    match apply_bundle_final_state(cmd, caller_sampler_heap, snap) {
        Ok(()) => com_ok(HRESULT_S_OK),
        Err(err) => com_err(&err),
    }
}
