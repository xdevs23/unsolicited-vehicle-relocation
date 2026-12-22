// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    PipelineKind, PipelineStateDescriptor, PixelFormat, PrimitiveTopology, RootArgumentLayout,
};
use uvr_guest_mem::read_com_proxy_handle;
use uvr_runtime_core::ComCallOutcome;

use crate::cmdlist_com::require_open_cmd;
use crate::cmdlist_draw::{BoundDescriptorHeaps, find_bound_descriptor_heaps, trim_trailing_zeros};
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::state::{
    BoundRootView, BundleRootConstantOverlay, CommandListState, ObjectTables, RecordedCmdOp,
    RecordedDispatchState, RecordedDrawState, RecordedIndirectTarget, RecordedTouch,
    apply_root_constant_overlay,
};

struct BundleRootBindPointSnapshot {
    signature: Option<u64>,
    constants: Vec<u32>,
    constant_overlay: BundleRootConstantOverlay,
    views: Vec<BoundRootView>,
    tables: Vec<(u32, u64)>,
}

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
    depth_bounds: Option<(f32, f32)>,
    graphics: BundleRootBindPointSnapshot,
    compute: BundleRootBindPointSnapshot,
}

#[derive(Clone, Copy)]
struct CallerRootBindPoint<'a> {
    signature: Option<u64>,
    layout: Option<&'a RootArgumentLayout>,
    constants: &'a [u32],
    overlay: &'a BundleRootConstantOverlay,
    views: &'a [BoundRootView],
    tables: &'a [(u32, u64)],
}

struct RootBindPointRefs<'a> {
    signature: &'a mut Option<u64>,
    constants: &'a mut Vec<u32>,
    views: &'a mut Vec<BoundRootView>,
    tables: &'a mut Vec<(u32, u64)>,
}

fn overlay_root_tables(base: &[(u32, u64)], overlay: &[(u32, u64)]) -> Vec<(u32, u64)> {
    let mut merged = base.to_vec();
    for &(param, handle) in overlay {
        merged.retain(|&(existing, _)| existing != param);
        merged.push((param, handle));
    }
    merged
}

fn overlay_root_views(base: &[BoundRootView], overlay: &[BoundRootView]) -> Vec<BoundRootView> {
    let mut merged = base.to_vec();
    for &view in overlay {
        merged.retain(|existing| existing.param_index != view.param_index);
        merged.push(view);
    }
    merged
}

fn merge_root_tables_into(target: &mut Vec<(u32, u64)>, overlay: Vec<(u32, u64)>) {
    for (param, handle) in overlay {
        target.retain(|&(existing, _)| existing != param);
        target.push((param, handle));
    }
}

fn merge_root_views_into(target: &mut Vec<BoundRootView>, overlay: Vec<BoundRootView>) {
    for view in overlay {
        target.retain(|existing| existing.param_index != view.param_index);
        target.push(view);
    }
}

impl RootBindPointRefs<'_> {
    fn inherit_caller(
        &mut self,
        overlay: &mut BundleRootConstantOverlay,
        caller: CallerRootBindPoint<'_>,
    ) -> Result<(), D3D12XError> {
        let inherits_caller = self.signature.is_none() || *self.signature == caller.signature;
        if self.signature.is_none() {
            *self.signature = caller.signature;
        }
        if inherits_caller {
            let mut merged = caller.constants.to_vec();
            apply_root_constant_overlay(&mut merged, overlay, caller.layout)?;
            *self.constants = merged;
            *self.tables = overlay_root_tables(caller.tables, self.tables);
            *self.views = overlay_root_views(caller.views, self.views);
            if caller.layout.is_none() {
                let mut combined = caller.overlay.clone();
                combined.deferred_writes.extend(&overlay.deferred_writes);
                *overlay = combined;
            } else {
                overlay.clear();
            }
        } else {
            overlay.clear();
        }
        Ok(())
    }

    fn apply_bundle(
        &mut self,
        caller_layout: Option<&RootArgumentLayout>,
        caller_overlay: &mut BundleRootConstantOverlay,
        snap: BundleRootBindPointSnapshot,
    ) -> Result<(), D3D12XError> {
        if snap.signature.is_none() || snap.signature == *self.signature {
            apply_root_constant_overlay(self.constants, &snap.constant_overlay, caller_layout)?;
            if caller_layout.is_none() && snap.signature.is_none() {
                caller_overlay
                    .deferred_writes
                    .extend(&snap.constant_overlay.deferred_writes);
            }
            merge_root_tables_into(self.tables, snap.tables);
            merge_root_views_into(self.views, snap.views);
        } else if let Some(rs) = snap.signature {
            *self.signature = Some(rs);
            *self.constants = snap.constants;
            caller_overlay.clear();
            *self.tables = snap.tables;
            *self.views = snap.views;
        }
        Ok(())
    }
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
    caller_heaps: BoundDescriptorHeaps,
    caller_gfx_layout: Option<&RootArgumentLayout>,
) -> Result<(), D3D12XError> {
    if state.rtv_resources.is_empty() && !cmd.bound_rtv_resources.is_empty() {
        state.rtv_resources.clone_from(&cmd.bound_rtv_resources);
        state
            .rtv_subresources
            .clone_from(&cmd.bound_rtv_subresources);
        state
            .variant
            .bound_rtv_formats
            .clone_from(&cmd.bound_rtv_formats);
    }
    if state.dsv_resource.is_none() && cmd.bound_dsv_resource.is_some() {
        state.dsv_resource = cmd.bound_dsv_resource;
        state.dsv_subresource = cmd.bound_dsv_subresource;
        state.variant.bound_dsv_format = cmd.bound_dsv_format;
    }
    if state.pso_descriptor.kind == PipelineKind::Graphics
        && !state.topology_set
        && let Some(topo) = cmd.primitive_topology
    {
        state.variant.primitive_topology = topo;
        state.topology_set = true;
    }
    if state.viewports.is_empty() && !cmd.viewports.is_empty() {
        state.viewports.clone_from(&cmd.viewports);
    }
    if state.scissors.is_empty() && !cmd.scissors.is_empty() {
        state.scissors.clone_from(&cmd.scissors);
    }
    if state.stencil_ref.is_none() {
        state.stencil_ref = cmd.stencil_ref;
    }
    if state.blend_factor.is_none() {
        state.blend_factor = cmd.blend_factor;
    }
    if state.depth_bounds.is_none() {
        state.depth_bounds = cmd.last_depth_bounds;
    }
    if state.bound_sampler_heap.is_none() {
        state.bound_sampler_heap = caller_heaps.sampler;
    }
    if state.bound_resource_heap.is_none() {
        state.bound_resource_heap = caller_heaps.resource;
    }
    let mut target = RootBindPointRefs {
        signature: &mut state.root_signature,
        constants: &mut state.root_constants,
        views: &mut state.root_views,
        tables: &mut state.root_tables,
    };
    target.inherit_caller(
        &mut state.root_constant_overlay,
        CallerRootBindPoint {
            signature: cmd.bound_graphics_root_sig,
            layout: caller_gfx_layout,
            constants: &cmd.graphics_root_constants,
            overlay: &cmd.graphics_root_constant_overlay,
            views: &cmd.graphics_root_views,
            tables: &cmd.graphics_root_tables,
        },
    )
}

fn inherit_caller_state_into_dispatch(
    state: &mut RecordedDispatchState,
    cmd: &CommandListState,
    caller_heaps: BoundDescriptorHeaps,
    caller_comp_layout: Option<&RootArgumentLayout>,
) -> Result<(), D3D12XError> {
    if state.bound_sampler_heap.is_none() {
        state.bound_sampler_heap = caller_heaps.sampler;
    }
    if state.bound_resource_heap.is_none() {
        state.bound_resource_heap = caller_heaps.resource;
    }
    let mut target = RootBindPointRefs {
        signature: &mut state.root_signature,
        constants: &mut state.root_constants,
        views: &mut state.root_views,
        tables: &mut state.root_tables,
    };
    target.inherit_caller(
        &mut state.root_constant_overlay,
        CallerRootBindPoint {
            signature: cmd.bound_compute_root_sig,
            layout: caller_comp_layout,
            constants: &cmd.compute_root_constants,
            overlay: &cmd.compute_root_constant_overlay,
            views: &cmd.compute_root_views,
            tables: &cmd.compute_root_tables,
        },
    )
}

fn inherit_bundle_op_state(
    op: &mut RecordedCmdOp,
    cmd: &CommandListState,
    caller_heaps: BoundDescriptorHeaps,
    caller_gfx_layout: Option<&RootArgumentLayout>,
    caller_comp_layout: Option<&RootArgumentLayout>,
) -> Result<(), D3D12XError> {
    match op {
        RecordedCmdOp::Draw { state, .. }
        | RecordedCmdOp::DrawIndexed { state, .. }
        | RecordedCmdOp::DispatchMesh { state, .. } => {
            inherit_caller_state_into_draw(state, cmd, caller_heaps, caller_gfx_layout)?;
        }
        RecordedCmdOp::Dispatch(state) => {
            inherit_caller_state_into_dispatch(state, cmd, caller_heaps, caller_comp_layout)?;
        }
        RecordedCmdOp::ExecuteIndirect(indirect) => match &mut indirect.target {
            RecordedIndirectTarget::Graphics(state) => {
                inherit_caller_state_into_draw(state, cmd, caller_heaps, caller_gfx_layout)?;
            }
            RecordedIndirectTarget::Compute(state) => {
                inherit_caller_state_into_dispatch(state, cmd, caller_heaps, caller_comp_layout)?;
            }
        },
        _ => {}
    }
    Ok(())
}

fn apply_bundle_final_state(
    cmd: &mut CommandListState,
    caller_heaps: BoundDescriptorHeaps,
    caller_gfx_layout: Option<&RootArgumentLayout>,
    caller_comp_layout: Option<&RootArgumentLayout>,
    snap: BundleSnapshot,
) -> Result<(), D3D12XError> {
    for mut op in snap.ops {
        inherit_bundle_op_state(
            &mut op,
            cmd,
            caller_heaps,
            caller_gfx_layout,
            caller_comp_layout,
        )?;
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
    if let Some(depth_bounds) = snap.depth_bounds {
        cmd.last_depth_bounds = Some(depth_bounds);
    }
    let mut gfx_target = RootBindPointRefs {
        signature: &mut cmd.bound_graphics_root_sig,
        constants: &mut cmd.graphics_root_constants,
        views: &mut cmd.graphics_root_views,
        tables: &mut cmd.graphics_root_tables,
    };
    gfx_target.apply_bundle(
        caller_gfx_layout,
        &mut cmd.graphics_root_constant_overlay,
        snap.graphics,
    )?;
    let mut comp_target = RootBindPointRefs {
        signature: &mut cmd.bound_compute_root_sig,
        constants: &mut cmd.compute_root_constants,
        views: &mut cmd.compute_root_views,
        tables: &mut cmd.compute_root_tables,
    };
    comp_target.apply_bundle(
        caller_comp_layout,
        &mut cmd.compute_root_constant_overlay,
        snap.compute,
    )?;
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

pub(crate) fn cmd_execute_bundle(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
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
        depth_bounds: bundle.last_depth_bounds,
        graphics: BundleRootBindPointSnapshot {
            signature: bundle.bound_graphics_root_sig,
            constants: bundle.graphics_root_constants.clone(),
            constant_overlay: bundle.graphics_root_constant_overlay.clone(),
            views: bundle.graphics_root_views.clone(),
            tables: bundle.graphics_root_tables.clone(),
        },
        compute: BundleRootBindPointSnapshot {
            signature: bundle.bound_compute_root_sig,
            constants: bundle.compute_root_constants.clone(),
            constant_overlay: bundle.compute_root_constant_overlay.clone(),
            views: bundle.compute_root_views.clone(),
            tables: bundle.compute_root_tables.clone(),
        },
    };
    let ObjectTables {
        command_lists,
        descriptor_heaps,
        root_signatures,
        fast_views,
        ..
    } = tables;
    let cmd = match require_open_cmd(command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    let caller_heaps = find_bound_descriptor_heaps(descriptor_heaps, &cmd.bound_descriptor_heaps);
    let layout_for = |rs: Option<u64>| {
        rs.and_then(|h| root_signatures.get(&h))
            .map(|r| &r.root_argument_layout)
    };
    let caller_gfx_layout = layout_for(cmd.bound_graphics_root_sig);
    let caller_comp_layout = layout_for(cmd.bound_compute_root_sig);
    match apply_bundle_final_state(
        cmd,
        caller_heaps,
        caller_gfx_layout,
        caller_comp_layout,
        snap,
    ) {
        Ok(()) => {
            if let Some(fast) = fast_views.command_list(handle) {
                fast.sync_root_sigs(cmd.bound_graphics_root_sig, cmd.bound_compute_root_sig);
            }
            com_ok(HRESULT_S_OK)
        }
        Err(err) => com_err(&err),
    }
}
