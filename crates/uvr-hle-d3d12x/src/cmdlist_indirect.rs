// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{DrawVariantKey, PipelineKind, PipelineStateDescriptor};
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle};
use uvr_runtime_core::{ComCallOutcome, DxMetricKind};

use crate::cmdlist_com::require_open_cmd;
use crate::cmdlist_draw::{BoundDescriptorHeaps, build_draw_variant, find_bound_descriptor_heaps};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::fast_cmd_ops::DecodedIndirectArgs;
use crate::object_com::com_ok;
use crate::state::{
    CommandListState, IndirectActionKind, ObjectTables, RecordedCmdOp, RecordedDispatchState,
    RecordedDrawState, RecordedIndirectState, RecordedIndirectTarget, RecordedTouch,
};
use crate::state_services::D3D12XServices;

#[derive(Clone, Copy)]
pub(super) enum DrawInputBindings {
    VertexOnly,
    VertexAndIndex,
    None,
}

pub(super) fn build_recorded_draw_state(
    cmd: &CommandListState,
    pso_descriptor: Arc<PipelineStateDescriptor>,
    variant: DrawVariantKey,
    bound_heaps: BoundDescriptorHeaps,
    input_bindings: DrawInputBindings,
) -> Box<RecordedDrawState> {
    let (vertex_buffers, index_buffer) = match input_bindings {
        DrawInputBindings::VertexOnly => (cmd.bound_vertex_buffers.clone(), None),
        DrawInputBindings::VertexAndIndex => {
            (cmd.bound_vertex_buffers.clone(), cmd.bound_index_buffer)
        }
        DrawInputBindings::None => (Vec::new(), None),
    };
    Box::new(RecordedDrawState {
        pipeline_digest: pso_descriptor.pipeline_digest,
        variant,
        topology_set: cmd.primitive_topology.is_some(),
        pso_descriptor,
        rtv_resources: cmd.bound_rtv_resources.clone(),
        rtv_subresources: cmd.bound_rtv_subresources.clone(),
        dsv_resource: cmd.bound_dsv_resource,
        dsv_subresource: cmd.bound_dsv_subresource,
        viewports: cmd.viewports.clone(),
        scissors: cmd.scissors.clone(),
        stencil_ref: cmd.stencil_ref,
        blend_factor: cmd.blend_factor,
        depth_bounds: cmd.last_depth_bounds,
        vertex_buffers,
        index_buffer,
        root_constants: cmd.graphics_root_constants.clone(),
        root_constant_overlay: cmd.graphics_root_constant_overlay.clone(),
        root_views: cmd.graphics_root_views.clone(),
        root_tables: cmd.graphics_root_tables.clone(),
        root_signature: cmd.bound_graphics_root_sig,
        bound_sampler_heap: bound_heaps.sampler,
        bound_resource_heap: bound_heaps.resource,
    })
}

pub(super) fn build_recorded_dispatch_state(
    cmd: &CommandListState,
    pso_descriptor: &PipelineStateDescriptor,
    variant: DrawVariantKey,
    bound_heaps: BoundDescriptorHeaps,
    groups: [u32; 3],
    use_thread_dimensions: bool,
) -> Box<RecordedDispatchState> {
    Box::new(RecordedDispatchState {
        pipeline_digest: pso_descriptor.pipeline_digest,
        variant,
        pso_root_layout: pso_descriptor.root_argument_layout.clone(),
        root_constants: cmd.compute_root_constants.clone(),
        root_constant_overlay: cmd.compute_root_constant_overlay.clone(),
        root_views: cmd.compute_root_views.clone(),
        root_tables: cmd.compute_root_tables.clone(),
        root_signature: cmd.bound_compute_root_sig,
        bound_sampler_heap: bound_heaps.sampler,
        bound_resource_heap: bound_heaps.resource,
        group_x: groups[0],
        group_y: groups[1],
        group_z: groups[2],
        use_thread_dimensions,
    })
}

pub(super) fn decode_indirect_args(
    args: &[u64],
) -> Result<Option<DecodedIndirectArgs>, ComCallOutcome> {
    let [
        sig_ptr,
        _,
        arg_buf_ptr,
        arg_buffer_offset,
        count_buf_ptr,
        count_buffer_offset,
        ..,
    ] = *args
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let max_command_count = arg_u32_at(args, 1).unwrap_or(0);
    if max_command_count == 0 {
        return Ok(None);
    }
    // SAFETY: Caller passed `pCommandSignature` as an `ID3D12CommandSignature *` COM proxy.
    let Ok(command_signature) =
        (unsafe { read_com_proxy_handle(sig_ptr, ComInterfaceId::D3D12CommandSignature) })
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    // SAFETY: Caller passed `pArgumentBuffer` as an `ID3D12Resource *` COM proxy.
    let Ok(arg_buffer_resource) =
        (unsafe { read_com_proxy_handle(arg_buf_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let count_buffer_resource = if count_buf_ptr == 0 {
        None
    } else {
        // SAFETY: Caller passed non-null `pCountBuffer` as an `ID3D12Resource *` COM proxy.
        let Ok(handle) =
            (unsafe { read_com_proxy_handle(count_buf_ptr, ComInterfaceId::D3D12Resource) })
        else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        Some(handle)
    };
    Ok(Some(DecodedIndirectArgs {
        command_signature,
        max_command_count,
        arg_buffer_resource,
        arg_buffer_offset,
        count_buffer_resource,
        count_buffer_offset,
    }))
}

enum ValidatedIndirectKind {
    Compute,
    Graphics(DrawInputBindings),
}

const fn validate_indirect_kind(
    action: IndirectActionKind,
    kind: PipelineKind,
) -> Option<ValidatedIndirectKind> {
    match (action, kind) {
        (IndirectActionKind::Draw, PipelineKind::Graphics) => Some(
            ValidatedIndirectKind::Graphics(DrawInputBindings::VertexOnly),
        ),
        (IndirectActionKind::DrawIndexed, PipelineKind::Graphics) => Some(
            ValidatedIndirectKind::Graphics(DrawInputBindings::VertexAndIndex),
        ),
        (IndirectActionKind::Dispatch, PipelineKind::Compute) => {
            Some(ValidatedIndirectKind::Compute)
        }
        (IndirectActionKind::DispatchMesh, PipelineKind::Mesh) => {
            Some(ValidatedIndirectKind::Graphics(DrawInputBindings::None))
        }
        _ => None,
    }
}

fn log_unsupported_console_indirect(
    devices: &mut std::collections::HashMap<u64, crate::state::DeviceState>,
    sig_device: u64,
    arg_type: u32,
    max_command_count: u32,
) {
    if let Some(dev) = devices.get_mut(&sig_device)
        && dev
            .indirect_diagnostics
            .console_action_types
            .insert(arg_type)
    {
        eprintln!(
            "uvr-hle-d3d12x: skipping unsupported console ExecuteIndirect arg_type=0x{arg_type:x} (max_count={max_command_count})"
        );
    }
}

pub(super) fn apply_execute_indirect(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    decoded: DecodedIndirectArgs,
) -> ComCallOutcome {
    let ObjectTables {
        devices,
        command_lists,
        command_signatures,
        descriptor_heaps,
        ..
    } = tables;
    let Some((sig_device, action_kind)) = command_signatures
        .get(&decoded.command_signature)
        .map(|sig| (sig.device_handle, sig.action_kind))
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let cmd = match require_open_cmd(command_lists.get_mut(&handle), handle) {
        Ok(c) => c,
        Err(outcome) => return outcome,
    };
    if let IndirectActionKind::ConsoleExtended { arg_type } = action_kind {
        log_unsupported_console_indirect(devices, sig_device, arg_type, decoded.max_command_count);
        return com_ok(HRESULT_S_OK);
    }
    if let Some(descriptor) = cmd.bound_pso.as_ref().map(Arc::clone) {
        let Some(validated_kind) = validate_indirect_kind(action_kind, descriptor.kind) else {
            return com_ok(HRESULT_S_OK);
        };
        let uses_index_buffer = matches!(action_kind, IndirectActionKind::DrawIndexed);
        let variant = build_draw_variant(cmd, descriptor.kind, uses_index_buffer);
        let bound_heaps =
            find_bound_descriptor_heaps(descriptor_heaps, &cmd.bound_descriptor_heaps);
        let op_descriptor = Arc::clone(&descriptor);
        cmd.recorded_touches.push(RecordedTouch {
            descriptor,
            variant: variant.clone(),
            uses_index_buffer,
            topology_set: cmd.primitive_topology.is_some(),
            vertex_slot_ranges_set: cmd.vertex_slot_ranges_set.clone(),
            index_format_set: cmd.index_format.is_some(),
        });
        let target = match validated_kind {
            ValidatedIndirectKind::Compute => {
                RecordedIndirectTarget::Compute(build_recorded_dispatch_state(
                    cmd,
                    &op_descriptor,
                    variant,
                    bound_heaps,
                    [0, 0, 0],
                    false,
                ))
            }
            ValidatedIndirectKind::Graphics(input_bindings) => RecordedIndirectTarget::Graphics(
                build_recorded_draw_state(cmd, op_descriptor, variant, bound_heaps, input_bindings),
            ),
        };
        cmd.recorded_ops
            .push(RecordedCmdOp::ExecuteIndirect(Box::new(
                RecordedIndirectState {
                    command_signature: decoded.command_signature,
                    max_command_count: decoded.max_command_count,
                    arg_buffer_resource: decoded.arg_buffer_resource,
                    arg_buffer_offset: decoded.arg_buffer_offset,
                    count_buffer_resource: decoded.count_buffer_resource,
                    count_buffer_offset: decoded.count_buffer_offset,
                    target,
                },
            )));
    }
    services.record_dx_metric(DxMetricKind::ExecuteIndirect, 1);
    services.record_dx_trace(
        "ExecuteIndirect",
        handle,
        decoded.command_signature,
        u64::from(decoded.max_command_count),
        decoded.arg_buffer_resource,
    );
    com_ok(HRESULT_S_OK)
}

pub(super) fn cmd_execute_indirect(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let decoded = match decode_indirect_args(args) {
        Ok(Some(d)) => d,
        Ok(None) => return com_ok(HRESULT_S_OK),
        Err(outcome) => return outcome,
    };
    apply_execute_indirect(services, tables, handle, decoded)
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "tests_indirect_bundle.rs"]
mod tests;
