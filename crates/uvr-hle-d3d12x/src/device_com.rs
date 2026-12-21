// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{ContentDigest, RootArgumentLayout, ShaderStage, StageBytecodeOwned};
use uvr_guest_mem::{arg_u32_at, read_slice, write_u64};
use uvr_runtime_core::{ComCallOutcome, ComInvokeContext, ComInvokeOutcome, DxMetricKind};

use crate::device_descriptors::{
    SamplerDescAbi, handle_create_cbv, handle_create_rtv_or_dsv, handle_create_sampler,
    handle_create_srv_or_uav,
};
use crate::device_descriptors_copy::{handle_copy_descriptors, handle_copy_descriptors_simple};
use crate::device_placed_srv::handle_create_placed_srv_x;
use crate::device_queues::{
    create_command_allocator, create_command_list, create_command_list_x, create_command_queue,
    create_command_signature, create_query_heap,
};
use crate::device_resources::{
    create_committed_resource, create_placed_resource, create_placed_resource_x,
    create_reserved_resource,
};
use crate::device_views::{
    handle_check_feature_support, handle_get_adapter_luid, handle_get_copyable_footprints,
    handle_get_custom_heap_properties, handle_get_descriptor_increment_size,
    handle_get_frame_statistics_x, handle_get_resource_allocation_info, handle_wait_frame_event_x,
};
use crate::error::{
    D3D12XError, HRESULT_D3D12_ERROR_DRIVER_VERSION_MISMATCH, HRESULT_E_INVALIDARG,
    HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::fast_views::FenceAtomicState;
use crate::guids::DEVICE_IIDS;
use crate::heap_com::{create_descriptor_heap, create_heap};
use crate::object_com::{
    ObjectSlotTarget, com_created, com_err, com_ok, handle_object_slot, log_trap_slot,
};
use crate::pso_abi::{
    ParsedPipelineDesc, parse_compute_pipeline_desc, parse_graphics_pipeline_desc,
};
use crate::pso_record::{blake3_digest, build_pipeline_descriptor};
use crate::pso_stream::{StreamSubobjectAbi, parse_stream_pipeline_desc};
use crate::rootsig::RootSignatureModel;
use crate::rootsig_dxbc::extract_rts0_payload;
use crate::sampler_decode::decode_d3d12_static_sampler;
use crate::state::{
    FenceState, ObjectMeta, ObjectTables, PipelineState, RootSignatureState, insert_unique,
};
use crate::state_services::D3D12XServices;

fn invoke_device_object_slot(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> Option<ComCallOutcome> {
    let Some(dev) = tables.devices.get_mut(&handle) else {
        return Some(com_err(&D3D12XError::UnknownHandle { handle }));
    };
    handle_object_slot(
        services,
        &mut dev.meta,
        &ObjectSlotTarget {
            iface: ComInterfaceId::D3D12Device,
            handle,
            supported_iids: DEVICE_IIDS,
            parent_device_handle: None,
        },
        slot,
        args,
    )
}

fn dispatch_device_slot(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
    live_guest_mem: bool,
) -> ComCallOutcome {
    match slot {
        7 => com_ok(1),
        8 | 48 => create_command_queue(tables, handle, args, 2),
        9 => create_command_allocator(tables, handle, args),
        10 => create_pipeline_state(
            services,
            tables,
            handle,
            args,
            PipelineCreateKind::Graphics,
            2,
        ),
        11 => create_pipeline_state(
            services,
            tables,
            handle,
            args,
            PipelineCreateKind::Compute,
            2,
        ),
        12 => create_command_list(tables, handle, args, false),
        13 => handle_check_feature_support(tables, handle, args),
        15 => handle_get_descriptor_increment_size(args),
        16 => create_root_signature(tables, handle, args),
        17 => handle_create_cbv(tables, handle, args, live_guest_mem),
        18 => handle_create_srv_or_uav(tables, handle, args, false, live_guest_mem),
        19 => handle_create_srv_or_uav(tables, handle, args, true, live_guest_mem),
        20 => handle_create_rtv_or_dsv(tables, handle, args, false),
        21 => handle_create_rtv_or_dsv(tables, handle, args, true),
        22 | 61 => handle_create_sampler(
            tables,
            handle,
            args,
            if slot == 61 {
                SamplerDescAbi::Console
            } else {
                SamplerDescAbi::Pc
            },
            live_guest_mem,
        ),
        23 => handle_copy_descriptors(tables, handle, args, live_guest_mem),
        24 => handle_copy_descriptors_simple(tables, handle, args, live_guest_mem),
        25 | 56 | 68 | 108 => {
            let calc = services.surface_layout_calculator();
            handle_get_resource_allocation_info(
                args,
                slot != 25,
                matches!(slot, 68 | 108),
                calc.as_deref(),
            )
        }
        26 => handle_get_custom_heap_properties(args),
        28 => create_heap(tables, handle, args, 2),
        29 | 110 => create_placed_resource(services, tables, handle, args, 6),
        30 => create_reserved_resource(services, tables, handle, args, 4),
        34 | 35 | 37 | 40 | 46 | 50 | 65 | 71 | 74 | 78 | 79 | 111 | 130 => com_ok(HRESULT_S_OK),
        36 => create_fence(tables, handle, args),
        38 | 72 | 112 => handle_get_copyable_footprints(args),
        39 => create_query_heap(tables, handle, args),
        41 => create_command_signature(tables, handle, args),
        43 => handle_get_adapter_luid(tables, handle, args),
        47 => create_pipeline_state(
            services,
            tables,
            handle,
            args,
            PipelineCreateKind::Stream(StreamSubobjectAbi::Pc),
            2,
        ),
        51 => create_command_list(tables, handle, args, true),
        54 => create_heap(tables, handle, args, 3),
        55 => create_reserved_resource(services, tables, handle, args, 5),
        57 | 67 => com_ok(HRESULT_D3D12_ERROR_DRIVER_VERSION_MISMATCH),
        62 => create_pipeline_state(
            services,
            tables,
            handle,
            args,
            PipelineCreateKind::Compute,
            4,
        ),
        70 => handle_create_placed_srv_x(services, tables, handle, args, live_guest_mem),
        73 => create_command_list_x(tables, handle, args),
        75 => create_command_queue(tables, handle, args, 3),
        80 => handle_wait_frame_event_x(tables, handle, args),
        81 => handle_get_frame_statistics_x(args),
        86 => create_pipeline_state(
            services,
            tables,
            handle,
            args,
            PipelineCreateKind::Stream(StreamSubobjectAbi::ConsoleX),
            2,
        ),
        128 => create_placed_resource(services, tables, handle, args, 8),
        129 => create_reserved_resource(services, tables, handle, args, 7),
        133 => create_placed_resource_x(services, tables, handle, args),
        _ => log_trap_slot(services, "ID3D12Device", slot, args),
    }
}

pub fn invoke_device(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
    ctx: ComInvokeContext,
) -> ComInvokeOutcome {
    if matches!(slot, 0 | 3..=6)
        && let Some(outcome) = invoke_device_object_slot(services, tables, handle, slot, args)
    {
        return ComInvokeOutcome::Completed(outcome);
    }
    if slot == 14 {
        return create_descriptor_heap(tables, handle, args, ctx);
    }
    if matches!(slot, 27 | 53 | 69 | 109 | 127) {
        let out_idx = match slot {
            27 => 6,
            53 | 69 | 109 => 7,
            _ => 9,
        };
        return create_committed_resource(services, tables, handle, args, out_idx, ctx);
    }
    ComInvokeOutcome::Completed(dispatch_device_slot(
        services,
        tables,
        handle,
        slot,
        args,
        ctx.has_host_allocator,
    ))
}

pub(crate) fn check_out_slot(args: &[u64], out_idx: usize) -> Result<u16, ComCallOutcome> {
    let out_ptr = args.get(out_idx).copied().unwrap_or(0);
    if out_ptr == 0 {
        return Err(com_ok(HRESULT_E_POINTER));
    }
    // SAFETY: Caller passed non-null COM out-pointer `ppvObject`.
    if unsafe { write_u64(out_ptr, 0) }.is_err() {
        return Err(com_ok(HRESULT_E_POINTER));
    }
    u16::try_from(out_idx).map_err(|_| com_ok(HRESULT_E_INVALIDARG))
}

fn create_root_signature(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, 4) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let blob_ptr = args.get(1).copied().unwrap_or(0);
    let blob_len_u64 = args.get(2).copied().unwrap_or(0);
    let Ok(blob_len) = usize::try_from(blob_len_u64) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if blob_ptr == 0 || blob_len == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    // SAFETY: Caller guarantees `blob_ptr` points to `blob_len` readable DXBC bytes.
    let raw_blob = match unsafe { read_slice(blob_ptr, blob_len) } {
        Ok(b) => b,
        Err(err) => return com_err(&D3D12XError::from(err)),
    };
    let rts0_bytes = match extract_rts0_payload(&raw_blob) {
        Ok(payload) => payload,
        Err(err) => return com_err(&D3D12XError::from(err)),
    };
    let digest = blake3_digest(rts0_bytes);
    let model = match RootSignatureModel::deserialize_dxbc(&raw_blob) {
        Ok(m) => m,
        Err(err) => return com_err(&D3D12XError::from(err)),
    };

    let root_argument_layout = match model.to_root_argument_layout() {
        Ok(layout) => layout,
        Err(err) => return com_err(&D3D12XError::from(err)),
    };
    let Some(total_push_bytes) = root_argument_layout
        .total_push_constant_dwords()
        .and_then(|dwords| dwords.checked_mul(4))
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };

    let mut static_samplers = Vec::with_capacity(model.static_samplers.len());
    for s in &model.static_samplers {
        let Some(decoded) = decode_d3d12_static_sampler(s) else {
            return com_err(&D3D12XError::InvalidArgument);
        };
        static_samplers.push((s.shader_register, decoded));
    }

    if let Some(gpu_dev) = tables
        .devices
        .get(&device_handle)
        .and_then(|dev| dev.gpu_device.as_ref())
        && gpu_dev.capabilities().limits.max_push_constants_size < total_push_bytes
    {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let fast_layout = root_argument_layout.clone();
    let state = RootSignatureState {
        meta: ObjectMeta::default(),
        device_handle,
        parameter_count: model.parameters.len(),
        digest,
        root_argument_layout,
        static_samplers,
    };
    if let Err(err) = insert_unique(&mut tables.root_signatures, handle, state) {
        return com_err(&err);
    }
    tables.fast_views.insert_root_signature(handle, fast_layout);
    com_created(ComInterfaceId::D3D12RootSignature, handle, out_arg)
}

fn extract_embedded_root_signature(
    stage_bytecodes: &[(ShaderStage, Vec<u8>)],
) -> Result<Option<(ContentDigest, RootArgumentLayout)>, D3D12XError> {
    for (_, bytes) in stage_bytecodes {
        let Ok(rts0_bytes) = extract_rts0_payload(bytes) else {
            continue;
        };
        let digest = blake3_digest(rts0_bytes);
        let model = RootSignatureModel::deserialize_dxbc(bytes)?;
        let layout = model.to_root_argument_layout()?;
        return Ok(Some((digest, layout)));
    }
    Ok(None)
}

#[derive(Clone, Copy)]
enum PipelineCreateKind {
    Graphics,
    Compute,
    Stream(StreamSubobjectAbi),
}

fn create_pipeline_state(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    kind: PipelineCreateKind,
    out_idx: usize,
) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, out_idx) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let desc_ptr = args.first().copied().unwrap_or(0);
    if desc_ptr == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let parsed: ParsedPipelineDesc = match kind {
        PipelineCreateKind::Graphics => {
            // SAFETY: Caller passed `desc_ptr` as `const D3D12_GRAPHICS_PIPELINE_STATE_DESC *`.
            match unsafe { parse_graphics_pipeline_desc(desc_ptr) } {
                Ok(p) => p,
                Err(err) => return com_err(&err),
            }
        }
        PipelineCreateKind::Compute => {
            // SAFETY: Caller passed `desc_ptr` as `const D3D12_COMPUTE_PIPELINE_STATE_DESC *`.
            match unsafe { parse_compute_pipeline_desc(desc_ptr) } {
                Ok(p) => p,
                Err(err) => return com_err(&err),
            }
        }
        PipelineCreateKind::Stream(abi) => {
            // SAFETY: Caller passed `desc_ptr` as `const D3D12_PIPELINE_STATE_STREAM_DESC *`.
            match unsafe { parse_stream_pipeline_desc(desc_ptr, abi) } {
                Ok(p) => p,
                Err(err) => return com_err(&err),
            }
        }
    };

    let (root_sig_digest, root_argument_layout) = match parsed.root_signature_handle {
        Some(rs_handle) => {
            let Some(rs) = tables.root_signatures.get(&rs_handle) else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            if rs.device_handle != device_handle {
                return com_ok(HRESULT_E_INVALIDARG);
            }
            (Some(rs.digest), Some(rs.root_argument_layout.clone()))
        }
        None => match extract_embedded_root_signature(&parsed.stage_bytecodes) {
            Ok(Some((digest, layout))) => (Some(digest), Some(layout)),
            Ok(None) => (None, None),
            Err(err) => return com_err(&err),
        },
    };
    let descriptor = match build_pipeline_descriptor(
        parsed,
        root_sig_digest,
        root_argument_layout,
        &mut tables.shader_store,
    ) {
        Ok(desc) => Arc::new(desc),
        Err(err) => return com_err(&err),
    };
    let mut cached_blob = Vec::new();
    cached_blob.extend_from_slice(b"UVRPSO01");
    cached_blob.extend_from_slice(descriptor.pipeline_digest.as_bytes());
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let descriptor_for_hint = Arc::clone(&descriptor);
    let state = PipelineState {
        meta: ObjectMeta::default(),
        device_handle,
        descriptor,
        cached_blob,
    };
    if let Err(err) = insert_unique(&mut tables.pipeline_states, handle, state) {
        return com_err(&err);
    }
    if let Some(resolver) = tables.pipeline_resolver_for(device_handle) {
        let mut stages = Vec::with_capacity(descriptor_for_hint.stage_digests.len());
        for &(stage, digest) in &descriptor_for_hint.stage_digests {
            if let Some(stored) = tables.shader_store.entries.get(&digest) {
                stages.push(StageBytecodeOwned {
                    stage,
                    digest,
                    bytes: Arc::clone(&stored.bytes),
                });
            }
        }
        if !stages.is_empty() {
            resolver.hint_pipeline_registered(&descriptor_for_hint, &stages);
        }
    }
    services.record_dx_metric(DxMetricKind::CreatePso, 1);
    let trace_op = match kind {
        PipelineCreateKind::Graphics => "CreateGraphicsPipelineState",
        PipelineCreateKind::Compute => "CreateComputePipelineState",
        PipelineCreateKind::Stream(_) => "CreatePipelineState",
    };
    services.record_dx_trace(trace_op, handle, device_handle, desc_ptr, 0);
    com_created(ComInterfaceId::D3D12PipelineState, handle, out_arg)
}

fn create_fence(tables: &mut ObjectTables, device_handle: u64, args: &[u64]) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, 3) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let initial_value = args.first().copied().unwrap_or(0);
    let flags = arg_u32_at(args, 1).unwrap_or(0);
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let atomic = Arc::new(FenceAtomicState::new(initial_value, flags));
    let state = FenceState {
        meta: ObjectMeta::default(),
        device_handle,
        atomic: Arc::clone(&atomic),
        pending_signals: Vec::new(),
        pending_events: Vec::new(),
        pending_triggers: Vec::new(),
    };
    if let Err(err) = insert_unique(&mut tables.fences, handle, state) {
        return com_err(&err);
    }
    tables.fast_views.insert_fence(handle, atomic);
    com_created(ComInterfaceId::D3D12Fence, handle, out_arg)
}
