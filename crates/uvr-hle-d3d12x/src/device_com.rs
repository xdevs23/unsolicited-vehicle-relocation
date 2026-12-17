// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_slice, read_unaligned, write_u64};
use uvr_runtime_core::{
    ComCallOutcome, ComCallbackRequest, ComInvokeContext, ComInvokeOutcome, DxMetricKind,
};

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12DescriptorHeapDesc,
    XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS, align_up_u64, descriptor_increment_size,
};
use crate::device_descriptors::{
    handle_create_cbv, handle_create_rtv_or_dsv, handle_create_sampler, handle_create_srv_or_uav,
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
    HRESULT_E_OUTOFMEMORY, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::guids::DEVICE_IIDS;
use crate::heap_com::create_heap;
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
    D3D12XInner, DescriptorHeapState, FenceState, ObjectMeta, PipelineState, RootSignatureState,
    insert_unique,
};

fn invoke_device_object_slot(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> Option<ComCallOutcome> {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return Some(com_err(&err)),
    };
    let Some(dev) = tables.devices.get_mut(&handle) else {
        return Some(com_err(&D3D12XError::UnknownHandle { handle }));
    };
    handle_object_slot(
        inner,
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

pub fn invoke_device(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
    ctx: ComInvokeContext,
) -> ComInvokeOutcome {
    if matches!(slot, 0 | 3..=6)
        && let Some(outcome) = invoke_device_object_slot(inner, handle, slot, args)
    {
        return ComInvokeOutcome::Completed(outcome);
    }

    if slot == 14 {
        return create_descriptor_heap(inner, handle, args, ctx);
    }
    if matches!(slot, 27 | 53 | 69 | 109 | 127) {
        let out_idx = match slot {
            27 => 6,
            53 | 69 | 109 => 7,
            _ => 9,
        };
        return create_committed_resource(inner, handle, args, out_idx, ctx);
    }

    let outcome = match slot {
        7 => com_ok(1),
        8 | 48 => create_command_queue(inner, handle, args, 2),
        9 => create_command_allocator(inner, handle, args),
        10 => create_pipeline_state(inner, handle, args, PipelineCreateKind::Graphics, 2),
        11 => create_pipeline_state(inner, handle, args, PipelineCreateKind::Compute, 2),
        12 => create_command_list(inner, handle, args, false),
        13 => handle_check_feature_support(inner, handle, args),
        15 => handle_get_descriptor_increment_size(args),
        16 => create_root_signature(inner, handle, args),
        17 => handle_create_cbv(inner, handle, args, ctx.has_host_allocator),
        18 => handle_create_srv_or_uav(inner, handle, args, false, ctx.has_host_allocator),
        19 => handle_create_srv_or_uav(inner, handle, args, true, ctx.has_host_allocator),
        20 => handle_create_rtv_or_dsv(inner, handle, args, false),
        21 => handle_create_rtv_or_dsv(inner, handle, args, true),
        22 | 61 => handle_create_sampler(inner, handle, args, ctx.has_host_allocator),
        23 => handle_copy_descriptors(inner, handle, args, ctx.has_host_allocator),
        24 => handle_copy_descriptors_simple(inner, handle, args, ctx.has_host_allocator),
        34 | 35 | 37 | 40 | 46 | 50 | 65 | 71 | 74 | 78 | 79 | 111 | 130 => com_ok(HRESULT_S_OK),
        70 => handle_create_placed_srv_x(inner, handle, args, ctx.has_host_allocator),
        47 => create_pipeline_state(
            inner,
            handle,
            args,
            PipelineCreateKind::Stream(StreamSubobjectAbi::Pc),
            2,
        ),
        86 => create_pipeline_state(
            inner,
            handle,
            args,
            PipelineCreateKind::Stream(StreamSubobjectAbi::ConsoleX),
            2,
        ),
        25 => handle_get_resource_allocation_info(
            args,
            false,
            false,
            inner.surface_layout_calculator(),
        ),
        26 => handle_get_custom_heap_properties(args),
        28 => create_heap(inner, handle, args, 2),
        29 | 110 => create_placed_resource(inner, handle, args, 6),
        30 => create_reserved_resource(inner, handle, args, 4),
        36 => create_fence(inner, handle, args),
        38 | 72 | 112 => handle_get_copyable_footprints(args),
        39 => create_query_heap(inner, handle, args),
        41 => create_command_signature(inner, handle, args),
        43 => handle_get_adapter_luid(inner, handle, args),
        51 => create_command_list(inner, handle, args, true),
        54 => create_heap(inner, handle, args, 3),
        55 => create_reserved_resource(inner, handle, args, 5),
        56 => handle_get_resource_allocation_info(
            args,
            true,
            false,
            inner.surface_layout_calculator(),
        ),
        57 | 67 => com_ok(HRESULT_D3D12_ERROR_DRIVER_VERSION_MISMATCH),
        62 => create_pipeline_state(inner, handle, args, PipelineCreateKind::Compute, 4),
        68 | 108 => {
            handle_get_resource_allocation_info(args, true, true, inner.surface_layout_calculator())
        }
        73 => create_command_list_x(inner, handle, args),
        75 => create_command_queue(inner, handle, args, 3),
        80 => handle_wait_frame_event_x(inner, handle, args),
        81 => handle_get_frame_statistics_x(args),
        128 => create_placed_resource(inner, handle, args, 8),
        129 => create_reserved_resource(inner, handle, args, 7),
        133 => create_placed_resource_x(inner, handle, args),
        _ => log_trap_slot(inner, "ID3D12Device", slot, args),
    };
    ComInvokeOutcome::Completed(outcome)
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

fn create_descriptor_heap(
    inner: &D3D12XInner,
    device_handle: u64,
    args: &[u64],
    ctx: ComInvokeContext,
) -> ComInvokeOutcome {
    let out_arg = match check_out_slot(args, 2) {
        Ok(idx) => idx,
        Err(outcome) => return ComInvokeOutcome::Completed(outcome),
    };
    let desc_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed `desc_ptr` as `const D3D12_DESCRIPTOR_HEAP_DESC *`.
    let Ok(desc) = (unsafe { read_unaligned::<D3D12DescriptorHeapDesc>(desc_ptr) }) else {
        return ComInvokeOutcome::Completed(com_ok(HRESULT_E_INVALIDARG));
    };
    let increment = descriptor_increment_size(desc.heap_type);
    let raw_span = u64::from(desc.num_descriptors) * u64::from(increment);

    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return ComInvokeOutcome::Completed(com_err(&err)),
    };
    let Some(dev) = tables.devices.get_mut(&device_handle) else {
        return ComInvokeOutcome::Completed(com_err(&D3D12XError::UnknownHandle {
            handle: device_handle,
        }));
    };
    let shader_visible = (desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0;
    if raw_span > 0 && ctx.has_host_allocator && ctx.host_alloc_result.is_none() {
        return ComInvokeOutcome::Callback(ComCallbackRequest::AllocateGuestMemory {
            size: raw_span,
            attributes: XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS,
        });
    }

    let (cpu_start, cpu_end, gpu_start, host_alloc) = match ctx.host_alloc_result {
        Some(0) => return ComInvokeOutcome::Completed(com_ok(HRESULT_E_OUTOFMEMORY)),
        Some(ptr) => {
            let Some(end) = ptr.checked_add(raw_span) else {
                return ComInvokeOutcome::Completed(com_err(&D3D12XError::VaSpaceExhausted));
            };
            let gpu_start = if shader_visible { ptr } else { 0 };
            (
                ptr,
                end,
                gpu_start,
                Some((ptr, XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS)),
            )
        }
        None => {
            let span = u64::from(desc.num_descriptors.max(1)).saturating_mul(u64::from(increment));
            let Some(aligned_span) = align_up_u64(span, 4096) else {
                return ComInvokeOutcome::Completed(com_err(&D3D12XError::VaSpaceExhausted));
            };
            let cpu_start = dev.next_cpu_desc_ptr;
            let Some(next_cpu) = cpu_start.checked_add(aligned_span) else {
                return ComInvokeOutcome::Completed(com_err(&D3D12XError::VaSpaceExhausted));
            };
            dev.next_cpu_desc_ptr = next_cpu;
            let gpu_start = if shader_visible {
                let start = dev.next_gpu_desc_ptr;
                let Some(gpu_end) = start.checked_add(aligned_span) else {
                    return ComInvokeOutcome::Completed(com_err(&D3D12XError::VaSpaceExhausted));
                };
                dev.next_gpu_desc_ptr = gpu_end;
                start
            } else {
                0
            };
            (cpu_start, next_cpu, gpu_start, None)
        }
    };

    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return ComInvokeOutcome::Completed(com_err(&err)),
    };
    let state = DescriptorHeapState {
        meta: ObjectMeta::default(),
        device_handle,
        desc,
        cpu_start,
        cpu_end,
        gpu_start,
        host_alloc,
    };
    if let Err(err) = insert_unique(&mut tables.descriptor_heaps, handle, state) {
        return ComInvokeOutcome::Completed(com_err(&err));
    }
    ComInvokeOutcome::Completed(com_created(
        ComInterfaceId::D3D12DescriptorHeap,
        handle,
        out_arg,
    ))
}

fn create_root_signature(inner: &D3D12XInner, device_handle: u64, args: &[u64]) -> ComCallOutcome {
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

    let mut static_samplers = Vec::with_capacity(model.static_samplers.len());
    for s in &model.static_samplers {
        let Some(decoded) = decode_d3d12_static_sampler(s) else {
            return com_err(&D3D12XError::InvalidArgument);
        };
        static_samplers.push((s.shader_register, decoded));
    }

    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let table_slot_limits = crate::state_aux::root_signature_table_slot_limits(&model);
    let state = RootSignatureState {
        meta: ObjectMeta::default(),
        device_handle,
        parameter_count: model.parameters.len(),
        digest,
        static_samplers,
        table_slot_limits,
    };
    if let Err(err) = insert_unique(&mut tables.root_signatures, handle, state) {
        return com_err(&err);
    }
    com_created(ComInterfaceId::D3D12RootSignature, handle, out_arg)
}

#[derive(Clone, Copy)]
enum PipelineCreateKind {
    Graphics,
    Compute,
    Stream(StreamSubobjectAbi),
}

fn create_pipeline_state(
    inner: &D3D12XInner,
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

    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let root_sig_digest = match parsed.root_signature_handle {
        Some(rs_handle) => {
            let Some(rs) = tables.root_signatures.get(&rs_handle) else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            if rs.device_handle != device_handle {
                return com_ok(HRESULT_E_INVALIDARG);
            }
            Some(rs.digest)
        }
        None => None,
    };
    let descriptor =
        match build_pipeline_descriptor(parsed, root_sig_digest, &mut tables.shader_store) {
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
    let state = PipelineState {
        meta: ObjectMeta::default(),
        device_handle,
        descriptor,
        cached_blob,
    };
    if let Err(err) = insert_unique(&mut tables.pipeline_states, handle, state) {
        return com_err(&err);
    }
    drop(tables);
    inner.record_dx_metric(DxMetricKind::CreatePso, 1);
    let trace_op = match kind {
        PipelineCreateKind::Graphics => "CreateGraphicsPipelineState",
        PipelineCreateKind::Compute => "CreateComputePipelineState",
        PipelineCreateKind::Stream(_) => "CreatePipelineState",
    };
    inner.record_dx_trace(trace_op, handle, device_handle, desc_ptr, 0);
    com_created(ComInterfaceId::D3D12PipelineState, handle, out_arg)
}

fn create_fence(inner: &D3D12XInner, device_handle: u64, args: &[u64]) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, 3) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let initial_value = args.first().copied().unwrap_or(0);
    let flags = arg_u32_at(args, 1).unwrap_or(0);
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let state = FenceState {
        meta: ObjectMeta::default(),
        device_handle,
        flags,
        completed_value_cell: Box::new(AtomicU64::new(initial_value)),
        pending_signals: Vec::new(),
        pending_events: Vec::new(),
    };
    if let Err(err) = insert_unique(&mut tables.fences, handle, state) {
        return com_err(&err);
    }
    com_created(ComInterfaceId::D3D12Fence, handle, out_arg)
}
