// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle, read_unaligned};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSOLE_DISPATCH_SINGLE,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSOLE_EXTENDED_FIRST,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSOLE_EXTENDED_LAST, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
    D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
    D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW, D3D12CommandQueueDesc,
    D3D12CommandSignatureDesc, D3D12IndirectArgumentDescRaw, D3D12QueryHeapDesc,
};
use crate::device_com::check_out_slot;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG};
use crate::object_com::{com_created, com_err, com_ok};
use crate::state::{
    CommandAllocatorState, CommandListState, CommandQueueState, CommandSignatureState, D3D12XInner,
    IndirectActionKind, IndirectArgumentDesc, ObjectMeta, QueryHeapState, insert_unique,
};

pub fn create_command_queue(
    inner: &D3D12XInner,
    device_handle: u64,
    args: &[u64],
    out_idx: usize,
) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, out_idx) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let desc_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed `desc_ptr` as `const D3D12_COMMAND_QUEUE_DESC *`.
    let Ok(desc) = (unsafe { read_unaligned::<D3D12CommandQueueDesc>(desc_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let state = CommandQueueState {
        meta: ObjectMeta::default(),
        device_handle,
        desc,
        last_ticket: None,
        pending_waits: Vec::new(),
        pending_fence_waits: Vec::new(),
        last_write_seq: 0,
    };
    if let Err(err) = insert_unique(&mut tables.command_queues, handle, state) {
        return com_err(&err);
    }
    com_created(ComInterfaceId::D3D12CommandQueue, handle, out_arg)
}

pub fn create_command_allocator(
    inner: &D3D12XInner,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, 2) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let list_type = arg_u32_at(args, 0).unwrap_or(0);
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let state = CommandAllocatorState {
        meta: ObjectMeta::default(),
        device_handle,
        list_type,
    };
    if let Err(err) = insert_unique(&mut tables.command_allocators, handle, state) {
        return com_err(&err);
    }
    com_created(ComInterfaceId::D3D12CommandAllocator, handle, out_arg)
}

/// # Safety
///
/// Any non-null `pso_ptr` must point to a guest `ID3D12PipelineState` COM proxy.
unsafe fn read_optional_pso_handle(pso_ptr: u64) -> Result<Option<u64>, ComCallOutcome> {
    if pso_ptr == 0 {
        return Ok(None);
    }
    // SAFETY: Caller guarantees non-null `pso_ptr` is an `ID3D12PipelineState` COM proxy.
    let Ok(handle) =
        (unsafe { read_com_proxy_handle(pso_ptr, ComInterfaceId::D3D12PipelineState) })
    else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    Ok(Some(handle))
}

pub fn create_command_list_x(
    inner: &D3D12XInner,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, 4) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let desc_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed `desc_ptr` as a console command-list descriptor pointer whose first `u32` is `D3D12_COMMAND_LIST_TYPE`.
    let Ok(list_type) = (unsafe { read_unaligned::<u32>(desc_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let alloc_ptr = args.get(1).copied().unwrap_or(0);
    // SAFETY: Caller passed `pCommandAllocator` as an `ID3D12CommandAllocator *` COM proxy.
    let Ok(allocator_handle) =
        (unsafe { read_com_proxy_handle(alloc_ptr, ComInterfaceId::D3D12CommandAllocator) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let pso_ptr = args.get(2).copied().unwrap_or(0);
    // SAFETY: Caller passed optional `pInitialState` as an `ID3D12PipelineState *` COM proxy.
    let pso_handle = match unsafe { read_optional_pso_handle(pso_ptr) } {
        Ok(handle) => handle,
        Err(outcome) => return outcome,
    };
    insert_command_list(
        inner,
        device_handle,
        list_type,
        allocator_handle,
        pso_handle,
        false,
        out_arg,
    )
}

pub fn create_command_list(
    inner: &D3D12XInner,
    device_handle: u64,
    args: &[u64],
    closed_initial: bool,
) -> ComCallOutcome {
    let out_idx = if closed_initial { 4 } else { 5 };
    let out_arg = match check_out_slot(args, out_idx) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let list_type = arg_u32_at(args, 1).unwrap_or(0);
    let allocator_handle = if closed_initial {
        0
    } else {
        let alloc_ptr = args.get(2).copied().unwrap_or(0);
        // SAFETY: Caller passed `pCommandAllocator` as an `ID3D12CommandAllocator *` COM proxy.
        let Ok(handle) =
            (unsafe { read_com_proxy_handle(alloc_ptr, ComInterfaceId::D3D12CommandAllocator) })
        else {
            return com_ok(HRESULT_E_INVALIDARG);
        };
        handle
    };
    let pso_handle = if closed_initial {
        None
    } else {
        let pso_ptr = args.get(3).copied().unwrap_or(0);
        // SAFETY: Caller passed optional `pInitialState` as an `ID3D12PipelineState *` COM proxy.
        match unsafe { read_optional_pso_handle(pso_ptr) } {
            Ok(handle) => handle,
            Err(outcome) => return outcome,
        }
    };
    insert_command_list(
        inner,
        device_handle,
        list_type,
        allocator_handle,
        pso_handle,
        closed_initial,
        out_arg,
    )
}

fn insert_command_list(
    inner: &D3D12XInner,
    device_handle: u64,
    list_type: u32,
    allocator_handle: u64,
    pso_handle: Option<u64>,
    closed_initial: bool,
    out_arg: u16,
) -> ComCallOutcome {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    if allocator_handle != 0 {
        let Some(alloc) = tables.command_allocators.get(&allocator_handle) else {
            return com_ok(HRESULT_E_INVALIDARG);
        };
        if alloc.list_type != list_type {
            return com_ok(HRESULT_E_INVALIDARG);
        }
    }
    let bound_pso = match pso_handle {
        Some(h) => match tables.pso_descriptor(h) {
            Some(desc) => Some(desc),
            None => return com_ok(HRESULT_E_INVALIDARG),
        },
        None => None,
    };
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let state = CommandListState::new(
        device_handle,
        list_type,
        allocator_handle,
        bound_pso,
        closed_initial,
    );
    if let Err(err) = insert_unique(&mut tables.command_lists, handle, state) {
        return com_err(&err);
    }
    com_created(ComInterfaceId::D3D12GraphicsCommandList, handle, out_arg)
}

pub fn create_query_heap(inner: &D3D12XInner, device_handle: u64, args: &[u64]) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, 2) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let desc_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed `desc_ptr` as `const D3D12_QUERY_HEAP_DESC *`.
    let Ok(desc) = (unsafe { read_unaligned::<D3D12QueryHeapDesc>(desc_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if desc.count == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let state = QueryHeapState {
        meta: ObjectMeta::default(),
        device_handle,
        desc,
    };
    if let Err(err) = insert_unique(&mut tables.query_heaps, handle, state) {
        return com_err(&err);
    }
    com_created(ComInterfaceId::D3D12QueryHeap, handle, out_arg)
}

fn decode_indirect_argument_desc(
    raw: D3D12IndirectArgumentDescRaw,
) -> Option<IndirectArgumentDesc> {
    match raw.arg_type {
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW => Some(IndirectArgumentDesc::Draw),
        D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED => Some(IndirectArgumentDesc::DrawIndexed),
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH
        | D3D12_INDIRECT_ARGUMENT_TYPE_CONSOLE_DISPATCH_SINGLE => {
            Some(IndirectArgumentDesc::Dispatch)
        }
        D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW => {
            Some(IndirectArgumentDesc::VertexBufferView { slot: raw.data[0] })
        }
        D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW => {
            Some(IndirectArgumentDesc::IndexBufferView)
        }
        D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT => Some(IndirectArgumentDesc::Constant {
            root_parameter_index: raw.data[0],
            dest_offset_in_32bit_values: raw.data[1],
            num_32bit_values_to_set: raw.data[2],
        }),
        D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW => {
            Some(IndirectArgumentDesc::ConstantBufferView {
                root_parameter_index: raw.data[0],
            })
        }
        D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW => {
            Some(IndirectArgumentDesc::ShaderResourceView {
                root_parameter_index: raw.data[0],
            })
        }
        D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW => {
            Some(IndirectArgumentDesc::UnorderedAccessView {
                root_parameter_index: raw.data[0],
            })
        }
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS => Some(IndirectArgumentDesc::DispatchRays),
        D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH => Some(IndirectArgumentDesc::DispatchMesh),
        D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT => {
            Some(IndirectArgumentDesc::IncrementingConstant {
                root_parameter_index: raw.data[0],
                dest_offset_in_32bit_values: raw.data[1],
            })
        }
        D3D12_INDIRECT_ARGUMENT_TYPE_CONSOLE_EXTENDED_FIRST
            ..=D3D12_INDIRECT_ARGUMENT_TYPE_CONSOLE_EXTENDED_LAST => {
            Some(IndirectArgumentDesc::ConsoleExtended {
                arg_type: raw.arg_type,
                data: raw.data,
            })
        }
        _ => None,
    }
}

struct ParsedCommandSignature {
    arguments: Vec<IndirectArgumentDesc>,
    action_kind: IndirectActionKind,
}

fn parse_command_signature_args(
    desc: D3D12CommandSignatureDesc,
) -> Result<ParsedCommandSignature, ComCallOutcome> {
    if desc.byte_stride == 0
        || !desc.byte_stride.is_multiple_of(4)
        || desc.num_argument_descs == 0
        || desc.argument_descs_ptr == 0
    {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    let Ok(entry_stride) = u64::try_from(size_of::<D3D12IndirectArgumentDescRaw>()) else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    let mut arguments = Vec::new();
    let mut total_bytes = 0u32;
    let mut action_kind: Option<IndirectActionKind> = None;
    let last_idx = desc.num_argument_descs - 1;

    for idx in 0..desc.num_argument_descs {
        let Some(addr) = u64::from(idx)
            .checked_mul(entry_stride)
            .and_then(|off| desc.argument_descs_ptr.checked_add(off))
        else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        // SAFETY: Caller passed `pArgumentDescs` as an array of `NumArgumentDescs` `D3D12_INDIRECT_ARGUMENT_DESC` items.
        let Ok(raw) = (unsafe { read_unaligned::<D3D12IndirectArgumentDescRaw>(addr) }) else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        let Some(arg) = decode_indirect_argument_desc(raw) else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        let Some(arg_bytes) = arg.byte_size() else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        if let Some(kind) = arg.action_kind() {
            if idx != last_idx || action_kind.is_some() {
                return Err(com_ok(HRESULT_E_INVALIDARG));
            }
            action_kind = Some(kind);
        }
        let Some(next_total) = total_bytes.checked_add(arg_bytes) else {
            return Err(com_ok(HRESULT_E_INVALIDARG));
        };
        total_bytes = next_total;
        if arguments.try_reserve(1).is_err() {
            return Err(com_err(&D3D12XError::OutOfMemory));
        }
        arguments.push(arg);
    }

    let Some(action_kind) = action_kind else {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    };
    if desc.byte_stride < total_bytes {
        return Err(com_ok(HRESULT_E_INVALIDARG));
    }
    Ok(ParsedCommandSignature {
        arguments,
        action_kind,
    })
}

pub fn create_command_signature(
    inner: &D3D12XInner,
    device_handle: u64,
    args: &[u64],
) -> ComCallOutcome {
    let out_arg = match check_out_slot(args, 3) {
        Ok(idx) => idx,
        Err(outcome) => return outcome,
    };
    let desc_ptr = args.first().copied().unwrap_or(0);
    // SAFETY: Caller passed `desc_ptr` as `const D3D12_COMMAND_SIGNATURE_DESC *`.
    let Ok(desc) = (unsafe { read_unaligned::<D3D12CommandSignatureDesc>(desc_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let parsed = match parse_command_signature_args(desc) {
        Ok(p) => p,
        Err(outcome) => return outcome,
    };
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let state = CommandSignatureState {
        meta: ObjectMeta::default(),
        device_handle,
        byte_stride: desc.byte_stride,
        num_argument_descs: desc.num_argument_descs,
        arguments: parsed.arguments,
        action_kind: parsed.action_kind,
    };
    if let Err(err) = insert_unique(&mut tables.command_signatures, handle, state) {
        return com_err(&err);
    }
    com_created(ComInterfaceId::D3D12CommandSignature, handle, out_arg)
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "tests_cmd_sig.rs"]
pub(crate) mod tests;
