// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_com_proxy_handle};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::D3D12_RESOURCE_DIMENSION_BUFFER;
use crate::cmdlist_com::require_open_cmd;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::com_ok;
use crate::queue_ops_query::QueryType;
use crate::state::{ObjectTables, RecordedCmdOp};

fn validate_query_endpoint(
    tables: &mut ObjectTables,
    handle: u64,
    args: &[u64],
    is_begin: bool,
) -> ComCallOutcome {
    let Some(heap_ptr) = args.first().copied() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(raw_type) = arg_u32_at(args, 1) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(index) = arg_u32_at(args, 2) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(query_type) = QueryType::from_raw(raw_type) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if is_begin && query_type == QueryType::Timestamp {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    // SAFETY: Caller passed `pQueryHeap` as an `ID3D12QueryHeap *` COM proxy.
    let Ok(heap_handle) =
        (unsafe { read_com_proxy_handle(heap_ptr, ComInterfaceId::D3D12QueryHeap) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some((heap_device, heap_type, heap_count)) = tables
        .query_heaps
        .get(&heap_handle)
        .map(|heap| (heap.device_handle, heap.desc.heap_type, heap.desc.count))
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if !query_type.matches_heap_type(heap_type) || index >= heap_count {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(cmd) => cmd,
        Err(outcome) => return outcome,
    };
    if cmd.device_handle != heap_device {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    com_ok(HRESULT_S_OK)
}

pub(crate) fn cmd_query_slot(
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    match slot {
        28 => validate_query_endpoint(tables, handle, args, true),
        29 => validate_query_endpoint(tables, handle, args, false),
        30 => cmd_resolve_query_data(tables, handle, args),
        _ => com_ok(HRESULT_E_INVALIDARG),
    }
}

fn cmd_resolve_query_data(tables: &mut ObjectTables, handle: u64, args: &[u64]) -> ComCallOutcome {
    let Some(heap_ptr) = args.first().copied() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(raw_type) = arg_u32_at(args, 1) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(start_index) = arg_u32_at(args, 2) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(num_queries) = arg_u32_at(args, 3) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(dst_ptr) = args.get(4).copied() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(aligned_dst_offset) = args.get(5).copied() else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(query_type) = QueryType::from_raw(raw_type) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if !aligned_dst_offset.is_multiple_of(8) {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    // SAFETY: Caller passed `pQueryHeap` as an `ID3D12QueryHeap *` COM proxy.
    let Ok(heap_handle) =
        (unsafe { read_com_proxy_handle(heap_ptr, ComInterfaceId::D3D12QueryHeap) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    // SAFETY: Caller passed `pDestinationBuffer` as an `ID3D12Resource *` COM proxy.
    let Ok(dst_resource) =
        (unsafe { read_com_proxy_handle(dst_ptr, ComInterfaceId::D3D12Resource) })
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some((heap_device, heap_type, heap_count)) = tables
        .query_heaps
        .get(&heap_handle)
        .map(|heap| (heap.device_handle, heap.desc.heap_type, heap.desc.count))
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if !query_type.matches_heap_type(heap_type) {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let Some(end_query) = start_index.checked_add(num_queries) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if end_query > heap_count {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let Some((dst_device, dst_dim, dst_width)) = tables
        .resources
        .get(&dst_resource)
        .map(|res| (res.device_handle, res.desc.dimension, res.desc.width))
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if dst_dim != D3D12_RESOURCE_DIMENSION_BUFFER {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let Some(total_bytes) = u64::from(num_queries).checked_mul(query_type.result_byte_size())
    else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let Some(dst_end) = aligned_dst_offset.checked_add(total_bytes) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if dst_end > dst_width {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let cmd = match require_open_cmd(tables.command_lists.get_mut(&handle), handle) {
        Ok(cmd) => cmd,
        Err(outcome) => return outcome,
    };
    if cmd.device_handle != heap_device || cmd.device_handle != dst_device {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    if num_queries > 0 {
        cmd.recorded_ops.push(RecordedCmdOp::ResolveQueryData {
            query_type,
            num_queries,
            dst_resource,
            dst_offset: aligned_dst_offset,
        });
    }
    com_ok(HRESULT_S_OK)
}
