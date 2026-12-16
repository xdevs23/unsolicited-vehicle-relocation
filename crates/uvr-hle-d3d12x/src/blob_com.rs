// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{GuestBuffer, arg_u32_at, write_u64};
use uvr_runtime_core::ComCallOutcome;

use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::guids::{
    BLOB_IIDS, COMMAND_SIGNATURE_IIDS, PIPELINE_STATE_IIDS, QUERY_HEAP_IIDS,
    ROOT_SIG_DESERIALIZER_IIDS, ROOT_SIGNATURE_IIDS, VERSIONED_ROOT_SIG_DESERIALIZER_IIDS,
};
use crate::object_com::{
    ObjectSlotTarget, com_created, com_err, com_not_impl, com_ok, handle_object_slot,
    handle_query_interface,
};
use crate::rootsig::RootSignatureVersion;
use crate::state::{BlobState, D3D12XInner, alloc_guest_arena, insert_unique};

pub fn invoke_root_signature(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(rs) = tables.root_signatures.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    handle_object_slot(
        inner,
        &mut rs.meta,
        &ObjectSlotTarget {
            iface: ComInterfaceId::D3D12RootSignature,
            handle,
            supported_iids: ROOT_SIGNATURE_IIDS,
            parent_device_handle: Some(rs.device_handle),
        },
        slot,
        args,
    )
    .unwrap_or_else(com_not_impl)
}

pub fn invoke_query_heap(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(heap) = tables.query_heaps.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    handle_object_slot(
        inner,
        &mut heap.meta,
        &ObjectSlotTarget {
            iface: ComInterfaceId::D3D12QueryHeap,
            handle,
            supported_iids: QUERY_HEAP_IIDS,
            parent_device_handle: Some(heap.device_handle),
        },
        slot,
        args,
    )
    .unwrap_or_else(|| {
        eprintln!(
            "uvr-hle-d3d12x: unsupported ID3D12QueryHeap::slot_{slot} handle=0x{handle:x} type={} count={} node_mask=0x{:x}",
            heap.desc.heap_type, heap.desc.count, heap.desc.node_mask
        );
        com_not_impl()
    })
}

pub fn invoke_command_signature(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(sig) = tables.command_signatures.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    handle_object_slot(
        inner,
        &mut sig.meta,
        &ObjectSlotTarget {
            iface: ComInterfaceId::D3D12CommandSignature,
            handle,
            supported_iids: COMMAND_SIGNATURE_IIDS,
            parent_device_handle: Some(sig.device_handle),
        },
        slot,
        args,
    )
    .unwrap_or_else(|| {
        eprintln!(
            "uvr-hle-d3d12x: unsupported ID3D12CommandSignature::slot_{slot} handle=0x{handle:x} stride={} args={}",
            sig.byte_stride, sig.num_argument_descs
        );
        com_not_impl()
    })
}

pub fn invoke_pipeline_state(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(pso) = tables.pipeline_states.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if let Some(outcome) = handle_object_slot(
        inner,
        &mut pso.meta,
        &ObjectSlotTarget {
            iface: ComInterfaceId::D3D12PipelineState,
            handle,
            supported_iids: PIPELINE_STATE_IIDS,
            parent_device_handle: Some(pso.device_handle),
        },
        slot,
        args,
    ) {
        return outcome;
    }
    if slot == 8 {
        let out_ptr = args.first().copied().unwrap_or(0);
        if out_ptr == 0 {
            return com_ok(HRESULT_E_POINTER);
        }
        let bytes = pso.cached_blob.clone();
        let buffer = match GuestBuffer::from_bytes(&bytes) {
            Ok(b) => b,
            Err(err) => return com_err(&D3D12XError::from(err)),
        };
        let blob_handle = match tables.alloc_handle() {
            Ok(h) => h,
            Err(err) => return com_err(&err),
        };
        if let Err(err) = insert_unique(&mut tables.blobs, blob_handle, BlobState { buffer }) {
            return com_err(&err);
        }
        return com_created(ComInterfaceId::D3DBlob, blob_handle, 0);
    }
    com_not_impl()
}

pub fn invoke_blob(inner: &D3D12XInner, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
    match slot {
        0 => handle_query_interface(inner, ComInterfaceId::D3DBlob, handle, args, BLOB_IIDS),
        3 => {
            let tables = match inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_err(&err),
            };
            let addr = tables.blobs.get(&handle).map_or(0, |b| b.buffer.addr());
            com_ok(addr)
        }
        4 => {
            let tables = match inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_err(&err),
            };
            let len = tables
                .blobs
                .get(&handle)
                .and_then(|b| u64::try_from(b.buffer.len()).ok())
                .unwrap_or(0);
            com_ok(len)
        }
        _ => com_not_impl(),
    }
}

pub fn invoke_root_sig_deserializer(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    match slot {
        0 => handle_query_interface(
            inner,
            ComInterfaceId::D3D12RootSignatureDeserializer,
            handle,
            args,
            ROOT_SIG_DESERIALIZER_IIDS,
        ),
        3 => {
            let tables = match inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_err(&err),
            };
            let addr = tables
                .deserializers
                .get(&handle)
                .map_or(0, |d| d.arena_v10.addr());
            com_ok(addr)
        }
        _ => com_not_impl(),
    }
}

pub fn invoke_versioned_root_sig_deserializer(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    match slot {
        0 => handle_query_interface(
            inner,
            ComInterfaceId::D3D12VersionedRootSignatureDeserializer,
            handle,
            args,
            VERSIONED_ROOT_SIG_DESERIALIZER_IIDS,
        ),
        3 => {
            let version_raw = arg_u32_at(args, 0).unwrap_or(0);
            let pp_desc = args.get(1).copied().unwrap_or(0);
            if pp_desc == 0 {
                return com_ok(HRESULT_E_POINTER);
            }
            let Ok(target) = RootSignatureVersion::from_raw(version_raw) else {
                return com_ok(HRESULT_E_INVALIDARG);
            };
            let mut tables = match inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_err(&err),
            };
            let Some(deser) = tables.versioned_deserializers.get_mut(&handle) else {
                return com_err(&D3D12XError::UnknownHandle { handle });
            };
            let arena_addr = if deser.model.version == target {
                deser.unconverted_arena.addr()
            } else {
                let slot_buf = match target {
                    RootSignatureVersion::V1_0 => &mut deser.v10_arena,
                    RootSignatureVersion::V1_1 => &mut deser.v11_arena,
                };
                if slot_buf.is_none() {
                    let converted = deser.model.convert_version(target);
                    match alloc_guest_arena(&converted, true) {
                        Ok(arena) => *slot_buf = Some(arena),
                        Err(err) => return com_err(&err),
                    }
                }
                slot_buf.as_ref().map_or(0, GuestBuffer::addr)
            };
            drop(tables);
            // SAFETY: Caller passed non-null `ppDesc` (`const D3D12_VERSIONED_ROOT_SIGNATURE_DESC **`).
            if unsafe { write_u64(pp_desc, arena_addr) }.is_err() {
                return com_ok(HRESULT_E_POINTER);
            }
            com_ok(HRESULT_S_OK)
        }
        4 => {
            let tables = match inner.lock_tables() {
                Ok(guard) => guard,
                Err(err) => return com_err(&err),
            };
            let addr = tables
                .versioned_deserializers
                .get(&handle)
                .map_or(0, |d| d.unconverted_arena.addr());
            com_ok(addr)
        }
        _ => com_not_impl(),
    }
}
