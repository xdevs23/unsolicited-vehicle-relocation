// SPDX-License-Identifier: MIT

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::read_unaligned;
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12DescriptorHeapDesc, D3D12HeapDesc,
};
use crate::device_com::check_out_slot;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG};
use crate::guids::{DESCRIPTOR_HEAP_IIDS, HEAP_IIDS};
use crate::object_com::{
    ObjectSlotTarget, com_created, com_err, com_not_impl, com_ok, handle_object_slot, write_sret,
};
use crate::state::{D3D12XInner, HeapState, ObjectMeta, insert_unique};

pub fn create_heap(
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
    // SAFETY: Caller passed `desc_ptr` as `const D3D12_HEAP_DESC *`.
    let Ok(desc) = (unsafe { read_unaligned::<D3D12HeapDesc>(desc_ptr) }) else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    if desc.size_in_bytes == 0 {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    let heap_align = if desc.alignment == 0 {
        D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
    } else if desc.alignment.is_power_of_two() {
        desc.alignment
    } else {
        return com_ok(HRESULT_E_INVALIDARG);
    };
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(dev) = tables.devices.get_mut(&device_handle) else {
        return com_err(&D3D12XError::UnknownHandle {
            handle: device_handle,
        });
    };
    let base_va = match dev.va_map.allocate_va(desc.size_in_bytes, heap_align) {
        Ok(va) => va,
        Err(err) => return com_err(&err),
    };
    let handle = match tables.alloc_handle() {
        Ok(h) => h,
        Err(err) => {
            if let Some(d) = tables.devices.get_mut(&device_handle)
                && d.va_map.release_va(base_va).is_none()
            {
                eprintln!("uvr-hle-d3d12x: heap VA rollback missed 0x{base_va:x}");
            }
            return com_err(&err);
        }
    };
    let state = HeapState {
        meta: ObjectMeta::default(),
        device_handle,
        desc,
        base_va,
    };
    if let Err(err) = insert_unique(&mut tables.heaps, handle, state) {
        if let Some(d) = tables.devices.get_mut(&device_handle)
            && d.va_map.release_va(base_va).is_none()
        {
            eprintln!("uvr-hle-d3d12x: heap VA rollback missed 0x{base_va:x}");
        }
        return com_err(&err);
    }
    com_created(ComInterfaceId::D3D12Heap, handle, out_arg)
}

pub fn invoke_heap(inner: &D3D12XInner, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
    if slot == 8 {
        let ret_ptr = args.first().copied().unwrap_or(0);
        let desc = match inner.lock_tables() {
            Ok(tables) => tables
                .heaps
                .get(&handle)
                .map_or_else(D3D12HeapDesc::default, |heap| heap.desc),
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: ID3D12Heap::GetDesc error: {err}");
                D3D12HeapDesc::default()
            }
        };
        // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_HEAP_DESC` via MSVC x64 `sret` ABI.
        return unsafe { write_sret(ret_ptr, desc) };
    }
    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(heap) = tables.heaps.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if let Some(outcome) = handle_object_slot(
        inner,
        &mut heap.meta,
        &ObjectSlotTarget {
            iface: ComInterfaceId::D3D12Heap,
            handle,
            supported_iids: HEAP_IIDS,
            parent_device_handle: Some(heap.device_handle),
        },
        slot,
        args,
    ) {
        return outcome;
    }
    com_not_impl()
}

pub fn invoke_descriptor_heap(
    inner: &D3D12XInner,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    if matches!(slot, 8..=10) {
        let snapshot = match inner.lock_tables() {
            Ok(tables) => tables
                .descriptor_heaps
                .get(&handle)
                .map(|dh| (dh.desc, dh.cpu_start, dh.gpu_start)),
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: ID3D12DescriptorHeap slot {slot} error: {err}");
                None
            }
        };
        return match slot {
            8 => {
                let ret_ptr = args.first().copied().unwrap_or(0);
                let desc = snapshot.map_or_else(D3D12DescriptorHeapDesc::default, |(d, _, _)| d);
                // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_DESCRIPTOR_HEAP_DESC` via MSVC x64 `sret` ABI.
                unsafe { write_sret(ret_ptr, desc) }
            }
            9 => com_ok(snapshot.map_or(0, |(_, cpu_start, _)| cpu_start)),
            _ => com_ok(snapshot.map_or(0, |(_, _, gpu_start)| gpu_start)),
        };
    }

    let mut tables = match inner.lock_tables() {
        Ok(guard) => guard,
        Err(err) => return com_err(&err),
    };
    let Some(dh) = tables.descriptor_heaps.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if let Some(outcome) = handle_object_slot(
        inner,
        &mut dh.meta,
        &ObjectSlotTarget {
            iface: ComInterfaceId::D3D12DescriptorHeap,
            handle,
            supported_iids: DESCRIPTOR_HEAP_IIDS,
            parent_device_handle: Some(dh.device_handle),
        },
        slot,
        args,
    ) {
        return outcome;
    }
    com_not_impl()
}
