// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE;
use uvr_guest_mem::read_unaligned;
use uvr_runtime_core::{ComCallOutcome, ComCallbackRequest, ComInvokeContext, ComInvokeOutcome};

use crate::abi::{
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12DescriptorHeapDesc, D3D12HeapDesc,
    XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS, align_up_u64, descriptor_increment_size,
};
use crate::device_com::check_out_slot;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY};
use crate::fast_views::DescriptorHeapFastInfo;
use crate::guids::{DESCRIPTOR_HEAP_IIDS, HEAP_IIDS};
use crate::object_com::{
    ObjectSlotTarget, com_created, com_err, com_not_impl, com_ok, handle_object_slot, write_sret,
};
use crate::state::{DescriptorHeapState, HeapState, ObjectMeta, ObjectTables, insert_unique};
use crate::state_services::D3D12XServices;

pub fn create_heap(
    tables: &mut ObjectTables,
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
    tables.fast_views.insert_heap(handle, desc);
    com_created(ComInterfaceId::D3D12Heap, handle, out_arg)
}

pub fn invoke_heap(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    if slot == 8 {
        let ret_ptr = args.first().copied().unwrap_or(0);
        let desc = tables
            .heaps
            .get(&handle)
            .map_or_else(D3D12HeapDesc::default, |heap| heap.desc);
        // SAFETY: Caller passed hidden return pointer `ret_ptr` for `D3D12_HEAP_DESC` via MSVC x64 `sret` ABI.
        return unsafe { write_sret(ret_ptr, desc) };
    }
    let Some(heap) = tables.heaps.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if let Some(outcome) = handle_object_slot(
        services,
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

fn new_descriptor_heap_state(
    device_handle: u64,
    desc: D3D12DescriptorHeapDesc,
    cpu_start: u64,
    cpu_end: u64,
    gpu_start: u64,
    host_alloc: Option<(u64, u64)>,
) -> DescriptorHeapState {
    DescriptorHeapState {
        meta: ObjectMeta::default(),
        device_handle,
        desc,
        cpu_start,
        cpu_end,
        gpu_start,
        host_alloc,
        gpu_device: None,
        gpu_sampler_heap_set: None,
        synced_samplers: Vec::new(),
        gpu_resource_heap_set: None,
        synced_resources: HashMap::new(),
        buffer_to_synced_slots: HashMap::new(),
        image_to_synced_slots: HashMap::new(),
        raw_heap_shadow: Vec::new(),
        decoded_guest_slots: HashMap::new(),
        explicit_null_slots: HashSet::new(),
        uav_image_slots: HashMap::new(),
        pending_storage_companion_slots: HashSet::new(),
        uav_buffer_slots: HashSet::new(),
        buffer_slots: HashMap::new(),
        uncovered_raw_uma_slots: HashSet::new(),
        pending_uma_image_resources: HashSet::new(),
        dirty_resource_slots: HashSet::new(),
        pending_unmaterialized_slots: HashSet::new(),
        unresolved_guest_slots: HashSet::new(),
        imperfect_tsharp_slots: HashMap::new(),
        synced_views_generation: None,
        raw_heap_shadow_initialized: false,
        raw_heap_wp_epoch: None,
        last_unresolved_retry_va_gen: 0,
    }
}

pub fn create_descriptor_heap(
    tables: &mut ObjectTables,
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
    let shader_visible = (desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0;
    if desc.heap_type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        && shader_visible
        && desc.num_descriptors > D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE
    {
        return ComInvokeOutcome::Completed(com_ok(HRESULT_E_INVALIDARG));
    }
    let increment = descriptor_increment_size(desc.heap_type);
    let raw_span = u64::from(desc.num_descriptors) * u64::from(increment);

    let Some(dev) = tables.devices.get_mut(&device_handle) else {
        return ComInvokeOutcome::Completed(com_err(&D3D12XError::UnknownHandle {
            handle: device_handle,
        }));
    };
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
    let state = new_descriptor_heap_state(
        device_handle,
        desc,
        cpu_start,
        cpu_end,
        gpu_start,
        host_alloc,
    );
    if let Err(err) = insert_unique(&mut tables.descriptor_heaps, handle, state) {
        return ComInvokeOutcome::Completed(com_err(&err));
    }
    tables.fast_views.insert_descriptor_heap(
        handle,
        DescriptorHeapFastInfo {
            desc,
            cpu_start,
            gpu_start,
        },
    );
    ComInvokeOutcome::Completed(com_created(
        ComInterfaceId::D3D12DescriptorHeap,
        handle,
        out_arg,
    ))
}

pub fn invoke_descriptor_heap(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    handle: u64,
    slot: u16,
    args: &[u64],
) -> ComCallOutcome {
    if matches!(slot, 8..=10) {
        let snapshot = tables
            .descriptor_heaps
            .get(&handle)
            .map(|dh| (dh.desc, dh.cpu_start, dh.gpu_start));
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

    let Some(dh) = tables.descriptor_heaps.get_mut(&handle) else {
        return com_err(&D3D12XError::UnknownHandle { handle });
    };
    if let Some(outcome) = handle_object_slot(
        services,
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
