// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_gfx_core::SamplerDesc;
use uvr_guest_mem::{arg_u32_at, read_u32, read_u64};
use uvr_runtime_core::ComCallOutcome;

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, descriptor_increment_size,
};
use crate::descriptor_mem::{
    DescriptorSlotState, DescriptorVaResolver, SamplerSlotState,
    decode_raw_descriptor_bytes_with_va, decode_raw_sampler_bytes, read_raw_descriptor_bytes,
    read_raw_sampler_bytes, write_raw_descriptor_bytes, write_raw_sampler_bytes,
};
use crate::device_descriptors::set_tracked_view;
use crate::error::{D3D12XError, HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::object_com::{com_err, com_ok};
use crate::state::{DeviceState, ObjectTables, ResourceState};

fn copy_view_map<V: Copy>(
    map: &mut HashMap<u64, V>,
    src_handles: &[u64],
    dst_handles: &[u64],
) -> Result<(), D3D12XError> {
    let mut snapshot = Vec::new();
    for (&src_h, &dst_h) in src_handles.iter().zip(dst_handles.iter()) {
        snapshot
            .try_reserve(1)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        snapshot.push((dst_h, map.get(&src_h).copied()));
    }
    for (dst_h, maybe_view) in snapshot {
        set_tracked_view(map, dst_h, maybe_view);
    }
    Ok(())
}

fn copy_cbv_srv_uav_descriptors(
    dev: &mut DeviceState,
    resources: &HashMap<u64, ResourceState>,
    src_handles: &[u64],
    dst_handles: &[u64],
    live_guest_mem: bool,
) -> Result<(), D3D12XError> {
    if !live_guest_mem {
        let mut snapshot = Vec::new();
        for (&src_h, &dst_h) in src_handles.iter().zip(dst_handles.iter()) {
            snapshot
                .try_reserve(1)
                .map_err(|_| D3D12XError::OutOfMemory)?;
            let view = dev.cbv_srv_uav_views.get(&src_h).copied();
            let explicit_null =
                view.is_none() && dev.explicit_null_cbv_srv_uav_views.contains(&src_h);
            snapshot.push((dst_h, view, explicit_null));
        }
        for (dst_h, view, explicit_null) in snapshot {
            dev.set_cbv_srv_uav_view(dst_h, view, explicit_null);
        }
        return Ok(());
    }
    let va_resolver = DescriptorVaResolver {
        va_map: &dev.va_map,
        resources,
        companions: &dev.storage_companions,
    };
    let mut snapshot = Vec::new();
    for (&src_h, &dst_h) in src_handles.iter().zip(dst_handles.iter()) {
        snapshot
            .try_reserve(1)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        let raw_bytes = if src_h != 0 {
            // SAFETY: When `live_guest_mem` is true, each non-null source handle from `CopyDescriptors*` addresses 32 readable bytes of guest descriptor storage.
            unsafe { read_raw_descriptor_bytes(src_h) }
        } else {
            None
        };
        let decoded = raw_bytes.and_then(|bytes| {
            decode_raw_descriptor_bytes_with_va(bytes, |query| va_resolver.resolve(query))
        });
        let (view, explicit_null) = match decoded {
            Some(DescriptorSlotState::Valid(desc)) => (Some(desc), false),
            Some(DescriptorSlotState::Null) => (None, true),
            Some(DescriptorSlotState::Zeroed) => (None, false),
            None => {
                let fallback = dev.cbv_srv_uav_views.get(&src_h).copied();
                let is_null =
                    fallback.is_none() && dev.explicit_null_cbv_srv_uav_views.contains(&src_h);
                (fallback, is_null)
            }
        };
        snapshot.push((dst_h, raw_bytes, view, explicit_null));
    }
    for (dst_h, raw_bytes, view, explicit_null) in snapshot {
        if let Some(bytes) = raw_bytes
            && dst_h != 0
        {
            // SAFETY: When `live_guest_mem` is true, each non-null destination handle from `CopyDescriptors*` addresses 32 writable bytes of guest descriptor storage.
            unsafe { write_raw_descriptor_bytes(dst_h, bytes) };
        }
        dev.set_cbv_srv_uav_view(dst_h, view, explicit_null);
    }
    Ok(())
}

fn copy_sampler_descriptors(
    map: &mut HashMap<u64, SamplerDesc>,
    src_handles: &[u64],
    dst_handles: &[u64],
    live_guest_mem: bool,
) -> Result<(), D3D12XError> {
    if !live_guest_mem {
        return copy_view_map(map, src_handles, dst_handles);
    }
    let mut snapshot = Vec::new();
    for (&src_h, &dst_h) in src_handles.iter().zip(dst_handles.iter()) {
        snapshot
            .try_reserve(1)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        let raw_bytes = if src_h != 0 {
            // SAFETY: When `live_guest_mem` is true, each non-null source handle from `CopyDescriptors*` addresses 16 readable bytes of guest sampler descriptor storage.
            unsafe { read_raw_sampler_bytes(src_h) }
        } else {
            None
        };
        let view = match raw_bytes.and_then(decode_raw_sampler_bytes) {
            Some(SamplerSlotState::Valid(desc)) => Some(desc),
            Some(SamplerSlotState::Zeroed) => None,
            None => map.get(&src_h).copied(),
        };
        snapshot.push((dst_h, raw_bytes, view));
    }
    for (dst_h, raw_bytes, view) in snapshot {
        if let Some(bytes) = raw_bytes
            && dst_h != 0
        {
            // SAFETY: When `live_guest_mem` is true, each non-null destination handle from `CopyDescriptors*` addresses 16 writable bytes of guest sampler descriptor storage.
            unsafe { write_raw_sampler_bytes(dst_h, bytes) };
        }
        set_tracked_view(map, dst_h, view);
    }
    Ok(())
}

const fn is_tracked_descriptor_heap(heap_type: u32) -> bool {
    matches!(
        heap_type,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
            | D3D12_DESCRIPTOR_HEAP_TYPE_RTV
            | D3D12_DESCRIPTOR_HEAP_TYPE_DSV
    )
}

/// # Safety
///
/// `starts_ptr` must point to `range_count` readable `D3D12_CPU_DESCRIPTOR_HANDLE` (`u64`) entries, and when `sizes_ptr != 0` it must point to `range_count` readable `u32` entries.
unsafe fn read_descriptor_ranges(
    range_count: u32,
    starts_ptr: u64,
    sizes_ptr: u64,
) -> Result<Vec<(u64, u32)>, D3D12XError> {
    if range_count > 0 && starts_ptr == 0 {
        return Err(D3D12XError::InvalidArgument);
    }
    let mut ranges = Vec::new();
    for idx in 0..range_count {
        let start_addr = u64::from(idx)
            .checked_mul(8)
            .and_then(|off| starts_ptr.checked_add(off))
            .ok_or(D3D12XError::InvalidArgument)?;
        // SAFETY: Caller guarantees `starts_ptr` holds `range_count` readable `u64` handles.
        let start = unsafe { read_u64(start_addr) }.map_err(|_| D3D12XError::InvalidArgument)?;
        let count = if sizes_ptr == 0 {
            1
        } else {
            let size_addr = u64::from(idx)
                .checked_mul(4)
                .and_then(|off| sizes_ptr.checked_add(off))
                .ok_or(D3D12XError::InvalidArgument)?;
            // SAFETY: Caller guarantees non-null `sizes_ptr` holds `range_count` readable `u32` range sizes.
            unsafe { read_u32(size_addr) }.map_err(|_| D3D12XError::InvalidArgument)?
        };
        ranges
            .try_reserve(1)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        ranges.push((start, count));
    }
    Ok(ranges)
}

fn expand_descriptor_ranges(ranges: &[(u64, u32)], inc: u64) -> Result<Vec<u64>, D3D12XError> {
    let mut handles = Vec::new();
    for &(start, count) in ranges {
        for idx in 0..count {
            let handle = u64::from(idx)
                .checked_mul(inc)
                .and_then(|off| start.checked_add(off))
                .ok_or(D3D12XError::InvalidArgument)?;
            handles
                .try_reserve(1)
                .map_err(|_| D3D12XError::OutOfMemory)?;
            handles.push(handle);
        }
    }
    Ok(handles)
}

fn copy_descriptor_formats(
    tables: &mut ObjectTables,
    device_handle: u64,
    heap_type: u32,
    dst_ranges: &[(u64, u32)],
    src_ranges: &[(u64, u32)],
    live_guest_mem: bool,
) -> ComCallOutcome {
    if !is_tracked_descriptor_heap(heap_type) {
        return com_ok(HRESULT_S_OK);
    }
    let inc = u64::from(descriptor_increment_size(heap_type));
    let dst_handles = match expand_descriptor_ranges(dst_ranges, inc) {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    let src_handles = match expand_descriptor_ranges(src_ranges, inc) {
        Ok(h) => h,
        Err(err) => return com_err(&err),
    };
    if dst_handles.len() != src_handles.len() {
        return com_ok(HRESULT_E_INVALIDARG);
    }
    if dst_handles.is_empty() {
        return com_ok(HRESULT_S_OK);
    }

    let ObjectTables {
        devices,
        resources,
        fast_views,
        ..
    } = tables;
    if let Some(dev) = devices.get_mut(&device_handle) {
        let res = match heap_type {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => copy_cbv_srv_uav_descriptors(
                dev,
                resources,
                &src_handles,
                &dst_handles,
                live_guest_mem,
            ),
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => copy_sampler_descriptors(
                &mut dev.sampler_views,
                &src_handles,
                &dst_handles,
                live_guest_mem,
            ),
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
                fast_views.copy_dsv_views(device_handle, &src_handles, &dst_handles)
            }
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV => {
                fast_views.copy_rtv_views(device_handle, &src_handles, &dst_handles)
            }
            _ => Ok(()),
        };
        if let Err(err) = res {
            return com_err(&err);
        }
    }
    com_ok(HRESULT_S_OK)
}

pub fn handle_copy_descriptors(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    live_guest_mem: bool,
) -> ComCallOutcome {
    let num_dst = arg_u32_at(args, 0).unwrap_or(0);
    let dst_starts_ptr = args.get(1).copied().unwrap_or(0);
    let dst_sizes_ptr = args.get(2).copied().unwrap_or(0);
    let num_src = arg_u32_at(args, 3).unwrap_or(0);
    let src_starts_ptr = args.get(4).copied().unwrap_or(0);
    let src_sizes_ptr = args.get(5).copied().unwrap_or(0);
    let heap_type = arg_u32_at(args, 6).unwrap_or(0);
    if !is_tracked_descriptor_heap(heap_type) {
        return com_ok(HRESULT_S_OK);
    }
    // SAFETY: Caller passed destination descriptor range start/size arrays per `ID3D12Device::CopyDescriptors`.
    let dst_ranges = match unsafe { read_descriptor_ranges(num_dst, dst_starts_ptr, dst_sizes_ptr) }
    {
        Ok(r) => r,
        Err(err) => return com_err(&err),
    };
    // SAFETY: Caller passed source descriptor range start/size arrays per `ID3D12Device::CopyDescriptors`.
    let src_ranges = match unsafe { read_descriptor_ranges(num_src, src_starts_ptr, src_sizes_ptr) }
    {
        Ok(r) => r,
        Err(err) => return com_err(&err),
    };
    copy_descriptor_formats(
        tables,
        device_handle,
        heap_type,
        &dst_ranges,
        &src_ranges,
        live_guest_mem,
    )
}

pub fn handle_copy_descriptors_simple(
    tables: &mut ObjectTables,
    device_handle: u64,
    args: &[u64],
    live_guest_mem: bool,
) -> ComCallOutcome {
    let count = arg_u32_at(args, 0).unwrap_or(0);
    let dst_start = args.get(1).copied().unwrap_or(0);
    let src_start = args.get(2).copied().unwrap_or(0);
    let heap_type = arg_u32_at(args, 3).unwrap_or(0);
    if count == 0 {
        return com_ok(HRESULT_S_OK);
    }
    copy_descriptor_formats(
        tables,
        device_handle,
        heap_type,
        &[(dst_start, count)],
        &[(src_start, count)],
        live_guest_mem,
    )
}
