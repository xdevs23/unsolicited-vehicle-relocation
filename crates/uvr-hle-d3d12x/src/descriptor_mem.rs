// SPDX-License-Identifier: MIT

#[path = "descriptor_mem_decode.rs"]
#[forbid(unsafe_code)]
mod decode;

use std::collections::HashMap;

use uvr_gfx_core::{PixelFormat, SamplerDesc};
use uvr_gfx10_desc::encode_gfx10_sampler_descriptor;
use uvr_guest_mem::{read_bytes, write_bytes, write_unaligned};

use self::decode::TaggedGuestDescriptor;
#[cfg(test)]
pub(crate) use self::decode::encode_tagged_descriptor_bytes;
pub(crate) use self::decode::{
    DescriptorSlotState, ResolvedVaTarget, SamplerSlotState, decode_raw_descriptor_bytes_with_va,
    decode_raw_sampler_bytes,
};
use crate::abi::{
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
};
use crate::error::D3D12XError;
use crate::pso_enums::decode_dxgi_format;
use crate::state::{CbvSrvUavDescriptor, DescriptorHeapState, ResourceState};
use crate::va_map::GpuVaMap;

/// # Safety
///
/// `cpu_handle` must point to at least 32 writable bytes of live guest descriptor storage.
pub(crate) unsafe fn write_guest_descriptor(
    cpu_handle: u64,
    desc: Option<CbvSrvUavDescriptor>,
) -> Result<(), D3D12XError> {
    let tagged = TaggedGuestDescriptor::encode(desc).ok_or(D3D12XError::InvalidArgument)?;
    // SAFETY: Caller guarantees `cpu_handle` addresses 32 writable bytes of live guest descriptor memory.
    if let Err(err) = unsafe { write_unaligned(cpu_handle, tagged) } {
        eprintln!("uvr-hle-d3d12x: write guest descriptor at 0x{cpu_handle:x} failed: {err}");
    }
    Ok(())
}

/// # Safety
///
/// `cpu_handle` must point to at least 16 writable bytes of live guest sampler descriptor storage.
pub(crate) unsafe fn write_guest_sampler_descriptor(cpu_handle: u64, desc: Option<SamplerDesc>) {
    let bytes = desc.map_or([0u8; 16], |sampler| {
        let mut raw = [0u8; 16];
        for (idx, word) in encode_gfx10_sampler_descriptor(sampler)
            .into_iter()
            .enumerate()
        {
            raw[idx * 4..idx * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        raw
    });
    // SAFETY: Caller guarantees `cpu_handle` addresses 16 writable bytes of live guest sampler descriptor memory.
    if let Err(err) = unsafe { write_bytes(cpu_handle, &bytes) } {
        eprintln!(
            "uvr-hle-d3d12x: write guest sampler descriptor at 0x{cpu_handle:x} failed: {err}"
        );
    }
}

/// # Safety
///
/// `cpu_handle` must point to at least `N` readable bytes of live guest descriptor storage.
unsafe fn read_raw_slot_bytes<const N: usize>(cpu_handle: u64) -> Option<[u8; N]> {
    // SAFETY: Caller guarantees `cpu_handle` addresses `N` readable bytes of live guest memory.
    unsafe { read_bytes::<N>(cpu_handle) }.ok()
}

/// # Safety
///
/// `cpu_handle` must point to at least `N` writable bytes of live guest descriptor storage.
unsafe fn write_raw_slot_bytes<const N: usize>(cpu_handle: u64, bytes: [u8; N], kind: &str) {
    // SAFETY: Caller guarantees `cpu_handle` addresses `N` writable bytes of live guest memory.
    if let Err(err) = unsafe { write_bytes(cpu_handle, &bytes) } {
        eprintln!("uvr-hle-d3d12x: write raw {kind} bytes at 0x{cpu_handle:x} failed: {err}");
    }
}

/// # Safety
///
/// `cpu_handle` must point to at least 32 readable bytes of live guest descriptor storage.
pub(crate) unsafe fn read_raw_descriptor_bytes(cpu_handle: u64) -> Option<[u8; 32]> {
    // SAFETY: Caller guarantees 32 readable bytes at `cpu_handle`.
    unsafe { read_raw_slot_bytes::<32>(cpu_handle) }
}

/// # Safety
///
/// `cpu_handle` must point to at least 32 writable bytes of live guest descriptor storage.
pub(crate) unsafe fn write_raw_descriptor_bytes(cpu_handle: u64, bytes: [u8; 32]) {
    // SAFETY: Caller guarantees 32 writable bytes at `cpu_handle`.
    unsafe { write_raw_slot_bytes(cpu_handle, bytes, "descriptor") }
}

/// # Safety
///
/// `cpu_handle` must point to at least 16 readable bytes of live guest sampler descriptor storage.
pub(crate) unsafe fn read_raw_sampler_bytes(cpu_handle: u64) -> Option<[u8; 16]> {
    // SAFETY: Caller guarantees 16 readable bytes at `cpu_handle`.
    unsafe { read_raw_slot_bytes::<16>(cpu_handle) }
}

/// # Safety
///
/// `cpu_handle` must point to at least 16 writable bytes of live guest sampler descriptor storage.
pub(crate) unsafe fn write_raw_sampler_bytes(cpu_handle: u64, bytes: [u8; 16]) {
    // SAFETY: Caller guarantees 16 writable bytes at `cpu_handle`.
    unsafe { write_raw_slot_bytes(cpu_handle, bytes, "sampler") }
}

pub(crate) fn resolve_va_target(
    va_map: &GpuVaMap,
    resources: &HashMap<u64, ResourceState>,
    va: u64,
) -> Option<ResolvedVaTarget> {
    let (entry, offset) = va_map.resolve(va)?;
    let (byte_size, is_image, is_uav, resource_format) = resources
        .get(&entry.resource_handle)
        .map_or((entry.size, false, false, PixelFormat::Unknown), |res| {
            let image = res.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER;
            let uav_only = (res.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0
                && (res.desc.flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != 0;
            (
                res.byte_size,
                image,
                uav_only,
                decode_dxgi_format(res.desc.format),
            )
        });
    Some(ResolvedVaTarget {
        resource_handle: entry.resource_handle,
        offset,
        byte_size,
        is_image,
        is_uav,
        resource_format,
    })
}

fn read_heap_slot_raw<const N: usize>(
    heap: &DescriptorHeapState,
    cpu_handle: u64,
    live_guest_mem: bool,
) -> Option<[u8; N]> {
    if !live_guest_mem || heap.host_alloc.is_none() || cpu_handle < heap.cpu_start {
        return None;
    }
    let byte_len = u64::try_from(N).ok()?;
    let end = cpu_handle.checked_add(byte_len)?;
    if end > heap.cpu_end {
        return None;
    }
    // SAFETY: `live_guest_mem` and `heap.host_alloc.is_some()` establish that `[heap.cpu_start, heap.cpu_end)` is a live guest-allocated descriptor heap, and the bounds check above guarantees `[cpu_handle, cpu_handle + N)` lies within that allocation.
    unsafe { read_bytes::<N>(cpu_handle) }.ok()
}

pub(crate) fn read_heap_page(
    heap: &DescriptorHeapState,
    cpu_handle: u64,
    live_guest_mem: bool,
) -> Option<[u8; 4096]> {
    read_heap_slot_raw::<4096>(heap, cpu_handle, live_guest_mem)
}

pub(crate) fn read_heap_slot_raw_bytes(
    heap: &DescriptorHeapState,
    cpu_handle: u64,
    live_guest_mem: bool,
) -> Option<[u8; 32]> {
    read_heap_slot_raw::<32>(heap, cpu_handle, live_guest_mem)
}

pub(crate) fn read_heap_slot_descriptor(
    heap: &DescriptorHeapState,
    dev_va_map: &GpuVaMap,
    resources: &HashMap<u64, ResourceState>,
    cpu_handle: u64,
    live_guest_mem: bool,
) -> Option<DescriptorSlotState> {
    let bytes = read_heap_slot_raw::<32>(heap, cpu_handle, live_guest_mem)?;
    decode_raw_descriptor_bytes_with_va(bytes, |va| resolve_va_target(dev_va_map, resources, va))
}

pub(crate) fn read_heap_slot_sampler(
    heap: &DescriptorHeapState,
    cpu_handle: u64,
    live_guest_mem: bool,
) -> Option<SamplerSlotState> {
    let bytes = read_heap_slot_raw::<16>(heap, cpu_handle, live_guest_mem)?;
    decode_raw_sampler_bytes(bytes)
}
