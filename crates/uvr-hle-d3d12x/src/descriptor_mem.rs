// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::mem::size_of;

use uvr_gfx_core::{ComponentSwizzle, ImageViewSpec, PixelFormat, SamplerDesc};
use uvr_gfx10_desc::{decode_gfx10_sampler_descriptor, encode_gfx10_sampler_descriptor};
use uvr_guest_mem::{read_bytes, write_bytes, write_unaligned};

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
};
use crate::srv_decode::{
    decode_gfx10_image_swizzle, pack_image_view_fields, unpack_image_view_fields,
};
use crate::state::{CbvSrvUavDescriptor, DescriptorHeapState, ResourceState};
use crate::va_map::GpuVaMap;

const TAGGED_DESCRIPTOR_MAGIC: u32 = 0x5556_5244;
const TAGGED_KIND_MASK: u32 = 0xFF;
const TAGGED_STRIDE_SHIFT: u32 = 8;
const KIND_BUFFER: u32 = 1;
const KIND_RAW_UMA_BUFFER: u32 = 2;
const KIND_IMAGE_SRV: u32 = 3;
const KIND_IMAGE_UAV: u32 = 4;
const KIND_NULL: u32 = 5;
const KIND_BUFFER_UAV: u32 = 6;
const KIND_IMAGE_SRV_VIEW: u32 = 7;
const KIND_IMAGE_UAV_VIEW: u32 = 8;
const MIN_GFX10_BUFFER_VA: u64 = 0x1_0000;
const GFX10_VA_HI_MASK: u32 = 0xFFFF;
const GFX10_BUF_VA_NONCANONICAL_BIT: u32 = 0x8000;
const GFX10_STRIDE_SHIFT: u32 = 16;
const GFX10_STRIDE_MASK: u32 = 0x3FFF;
const GFX10_RSRC_TYPE_SHIFT: u32 = 28;
const GFX10_BUF_FORMAT_SHIFT: u32 = 12;
const GFX10_BUF_FORMAT_MASK: u32 = 0x7F;
const GFX10_BUF_OOB_SELECT_SHIFT: u32 = 28;
const GFX10_BUF_TYPE_SHIFT: u32 = 30;
const GFX10_BUF_RESERVED_MASK: u32 = (1 << 27) | (0x3 << 19);
const GFX10_IMG_VA_HI_MASK: u32 = 0xFF;
const GFX10_IMG_BASE_LEVEL_SHIFT: u32 = 12;
const GFX10_IMG_LAST_LEVEL_SHIFT: u32 = 16;
const GFX10_IMG_ARRAY_MASK: u32 = 0x1FFF;
const GFX10_IMG_BASE_ARRAY_SHIFT: u32 = 13;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedVaTarget {
    pub resource_handle: u64,
    pub offset: u64,
    pub byte_size: u64,
    pub is_image: bool,
    pub is_uav: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DescriptorSlotState {
    Valid(CbvSrvUavDescriptor),
    Null,
    Zeroed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SamplerSlotState {
    Valid(SamplerDesc),
    Zeroed,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TaggedGuestDescriptor {
    magic: u32,
    kind: u32,
    field0: u64,
    field1: u64,
    field2: u64,
}

const _: () = assert!(size_of::<TaggedGuestDescriptor>() == 32);

impl TaggedGuestDescriptor {
    const fn new(kind: u32, field0: u64, field1: u64, field2: u64) -> Self {
        Self {
            magic: TAGGED_DESCRIPTOR_MAGIC,
            kind,
            field0,
            field1,
            field2,
        }
    }

    const fn encode(desc: Option<CbvSrvUavDescriptor>) -> Self {
        match desc {
            Some(CbvSrvUavDescriptor::Buffer {
                resource_handle,
                offset,
                size,
                is_uav,
                stride,
            }) => {
                let kind = (stride << TAGGED_STRIDE_SHIFT)
                    | if is_uav { KIND_BUFFER_UAV } else { KIND_BUFFER };
                Self::new(kind, resource_handle, offset, size)
            }
            Some(CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va,
                size,
                stride,
            }) => {
                let kind = (stride << TAGGED_STRIDE_SHIFT) | KIND_RAW_UMA_BUFFER;
                Self::new(kind, gpu_va, size, 0)
            }
            Some(CbvSrvUavDescriptor::Image {
                resource_handle,
                is_uav,
                view,
            }) => match view {
                None => {
                    let kind = if is_uav {
                        KIND_IMAGE_UAV
                    } else {
                        KIND_IMAGE_SRV
                    };
                    Self::new(kind, resource_handle, 0, 0)
                }
                Some(spec) => {
                    let kind = if is_uav {
                        KIND_IMAGE_UAV_VIEW
                    } else {
                        KIND_IMAGE_SRV_VIEW
                    };
                    let (field1, field2) = pack_image_view_fields(spec);
                    Self::new(kind, resource_handle, field1, field2)
                }
            },
            None => Self::new(KIND_NULL, 0, 0, 0),
        }
    }

    fn from_bytes(bytes: [u8; 32]) -> Option<Self> {
        Some(Self {
            magic: u32::from_ne_bytes(bytes[0..4].try_into().ok()?),
            kind: u32::from_ne_bytes(bytes[4..8].try_into().ok()?),
            field0: u64::from_ne_bytes(bytes[8..16].try_into().ok()?),
            field1: u64::from_ne_bytes(bytes[16..24].try_into().ok()?),
            field2: u64::from_ne_bytes(bytes[24..32].try_into().ok()?),
        })
    }

    const fn decode(self) -> Option<DescriptorSlotState> {
        if self.magic != TAGGED_DESCRIPTOR_MAGIC {
            return None;
        }
        let base_kind = self.kind & TAGGED_KIND_MASK;
        let stride = self.kind >> TAGGED_STRIDE_SHIFT;
        match base_kind {
            KIND_BUFFER | KIND_BUFFER_UAV => {
                Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
                    resource_handle: self.field0,
                    offset: self.field1,
                    size: self.field2,
                    is_uav: base_kind == KIND_BUFFER_UAV,
                    stride,
                }))
            }
            KIND_RAW_UMA_BUFFER => Some(DescriptorSlotState::Valid(
                CbvSrvUavDescriptor::RawUmaBuffer {
                    gpu_va: self.field0,
                    size: self.field1,
                    stride,
                },
            )),
            KIND_IMAGE_SRV | KIND_IMAGE_UAV if stride == 0 => {
                Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
                    resource_handle: self.field0,
                    is_uav: base_kind == KIND_IMAGE_UAV,
                    view: None,
                }))
            }
            KIND_IMAGE_SRV_VIEW | KIND_IMAGE_UAV_VIEW if stride == 0 => {
                Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
                    resource_handle: self.field0,
                    is_uav: base_kind == KIND_IMAGE_UAV_VIEW,
                    view: Some(unpack_image_view_fields(self.field1, self.field2)),
                }))
            }
            KIND_NULL if stride == 0 => Some(DescriptorSlotState::Null),
            _ => None,
        }
    }
}

fn has_valid_gfx10_dst_sels(w3: u32) -> bool {
    [0u32, 3, 6, 9]
        .into_iter()
        .all(|shift| !matches!((w3 >> shift) & 0x7, 2 | 3))
}

fn decode_gfx10_buffer_descriptor(
    bytes: [u8; 32],
    resolve_va: impl FnOnce(u64) -> Option<ResolvedVaTarget>,
) -> Option<DescriptorSlotState> {
    let w0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let w1 = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let w2 = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let w3 = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if w3 == 0
        || (w1 & GFX10_BUF_VA_NONCANONICAL_BIT) != 0
        || (w3 >> GFX10_BUF_TYPE_SHIFT) != 0
        || (w3 & GFX10_BUF_RESERVED_MASK) != 0
        || ((w3 >> GFX10_BUF_FORMAT_SHIFT) & GFX10_BUF_FORMAT_MASK) == 0
        || !has_valid_gfx10_dst_sels(w3)
    {
        return None;
    }
    let gpu_va = (u64::from(w1 & GFX10_VA_HI_MASK) << 32) | u64::from(w0);
    if gpu_va < MIN_GFX10_BUFFER_VA {
        return None;
    }
    let stride = (w1 >> GFX10_STRIDE_SHIFT) & GFX10_STRIDE_MASK;
    let oob_select = (w3 >> GFX10_BUF_OOB_SELECT_SHIFT) & 0x3;
    if oob_select == 2 {
        let target = resolve_va(gpu_va)?;
        if target.is_image {
            return None;
        }
        let size = target.byte_size.saturating_sub(target.offset);
        if size == 0 {
            return None;
        }
        return Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
            resource_handle: target.resource_handle,
            offset: target.offset,
            size,
            is_uav: false,
            stride,
        }));
    }
    if w2 == 0 {
        return None;
    }
    let byte_size = match oob_select {
        0 | 1 => {
            if stride == 0 {
                u64::from(w2)
            } else {
                u64::from(w2).checked_mul(u64::from(stride))?
            }
        }
        3 => u64::from(w2),
        _ => return None,
    };
    if byte_size == 0 {
        return None;
    }
    let desc = match resolve_va(gpu_va) {
        Some(target) => CbvSrvUavDescriptor::Buffer {
            resource_handle: target.resource_handle,
            offset: target.offset,
            size: byte_size,
            is_uav: false,
            stride,
        },
        None => CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va,
            size: byte_size,
            stride,
        },
    };
    Some(DescriptorSlotState::Valid(desc))
}

fn decode_gfx10_image_descriptor(
    bytes: [u8; 32],
    resolve_va: impl FnOnce(u64) -> Option<ResolvedVaTarget>,
) -> Option<DescriptorSlotState> {
    let w0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let w1 = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let w3 = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let w4 = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let w5 = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let rsrc_type = (w3 >> GFX10_RSRC_TYPE_SHIFT) & 0xF;
    if !(8..=15).contains(&rsrc_type) {
        return None;
    }
    let gpu_va = ((u64::from(w1 & GFX10_IMG_VA_HI_MASK) << 32) | u64::from(w0)) << 8;
    if gpu_va < MIN_GFX10_BUFFER_VA {
        return None;
    }
    let target = resolve_va(gpu_va)?;
    if !target.is_image {
        return None;
    }
    let swizzle = decode_gfx10_image_swizzle(w3);
    let base_mip = (w3 >> GFX10_IMG_BASE_LEVEL_SHIFT) & 0xF;
    let last_mip = (w3 >> GFX10_IMG_LAST_LEVEL_SHIFT) & 0xF;
    let max_mip = w5 & 0xF;
    let mip_count = if base_mip > 0 || last_mip > 0 {
        last_mip.checked_sub(base_mip).map_or(0, |d| d + 1)
    } else {
        u32::from(max_mip > 0)
    };
    let (base_layer, layer_count) = if matches!(rsrc_type, 11 | 12 | 13 | 15) {
        let base_array = (w4 >> GFX10_IMG_BASE_ARRAY_SHIFT) & GFX10_IMG_ARRAY_MASK;
        let last_array = w4 & GFX10_IMG_ARRAY_MASK;
        let count = if base_array > 0 || last_array > 0 {
            last_array.checked_sub(base_array).map_or(0, |d| d + 1)
        } else {
            0
        };
        (base_array, count)
    } else {
        (0, 0)
    };
    let has_custom_view = swizzle != [ComponentSwizzle::Identity; 4]
        || base_mip != 0
        || mip_count != 0
        || base_layer != 0
        || layer_count != 0;
    let view = has_custom_view.then_some(ImageViewSpec {
        format: PixelFormat::Unknown,
        swizzle,
        base_mip,
        mip_count,
        base_layer,
        layer_count,
    });
    Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
        resource_handle: target.resource_handle,
        is_uav: target.is_uav,
        view,
    }))
}

pub(crate) fn decode_raw_descriptor_bytes_with_va(
    bytes: [u8; 32],
    resolve_va: impl FnOnce(u64) -> Option<ResolvedVaTarget>,
) -> Option<DescriptorSlotState> {
    if let Some(state) = TaggedGuestDescriptor::from_bytes(bytes)?.decode() {
        return Some(state);
    }
    if bytes == [0u8; 32] {
        return Some(DescriptorSlotState::Zeroed);
    }
    let w3 = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    match (w3 >> GFX10_RSRC_TYPE_SHIFT) & 0xF {
        0..=3 => decode_gfx10_buffer_descriptor(bytes, resolve_va),
        8..=15 => decode_gfx10_image_descriptor(bytes, resolve_va),
        _ => None,
    }
}

pub(crate) fn decode_raw_sampler_bytes(bytes: [u8; 16]) -> Option<SamplerSlotState> {
    if bytes == [0u8; 16] {
        return Some(SamplerSlotState::Zeroed);
    }
    let words = [
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
    ];
    decode_gfx10_sampler_descriptor(words).map(SamplerSlotState::Valid)
}

/// # Safety
///
/// `cpu_handle` must point to at least 32 writable bytes of live guest descriptor storage.
pub(crate) unsafe fn write_guest_descriptor(cpu_handle: u64, desc: Option<CbvSrvUavDescriptor>) {
    let tagged = TaggedGuestDescriptor::encode(desc);
    // SAFETY: Caller guarantees `cpu_handle` addresses 32 writable bytes of live guest descriptor memory.
    if let Err(err) = unsafe { write_unaligned(cpu_handle, tagged) } {
        eprintln!("uvr-hle-d3d12x: write guest descriptor at 0x{cpu_handle:x} failed: {err}");
    }
}

/// # Safety
///
/// `cpu_handle` must point to at least 16 writable bytes of live guest sampler descriptor storage.
pub(crate) unsafe fn write_guest_sampler_descriptor(cpu_handle: u64, desc: Option<SamplerDesc>) {
    let bytes = desc.map_or([0u8; 16], |sampler| {
        let [w0, w1, w2, w3] = encode_gfx10_sampler_descriptor(sampler);
        let mut raw = [0u8; 16];
        raw[0..4].copy_from_slice(&w0.to_le_bytes());
        raw[4..8].copy_from_slice(&w1.to_le_bytes());
        raw[8..12].copy_from_slice(&w2.to_le_bytes());
        raw[12..16].copy_from_slice(&w3.to_le_bytes());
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
/// `cpu_handle` must point to at least 32 readable bytes of live guest descriptor storage.
pub(crate) unsafe fn read_raw_descriptor_bytes(cpu_handle: u64) -> Option<[u8; 32]> {
    // SAFETY: Caller guarantees `cpu_handle` addresses 32 readable bytes of live guest descriptor memory.
    unsafe { read_bytes::<32>(cpu_handle) }.ok()
}

/// # Safety
///
/// `cpu_handle` must point to at least 32 writable bytes of live guest descriptor storage.
pub(crate) unsafe fn write_raw_descriptor_bytes(cpu_handle: u64, bytes: [u8; 32]) {
    // SAFETY: Caller guarantees `cpu_handle` addresses 32 writable bytes of live guest descriptor memory.
    if let Err(err) = unsafe { write_bytes(cpu_handle, &bytes) } {
        eprintln!("uvr-hle-d3d12x: write raw descriptor bytes at 0x{cpu_handle:x} failed: {err}");
    }
}

/// # Safety
///
/// `cpu_handle` must point to at least 16 readable bytes of live guest sampler descriptor storage.
pub(crate) unsafe fn read_raw_sampler_bytes(cpu_handle: u64) -> Option<[u8; 16]> {
    // SAFETY: Caller guarantees `cpu_handle` addresses 16 readable bytes of live guest sampler descriptor memory.
    unsafe { read_bytes::<16>(cpu_handle) }.ok()
}

/// # Safety
///
/// `cpu_handle` must point to at least 16 writable bytes of live guest sampler descriptor storage.
pub(crate) unsafe fn write_raw_sampler_bytes(cpu_handle: u64, bytes: [u8; 16]) {
    // SAFETY: Caller guarantees `cpu_handle` addresses 16 writable bytes of live guest sampler descriptor memory.
    if let Err(err) = unsafe { write_bytes(cpu_handle, &bytes) } {
        eprintln!("uvr-hle-d3d12x: write raw sampler bytes at 0x{cpu_handle:x} failed: {err}");
    }
}

pub(crate) fn resolve_va_target(
    va_map: &GpuVaMap,
    resources: &HashMap<u64, ResourceState>,
    va: u64,
) -> Option<ResolvedVaTarget> {
    let (entry, offset) = va_map.resolve(va)?;
    let (byte_size, is_image, is_uav) =
        resources
            .get(&entry.resource_handle)
            .map_or((entry.size, false, false), |res| {
                let image = res.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER;
                let uav_only = (res.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0
                    && (res.desc.flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != 0;
                (res.byte_size, image, uav_only)
            });
    Some(ResolvedVaTarget {
        resource_handle: entry.resource_handle,
        offset,
        byte_size,
        is_image,
        is_uav,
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
