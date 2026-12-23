// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_gfx_core::{
    BUFFER_ELEMENT_FORMAT_BITS, BUFFER_ELEMENT_STRIDE_BITS, BufferElement, ComponentSwizzle,
    ImageViewSpec, PixelFormat, SamplerDesc,
};
use uvr_gfx10_desc::{
    decode_gfx10_buffer_descriptor_format, decode_gfx10_image_format,
    decode_gfx10_sampler_descriptor,
};

use crate::srv_decode::{
    decode_gfx10_image_swizzle, pack_image_view_fields, unpack_image_view_fields,
};
use crate::state::CbvSrvUavDescriptor;

const TAGGED_DESCRIPTOR_MAGIC: u32 = 0x5556_5244;
const TAGGED_KIND_MASK: u32 = 0xF;
const TAGGED_ELEMENT_SHIFT: u32 = 4;
const KIND_BUFFER: u32 = 1;
const KIND_RAW_UMA_BUFFER: u32 = 2;
const KIND_IMAGE_SRV: u32 = 3;
const KIND_IMAGE_UAV: u32 = 4;
const KIND_NULL: u32 = 5;
const KIND_BUFFER_UAV: u32 = 6;
const KIND_IMAGE_SRV_VIEW: u32 = 7;
const KIND_IMAGE_UAV_VIEW: u32 = 8;
const KIND_RAW_UMA_BUFFER_UAV: u32 = 9;
const MIN_GFX10_BUFFER_VA: u64 = 0x1_0000;
const GFX10_VA_HI_MASK: u32 = 0xFFFF;
const GFX10_BUF_VA_NONCANONICAL_BIT: u32 = 0x8000;
const GFX10_STRIDE_SHIFT: u32 = 16;
const GFX10_STRIDE_MASK: u32 = 0x3FFF;
const GFX10_RSRC_TYPE_SHIFT: u32 = 28;
const GFX10_BUF_FORMAT_FIELD: u32 = 0x7F << 12;
const GFX10_BUF_OOB_SELECT_SHIFT: u32 = 28;
const GFX10_BUF_TYPE_SHIFT: u32 = 30;
const GFX10_BUF_RESERVED_MASK: u32 = (1 << 27) | (0x3 << 19);
const GFX10_IMG_VA_HI_MASK: u32 = 0xFF;
const GFX10_IMG_BASE_LEVEL_SHIFT: u32 = 12;
const GFX10_IMG_LAST_LEVEL_SHIFT: u32 = 16;
const GFX10_IMG_ARRAY_MASK: u32 = 0x1FFF;
const GFX10_IMG_BASE_ARRAY_SHIFT: u32 = 16;
const GFX10_IMG_MAX_MIP_SHIFT: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedVaTarget {
    pub resource_handle: u64,
    pub offset: u64,
    pub byte_size: u64,
    pub is_image: bool,
    pub is_uav: bool,
    pub resource_format: PixelFormat,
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
pub(super) struct TaggedGuestDescriptor {
    magic: u32,
    kind: u32,
    field0: u64,
    field1: u64,
    field2: u64,
}

const _: () = {
    assert!(size_of::<TaggedGuestDescriptor>() == 32);
    assert!(
        BUFFER_ELEMENT_STRIDE_BITS + BUFFER_ELEMENT_FORMAT_BITS + TAGGED_ELEMENT_SHIFT <= u32::BITS
    );
    assert!(KIND_RAW_UMA_BUFFER_UAV <= TAGGED_KIND_MASK);
};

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

    pub(super) const fn encode(desc: Option<CbvSrvUavDescriptor>) -> Self {
        match desc {
            Some(CbvSrvUavDescriptor::Buffer {
                resource_handle,
                offset,
                size,
                is_uav,
                element,
            }) => Self::new(
                (element.pack() << TAGGED_ELEMENT_SHIFT)
                    | if is_uav { KIND_BUFFER_UAV } else { KIND_BUFFER },
                resource_handle,
                offset,
                size,
            ),
            Some(CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va,
                size,
                is_uav,
                element,
            }) => Self::new(
                (element.pack() << TAGGED_ELEMENT_SHIFT)
                    | if is_uav {
                        KIND_RAW_UMA_BUFFER_UAV
                    } else {
                        KIND_RAW_UMA_BUFFER
                    },
                gpu_va,
                size,
                0,
            ),
            Some(CbvSrvUavDescriptor::Image {
                resource_handle,
                is_uav,
                view: None,
            }) => Self::new(
                if is_uav {
                    KIND_IMAGE_UAV
                } else {
                    KIND_IMAGE_SRV
                },
                resource_handle,
                0,
                0,
            ),
            Some(CbvSrvUavDescriptor::Image {
                resource_handle,
                is_uav,
                view: Some(spec),
            }) => {
                let kind = if is_uav {
                    KIND_IMAGE_UAV_VIEW
                } else {
                    KIND_IMAGE_SRV_VIEW
                };
                let (field1, field2) = pack_image_view_fields(spec);
                Self::new(kind, resource_handle, field1, field2)
            }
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

    fn decode(self) -> Option<DescriptorSlotState> {
        if self.magic != TAGGED_DESCRIPTOR_MAGIC {
            return None;
        }
        let base_kind = self.kind & TAGGED_KIND_MASK;
        let element = BufferElement::unpack(self.kind >> TAGGED_ELEMENT_SHIFT)?;
        let no_element = element == BufferElement::UNSPECIFIED;
        match base_kind {
            KIND_BUFFER | KIND_BUFFER_UAV => {
                Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Buffer {
                    resource_handle: self.field0,
                    offset: self.field1,
                    size: self.field2,
                    is_uav: base_kind == KIND_BUFFER_UAV,
                    element,
                }))
            }
            KIND_RAW_UMA_BUFFER | KIND_RAW_UMA_BUFFER_UAV => Some(DescriptorSlotState::Valid(
                CbvSrvUavDescriptor::RawUmaBuffer {
                    gpu_va: self.field0,
                    size: self.field1,
                    is_uav: base_kind == KIND_RAW_UMA_BUFFER_UAV,
                    element,
                },
            )),
            KIND_IMAGE_SRV | KIND_IMAGE_UAV if no_element => {
                Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
                    resource_handle: self.field0,
                    is_uav: base_kind == KIND_IMAGE_UAV,
                    view: None,
                }))
            }
            KIND_IMAGE_SRV_VIEW | KIND_IMAGE_UAV_VIEW if no_element => {
                Some(DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
                    resource_handle: self.field0,
                    is_uav: base_kind == KIND_IMAGE_UAV_VIEW,
                    view: Some(unpack_image_view_fields(self.field1, self.field2)),
                }))
            }
            KIND_NULL if no_element => Some(DescriptorSlotState::Null),
            _ => None,
        }
    }
}

const fn le_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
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
    let [w0, w1, w2, w3] = [
        le_u32(&bytes, 0),
        le_u32(&bytes, 4),
        le_u32(&bytes, 8),
        le_u32(&bytes, 12),
    ];
    if w3 == 0
        || (w1 & GFX10_BUF_VA_NONCANONICAL_BIT) != 0
        || (w3 >> GFX10_BUF_TYPE_SHIFT) != 0
        || (w3 & GFX10_BUF_RESERVED_MASK) != 0
        || (w3 & GFX10_BUF_FORMAT_FIELD) == 0
        || !has_valid_gfx10_dst_sels(w3)
    {
        return None;
    }
    let gpu_va = (u64::from(w1 & GFX10_VA_HI_MASK) << 32) | u64::from(w0);
    if gpu_va < MIN_GFX10_BUFFER_VA {
        return None;
    }
    let stride = (w1 >> GFX10_STRIDE_SHIFT) & GFX10_STRIDE_MASK;
    let format = decode_gfx10_buffer_descriptor_format(w3)?;
    let element = BufferElement::new(stride, format)?;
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
            element,
        }));
    }
    if w2 == 0 {
        return None;
    }
    let byte_size = match oob_select {
        0 | 1 if stride > 0 => u64::from(w2).checked_mul(u64::from(stride))?,
        0 | 1 | 3 => u64::from(w2),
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
            element,
        },
        None => CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va,
            size: byte_size,
            is_uav: false,
            element,
        },
    };
    Some(DescriptorSlotState::Valid(desc))
}

fn inclusive_level_count(base: u32, last: u32, fallback: u32) -> u32 {
    if base > 0 || last > 0 {
        last.checked_sub(base).map_or(0, |d| d + 1)
    } else {
        fallback
    }
}

const fn swap_rb_component(swizzle: ComponentSwizzle, channel: usize) -> ComponentSwizzle {
    let resolved = match swizzle {
        ComponentSwizzle::Identity => match channel {
            0 => ComponentSwizzle::R,
            1 => ComponentSwizzle::G,
            2 => ComponentSwizzle::B,
            _ => ComponentSwizzle::A,
        },
        other => other,
    };
    match resolved {
        ComponentSwizzle::R => ComponentSwizzle::B,
        ComponentSwizzle::B => ComponentSwizzle::R,
        other => other,
    }
}

const fn undo_rb_swizzle(swizzle: [ComponentSwizzle; 4]) -> [ComponentSwizzle; 4] {
    let swapped = [
        swap_rb_component(swizzle[0], 0),
        swap_rb_component(swizzle[1], 1),
        swap_rb_component(swizzle[2], 2),
        swap_rb_component(swizzle[3], 3),
    ];
    match swapped {
        [
            ComponentSwizzle::R,
            ComponentSwizzle::G,
            ComponentSwizzle::B,
            ComponentSwizzle::A,
        ] => [ComponentSwizzle::Identity; 4],
        other => other,
    }
}

fn resolve_tsharp_format_and_swizzle(
    w1: u32,
    w3: u32,
    resource_format: PixelFormat,
) -> (PixelFormat, [ComponentSwizzle; 4]) {
    let raw_format = decode_gfx10_image_format(w1);
    let raw_swizzle = decode_gfx10_image_swizzle(w3);
    let (resolved_format, swizzle) = match (raw_format, resource_format) {
        (PixelFormat::Rgba8Unorm, PixelFormat::Bgra8Unorm | PixelFormat::Bgra8UnormSrgb) => {
            (PixelFormat::Bgra8Unorm, undo_rb_swizzle(raw_swizzle))
        }
        (PixelFormat::Rgba8UnormSrgb, PixelFormat::Bgra8Unorm | PixelFormat::Bgra8UnormSrgb) => {
            (PixelFormat::Bgra8UnormSrgb, undo_rb_swizzle(raw_swizzle))
        }
        (PixelFormat::R8Unorm, PixelFormat::A8Unorm) => {
            let swizzle = match raw_swizzle {
                [
                    ComponentSwizzle::Zero,
                    ComponentSwizzle::Zero,
                    ComponentSwizzle::Zero,
                    ComponentSwizzle::R,
                ] => [ComponentSwizzle::Identity; 4],
                other => other,
            };
            (PixelFormat::A8Unorm, swizzle)
        }
        (PixelFormat::B5G6R5Unorm | PixelFormat::B5G5R5A1Unorm | PixelFormat::B4G4R4A4Unorm, _) => {
            (raw_format, undo_rb_swizzle(raw_swizzle))
        }
        _ => (raw_format, raw_swizzle),
    };
    let view_format =
        if resource_format != PixelFormat::Unknown && resolved_format == resource_format {
            PixelFormat::Unknown
        } else {
            resolved_format
        };
    (view_format, swizzle)
}

fn decode_gfx10_image_descriptor(
    bytes: [u8; 32],
    resolve_va: impl FnOnce(u64) -> Option<ResolvedVaTarget>,
) -> Option<DescriptorSlotState> {
    let (w0, w1, w3, w4, w5) = (
        le_u32(&bytes, 0),
        le_u32(&bytes, 4),
        le_u32(&bytes, 12),
        le_u32(&bytes, 16),
        le_u32(&bytes, 20),
    );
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
    let (format, swizzle) = resolve_tsharp_format_and_swizzle(w1, w3, target.resource_format);
    let (base_mip, mip_count) = if matches!(rsrc_type, 14 | 15) {
        (0, 0)
    } else {
        let base_mip = (w3 >> GFX10_IMG_BASE_LEVEL_SHIFT) & 0xF;
        let last_mip = (w3 >> GFX10_IMG_LAST_LEVEL_SHIFT) & 0xF;
        let mip_count = inclusive_level_count(
            base_mip,
            last_mip,
            u32::from(((w5 >> GFX10_IMG_MAX_MIP_SHIFT) & 0xF) > 0),
        );
        (base_mip, mip_count)
    };
    let (base_layer, layer_count) = if matches!(rsrc_type, 11 | 12 | 13 | 15) {
        let base_array = (w4 >> GFX10_IMG_BASE_ARRAY_SHIFT) & GFX10_IMG_ARRAY_MASK;
        (
            base_array,
            inclusive_level_count(base_array, w4 & GFX10_IMG_ARRAY_MASK, 0),
        )
    } else {
        (0, 0)
    };
    let has_custom_view = format != PixelFormat::Unknown
        || swizzle != [ComponentSwizzle::Identity; 4]
        || base_mip != 0
        || mip_count != 0
        || base_layer != 0
        || layer_count != 0;
    let view = has_custom_view.then_some(ImageViewSpec {
        format,
        swizzle,
        base_mip,
        mip_count,
        base_layer,
        layer_count,
        view_kind: None,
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
    let w3 = le_u32(&bytes, 12);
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
        le_u32(&bytes, 0),
        le_u32(&bytes, 4),
        le_u32(&bytes, 8),
        le_u32(&bytes, 12),
    ];
    decode_gfx10_sampler_descriptor(words).map(SamplerSlotState::Valid)
}

#[cfg(test)]
pub(crate) fn encode_tagged_descriptor_bytes(desc: Option<CbvSrvUavDescriptor>) -> [u8; 32] {
    let tagged = TaggedGuestDescriptor::encode(desc);
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&tagged.magic.to_ne_bytes());
    out[4..8].copy_from_slice(&tagged.kind.to_ne_bytes());
    out[8..16].copy_from_slice(&tagged.field0.to_ne_bytes());
    out[16..24].copy_from_slice(&tagged.field1.to_ne_bytes());
    out[24..32].copy_from_slice(&tagged.field2.to_ne_bytes());
    out
}
