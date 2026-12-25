// SPDX-License-Identifier: MIT

use std::mem::size_of;

use uvr_gfx_core::{
    BUFFER_ELEMENT_FORMAT_BITS, BUFFER_ELEMENT_STRIDE_BITS, BufferElement, SamplerDesc,
};
use uvr_gfx10_desc::decode_gfx10_sampler_descriptor;

use super::tsharp::decode_gfx10_image_descriptor;
use super::va_target::{DescriptorVaQuery, ResolvedVaTarget};
use super::vsharp::decode_gfx10_buffer_descriptor;
use crate::srv_decode::{pack_image_view_fields, unpack_image_view_fields};
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess};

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
const KIND_IMAGE_RAW: u32 = 10;
const KIND_IMAGE_RAW_VIEW: u32 = 11;
pub(super) const MIN_GFX10_BUFFER_VA: u64 = 0x1_0000;
pub(super) const GFX10_RSRC_TYPE_SHIFT: u32 = 28;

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
    assert!(KIND_IMAGE_RAW_VIEW <= TAGGED_KIND_MASK);
};

const fn image_kind(base_kind: u32) -> Option<(ImageDescriptorAccess, bool)> {
    match base_kind {
        KIND_IMAGE_SRV => Some((ImageDescriptorAccess::Srv, false)),
        KIND_IMAGE_SRV_VIEW => Some((ImageDescriptorAccess::Srv, true)),
        KIND_IMAGE_UAV => Some((ImageDescriptorAccess::Uav, false)),
        KIND_IMAGE_UAV_VIEW => Some((ImageDescriptorAccess::Uav, true)),
        KIND_IMAGE_RAW => Some((ImageDescriptorAccess::RawTSharp, false)),
        KIND_IMAGE_RAW_VIEW => Some((ImageDescriptorAccess::RawTSharp, true)),
        _ => None,
    }
}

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
                access,
                view: None,
            }) => Self::new(
                match access {
                    ImageDescriptorAccess::Srv => KIND_IMAGE_SRV,
                    ImageDescriptorAccess::Uav => KIND_IMAGE_UAV,
                    ImageDescriptorAccess::RawTSharp => KIND_IMAGE_RAW,
                },
                resource_handle,
                0,
                0,
            ),
            Some(CbvSrvUavDescriptor::Image {
                resource_handle,
                access,
                view: Some(spec),
            }) => {
                let kind = match access {
                    ImageDescriptorAccess::Srv => KIND_IMAGE_SRV_VIEW,
                    ImageDescriptorAccess::Uav => KIND_IMAGE_UAV_VIEW,
                    ImageDescriptorAccess::RawTSharp => KIND_IMAGE_RAW_VIEW,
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
        if let Some((access, has_view)) = image_kind(base_kind) {
            return no_element.then(|| {
                DescriptorSlotState::Valid(CbvSrvUavDescriptor::Image {
                    resource_handle: self.field0,
                    access,
                    view: has_view.then(|| unpack_image_view_fields(self.field1, self.field2)),
                })
            });
        }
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
            KIND_NULL if no_element => Some(DescriptorSlotState::Null),
            _ => None,
        }
    }
}

pub(super) const fn le_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

pub(crate) fn decode_raw_descriptor_bytes_with_va(
    bytes: [u8; 32],
    resolve_va: impl FnOnce(DescriptorVaQuery) -> Option<ResolvedVaTarget>,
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
