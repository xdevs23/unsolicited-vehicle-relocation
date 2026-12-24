// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

use uvr_gfx_core::{
    BufferElement, BufferFormat, ComponentSwizzle, ImageViewKind, ImageViewSpec, PixelFormat,
};

use crate::abi::format_bytes_per_element;
use crate::buffer_format_decode::decode_dxgi_buffer_format;
use crate::pso_enums::{decode_dxgi_format, encode_dxgi_format};

pub const D3D12_SRV_DIMENSION_BUFFER: u32 = 1;
pub const D3D12_SRV_DIMENSION_TEXTURE1D: u32 = 2;
pub const D3D12_SRV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
pub const D3D12_SRV_DIMENSION_TEXTURE2D: u32 = 4;
pub const D3D12_SRV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
pub const D3D12_SRV_DIMENSION_TEXTURE2DMS: u32 = 6;
pub const D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY: u32 = 7;
pub const D3D12_SRV_DIMENSION_TEXTURE3D: u32 = 8;
pub const D3D12_SRV_DIMENSION_TEXTURECUBE: u32 = 9;
pub const D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: u32 = 10;
pub const D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 11;

const D3D12_BUFFER_SRV_FLAG_RAW: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct D3D12ShaderResourceViewDescRaw {
    pub format: u32,
    pub view_dimension: u32,
    pub shader_4_component_mapping: u32,
    pub pad0: u32,
    pub payload_u64: u64,
    pub payload_w2: u32,
    pub payload_w3: u32,
    pub payload_w4: u32,
    pub payload_w5: u32,
}

const _: () = {
    assert!(size_of::<D3D12ShaderResourceViewDescRaw>() == 40);
    assert!(offset_of!(D3D12ShaderResourceViewDescRaw, format) == 0);
    assert!(offset_of!(D3D12ShaderResourceViewDescRaw, view_dimension) == 4);
    assert!(offset_of!(D3D12ShaderResourceViewDescRaw, shader_4_component_mapping) == 8);
    assert!(offset_of!(D3D12ShaderResourceViewDescRaw, payload_u64) == 16);
    assert!(offset_of!(D3D12ShaderResourceViewDescRaw, payload_w2) == 24);
    assert!(offset_of!(D3D12ShaderResourceViewDescRaw, payload_w3) == 28);
    assert!(offset_of!(D3D12ShaderResourceViewDescRaw, payload_w4) == 32);
    assert!(offset_of!(D3D12ShaderResourceViewDescRaw, payload_w5) == 36);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct D3D12UnorderedAccessViewDescRaw {
    pub format: u32,
    pub view_dimension: u32,
    pub payload_u64: u64,
    pub payload_w2: u32,
    pub payload_w3: u32,
    pub payload_w4: u32,
    pub payload_w5: u32,
    pub payload_w6: u32,
    pub pad0: u32,
}

const _: () = {
    assert!(size_of::<D3D12UnorderedAccessViewDescRaw>() == 40);
    assert!(offset_of!(D3D12UnorderedAccessViewDescRaw, format) == 0);
    assert!(offset_of!(D3D12UnorderedAccessViewDescRaw, view_dimension) == 4);
    assert!(offset_of!(D3D12UnorderedAccessViewDescRaw, payload_u64) == 8);
    assert!(offset_of!(D3D12UnorderedAccessViewDescRaw, payload_w2) == 16);
    assert!(offset_of!(D3D12UnorderedAccessViewDescRaw, payload_w3) == 20);
    assert!(offset_of!(D3D12UnorderedAccessViewDescRaw, payload_w4) == 24);
    assert!(offset_of!(D3D12UnorderedAccessViewDescRaw, payload_w5) == 28);
    assert!(offset_of!(D3D12UnorderedAccessViewDescRaw, payload_w6) == 32);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct D3D12PlacementSrvDescRaw {
    pub srv: D3D12ShaderResourceViewDescRaw,
    pub gpu_va: u64,
}

const _: () = {
    assert!(size_of::<D3D12PlacementSrvDescRaw>() == 48);
    assert!(offset_of!(D3D12PlacementSrvDescRaw, srv) == 0);
    assert!(offset_of!(D3D12PlacementSrvDescRaw, gpu_va) == 40);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct D3D12PlacementUavDescRaw {
    pub uav: D3D12UnorderedAccessViewDescRaw,
    pub gpu_va: u64,
}

const _: () = {
    assert!(size_of::<D3D12PlacementUavDescRaw>() == 48);
    assert!(offset_of!(D3D12PlacementUavDescRaw, uav) == 0);
    assert!(offset_of!(D3D12PlacementUavDescRaw, gpu_va) == 40);
};

const fn split_u64_to_u32s(value: u64) -> (u32, u32) {
    let b = value.to_le_bytes();
    (
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
    )
}

const fn normalize_identity_swizzle(swizzle: [ComponentSwizzle; 4]) -> [ComponentSwizzle; 4] {
    match swizzle {
        [
            ComponentSwizzle::R,
            ComponentSwizzle::G,
            ComponentSwizzle::B,
            ComponentSwizzle::A,
        ] => [ComponentSwizzle::Identity; 4],
        other => other,
    }
}

const fn decode_d3d12_component_lane(lane: u32) -> Option<ComponentSwizzle> {
    match lane & 7 {
        0 => Some(ComponentSwizzle::R),
        1 => Some(ComponentSwizzle::G),
        2 => Some(ComponentSwizzle::B),
        3 => Some(ComponentSwizzle::A),
        4 => Some(ComponentSwizzle::Zero),
        5 => Some(ComponentSwizzle::One),
        _ => None,
    }
}

#[must_use]
pub(crate) const fn decode_shader_4_component_mapping(
    mapping: u32,
) -> Option<[ComponentSwizzle; 4]> {
    let Some(r) = decode_d3d12_component_lane(mapping) else {
        return None;
    };
    let Some(g) = decode_d3d12_component_lane(mapping >> 3) else {
        return None;
    };
    let Some(b) = decode_d3d12_component_lane(mapping >> 6) else {
        return None;
    };
    let Some(a) = decode_d3d12_component_lane(mapping >> 9) else {
        return None;
    };
    Some(normalize_identity_swizzle([r, g, b, a]))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BufferViewRange {
    pub offset: u64,
    pub size: u64,
    pub element: BufferElement,
}

impl BufferViewRange {
    #[must_use]
    pub(crate) const fn whole(byte_size: u64) -> Self {
        Self {
            offset: 0,
            size: byte_size,
            element: BufferElement::UNSPECIFIED,
        }
    }
}

struct BufferViewFields {
    format: u32,
    first_element: u64,
    num_elements: u32,
    structure_byte_stride: u32,
    flags: u32,
}

impl BufferViewFields {
    fn decode_range(&self, res_byte_size: u64) -> Option<BufferViewRange> {
        let (elem_stride, element) = if self.structure_byte_stride > 0 {
            (
                u64::from(self.structure_byte_stride),
                BufferElement::new(self.structure_byte_stride, BufferFormat::RAW)?,
            )
        } else if (self.flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0 {
            (4, BufferElement::UNSPECIFIED)
        } else if self.format != 0 {
            let fmt_bytes = format_bytes_per_element(self.format);
            (
                fmt_bytes.max(1),
                BufferElement::new(
                    u32::try_from(fmt_bytes).ok()?,
                    decode_dxgi_buffer_format(self.format),
                )?,
            )
        } else {
            (1, BufferElement::UNSPECIFIED)
        };
        let offset = self.first_element.checked_mul(elem_stride).unwrap_or(0);
        let raw_size = u64::from(self.num_elements)
            .checked_mul(elem_stride)
            .unwrap_or(0);
        let size = if raw_size == 0 {
            res_byte_size.saturating_sub(offset)
        } else {
            raw_size
        };
        Some(BufferViewRange {
            offset,
            size,
            element,
        })
    }
}

#[must_use]
pub(crate) fn decode_buffer_srv_range(
    desc: &D3D12ShaderResourceViewDescRaw,
    res_byte_size: u64,
) -> Option<BufferViewRange> {
    if desc.view_dimension != D3D12_SRV_DIMENSION_BUFFER {
        return Some(BufferViewRange::whole(res_byte_size));
    }
    BufferViewFields {
        format: desc.format,
        first_element: desc.payload_u64,
        num_elements: desc.payload_w2,
        structure_byte_stride: desc.payload_w3,
        flags: desc.payload_w4,
    }
    .decode_range(res_byte_size)
}

const fn decode_srv_view_kind(dim: u32) -> Option<ImageViewKind> {
    match dim {
        D3D12_SRV_DIMENSION_TEXTURE1D => Some(ImageViewKind::Dim1D),
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY => Some(ImageViewKind::Dim1DArray),
        D3D12_SRV_DIMENSION_TEXTURE2D => Some(ImageViewKind::Dim2D),
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => Some(ImageViewKind::Dim2DArray),
        D3D12_SRV_DIMENSION_TEXTURE2DMS => Some(ImageViewKind::Dim2DMs),
        D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => Some(ImageViewKind::Dim2DArrayMs),
        D3D12_SRV_DIMENSION_TEXTURE3D => Some(ImageViewKind::Dim3D),
        D3D12_SRV_DIMENSION_TEXTURECUBE | D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
            Some(ImageViewKind::Cube)
        }
        _ => None,
    }
}

const fn decode_uav_view_kind(dim: u32) -> Option<ImageViewKind> {
    match dim {
        D3D12_SRV_DIMENSION_TEXTURE1D => Some(ImageViewKind::Dim1D),
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY => Some(ImageViewKind::Dim1DArray),
        D3D12_SRV_DIMENSION_TEXTURE2D => Some(ImageViewKind::Dim2D),
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => Some(ImageViewKind::Dim2DArray),
        D3D12_SRV_DIMENSION_TEXTURE3D => Some(ImageViewKind::Dim3D),
        _ => None,
    }
}

#[must_use]
pub(crate) const fn decode_image_srv_view(
    desc: &D3D12ShaderResourceViewDescRaw,
) -> Option<ImageViewSpec> {
    let format = if desc.format != 0 {
        decode_dxgi_format(desc.format)
    } else {
        PixelFormat::Unknown
    };
    let Some(swizzle) = decode_shader_4_component_mapping(desc.shader_4_component_mapping) else {
        return None;
    };
    let (w0, w1) = split_u64_to_u32s(desc.payload_u64);
    let (base_mip, mip_count, base_layer, layer_count) = match desc.view_dimension {
        D3D12_SRV_DIMENSION_TEXTURE1D
        | D3D12_SRV_DIMENSION_TEXTURE2D
        | D3D12_SRV_DIMENSION_TEXTURE3D
        | D3D12_SRV_DIMENSION_TEXTURECUBE => (w0, w1, 0, 0),
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY | D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            (w0, w1, desc.payload_w2, desc.payload_w3)
        }
        D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
            (w0, w1, desc.payload_w2, desc.payload_w3.saturating_mul(6))
        }
        D3D12_SRV_DIMENSION_TEXTURE2DMS => (0, 1, 0, 0),
        D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => (0, 1, w0, w1),
        _ => (0, 0, 0, 0),
    };
    Some(ImageViewSpec {
        format,
        swizzle,
        base_mip,
        mip_count,
        base_layer,
        layer_count,
        view_kind: decode_srv_view_kind(desc.view_dimension),
    })
}

#[must_use]
pub(crate) fn decode_buffer_uav_range(
    desc: &D3D12UnorderedAccessViewDescRaw,
    res_byte_size: u64,
) -> Option<BufferViewRange> {
    if desc.view_dimension != D3D12_SRV_DIMENSION_BUFFER {
        return Some(BufferViewRange::whole(res_byte_size));
    }
    BufferViewFields {
        format: desc.format,
        first_element: desc.payload_u64,
        num_elements: desc.payload_w2,
        structure_byte_stride: desc.payload_w3,
        flags: desc.payload_w6,
    }
    .decode_range(res_byte_size)
}

#[must_use]
pub(crate) const fn decode_image_uav_view(desc: &D3D12UnorderedAccessViewDescRaw) -> ImageViewSpec {
    let format = if desc.format != 0 {
        decode_dxgi_format(desc.format)
    } else {
        PixelFormat::Unknown
    };
    let (w0, w1) = split_u64_to_u32s(desc.payload_u64);
    let (base_mip, mip_count, base_layer, layer_count) = match desc.view_dimension {
        D3D12_SRV_DIMENSION_TEXTURE1D
        | D3D12_SRV_DIMENSION_TEXTURE2D
        | D3D12_SRV_DIMENSION_TEXTURE3D => (w0, 1, 0, 0),
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY | D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            (w0, 1, w1, desc.payload_w2)
        }
        _ => (0, 0, 0, 0),
    };
    ImageViewSpec {
        format,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip,
        mip_count,
        base_layer,
        layer_count,
        view_kind: decode_uav_view_kind(desc.view_dimension),
    }
}

const fn decode_gfx10_dst_sel(bits: u32) -> ComponentSwizzle {
    match bits & 7 {
        0 => ComponentSwizzle::Zero,
        1 => ComponentSwizzle::One,
        4 => ComponentSwizzle::R,
        5 => ComponentSwizzle::G,
        6 => ComponentSwizzle::B,
        7 => ComponentSwizzle::A,
        _ => ComponentSwizzle::Identity,
    }
}

#[must_use]
pub(crate) const fn decode_gfx10_image_swizzle(w3: u32) -> [ComponentSwizzle; 4] {
    normalize_identity_swizzle([
        decode_gfx10_dst_sel(w3),
        decode_gfx10_dst_sel(w3 >> 3),
        decode_gfx10_dst_sel(w3 >> 6),
        decode_gfx10_dst_sel(w3 >> 9),
    ])
}

const fn encode_swizzle_tag(swizzle: ComponentSwizzle) -> u16 {
    match swizzle {
        ComponentSwizzle::Identity => 0,
        ComponentSwizzle::Zero => 1,
        ComponentSwizzle::One => 2,
        ComponentSwizzle::R => 3,
        ComponentSwizzle::G => 4,
        ComponentSwizzle::B => 5,
        ComponentSwizzle::A => 6,
    }
}

const fn decode_swizzle_tag(bits: u16) -> ComponentSwizzle {
    match bits & 7 {
        1 => ComponentSwizzle::Zero,
        2 => ComponentSwizzle::One,
        3 => ComponentSwizzle::R,
        4 => ComponentSwizzle::G,
        5 => ComponentSwizzle::B,
        6 => ComponentSwizzle::A,
        _ => ComponentSwizzle::Identity,
    }
}

const fn clamp_u32_to_u16(value: u32) -> u16 {
    if value >= u16::MAX as u32 {
        u16::MAX
    } else {
        let [lo, hi, ..] = value.to_le_bytes();
        u16::from_le_bytes([lo, hi])
    }
}

const fn encode_view_kind_tag(view_kind: Option<ImageViewKind>) -> u16 {
    match view_kind {
        None => 0,
        Some(ImageViewKind::Dim1D) => 1,
        Some(ImageViewKind::Dim1DArray) => 2,
        Some(ImageViewKind::Dim2D) => 3,
        Some(ImageViewKind::Dim2DArray) => 4,
        Some(ImageViewKind::Dim2DMs) => 5,
        Some(ImageViewKind::Dim2DArrayMs) => 6,
        Some(ImageViewKind::Dim3D) => 7,
        Some(ImageViewKind::Cube) => 8,
    }
}

const fn decode_view_kind_tag(bits: u16) -> Option<ImageViewKind> {
    match bits & 0xF {
        1 => Some(ImageViewKind::Dim1D),
        2 => Some(ImageViewKind::Dim1DArray),
        3 => Some(ImageViewKind::Dim2D),
        4 => Some(ImageViewKind::Dim2DArray),
        5 => Some(ImageViewKind::Dim2DMs),
        6 => Some(ImageViewKind::Dim2DArrayMs),
        7 => Some(ImageViewKind::Dim3D),
        8 => Some(ImageViewKind::Cube),
        _ => None,
    }
}

#[must_use]
pub(crate) const fn pack_image_view_fields(spec: ImageViewSpec) -> (u64, u64) {
    let format_u16 = clamp_u32_to_u16(encode_dxgi_format(spec.format));
    let swizzle_u16 = encode_swizzle_tag(spec.swizzle[0])
        | (encode_swizzle_tag(spec.swizzle[1]) << 3)
        | (encode_swizzle_tag(spec.swizzle[2]) << 6)
        | (encode_swizzle_tag(spec.swizzle[3]) << 9)
        | (encode_view_kind_tag(spec.view_kind) << 12);
    let base_mip_u16 = clamp_u32_to_u16(spec.base_mip);
    let mip_count_u16 = clamp_u32_to_u16(spec.mip_count);
    let field1 = (format_u16 as u64)
        | ((swizzle_u16 as u64) << 16)
        | ((base_mip_u16 as u64) << 32)
        | ((mip_count_u16 as u64) << 48);
    let field2 = (spec.base_layer as u64) | ((spec.layer_count as u64) << 32);
    (field1, field2)
}

#[must_use]
pub(crate) const fn unpack_image_view_fields(field1: u64, field2: u64) -> ImageViewSpec {
    let b1 = field1.to_le_bytes();
    let format_raw = u16::from_le_bytes([b1[0], b1[1]]);
    let swizzle_raw = u16::from_le_bytes([b1[2], b1[3]]);
    let base_mip = u16::from_le_bytes([b1[4], b1[5]]) as u32;
    let mip_count_raw = u16::from_le_bytes([b1[6], b1[7]]);
    let mip_count = if mip_count_raw == u16::MAX {
        u32::MAX
    } else {
        mip_count_raw as u32
    };
    let (base_layer, layer_count) = split_u64_to_u32s(field2);
    let swizzle = normalize_identity_swizzle([
        decode_swizzle_tag(swizzle_raw),
        decode_swizzle_tag(swizzle_raw >> 3),
        decode_swizzle_tag(swizzle_raw >> 6),
        decode_swizzle_tag(swizzle_raw >> 9),
    ]);
    ImageViewSpec {
        format: decode_dxgi_format(format_raw as u32),
        swizzle,
        base_mip,
        mip_count,
        base_layer,
        layer_count,
        view_kind: decode_view_kind_tag(swizzle_raw >> 12),
    }
}

#[cfg(test)]
#[path = "tests_srv_decode.rs"]
mod tests;
