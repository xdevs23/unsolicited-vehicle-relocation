// SPDX-License-Identifier: MIT

use std::mem::size_of;

use crate::abi::D3D12PlacedSubresourceFootprint;

pub const D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV: u32 = 0;
pub const D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER: u32 = 1;

pub const D3D12_RESOURCE_DIMENSION_TEXTURE1D: u32 = 2;
pub const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;

pub const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
pub const D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;
pub const D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
pub const D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE: u32 = 0x8;

pub const D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX: u32 = 0;
pub const D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT: u32 = 1;

pub const D3D12_CLEAR_FLAG_DEPTH: u32 = 0x1;
pub const D3D12_CLEAR_FLAG_STENCIL: u32 = 0x2;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct D3D12Viewport {
    pub top_left_x: f32,
    pub top_left_y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12Box {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct D3D12TextureCopyLocationRaw {
    pub resource_ptr: u64,
    pub copy_type: u32,
    pub pad0: u32,
    pub placed_footprint: D3D12PlacedSubresourceFootprint,
}

impl D3D12TextureCopyLocationRaw {
    #[must_use]
    pub const fn subresource_index(self) -> u32 {
        let bytes = self.placed_footprint.offset.to_le_bytes();
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct D3D12ConstantBufferViewDesc {
    pub buffer_location: u64,
    pub size_in_bytes: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct D3D12SamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: [f32; 4],
    pub min_lod: f32,
    pub max_lod: f32,
}

const _: () = assert!(size_of::<D3D12SamplerDesc>() == 52);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct D3D12ConsoleSamplerDesc {
    pub filter_reduction: u32,
    pub mag_filter: u32,
    pub min_filter: u32,
    pub mip_filter: u32,
    pub z_filter: u32,
    pub mip_lod_bias: f32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border_color: u32,
    pub comparison_func: u32,
    pub max_anisotropy: u32,
}

const _: () = assert!(size_of::<D3D12ConsoleSamplerDesc>() == 56);

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct D3D12PresentPlaneParameters {
    pub token: u64,
    pub resource_count: u32,
    pub pad0: u32,
    pub pp_resources: u64,
}
