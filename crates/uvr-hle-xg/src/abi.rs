// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::mem::{offset_of, size_of};

use uvr_runtime_core::TEXTURE_LAYOUT_SWIZZLE_BASE;

pub const XG_DLL_NAME: &str = "xg_xs.dll";

pub const XG_MAX_PLANES: usize = 4;
pub const XG_MAX_MIP_LEVELS: usize = 15;

pub const XG_DIM_BUFFER: u32 = 1;
pub const XG_DIM_TEXTURE1D: u32 = 2;
pub const XG_DIM_TEXTURE2D: u32 = 3;
pub const XG_DIM_TEXTURE3D: u32 = 4;

pub const XG_PLANE_USAGE_DEFAULT: u32 = 0;
pub const XG_PLANE_USAGE_DEPTH: u32 = 2;
pub const XG_PLANE_USAGE_STENCIL: u32 = 3;

pub const XG_TEXTURE_LAYOUT_UNKNOWN: u32 = 0;
pub const XG_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
pub const XG_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE: u32 = 2;
pub const XG_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE: u32 = 3;
pub const XG_TEXTURE_LAYOUT_SWIZZLE_BASE: u32 = TEXTURE_LAYOUT_SWIZZLE_BASE;

pub const XG_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
pub const XG_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct XgTextureDesc {
    pub dimension: u32,
    pub pad0: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub dxgi_format: u32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub layout: u32,
    pub flags: u32,
    pub pad1: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct XgMipLevelLayout {
    pub size_bytes: u64,
    pub offset_bytes: u64,
    pub slice_2d_bytes: u64,
    pub pitch_pixels: u32,
    pub pitch_bytes: u32,
    pub alignment_bytes: u32,
    pub padded_width_elements: u32,
    pub padded_height_elements: u32,
    pub padded_depth_or_array_size: u32,
    pub width_elements: u32,
    pub height_elements: u32,
    pub depth_or_array_size: u32,
    pub sample_count: u32,
    pub tile_mode: u32,
    pub reserved: [u32; 11],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct XgPlaneLayout {
    pub usage: u32,
    pub pad0: u32,
    pub size_bytes: u64,
    pub slice_stride_bytes: u64,
    pub base_offset_bytes: u64,
    pub base_alignment_bytes: u64,
    pub bytes_per_element: u32,
    pub mip_tail_first_level: u32,
    pub reserved: u64,
    pub mip_levels: [XgMipLevelLayout; XG_MAX_MIP_LEVELS],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct XgResourceLayout {
    pub size_bytes: u64,
    pub base_alignment_bytes: u64,
    pub planes: u32,
    pub dimension: u32,
    pub plane: [XgPlaneLayout; XG_MAX_PLANES],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct XgPackedMipInfo {
    pub num_standard_mips: u8,
    pub num_packed_mips: u8,
    pub pad0: u16,
    pub num_tiles_for_packed_mips: u32,
    pub start_tile_index_in_overall_resource: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct XgTileShape {
    pub width_in_texels: u32,
    pub height_in_texels: u32,
    pub depth_in_texels: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct XgSubresourceTiling {
    pub width_in_tiles: u32,
    pub height_in_tiles: u16,
    pub depth_in_tiles: u16,
    pub start_tile_index_in_overall_resource: u32,
}

const _: () = {
    assert!(size_of::<XgTextureDesc>() == 56);
    assert!(offset_of!(XgTextureDesc, width) == 0x10);
    assert!(offset_of!(XgTextureDesc, height) == 0x18);
    assert!(offset_of!(XgTextureDesc, depth_or_array_size) == 0x1c);
    assert!(offset_of!(XgTextureDesc, mip_levels) == 0x1e);
    assert!(offset_of!(XgTextureDesc, dxgi_format) == 0x20);
    assert!(offset_of!(XgTextureDesc, sample_count) == 0x24);
    assert!(offset_of!(XgTextureDesc, layout) == 0x2c);
    assert!(offset_of!(XgTextureDesc, flags) == 0x30);

    assert!(size_of::<XgMipLevelLayout>() == 0x70);
    assert!(offset_of!(XgMipLevelLayout, size_bytes) == 0x00);
    assert!(offset_of!(XgMipLevelLayout, offset_bytes) == 0x08);
    assert!(offset_of!(XgMipLevelLayout, slice_2d_bytes) == 0x10);
    assert!(offset_of!(XgMipLevelLayout, pitch_pixels) == 0x18);
    assert!(offset_of!(XgMipLevelLayout, pitch_bytes) == 0x1c);
    assert!(offset_of!(XgMipLevelLayout, alignment_bytes) == 0x20);
    assert!(offset_of!(XgMipLevelLayout, padded_width_elements) == 0x24);
    assert!(offset_of!(XgMipLevelLayout, padded_height_elements) == 0x28);
    assert!(offset_of!(XgMipLevelLayout, padded_depth_or_array_size) == 0x2c);
    assert!(offset_of!(XgMipLevelLayout, width_elements) == 0x30);
    assert!(offset_of!(XgMipLevelLayout, height_elements) == 0x34);
    assert!(offset_of!(XgMipLevelLayout, depth_or_array_size) == 0x38);
    assert!(offset_of!(XgMipLevelLayout, sample_count) == 0x3c);
    assert!(offset_of!(XgMipLevelLayout, tile_mode) == 0x40);
    assert!(offset_of!(XgMipLevelLayout, reserved) == 0x44);

    assert!(size_of::<XgPlaneLayout>() == 0x6c8);
    assert!(offset_of!(XgPlaneLayout, usage) == 0x00);
    assert!(offset_of!(XgPlaneLayout, pad0) == 0x04);
    assert!(offset_of!(XgPlaneLayout, size_bytes) == 0x08);
    assert!(offset_of!(XgPlaneLayout, slice_stride_bytes) == 0x10);
    assert!(offset_of!(XgPlaneLayout, base_offset_bytes) == 0x18);
    assert!(offset_of!(XgPlaneLayout, base_alignment_bytes) == 0x20);
    assert!(offset_of!(XgPlaneLayout, bytes_per_element) == 0x28);
    assert!(offset_of!(XgPlaneLayout, mip_tail_first_level) == 0x2c);
    assert!(offset_of!(XgPlaneLayout, reserved) == 0x30);
    assert!(offset_of!(XgPlaneLayout, mip_levels) == 0x38);

    assert!(size_of::<XgResourceLayout>() == 0x1b38);
    assert!(offset_of!(XgResourceLayout, size_bytes) == 0x00);
    assert!(offset_of!(XgResourceLayout, base_alignment_bytes) == 0x08);
    assert!(offset_of!(XgResourceLayout, planes) == 0x10);
    assert!(offset_of!(XgResourceLayout, dimension) == 0x14);
    assert!(offset_of!(XgResourceLayout, plane) == 0x18);

    assert!(size_of::<XgPackedMipInfo>() == 12);
    assert!(offset_of!(XgPackedMipInfo, num_standard_mips) == 0);
    assert!(offset_of!(XgPackedMipInfo, num_packed_mips) == 1);
    assert!(offset_of!(XgPackedMipInfo, pad0) == 2);
    assert!(offset_of!(XgPackedMipInfo, num_tiles_for_packed_mips) == 4);
    assert!(offset_of!(XgPackedMipInfo, start_tile_index_in_overall_resource) == 8);

    assert!(size_of::<XgTileShape>() == 12);
    assert!(offset_of!(XgTileShape, width_in_texels) == 0);
    assert!(offset_of!(XgTileShape, height_in_texels) == 4);
    assert!(offset_of!(XgTileShape, depth_in_texels) == 8);

    assert!(size_of::<XgSubresourceTiling>() == 12);
    assert!(offset_of!(XgSubresourceTiling, width_in_tiles) == 0);
    assert!(offset_of!(XgSubresourceTiling, height_in_tiles) == 4);
    assert!(offset_of!(XgSubresourceTiling, depth_in_tiles) == 6);
    assert!(offset_of!(XgSubresourceTiling, start_tile_index_in_overall_resource) == 8);
};
