// SPDX-License-Identifier: MIT

use std::mem::{offset_of, size_of};

use uvr_gfx_core::ImageSubresourceRange;

pub const D3D12_RTV_DIMENSION_TEXTURE1D: u32 = 2;
pub const D3D12_RTV_DIMENSION_TEXTURE1DARRAY: u32 = 3;
pub const D3D12_RTV_DIMENSION_TEXTURE2D: u32 = 4;
pub const D3D12_RTV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
pub const D3D12_RTV_DIMENSION_TEXTURE2DMS: u32 = 6;
pub const D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY: u32 = 7;
pub const D3D12_RTV_DIMENSION_TEXTURE3D: u32 = 8;

pub const D3D12_DSV_DIMENSION_TEXTURE1D: u32 = 1;
pub const D3D12_DSV_DIMENSION_TEXTURE1DARRAY: u32 = 2;
pub const D3D12_DSV_DIMENSION_TEXTURE2D: u32 = 3;
pub const D3D12_DSV_DIMENSION_TEXTURE2DARRAY: u32 = 4;
pub const D3D12_DSV_DIMENSION_TEXTURE2DMS: u32 = 5;
pub const D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY: u32 = 6;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct D3D12RtvDescRaw {
    pub format: u32,
    pub view_dimension: u32,
    pub params: [u32; 4],
}

const _: () = {
    assert!(size_of::<D3D12RtvDescRaw>() == 24);
    assert!(offset_of!(D3D12RtvDescRaw, format) == 0);
    assert!(offset_of!(D3D12RtvDescRaw, view_dimension) == 4);
    assert!(offset_of!(D3D12RtvDescRaw, params) == 8);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct D3D12DsvDescRaw {
    pub format: u32,
    pub view_dimension: u32,
    pub flags: u32,
    pub params: [u32; 3],
}

const _: () = {
    assert!(size_of::<D3D12DsvDescRaw>() == 24);
    assert!(offset_of!(D3D12DsvDescRaw, format) == 0);
    assert!(offset_of!(D3D12DsvDescRaw, view_dimension) == 4);
    assert!(offset_of!(D3D12DsvDescRaw, flags) == 8);
    assert!(offset_of!(D3D12DsvDescRaw, params) == 12);
};

const fn normalize_array_size(array_size: u32) -> u32 {
    if array_size == u32::MAX {
        0
    } else {
        array_size
    }
}

const fn normalize_subresource(
    base_mip: u32,
    base_layer: u32,
    layer_count: u32,
) -> Option<ImageSubresourceRange> {
    if base_mip == 0 && base_layer == 0 && layer_count == 0 {
        None
    } else {
        Some(ImageSubresourceRange {
            base_mip,
            mip_count: 1,
            base_layer,
            layer_count,
        })
    }
}

const fn normalize_single_layer_subresource(base_mip: u32) -> Option<ImageSubresourceRange> {
    if base_mip == 0 {
        None
    } else {
        Some(ImageSubresourceRange {
            base_mip,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
    }
}

#[must_use]
pub const fn decode_rtv_subresource(desc: &D3D12RtvDescRaw) -> Option<ImageSubresourceRange> {
    match desc.view_dimension {
        D3D12_RTV_DIMENSION_TEXTURE1D | D3D12_RTV_DIMENSION_TEXTURE2D => {
            normalize_single_layer_subresource(desc.params[0])
        }
        D3D12_RTV_DIMENSION_TEXTURE3D => normalize_subresource(desc.params[0], 0, 0),
        D3D12_RTV_DIMENSION_TEXTURE1DARRAY | D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
            normalize_subresource(
                desc.params[0],
                desc.params[1],
                normalize_array_size(desc.params[2]),
            )
        }
        D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => {
            normalize_subresource(0, desc.params[0], normalize_array_size(desc.params[1]))
        }
        0..=1 | D3D12_RTV_DIMENSION_TEXTURE2DMS | 9.. => None,
    }
}

#[must_use]
pub const fn decode_dsv_subresource(desc: &D3D12DsvDescRaw) -> Option<ImageSubresourceRange> {
    match desc.view_dimension {
        D3D12_DSV_DIMENSION_TEXTURE1D | D3D12_DSV_DIMENSION_TEXTURE2D => {
            normalize_single_layer_subresource(desc.params[0])
        }
        D3D12_DSV_DIMENSION_TEXTURE1DARRAY | D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
            normalize_subresource(
                desc.params[0],
                desc.params[1],
                normalize_array_size(desc.params[2]),
            )
        }
        D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
            normalize_subresource(0, desc.params[0], normalize_array_size(desc.params[1]))
        }
        0 | D3D12_DSV_DIMENSION_TEXTURE2DMS | 7.. => None,
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "tests_rtv_dsv_subresource.rs"]
mod tests;
