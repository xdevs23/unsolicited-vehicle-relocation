// SPDX-License-Identifier: MIT

use uvr_gfx_core::{CompareOp, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter};

use crate::abi::{D3D12SamplerDesc, D3D12StaticSamplerDescRaw};
use crate::pso_enums::decode_compare_op;

const D3D12_ANISOTROPIC_FILTERING_BIT: u32 = 0x40;
const D3D12_FILTER_REDUCTION_TYPE_SHIFT: u32 = 7;
const D3D12_FILTER_REDUCTION_TYPE_COMPARISON: u32 = 1;

const fn decode_2bit_filter(bits: u32) -> SamplerFilter {
    match bits & 0x3 {
        0 => SamplerFilter::Nearest,
        _ => SamplerFilter::Linear,
    }
}

const fn decode_d3d12_filter(
    filter: u32,
) -> (SamplerFilter, SamplerFilter, SamplerFilter, bool, bool) {
    let min_filter = decode_2bit_filter(filter >> 4);
    let mag_filter = decode_2bit_filter(filter >> 2);
    let mipmap_mode = decode_2bit_filter(filter);
    let aniso = (filter & D3D12_ANISOTROPIC_FILTERING_BIT) != 0;
    let is_comparison = ((filter >> D3D12_FILTER_REDUCTION_TYPE_SHIFT) & 0x3)
        == D3D12_FILTER_REDUCTION_TYPE_COMPARISON;
    (min_filter, mag_filter, mipmap_mode, aniso, is_comparison)
}

const fn decode_d3d12_address_mode(raw: u32) -> SamplerAddressMode {
    match raw {
        1 => SamplerAddressMode::Repeat,
        2 => SamplerAddressMode::MirroredRepeat,
        4 => SamplerAddressMode::ClampToBorder,
        5 => SamplerAddressMode::MirrorClampToEdge,
        _ => SamplerAddressMode::ClampToEdge,
    }
}

const fn decode_d3d12_static_border_color(raw: u32) -> SamplerBorderColor {
    match raw {
        1 | 3 => SamplerBorderColor::OpaqueBlack,
        2 | 4 => SamplerBorderColor::OpaqueWhite,
        _ => SamplerBorderColor::TransparentBlack,
    }
}

const fn is_zero_f32(v: f32) -> bool {
    v.to_bits().trailing_zeros() >= 31
}

const fn is_one_f32(v: f32) -> bool {
    v.to_bits() == 1.0f32.to_bits()
}

const fn decode_d3d12_float_border_color(rgba: [f32; 4]) -> SamplerBorderColor {
    if is_zero_f32(rgba[3]) {
        SamplerBorderColor::TransparentBlack
    } else if is_one_f32(rgba[0])
        && is_one_f32(rgba[1])
        && is_one_f32(rgba[2])
        && is_one_f32(rgba[3])
    {
        SamplerBorderColor::OpaqueWhite
    } else {
        SamplerBorderColor::OpaqueBlack
    }
}

fn clamp_anisotropy_u8(raw: u32) -> u8 {
    u8::try_from(raw.clamp(1, 16)).unwrap_or(16)
}

fn decode_d3d12_sampler_compare_op(raw: u32) -> Option<CompareOp> {
    (raw != 0).then(|| decode_compare_op(raw).ok()).flatten()
}

#[must_use]
pub(crate) fn decode_d3d12_sampler_desc(raw: &D3D12SamplerDesc) -> Option<SamplerDesc> {
    let (min_filter, mag_filter, mipmap_mode, anisotropy_enable, is_comparison) =
        decode_d3d12_filter(raw.filter);
    let compare_op = if is_comparison {
        Some(decode_d3d12_sampler_compare_op(raw.comparison_func)?)
    } else {
        None
    };
    Some(SamplerDesc {
        mag_filter,
        min_filter,
        mipmap_mode,
        address_u: decode_d3d12_address_mode(raw.address_u),
        address_v: decode_d3d12_address_mode(raw.address_v),
        address_w: decode_d3d12_address_mode(raw.address_w),
        mip_lod_bias_bits: raw.mip_lod_bias.to_bits(),
        anisotropy_enable,
        max_anisotropy: clamp_anisotropy_u8(raw.max_anisotropy),
        compare_op,
        min_lod_bits: raw.min_lod.to_bits(),
        max_lod_bits: raw.max_lod.to_bits(),
        border_color: decode_d3d12_float_border_color(raw.border_color),
    })
}

#[must_use]
pub(crate) fn decode_d3d12_static_sampler(raw: &D3D12StaticSamplerDescRaw) -> Option<SamplerDesc> {
    let (min_filter, mag_filter, mipmap_mode, anisotropy_enable, is_comparison) =
        decode_d3d12_filter(raw.filter);
    let compare_op = if is_comparison {
        Some(decode_d3d12_sampler_compare_op(raw.comparison_func)?)
    } else {
        None
    };
    Some(SamplerDesc {
        mag_filter,
        min_filter,
        mipmap_mode,
        address_u: decode_d3d12_address_mode(raw.address_u),
        address_v: decode_d3d12_address_mode(raw.address_v),
        address_w: decode_d3d12_address_mode(raw.address_w),
        mip_lod_bias_bits: raw.mip_lod_bias_bits,
        anisotropy_enable,
        max_anisotropy: clamp_anisotropy_u8(raw.max_anisotropy),
        compare_op,
        min_lod_bits: raw.min_lod_bits,
        max_lod_bits: raw.max_lod_bits,
        border_color: decode_d3d12_static_border_color(raw.border_color),
    })
}
