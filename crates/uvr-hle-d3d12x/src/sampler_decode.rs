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

const fn decode_gfx10_clamp(bits: u32) -> SamplerAddressMode {
    match bits & 7 {
        0 => SamplerAddressMode::Repeat,
        1 => SamplerAddressMode::MirroredRepeat,
        2 | 4 => SamplerAddressMode::ClampToEdge,
        3 | 5 => SamplerAddressMode::MirrorClampToEdge,
        _ => SamplerAddressMode::ClampToBorder,
    }
}

const fn decode_gfx10_xy_filter(bits: u32) -> (SamplerFilter, bool) {
    match bits & 3 {
        0 => (SamplerFilter::Nearest, false),
        1 => (SamplerFilter::Linear, false),
        2 => (SamplerFilter::Nearest, true),
        _ => (SamplerFilter::Linear, true),
    }
}

const fn decode_gfx10_depth_compare(bits: u32) -> Option<CompareOp> {
    match bits & 7 {
        1 => Some(CompareOp::Less),
        2 => Some(CompareOp::Equal),
        3 => Some(CompareOp::LessOrEqual),
        4 => Some(CompareOp::Greater),
        5 => Some(CompareOp::NotEqual),
        6 => Some(CompareOp::GreaterOrEqual),
        7 => Some(CompareOp::Always),
        _ => None,
    }
}

#[must_use]
pub(crate) fn decode_gfx10_sampler_descriptor(words: [u32; 4]) -> Option<SamplerDesc> {
    if words == [0, 0, 0, 0] {
        return None;
    }
    let [w0, w1, w2, w3] = words;
    let address_u = decode_gfx10_clamp(w0);
    let address_v = decode_gfx10_clamp(w0 >> 3);
    let address_w = decode_gfx10_clamp(w0 >> 6);
    let max_aniso_ratio = (w0 >> 9) & 7;
    let compare_op = decode_gfx10_depth_compare(w0 >> 12);

    let min_lod = f32::from(u16::try_from(w1 & 0xFFF).unwrap_or(0)) / 256.0;
    let raw_max_lod = f32::from(u16::try_from((w1 >> 12) & 0xFFF).unwrap_or(0)) / 256.0;

    let raw_bias = i16::try_from(w2 & 0x3FFF).unwrap_or(0);
    let signed_bias = (raw_bias << 2) >> 2;
    let lod_bias = f32::from(signed_bias) / 256.0;

    let (mag_filter, mag_aniso) = decode_gfx10_xy_filter(w2 >> 20);
    let (min_filter, min_aniso) = decode_gfx10_xy_filter(w2 >> 22);
    let anisotropy_enable = (mag_aniso || min_aniso) && max_aniso_ratio > 0;
    let max_anisotropy = if anisotropy_enable {
        1u8 << max_aniso_ratio.min(4)
    } else {
        1
    };
    let (mipmap_mode, max_lod) = match (w2 >> 26) & 3 {
        0 => (SamplerFilter::Nearest, min_lod),
        2 => (SamplerFilter::Linear, raw_max_lod),
        _ => (SamplerFilter::Nearest, raw_max_lod),
    };

    let border_color = match (w3 >> 30) & 3 {
        1 => SamplerBorderColor::OpaqueBlack,
        2 => SamplerBorderColor::OpaqueWhite,
        _ => SamplerBorderColor::TransparentBlack,
    };

    Some(SamplerDesc {
        mag_filter,
        min_filter,
        mipmap_mode,
        address_u,
        address_v,
        address_w,
        mip_lod_bias_bits: lod_bias.to_bits(),
        anisotropy_enable,
        max_anisotropy,
        compare_op,
        min_lod_bits: min_lod.to_bits(),
        max_lod_bits: max_lod.to_bits(),
        border_color,
    })
}

const fn encode_address_mode(mode: SamplerAddressMode) -> u32 {
    match mode {
        SamplerAddressMode::Repeat => 0,
        SamplerAddressMode::MirroredRepeat => 1,
        SamplerAddressMode::ClampToEdge => 2,
        SamplerAddressMode::ClampToBorder => 3,
        SamplerAddressMode::MirrorClampToEdge => 4,
    }
}

const fn decode_packed_address_mode(raw: u32) -> Option<SamplerAddressMode> {
    match raw {
        0 => Some(SamplerAddressMode::Repeat),
        1 => Some(SamplerAddressMode::MirroredRepeat),
        2 => Some(SamplerAddressMode::ClampToEdge),
        3 => Some(SamplerAddressMode::ClampToBorder),
        4 => Some(SamplerAddressMode::MirrorClampToEdge),
        _ => None,
    }
}

const fn encode_compare_op(op: Option<CompareOp>) -> u32 {
    match op {
        None => 0,
        Some(CompareOp::Never) => 1,
        Some(CompareOp::Less) => 2,
        Some(CompareOp::Equal) => 3,
        Some(CompareOp::LessOrEqual) => 4,
        Some(CompareOp::Greater) => 5,
        Some(CompareOp::NotEqual) => 6,
        Some(CompareOp::GreaterOrEqual) => 7,
        Some(CompareOp::Always) => 8,
    }
}

enum DecodedCompareOp {
    None,
    Some(CompareOp),
    Invalid,
}

const fn decode_packed_compare_op(raw: u32) -> DecodedCompareOp {
    match raw {
        0 => DecodedCompareOp::None,
        1 => DecodedCompareOp::Some(CompareOp::Never),
        2 => DecodedCompareOp::Some(CompareOp::Less),
        3 => DecodedCompareOp::Some(CompareOp::Equal),
        4 => DecodedCompareOp::Some(CompareOp::LessOrEqual),
        5 => DecodedCompareOp::Some(CompareOp::Greater),
        6 => DecodedCompareOp::Some(CompareOp::NotEqual),
        7 => DecodedCompareOp::Some(CompareOp::GreaterOrEqual),
        8 => DecodedCompareOp::Some(CompareOp::Always),
        _ => DecodedCompareOp::Invalid,
    }
}

const fn encode_border_color(color: SamplerBorderColor) -> u32 {
    match color {
        SamplerBorderColor::TransparentBlack => 0,
        SamplerBorderColor::OpaqueBlack => 1,
        SamplerBorderColor::OpaqueWhite => 2,
    }
}

const fn decode_packed_border_color(raw: u32) -> Option<SamplerBorderColor> {
    match raw {
        0 => Some(SamplerBorderColor::TransparentBlack),
        1 => Some(SamplerBorderColor::OpaqueBlack),
        2 => Some(SamplerBorderColor::OpaqueWhite),
        _ => None,
    }
}

#[must_use]
pub(crate) const fn pack_sampler_fields(desc: SamplerDesc) -> (u64, u64) {
    let mag = match desc.mag_filter {
        SamplerFilter::Nearest => 0u32,
        SamplerFilter::Linear => 1u32,
    };
    let min = match desc.min_filter {
        SamplerFilter::Nearest => 0u32,
        SamplerFilter::Linear => 1u32,
    };
    let mip = match desc.mipmap_mode {
        SamplerFilter::Nearest => 0u32,
        SamplerFilter::Linear => 1u32,
    };
    let aniso = if desc.anisotropy_enable { 1u32 } else { 0u32 };
    let flags = mag
        | (min << 1)
        | (mip << 2)
        | (encode_address_mode(desc.address_u) << 3)
        | (encode_address_mode(desc.address_v) << 6)
        | (encode_address_mode(desc.address_w) << 9)
        | (aniso << 12)
        | ((desc.max_anisotropy as u32) << 13)
        | (encode_compare_op(desc.compare_op) << 21)
        | (encode_border_color(desc.border_color) << 25);
    let field0 = (flags as u64) | ((desc.mip_lod_bias_bits as u64) << 32);
    let field1 = (desc.min_lod_bits as u64) | ((desc.max_lod_bits as u64) << 32);
    (field0, field1)
}

#[must_use]
pub(crate) const fn unpack_sampler_fields(field0: u64, field1: u64) -> Option<SamplerDesc> {
    let f0 = field0.to_le_bytes();
    let flags = u32::from_le_bytes([f0[0], f0[1], f0[2], f0[3]]);
    let mip_lod_bias_bits = u32::from_le_bytes([f0[4], f0[5], f0[6], f0[7]]);
    let f1 = field1.to_le_bytes();
    let min_lod_bits = u32::from_le_bytes([f1[0], f1[1], f1[2], f1[3]]);
    let max_lod_bits = u32::from_le_bytes([f1[4], f1[5], f1[6], f1[7]]);

    let Some(address_u) = decode_packed_address_mode((flags >> 3) & 7) else {
        return None;
    };
    let Some(address_v) = decode_packed_address_mode((flags >> 6) & 7) else {
        return None;
    };
    let Some(address_w) = decode_packed_address_mode((flags >> 9) & 7) else {
        return None;
    };
    let compare_op = match decode_packed_compare_op((flags >> 21) & 0xF) {
        DecodedCompareOp::None => None,
        DecodedCompareOp::Some(op) => Some(op),
        DecodedCompareOp::Invalid => return None,
    };
    let Some(border_color) = decode_packed_border_color((flags >> 25) & 3) else {
        return None;
    };
    let max_anisotropy = ((flags >> 13) & 0xFF).to_le_bytes()[0];
    Some(SamplerDesc {
        mag_filter: if (flags & 1) == 0 {
            SamplerFilter::Nearest
        } else {
            SamplerFilter::Linear
        },
        min_filter: if ((flags >> 1) & 1) == 0 {
            SamplerFilter::Nearest
        } else {
            SamplerFilter::Linear
        },
        mipmap_mode: if ((flags >> 2) & 1) == 0 {
            SamplerFilter::Nearest
        } else {
            SamplerFilter::Linear
        },
        address_u,
        address_v,
        address_w,
        mip_lod_bias_bits,
        anisotropy_enable: ((flags >> 12) & 1) != 0,
        max_anisotropy,
        compare_op,
        min_lod_bits,
        max_lod_bits,
        border_color,
    })
}
