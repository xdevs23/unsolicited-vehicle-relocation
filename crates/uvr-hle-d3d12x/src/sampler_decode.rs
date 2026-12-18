// SPDX-License-Identifier: MIT

use uvr_gfx_core::{CompareOp, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter};

use crate::abi::{D3D12SamplerDesc, D3D12StaticSamplerDescRaw};
use crate::pso_enums::decode_compare_op;

const D3D12_ANISOTROPIC_FILTERING_BIT: u32 = 0x40;
const D3D12_FILTER_REDUCTION_TYPE_SHIFT: u32 = 7;
const D3D12_FILTER_REDUCTION_TYPE_COMPARISON: u32 = 1;
const GFX10_COMPARE_NEVER_BIT: u32 = 1 << 29;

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

const fn decode_gfx10_depth_compare(bits: u32, compare_never: bool) -> Option<CompareOp> {
    match bits & 7 {
        0 if compare_never => Some(CompareOp::Never),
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
    let compare_op = decode_gfx10_depth_compare(w0 >> 12, (w3 & GFX10_COMPARE_NEVER_BIT) != 0);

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

const fn encode_gfx10_clamp(mode: SamplerAddressMode) -> u32 {
    match mode {
        SamplerAddressMode::Repeat => 0,
        SamplerAddressMode::MirroredRepeat => 1,
        SamplerAddressMode::ClampToEdge => 2,
        SamplerAddressMode::MirrorClampToEdge => 3,
        SamplerAddressMode::ClampToBorder => 6,
    }
}

const fn encode_gfx10_xy_filter(filter: SamplerFilter, aniso: bool) -> u32 {
    match (filter, aniso) {
        (SamplerFilter::Nearest, false) => 0,
        (SamplerFilter::Linear, false) => 1,
        (SamplerFilter::Nearest, true) => 2,
        (SamplerFilter::Linear, true) => 3,
    }
}

const fn encode_gfx10_depth_compare(op: Option<CompareOp>) -> u32 {
    match op {
        None | Some(CompareOp::Never) => 0,
        Some(CompareOp::Less) => 1,
        Some(CompareOp::Equal) => 2,
        Some(CompareOp::LessOrEqual) => 3,
        Some(CompareOp::Greater) => 4,
        Some(CompareOp::NotEqual) => 5,
        Some(CompareOp::GreaterOrEqual) => 6,
        Some(CompareOp::Always) => 7,
    }
}

const fn encode_gfx10_max_aniso_ratio(anisotropy_enable: bool, max_anisotropy: u8) -> u32 {
    if !anisotropy_enable || max_anisotropy <= 1 {
        return 0;
    }
    let clamped = if max_anisotropy > 16 {
        16
    } else {
        max_anisotropy
    };
    clamped.ilog2()
}

const fn encode_fixed_u4_8(bits: u32) -> u32 {
    let sign = (bits >> 31) != 0;
    let biased_exp = (bits >> 23) & 0xFF;
    let frac = bits & 0x7F_FFFF;
    if biased_exp == 0xFF {
        return if frac == 0 && !sign { 0xFFF } else { 0 };
    }
    if sign || biased_exp == 0 || biased_exp < 118 {
        return 0;
    }
    if biased_exp >= 131 {
        return 0xFFF;
    }
    let sig = (1u32 << 23) | frac;
    let rshift = 142 - biased_exp;
    let rounded = (sig + (1u32 << (rshift - 1))) >> rshift;
    if rounded > 0xFFF { 0xFFF } else { rounded }
}

const fn encode_fixed_s6_8(bits: u32) -> u32 {
    let sign = (bits >> 31) != 0;
    let biased_exp = (bits >> 23) & 0xFF;
    let frac = bits & 0x7F_FFFF;
    if biased_exp == 0xFF {
        if frac != 0 {
            return 0;
        }
        return if sign { 0x2000 } else { 0x1FFF };
    }
    if biased_exp == 0 || biased_exp < 118 {
        return 0;
    }
    let mag = if biased_exp >= 132 {
        if sign { 0x2000 } else { 0x1FFF }
    } else {
        let sig = (1u32 << 23) | frac;
        let rshift = 142 - biased_exp;
        let rounded = (sig + (1u32 << (rshift - 1))) >> rshift;
        let max_mag = if sign { 0x2000 } else { 0x1FFF };
        if rounded > max_mag { max_mag } else { rounded }
    };
    if sign {
        (!mag).wrapping_add(1) & 0x3FFF
    } else {
        mag & 0x3FFF
    }
}

#[must_use]
pub(crate) const fn encode_gfx10_sampler_descriptor(desc: SamplerDesc) -> [u32; 4] {
    let max_aniso_ratio = encode_gfx10_max_aniso_ratio(desc.anisotropy_enable, desc.max_anisotropy);
    let aniso_active = max_aniso_ratio > 0;
    let w0 = encode_gfx10_clamp(desc.address_u)
        | (encode_gfx10_clamp(desc.address_v) << 3)
        | (encode_gfx10_clamp(desc.address_w) << 6)
        | (max_aniso_ratio << 9)
        | (encode_gfx10_depth_compare(desc.compare_op) << 12);
    let min_lod = encode_fixed_u4_8(desc.min_lod_bits);
    let max_lod = encode_fixed_u4_8(desc.max_lod_bits);
    let w1 = min_lod | (max_lod << 12);
    let lod_bias = encode_fixed_s6_8(desc.mip_lod_bias_bits);
    let mag_bits = encode_gfx10_xy_filter(desc.mag_filter, aniso_active);
    let min_bits = encode_gfx10_xy_filter(desc.min_filter, aniso_active);
    let mipmap_bits = match desc.mipmap_mode {
        SamplerFilter::Nearest => 1u32,
        SamplerFilter::Linear => 2u32,
    };
    let w2 = lod_bias | (mag_bits << 20) | (min_bits << 22) | (mipmap_bits << 26);
    let border_color = match desc.border_color {
        SamplerBorderColor::TransparentBlack => 0u32,
        SamplerBorderColor::OpaqueBlack => 1u32,
        SamplerBorderColor::OpaqueWhite => 2u32,
    };
    let compare_never = if matches!(desc.compare_op, Some(CompareOp::Never)) {
        GFX10_COMPARE_NEVER_BIT
    } else {
        0
    };
    let w3 = (border_color << 30) | compare_never;
    [w0, w1, w2, w3]
}
