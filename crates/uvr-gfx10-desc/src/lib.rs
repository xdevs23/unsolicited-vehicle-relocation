// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

mod buffer_format_decode;
mod format_decode;

pub use buffer_format_decode::{decode_gfx10_buffer_descriptor_format, decode_gfx10_buffer_format};
pub use format_decode::decode_gfx10_image_format;

use uvr_gfx_core::{CompareOp, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter};

const GFX10_COMPARE_NEVER_BIT: u32 = 1 << 29;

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

const fn decode_gfx10_depth_compare_dref(bits: u32) -> CompareOp {
    match bits & 7 {
        0 => CompareOp::Never,
        1 => CompareOp::Less,
        2 => CompareOp::Equal,
        3 => CompareOp::LessOrEqual,
        4 => CompareOp::Greater,
        5 => CompareOp::NotEqual,
        6 => CompareOp::GreaterOrEqual,
        _ => CompareOp::Always,
    }
}

const fn decode_gfx10_depth_compare(bits: u32, compare_never: bool) -> Option<CompareOp> {
    match bits & 7 {
        0 if !compare_never => None,
        _ => Some(decode_gfx10_depth_compare_dref(bits)),
    }
}

const fn low_u16(word: u32) -> u16 {
    let [b0, b1, _, _] = word.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

fn decode_gfx10_sampler_fields(words: [u32; 4], compare_op: Option<CompareOp>) -> SamplerDesc {
    let [w0, w1, w2, w3] = words;
    let address_u = decode_gfx10_clamp(w0);
    let address_v = decode_gfx10_clamp(w0 >> 3);
    let address_w = decode_gfx10_clamp(w0 >> 6);
    let max_aniso_ratio = (w0 >> 9) & 7;

    let min_lod = f32::from(low_u16(w1 & 0xFFF)) / 256.0;
    let raw_max_lod = f32::from(low_u16((w1 >> 12) & 0xFFF)) / 256.0;

    let raw_bias = i16::from_ne_bytes(low_u16(w2 & 0x3FFF).to_ne_bytes());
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

    SamplerDesc {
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
    }
}

#[must_use]
pub fn decode_gfx10_sampler_descriptor(words: [u32; 4]) -> Option<SamplerDesc> {
    if words == [0, 0, 0, 0] {
        return None;
    }
    let compare_op =
        decode_gfx10_depth_compare(words[0] >> 12, (words[3] & GFX10_COMPARE_NEVER_BIT) != 0);
    Some(decode_gfx10_sampler_fields(words, compare_op))
}

#[must_use]
pub fn decode_gfx10_inline_sampler_descriptor(words: [u32; 4], uses_dref: bool) -> SamplerDesc {
    let compare_op = uses_dref.then(|| decode_gfx10_depth_compare_dref(words[0] >> 12));
    decode_gfx10_sampler_fields(words, compare_op)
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
pub const fn encode_gfx10_sampler_descriptor(desc: SamplerDesc) -> [u32; 4] {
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

#[cfg(test)]
mod tests {
    use uvr_gfx_core::{
        CompareOp, SamplerAddressMode, SamplerBorderColor, SamplerDesc, SamplerFilter,
    };

    use crate::{
        GFX10_COMPARE_NEVER_BIT, decode_gfx10_inline_sampler_descriptor,
        decode_gfx10_sampler_descriptor, encode_gfx10_sampler_descriptor,
    };

    #[test]
    fn zeroed_words_return_none() {
        assert_eq!(decode_gfx10_sampler_descriptor([0, 0, 0, 0]), None);
    }

    #[test]
    fn round_trips_linear_clamp_and_aniso_compare_descriptors() {
        let clamp = SamplerDesc {
            mag_filter: SamplerFilter::Linear,
            min_filter: SamplerFilter::Linear,
            mipmap_mode: SamplerFilter::Nearest,
            address_u: SamplerAddressMode::ClampToEdge,
            address_v: SamplerAddressMode::ClampToEdge,
            address_w: SamplerAddressMode::ClampToEdge,
            mip_lod_bias_bits: 0.0f32.to_bits(),
            anisotropy_enable: false,
            max_anisotropy: 1,
            compare_op: None,
            min_lod_bits: 0.0f32.to_bits(),
            max_lod_bits: 12.0f32.to_bits(),
            border_color: SamplerBorderColor::TransparentBlack,
        };
        assert_eq!(
            decode_gfx10_sampler_descriptor(encode_gfx10_sampler_descriptor(clamp)),
            Some(clamp)
        );

        let aniso_cmp = SamplerDesc {
            mag_filter: SamplerFilter::Linear,
            min_filter: SamplerFilter::Nearest,
            mipmap_mode: SamplerFilter::Linear,
            address_u: SamplerAddressMode::Repeat,
            address_v: SamplerAddressMode::MirroredRepeat,
            address_w: SamplerAddressMode::ClampToBorder,
            mip_lod_bias_bits: (-0.5f32).to_bits(),
            anisotropy_enable: true,
            max_anisotropy: 8,
            compare_op: Some(CompareOp::Never),
            min_lod_bits: 1.0f32.to_bits(),
            max_lod_bits: 4.0f32.to_bits(),
            border_color: SamplerBorderColor::OpaqueWhite,
        };
        assert_eq!(
            decode_gfx10_sampler_descriptor(encode_gfx10_sampler_descriptor(aniso_cmp)),
            Some(aniso_cmp)
        );
    }

    #[test]
    fn decodes_inline_clamp_and_repeat_hardware_words() {
        let clamp_words = [0x0000_0092, 0x00C0_0000, 0x1450_0000, 0x0000_0000];
        let Some(clamp) = decode_gfx10_sampler_descriptor(clamp_words) else {
            panic!("expected clamp descriptor");
        };
        assert_eq!(clamp.address_u, SamplerAddressMode::ClampToEdge);
        assert_eq!(clamp.address_v, SamplerAddressMode::ClampToEdge);
        assert_eq!(clamp.address_w, SamplerAddressMode::ClampToEdge);
        assert_eq!(clamp.mag_filter, SamplerFilter::Linear);
        assert_eq!(clamp.min_filter, SamplerFilter::Linear);
        assert_eq!(clamp.mipmap_mode, SamplerFilter::Nearest);
        assert_eq!(clamp.max_lod_bits, 12.0f32.to_bits());

        let repeat_words = [0x0000_0000, 0x00C0_0000, 0x1850_0000, 0x0000_0000];
        let Some(repeat) = decode_gfx10_sampler_descriptor(repeat_words) else {
            panic!("expected repeat descriptor");
        };
        assert_eq!(repeat.address_u, SamplerAddressMode::Repeat);
        assert_eq!(repeat.address_v, SamplerAddressMode::Repeat);
        assert_eq!(repeat.address_w, SamplerAddressMode::Repeat);
        assert_eq!(repeat.mipmap_mode, SamplerFilter::Linear);
    }

    #[test]
    fn inline_all_zero_words_decode_as_repeat_nearest_sampler() {
        let desc = decode_gfx10_inline_sampler_descriptor([0, 0, 0, 0], false);
        assert_eq!(desc.address_u, SamplerAddressMode::Repeat);
        assert_eq!(desc.address_v, SamplerAddressMode::Repeat);
        assert_eq!(desc.address_w, SamplerAddressMode::Repeat);
        assert_eq!(desc.mag_filter, SamplerFilter::Nearest);
        assert_eq!(desc.min_filter, SamplerFilter::Nearest);
        assert_eq!(desc.mipmap_mode, SamplerFilter::Nearest);
        assert_eq!(desc.min_lod_bits, 0.0f32.to_bits());
        assert_eq!(desc.max_lod_bits, 0.0f32.to_bits());
        assert_eq!(desc.compare_op, None);
    }

    #[test]
    fn inline_non_compare_drops_nonzero_compare_field_and_bit29() {
        let with_cmp_and_bit29 = [
            0x0000_0092 | (3u32 << 12),
            0x00C0_0000,
            0x1450_0000,
            GFX10_COMPARE_NEVER_BIT,
        ];
        let desc = decode_gfx10_inline_sampler_descriptor(with_cmp_and_bit29, false);
        assert_eq!(desc.compare_op, None);

        let with_only_bit29 = [
            0x0000_0092,
            0x00C0_0000,
            0x1450_0000,
            GFX10_COMPARE_NEVER_BIT,
        ];
        assert_eq!(
            decode_gfx10_inline_sampler_descriptor(with_only_bit29, false).compare_op,
            None
        );
    }

    #[test]
    fn inline_compare_maps_all_hardware_depth_compare_ops() {
        let expected = [
            CompareOp::Never,
            CompareOp::Less,
            CompareOp::Equal,
            CompareOp::LessOrEqual,
            CompareOp::Greater,
            CompareOp::NotEqual,
            CompareOp::GreaterOrEqual,
            CompareOp::Always,
        ];
        for (bits, op) in expected.into_iter().enumerate() {
            let Ok(bits_u32) = u32::try_from(bits) else {
                panic!("compare op index must fit in u32");
            };
            let words_plain = [0x0000_0092 | (bits_u32 << 12), 0x00C0_0000, 0x1450_0000, 0];
            assert_eq!(
                decode_gfx10_inline_sampler_descriptor(words_plain, true).compare_op,
                Some(op)
            );
            let words_bit29 = [
                0x0000_0092 | (bits_u32 << 12),
                0x00C0_0000,
                0x1450_0000,
                GFX10_COMPARE_NEVER_BIT,
            ];
            assert_eq!(
                decode_gfx10_inline_sampler_descriptor(words_bit29, true).compare_op,
                Some(op)
            );
        }
    }
}
