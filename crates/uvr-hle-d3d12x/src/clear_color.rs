// SPDX-License-Identifier: MIT

use uvr_gfx_core::PixelFormat;

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros().saturating_sub(21);
            let norm_mant = (mant << shift) & 0x03FF;
            let f32_exp = (127u32 - 14).saturating_sub(shift);
            sign | (f32_exp << 23) | (norm_mant << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

pub(crate) fn float_to_u32_clamped(v: f32) -> u32 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    if v >= 4_294_967_296.0 {
        return u32::MAX;
    }
    let bits = v.to_bits();
    let exp = i32::try_from((bits >> 23) & 0xFF).unwrap_or(0) - 127;
    if exp < 0 {
        return 0;
    }
    let mant = (bits & 0x007F_FFFF) | 0x0080_0000;
    if exp >= 23 {
        let shift = u32::try_from(exp - 23).unwrap_or(0);
        mant.checked_shl(shift).unwrap_or(u32::MAX)
    } else {
        let shift = u32::try_from(23 - exp).unwrap_or(0);
        mant >> shift
    }
}

fn float_to_i32_clamped(v: f32) -> i32 {
    if v.is_nan() {
        return 0;
    }
    if v <= -2_147_483_648.0 {
        return i32::MIN;
    }
    if v >= 2_147_483_648.0 {
        return i32::MAX;
    }
    let mag = float_to_u32_clamped(v.abs());
    if v.is_sign_negative() {
        i32::try_from(mag).map_or(i32::MIN, i32::wrapping_neg)
    } else {
        i32::try_from(mag).unwrap_or(i32::MAX)
    }
}

pub(crate) fn uint_to_clear_color(format: PixelFormat, values: [u32; 4]) -> [f32; 4] {
    match format {
        PixelFormat::R8Unorm
        | PixelFormat::Rg8Unorm
        | PixelFormat::Rgba8Unorm
        | PixelFormat::Bgra8Unorm
        | PixelFormat::A8Unorm => {
            values.map(|v| f32::from(u8::try_from(v & 0xFF).unwrap_or(0)) / 255.0)
        }
        PixelFormat::R16Unorm | PixelFormat::Rg16Unorm | PixelFormat::Rgba16Unorm => {
            values.map(|v| f32::from(u16::try_from(v & 0xFFFF).unwrap_or(0)) / 65_535.0)
        }
        PixelFormat::R16Float | PixelFormat::Rg16Float | PixelFormat::Rgba16Float => {
            values.map(|v| f16_bits_to_f32(u16::try_from(v & 0xFFFF).unwrap_or(0)))
        }
        PixelFormat::R8Sint | PixelFormat::Rg8Sint | PixelFormat::Rgba8Sint => values.map(|v| {
            let signed = i32::from(u8::try_from(v & 0xFF).unwrap_or(0).cast_signed());
            f32::from_bits(signed.cast_unsigned())
        }),
        PixelFormat::R16Sint | PixelFormat::Rg16Sint | PixelFormat::Rgba16Sint => values.map(|v| {
            let signed = i32::from(u16::try_from(v & 0xFFFF).unwrap_or(0).cast_signed());
            f32::from_bits(signed.cast_unsigned())
        }),
        _ if uint_channel_max(format, 0).is_some() => std::array::from_fn(|channel| {
            let mask = uint_channel_max(format, channel).unwrap_or(u32::MAX);
            f32::from_bits(values[channel] & mask)
        }),
        _ => values.map(f32::from_bits),
    }
}

const fn uint_channel_max(format: PixelFormat, channel: usize) -> Option<u32> {
    match format {
        PixelFormat::R8Uint | PixelFormat::Rg8Uint | PixelFormat::Rgba8Uint => Some(255),
        PixelFormat::R16Uint | PixelFormat::Rg16Uint | PixelFormat::Rgba16Uint => Some(65_535),
        PixelFormat::Rgb10A2Uint => Some(if channel == 3 { 3 } else { 1023 }),
        PixelFormat::R32Uint
        | PixelFormat::Rg32Uint
        | PixelFormat::Rgb32Uint
        | PixelFormat::Rgba32Uint => Some(u32::MAX),
        _ => None,
    }
}

const fn sint_channel_bounds(format: PixelFormat) -> Option<(i32, i32)> {
    match format {
        PixelFormat::R8Sint | PixelFormat::Rg8Sint | PixelFormat::Rgba8Sint => Some((-128, 127)),
        PixelFormat::R16Sint | PixelFormat::Rg16Sint | PixelFormat::Rgba16Sint => {
            Some((-32_768, 32_767))
        }
        PixelFormat::R32Sint
        | PixelFormat::Rg32Sint
        | PixelFormat::Rgb32Sint
        | PixelFormat::Rgba32Sint => Some((i32::MIN, i32::MAX)),
        _ => None,
    }
}

pub(crate) fn float_to_clear_color(format: PixelFormat, values: [f32; 4]) -> [f32; 4] {
    if uint_channel_max(format, 0).is_some() {
        std::array::from_fn(|channel| {
            let max = uint_channel_max(format, channel).unwrap_or(u32::MAX);
            f32::from_bits(float_to_u32_clamped(values[channel]).min(max))
        })
    } else if let Some((min, max)) = sint_channel_bounds(format) {
        values.map(|v| f32::from_bits(float_to_i32_clamped(v).clamp(min, max).cast_unsigned()))
    } else {
        values
    }
}

#[cfg(test)]
#[path = "tests_clear_color.rs"]
mod tests;
