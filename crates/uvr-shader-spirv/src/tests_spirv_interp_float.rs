// SPDX-License-Identifier: MIT

const HALF_ONE_EXPONENT: i32 = 15;
const SMALLEST_NORMAL_HALF: f32 = 1.0 / 16_384.0;

pub(crate) fn u32_to_float(value: u32) -> u32 {
    let [b0, b1, b2, b3] = value.to_le_bytes();
    let low = f32::from(u16::from_le_bytes([b0, b1]));
    let high = f32::from(u16::from_le_bytes([b2, b3]));
    (high * 65_536.0 + low).to_bits()
}

pub(crate) fn i32_to_float(value: i32) -> u32 {
    let magnitude = u32_to_float(value.unsigned_abs());
    magnitude | (u32::from(value < 0) << 31)
}

pub(crate) fn float_to_u32(bits: u32) -> u32 {
    let value = f32::from_bits(bits);
    assert!(
        value.is_finite() && (0.0..4_294_967_296.0).contains(&value),
        "ConvertFToU operand out of range: {value} (0x{bits:08x})"
    );
    let exponent = ((bits >> 23) & 0xFF).cast_signed() - 127;
    if bits >> 31 != 0 || exponent < 0 {
        return 0;
    }
    let mantissa = u64::from((bits & 0x7F_FFFF) | 0x80_0000);
    u32::try_from((mantissa << exponent) >> 23).unwrap_or(u32::MAX)
}

pub(crate) fn float_to_i32(bits: u32) -> i32 {
    let value = f32::from_bits(bits);
    assert!(
        value.is_finite() && (-2_147_483_648.0..2_147_483_648.0).contains(&value),
        "ConvertFToS operand out of range: {value} (0x{bits:08x})"
    );
    let magnitude = float_to_u32(bits & 0x7FFF_FFFF);
    if bits >> 31 == 0 {
        i32::try_from(magnitude).unwrap_or(i32::MAX)
    } else if magnitude == 0x8000_0000 {
        i32::MIN
    } else {
        -i32::try_from(magnitude).unwrap_or(i32::MAX)
    }
}

pub(crate) fn unpack_half(bits: u32) -> u32 {
    let sign = (bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 0x1F;
    let mantissa = bits & 0x3FF;
    let magnitude = match exponent {
        0 => (f32::from_bits(u32_to_float(mantissa)) * SMALLEST_NORMAL_HALF / 1024.0).to_bits(),
        31 => 0x7F80_0000 | (mantissa << 13),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    sign | magnitude
}

pub(crate) fn pack_half(bits: u32) -> u32 {
    let sign = (bits >> 16) & 0x8000;
    let value = f32::from_bits(bits).abs();
    if value.is_nan() {
        return sign | 0x7E00;
    }
    if value >= 65_520.0 {
        return sign | 0x7C00;
    }
    if value < SMALLEST_NORMAL_HALF {
        let scaled = (value / SMALLEST_NORMAL_HALF * 1024.0).round_ties_even();
        return sign | float_to_u32(scaled.to_bits());
    }
    let exponent = ((value.to_bits() >> 23) & 0xFF).cast_signed() - 127;
    let fraction = value.to_bits() & 0x7F_FFFF;
    let kept = fraction >> 13;
    let dropped = fraction & 0x1FFF;
    let round_up = dropped > 0x1000 || (dropped == 0x1000 && kept & 1 != 0);
    let biased = (exponent + HALF_ONE_EXPONENT).cast_unsigned();
    sign | ((biased << 10) + kept + u32::from(round_up))
}
