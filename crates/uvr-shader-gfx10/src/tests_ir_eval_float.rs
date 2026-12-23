// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, UnaryOp};

use crate::tests_ir_eval_ops::as_u16;

pub(crate) fn eval_f64_unary(op: UnaryOp, bits: u64) -> u64 {
    let value = f64::from_bits(bits);
    match op {
        UnaryOp::Abs => value.abs(),
        UnaryOp::Neg => -value,
        UnaryOp::Saturate => value.clamp(0.0, 1.0),
        other => panic!("unexpected f64 unary op {other:?}"),
    }
    .to_bits()
}

pub(crate) fn eval_f64_binary(op: BinaryOp, lhs: u64, rhs: u64) -> u64 {
    let (a, b) = (f64::from_bits(lhs), f64::from_bits(rhs));
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Mul => a * b,
        other => panic!("unexpected f64 binary op {other:?}"),
    }
    .to_bits()
}

pub(crate) fn f32_bits_to_u32(bits: u32) -> u32 {
    if (bits >> 31) != 0 {
        return 0;
    }
    let exp = ((bits >> 23) & 0xFF).cast_signed() - 127;
    if exp < 0 {
        return 0;
    }
    if exp >= 32 {
        return u32::MAX;
    }
    let mant = (bits & 0x7F_FFFF) | 0x80_0000;
    let shift = exp.cast_unsigned();
    if shift >= 23 {
        mant << (shift - 23)
    } else {
        mant >> (23 - shift)
    }
}

pub(crate) fn f32_bits_to_i32(bits: u32) -> i32 {
    if (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 {
        return 0;
    }
    let mag = f32_bits_to_u32(bits & 0x7FFF_FFFF);
    if (bits >> 31) != 0 {
        if mag >= i32::MIN.unsigned_abs() {
            i32::MIN
        } else {
            -mag.cast_signed()
        }
    } else {
        i32::try_from(mag).unwrap_or(i32::MAX)
    }
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x3FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut shift = 0u32;
            let mut m = frac;
            while (m & 0x400) == 0 {
                m <<= 1;
                shift += 1;
            }
            sign | ((127 - 15 - shift) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

pub(crate) fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = as_u16(u64::from((bits >> 16) & 0x8000));
    let exp = ((bits >> 23) & 0xFF).cast_signed() - 112;
    let frac = bits & 0x7F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | (as_u16(u64::from(exp.cast_unsigned())) << 10) | as_u16(u64::from(frac >> 13))
    }
}
