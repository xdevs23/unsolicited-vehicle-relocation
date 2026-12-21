// SPDX-License-Identifier: MIT

use std::ops::{Add, Div, Mul, Rem, Sub};

use crate::ir::{BinaryOp, ComparePredicate, ScalarType, UnaryOp};

trait IeeeFloat:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Rem<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    const SIGN_BIT: u64;
    const ABS_MASK: u64;

    fn from_raw(bits: u64) -> Option<Self>;
    fn to_raw(self) -> u64;
    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn trunc(self) -> Self;
    fn round_ties_even(self) -> Self;
    fn clamp_unit(self) -> Self;
    fn fma(self, b: Self, c: Self) -> Self;
}

impl IeeeFloat for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const SIGN_BIT: u64 = 0x8000_0000;
    const ABS_MASK: u64 = 0x7FFF_FFFF;

    fn from_raw(bits: u64) -> Option<Self> {
        u32::try_from(bits & 0xFFFF_FFFF).ok().map(Self::from_bits)
    }

    fn to_raw(self) -> u64 {
        u64::from(self.to_bits())
    }

    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }

    fn is_finite(self) -> bool {
        Self::is_finite(self)
    }

    fn floor(self) -> Self {
        Self::floor(self)
    }

    fn ceil(self) -> Self {
        Self::ceil(self)
    }

    fn trunc(self) -> Self {
        Self::trunc(self)
    }

    fn round_ties_even(self) -> Self {
        Self::round_ties_even(self)
    }

    fn clamp_unit(self) -> Self {
        Self::clamp(self, Self::ZERO, Self::ONE)
    }

    fn fma(self, b: Self, c: Self) -> Self {
        Self::mul_add(self, b, c)
    }
}

impl IeeeFloat for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const SIGN_BIT: u64 = 0x8000_0000_0000_0000;
    const ABS_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;

    fn from_raw(bits: u64) -> Option<Self> {
        Some(Self::from_bits(bits))
    }

    fn to_raw(self) -> u64 {
        self.to_bits()
    }

    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }

    fn is_finite(self) -> bool {
        Self::is_finite(self)
    }

    fn floor(self) -> Self {
        Self::floor(self)
    }

    fn ceil(self) -> Self {
        Self::ceil(self)
    }

    fn trunc(self) -> Self {
        Self::trunc(self)
    }

    fn round_ties_even(self) -> Self {
        Self::round_ties_even(self)
    }

    fn clamp_unit(self) -> Self {
        Self::clamp(self, Self::ZERO, Self::ONE)
    }

    fn fma(self, b: Self, c: Self) -> Self {
        Self::mul_add(self, b, c)
    }
}

fn eval_ieee_unary<F: IeeeFloat>(op: UnaryOp, bits: u64) -> Option<u64> {
    let raw = bits & (F::SIGN_BIT | F::ABS_MASK);
    match op {
        UnaryOp::Neg => Some(raw ^ F::SIGN_BIT),
        UnaryOp::Abs => Some(raw & F::ABS_MASK),
        UnaryOp::Floor => {
            let v = F::from_raw(raw)?;
            (!v.is_nan()).then(|| v.floor().to_raw())
        }
        UnaryOp::Ceil => {
            let v = F::from_raw(raw)?;
            (!v.is_nan()).then(|| v.ceil().to_raw())
        }
        UnaryOp::Trunc => {
            let v = F::from_raw(raw)?;
            (!v.is_nan()).then(|| v.trunc().to_raw())
        }
        UnaryOp::RoundEven => {
            let v = F::from_raw(raw)?;
            (!v.is_nan()).then(|| v.round_ties_even().to_raw())
        }
        UnaryOp::Fract => {
            let v = F::from_raw(raw)?;
            if !v.is_finite() {
                return None;
            }
            let res = v - v.floor();
            (!res.is_nan()).then(|| res.to_raw())
        }
        UnaryOp::Saturate => {
            let v = F::from_raw(raw)?;
            if v.is_nan() || raw == F::SIGN_BIT {
                None
            } else {
                Some(v.clamp_unit().to_raw())
            }
        }
        _ => None,
    }
}

fn eval_ieee_binary<F: IeeeFloat>(op: BinaryOp, lhs: u64, rhs: u64) -> Option<u64> {
    let a = F::from_raw(lhs)?;
    let b = F::from_raw(rhs)?;
    let res = match op {
        BinaryOp::Min | BinaryOp::Max => {
            if a.is_nan() && b.is_nan() {
                return None;
            }
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else if a == F::ZERO && b == F::ZERO && a.to_raw() != b.to_raw() {
                return None;
            } else if (op == BinaryOp::Min && a < b) || (op == BinaryOp::Max && a > b) {
                a
            } else {
                b
            }
        }
        BinaryOp::MulLegacy => {
            if a == F::ZERO || b == F::ZERO {
                F::ZERO
            } else if a.is_nan() || b.is_nan() {
                return None;
            } else {
                let prod = a * b;
                if prod.is_nan() {
                    return None;
                }
                prod
            }
        }
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem => {
            if a.is_nan() || b.is_nan() {
                return None;
            }
            let out = match op {
                BinaryOp::Add => a + b,
                BinaryOp::Sub => a - b,
                BinaryOp::Mul => a * b,
                BinaryOp::Div => a / b,
                BinaryOp::Rem => a % b,
                _ => return None,
            };
            if out.is_nan() {
                return None;
            }
            out
        }
        _ => return None,
    };
    Some(res.to_raw())
}

fn eval_ieee_fma<F: IeeeFloat>(a: u64, b: u64, c: u64) -> Option<u64> {
    let fa = F::from_raw(a)?;
    let fb = F::from_raw(b)?;
    let fc = F::from_raw(c)?;
    if !fa.is_finite() || !fb.is_finite() || !fc.is_finite() {
        return None;
    }
    let res = fa.fma(fb, fc);
    res.is_finite().then(|| res.to_raw())
}

pub(crate) fn eval_float_unary(op: UnaryOp, scalar: ScalarType, bits: u64) -> Option<u64> {
    match scalar {
        ScalarType::F32 => eval_ieee_unary::<f32>(op, bits),
        ScalarType::F64 => eval_ieee_unary::<f64>(op, bits),
        _ => None,
    }
}

pub(crate) fn eval_float_binary(
    op: BinaryOp,
    scalar: ScalarType,
    lhs: u64,
    rhs: u64,
) -> Option<u64> {
    match scalar {
        ScalarType::F32 => eval_ieee_binary::<f32>(op, lhs, rhs),
        ScalarType::F64 => eval_ieee_binary::<f64>(op, lhs, rhs),
        _ => None,
    }
}

pub(crate) fn eval_float_fma(scalar: ScalarType, a: u64, b: u64, c: u64) -> Option<u64> {
    match scalar {
        ScalarType::F32 => eval_ieee_fma::<f32>(a, b, c),
        ScalarType::F64 => eval_ieee_fma::<f64>(a, b, c),
        _ => None,
    }
}

pub(crate) fn eval_float_compare(
    pred: ComparePredicate,
    scalar: ScalarType,
    lhs: u64,
    rhs: u64,
) -> Option<bool> {
    match scalar {
        ScalarType::F32 => {
            let a = f32::from_raw(lhs)?;
            let b = f32::from_raw(rhs)?;
            Some(compare_f64(pred, f64::from(a), f64::from(b)))
        }
        ScalarType::F64 => Some(compare_f64(pred, f64::from_bits(lhs), f64::from_bits(rhs))),
        _ => None,
    }
}

fn compare_f64(pred: ComparePredicate, a: f64, b: f64) -> bool {
    use std::cmp::Ordering::{Equal, Greater, Less};
    let ord = a.partial_cmp(&b);
    match pred {
        ComparePredicate::Eq | ComparePredicate::OrderedEq => matches!(ord, Some(Equal)),
        ComparePredicate::Ne | ComparePredicate::OrderedNe => {
            matches!(ord, Some(Less | Greater))
        }
        ComparePredicate::Lt | ComparePredicate::OrderedLt => matches!(ord, Some(Less)),
        ComparePredicate::Le | ComparePredicate::OrderedLe => {
            matches!(ord, Some(Less | Equal))
        }
        ComparePredicate::Gt | ComparePredicate::OrderedGt => matches!(ord, Some(Greater)),
        ComparePredicate::Ge | ComparePredicate::OrderedGe => {
            matches!(ord, Some(Greater | Equal))
        }
        ComparePredicate::UnorderedEq => matches!(ord, None | Some(Equal)),
        ComparePredicate::UnorderedNe => matches!(ord, None | Some(Less | Greater)),
        ComparePredicate::UnorderedLt => matches!(ord, None | Some(Less)),
        ComparePredicate::UnorderedLe => matches!(ord, None | Some(Less | Equal)),
        ComparePredicate::UnorderedGt => matches!(ord, None | Some(Greater)),
        ComparePredicate::UnorderedGe => matches!(ord, None | Some(Greater | Equal)),
    }
}

pub(crate) fn encode_u64_to_ieee_float(sign: bool, mag: u64, exp_bias: u32, mant_bits: u32) -> u64 {
    if mag == 0 {
        return 0;
    }
    let msb = mag.ilog2();
    let mut exp = exp_bias + msb;
    let mut mant = if msb <= mant_bits {
        mag << (mant_bits - msb)
    } else {
        let drop = msb - mant_bits;
        let shifted = mag >> drop;
        let rem_mask = (1u64 << drop) - 1;
        let rem = mag & rem_mask;
        let half = 1u64 << (drop - 1);
        let round_up = rem > half || (rem == half && (shifted & 1) == 1);
        shifted + u64::from(round_up)
    };
    let implicit_bit = 1u64 << mant_bits;
    if mant >= (implicit_bit << 1) {
        mant >>= 1;
        exp += 1;
    }
    let frac = mant & (implicit_bit - 1);
    let total_bits = if mant_bits == 23 { 32 } else { 64 };
    let sign_bit = if sign { 1u64 << (total_bits - 1) } else { 0 };
    sign_bit | (u64::from(exp) << mant_bits) | frac
}

pub(crate) fn eval_float_to_int(
    src: ScalarType,
    dst_width: u32,
    dst_signed: bool,
    bits: u64,
) -> Option<u64> {
    let f = match src {
        ScalarType::F32 => f64::from(f32::from_raw(bits)?),
        ScalarType::F64 => f64::from_bits(bits),
        _ => return None,
    };
    if !f.is_finite() {
        return None;
    }
    let trunc = f.trunc();
    let raw = trunc.to_bits();
    let neg = (raw >> 63) != 0;
    let exp_biased = u32::try_from((raw >> 52) & 0x7FF).ok()?;
    let frac = raw & ((1u64 << 52) - 1);
    if exp_biased < 1023 {
        return Some(0);
    }
    let exp = exp_biased - 1023;
    if exp >= 64 {
        return None;
    }
    let mant = (1u64 << 52) | frac;
    let mag = if exp >= 52 {
        mant.checked_shl(exp - 52)?
    } else {
        mant >> (52 - exp)
    };
    let dst_mask = if dst_width == 64 {
        u64::MAX
    } else {
        (1u64 << dst_width) - 1
    };
    if dst_signed {
        let max_pos = (1u64 << (dst_width - 1)) - 1;
        let max_neg = 1u64 << (dst_width - 1);
        if neg {
            if mag > max_neg {
                return None;
            }
            Some(0u64.wrapping_sub(mag) & dst_mask)
        } else {
            if mag > max_pos {
                return None;
            }
            Some(mag & dst_mask)
        }
    } else {
        if neg || mag > dst_mask {
            return None;
        }
        Some(mag & dst_mask)
    }
}
