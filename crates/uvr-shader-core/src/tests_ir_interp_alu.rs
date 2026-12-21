// SPDX-License-Identifier: MIT

use crate::ir::{BinaryOp, ComparePredicate, IrType, ScalarType, UnaryOp};
use crate::tests_ir_interp_ops::{
    InterpValue, i64_bits, interp_is_int, interp_is_signed, interp_lanes, interp_mask,
    interp_scalar, interp_width, sext,
};

fn ref_f32_bin(op: BinaryOp, a: f32, b: f32) -> Option<f32> {
    Some(match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Rem => a % b,
        BinaryOp::Min => {
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else if b < a {
                b
            } else {
                a
            }
        }
        BinaryOp::Max => {
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else if a < b {
                b
            } else {
                a
            }
        }
        BinaryOp::MulLegacy => {
            if a == 0.0 || b == 0.0 {
                0.0
            } else {
                a * b
            }
        }
        _ => return None,
    })
}

fn ref_f64_bin(op: BinaryOp, a: f64, b: f64) -> Option<f64> {
    Some(match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Rem => a % b,
        BinaryOp::Min => {
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else if b < a {
                b
            } else {
                a
            }
        }
        BinaryOp::Max => {
            if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else if a < b {
                b
            } else {
                a
            }
        }
        BinaryOp::MulLegacy => {
            if a == 0.0 || b == 0.0 {
                0.0
            } else {
                a * b
            }
        }
        _ => return None,
    })
}

fn ref_int_bin(op: BinaryOp, s: ScalarType, lhs: u64, rhs: u64) -> Option<u64> {
    let width = interp_width(s);
    let mask = interp_mask(s);
    let a = lhs & mask;
    let b = rhs & mask;
    let signed = interp_is_signed(s);
    match op {
        BinaryOp::Add => Some(a.wrapping_add(b) & mask),
        BinaryOp::Sub => Some(a.wrapping_sub(b) & mask),
        BinaryOp::Mul => Some(a.wrapping_mul(b) & mask),
        BinaryOp::MulHigh => {
            let low = if signed {
                let p = i128::from(sext(a, width))
                    .wrapping_mul(i128::from(sext(b, width)))
                    .wrapping_shr(width);
                u64::from_ne_bytes(p.to_ne_bytes()[0..8].try_into().ok()?)
            } else {
                let p = u128::from(a)
                    .wrapping_mul(u128::from(b))
                    .wrapping_shr(width);
                u64::from_ne_bytes(p.to_ne_bytes()[0..8].try_into().ok()?)
            };
            Some(low & mask)
        }
        BinaryOp::Div | BinaryOp::Rem => {
            if b == 0 {
                return None;
            }
            if signed {
                let sa = sext(a, width);
                let sb = sext(b, width);
                let min_s = sext(1u64 << (width - 1), width);
                if sa == min_s && sb == -1 {
                    return None;
                }
                let r = if op == BinaryOp::Div {
                    sa / sb
                } else {
                    sa % sb
                };
                Some(i64_bits(r, mask))
            } else {
                let r = if op == BinaryOp::Div { a / b } else { a % b };
                Some(r & mask)
            }
        }
        BinaryOp::Min | BinaryOp::Max => {
            if signed {
                let (sa, sb) = (sext(a, width), sext(b, width));
                let r = if op == BinaryOp::Min {
                    sa.min(sb)
                } else {
                    sa.max(sb)
                };
                Some(i64_bits(r, mask))
            } else {
                let r = if op == BinaryOp::Min {
                    a.min(b)
                } else {
                    a.max(b)
                };
                Some(r & mask)
            }
        }
        BinaryOp::BitAnd => Some((a & b) & mask),
        BinaryOp::BitOr => Some((a | b) & mask),
        BinaryOp::BitXor => Some((a ^ b) & mask),
        BinaryOp::Shl => {
            let sh = u32::try_from(b).ok()?;
            (sh < width).then(|| a.wrapping_shl(sh) & mask)
        }
        BinaryOp::ShrLogical => {
            let sh = u32::try_from(b).ok()?;
            (sh < width).then(|| a.wrapping_shr(sh) & mask)
        }
        BinaryOp::ShrArith => {
            let sh = u32::try_from(b).ok()?;
            (sh < width).then(|| i64_bits(sext(a, width).wrapping_shr(sh), mask))
        }
        BinaryOp::MulLegacy => None,
    }
}

pub(crate) fn ref_eval_unary(op: UnaryOp, val: InterpValue) -> Option<InterpValue> {
    let s = interp_scalar(val.ty)?;
    let count = usize::from(interp_lanes(val.ty)?);
    let mask = interp_mask(s);
    let width = interp_width(s);
    let mut lanes = [0u64; 4];
    for (slot, &src) in lanes.iter_mut().zip(val.lanes.iter()).take(count) {
        let v = src & mask;
        *slot = match s {
            ScalarType::Bool => match op {
                UnaryOp::Not => v ^ 1,
                _ => return None,
            },
            ScalarType::F32 => {
                let f = f32::from_bits(u32::try_from(v).ok()?);
                let out = match op {
                    UnaryOp::Neg => -f,
                    UnaryOp::Abs => f.abs(),
                    UnaryOp::Floor => f.floor(),
                    UnaryOp::Ceil => f.ceil(),
                    UnaryOp::Trunc => f.trunc(),
                    UnaryOp::RoundEven => f.round_ties_even(),
                    UnaryOp::Fract => f - f.floor(),
                    UnaryOp::Saturate => f.clamp(0.0, 1.0),
                    _ => return None,
                };
                u64::from(out.to_bits())
            }
            ScalarType::F64 => {
                let f = f64::from_bits(v);
                let out = match op {
                    UnaryOp::Neg => -f,
                    UnaryOp::Abs => f.abs(),
                    UnaryOp::Floor => f.floor(),
                    UnaryOp::Ceil => f.ceil(),
                    UnaryOp::Trunc => f.trunc(),
                    UnaryOp::RoundEven => f.round_ties_even(),
                    UnaryOp::Fract => f - f.floor(),
                    UnaryOp::Saturate => f.clamp(0.0, 1.0),
                    _ => return None,
                };
                out.to_bits()
            }
            _ if interp_is_int(s) => match op {
                UnaryOp::Neg => 0u64.wrapping_sub(v) & mask,
                UnaryOp::Abs => i64_bits(sext(v, width).wrapping_abs(), mask),
                UnaryOp::Not => (!v) & mask,
                UnaryOp::BitCount => u64::from(v.count_ones()) & mask,
                UnaryOp::BitReverse => v.reverse_bits().wrapping_shr(64 - width) & mask,
                UnaryOp::FindLsb => {
                    if v == 0 {
                        mask
                    } else {
                        u64::from(v.trailing_zeros()) & mask
                    }
                }
                UnaryOp::FindMsb => {
                    if interp_is_signed(s) {
                        let sv = sext(v, width);
                        if sv == 0 || sv == -1 {
                            mask
                        } else {
                            let eff = if sv < 0 { (!v) & mask } else { v };
                            u64::from(width - 1 - (eff.leading_zeros() - (64 - width))) & mask
                        }
                    } else if v == 0 {
                        mask
                    } else {
                        u64::from(width - 1 - (v.leading_zeros() - (64 - width))) & mask
                    }
                }
                UnaryOp::Clz => {
                    if v == 0 {
                        mask
                    } else {
                        u64::from(v.leading_zeros() - (64 - width)) & mask
                    }
                }
                _ => return None,
            },
            _ => return None,
        };
    }
    Some(InterpValue { ty: val.ty, lanes })
}

pub(crate) fn ref_eval_binary(
    op: BinaryOp,
    lhs: InterpValue,
    rhs: InterpValue,
) -> Option<InterpValue> {
    if lhs.ty != rhs.ty {
        return None;
    }
    let s = interp_scalar(lhs.ty)?;
    let count = usize::from(interp_lanes(lhs.ty)?);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(count) {
        *slot = match s {
            ScalarType::Bool => match op {
                BinaryOp::BitAnd => (lhs.lanes[i] & rhs.lanes[i]) & 1,
                BinaryOp::BitOr => (lhs.lanes[i] | rhs.lanes[i]) & 1,
                BinaryOp::BitXor => (lhs.lanes[i] ^ rhs.lanes[i]) & 1,
                _ => return None,
            },
            ScalarType::F32 => {
                let a = f32::from_bits(u32::try_from(lhs.lanes[i] & 0xFFFF_FFFF).ok()?);
                let b = f32::from_bits(u32::try_from(rhs.lanes[i] & 0xFFFF_FFFF).ok()?);
                u64::from(ref_f32_bin(op, a, b)?.to_bits())
            }
            ScalarType::F64 => {
                let a = f64::from_bits(lhs.lanes[i]);
                let b = f64::from_bits(rhs.lanes[i]);
                ref_f64_bin(op, a, b)?.to_bits()
            }
            _ if interp_is_int(s) => ref_int_bin(op, s, lhs.lanes[i], rhs.lanes[i])?,
            _ => return None,
        };
    }
    Some(InterpValue { ty: lhs.ty, lanes })
}

pub(crate) fn ref_eval_fma(a: InterpValue, b: InterpValue, c: InterpValue) -> Option<InterpValue> {
    if a.ty != b.ty || a.ty != c.ty {
        return None;
    }
    let s = interp_scalar(a.ty)?;
    let count = usize::from(interp_lanes(a.ty)?);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(count) {
        *slot = match s {
            ScalarType::F32 => {
                let fa = f32::from_bits(u32::try_from(a.lanes[i] & 0xFFFF_FFFF).ok()?);
                let fb = f32::from_bits(u32::try_from(b.lanes[i] & 0xFFFF_FFFF).ok()?);
                let fc = f32::from_bits(u32::try_from(c.lanes[i] & 0xFFFF_FFFF).ok()?);
                u64::from(fa.mul_add(fb, fc).to_bits())
            }
            ScalarType::F64 => {
                let fa = f64::from_bits(a.lanes[i]);
                let fb = f64::from_bits(b.lanes[i]);
                let fc = f64::from_bits(c.lanes[i]);
                fa.mul_add(fb, fc).to_bits()
            }
            _ => return None,
        };
    }
    Some(InterpValue { ty: a.ty, lanes })
}

pub(crate) fn ref_eval_compare(
    pred: ComparePredicate,
    lhs: InterpValue,
    rhs: InterpValue,
    res_ty: IrType,
) -> Option<InterpValue> {
    use std::cmp::Ordering::{Equal, Greater, Less};
    if lhs.ty != rhs.ty {
        return None;
    }
    let s = interp_scalar(lhs.ty)?;
    let count = usize::from(interp_lanes(lhs.ty)?);
    let width = interp_width(s);
    let mask = interp_mask(s);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(count) {
        let a = lhs.lanes[i] & mask;
        let b = rhs.lanes[i] & mask;
        let ord = match s {
            ScalarType::F32 => {
                let fa = f32::from_bits(u32::try_from(a).ok()?);
                let fb = f32::from_bits(u32::try_from(b).ok()?);
                fa.partial_cmp(&fb)
            }
            ScalarType::F64 => f64::from_bits(a).partial_cmp(&f64::from_bits(b)),
            _ if interp_is_signed(s) => Some(sext(a, width).cmp(&sext(b, width))),
            _ => Some(a.cmp(&b)),
        };
        let bit = match pred {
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
        };
        *slot = u64::from(bit);
    }
    Some(InterpValue { ty: res_ty, lanes })
}
