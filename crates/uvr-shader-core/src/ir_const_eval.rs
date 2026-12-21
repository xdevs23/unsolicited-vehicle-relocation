// SPDX-License-Identifier: MIT

use crate::ir::{BinaryOp, IrOp, IrType, ScalarType, UnaryOp, ValueId};
use crate::ir_cfg::{
    is_int_scalar, is_signed_int_scalar, scalar_bit_width, type_lanes, type_scalar,
};
pub(crate) use crate::ir_const_bits::{
    eval_bitcast, eval_bitfield_extract, eval_bitfield_insert, eval_compare, eval_convert,
    eval_select,
};
use crate::ir_const_float::{eval_float_binary, eval_float_fma, eval_float_unary};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ConstValue {
    pub ty: IrType,
    pub lanes: [u64; 4],
}

pub(crate) const fn scalar_mask(scalar: ScalarType) -> u64 {
    match scalar {
        ScalarType::Bool => 1,
        ScalarType::I16 | ScalarType::U16 | ScalarType::F16 => 0xFFFF,
        ScalarType::I32 | ScalarType::U32 | ScalarType::F32 => 0xFFFF_FFFF,
        ScalarType::I64 | ScalarType::U64 | ScalarType::F64 => u64::MAX,
    }
}

pub(crate) const fn sign_extend(bits: u64, width: u32) -> i64 {
    let shift = 64 - width;
    let shifted = bits.wrapping_shl(shift);
    i64::from_ne_bytes(shifted.to_ne_bytes()).wrapping_shr(shift)
}

pub(crate) const fn i64_to_bits(v: i64, mask: u64) -> u64 {
    u64::from_ne_bytes(v.to_ne_bytes()) & mask
}

impl ConstValue {
    pub(crate) fn from_const_op(ty: IrType, bits: u64) -> Option<Self> {
        let scalar = type_scalar(ty)?;
        let count = usize::from(type_lanes(ty)?);
        let masked = bits & scalar_mask(scalar);
        let mut lanes = [0u64; 4];
        for slot in lanes.iter_mut().take(count) {
            *slot = masked;
        }
        Some(Self { ty, lanes })
    }

    pub(crate) fn splat_bits(self) -> Option<u64> {
        let count = usize::from(type_lanes(self.ty)?);
        let first = self.lanes[0];
        if self.lanes.iter().take(count).all(|&v| v == first) {
            Some(first)
        } else {
            None
        }
    }

    pub(crate) fn as_bool(self) -> Option<bool> {
        if self.ty == IrType::Scalar(ScalarType::Bool) {
            Some((self.lanes[0] & 1) != 0)
        } else {
            None
        }
    }

    pub(crate) fn as_u64(self) -> Option<u64> {
        match self.ty {
            IrType::Scalar(s) if is_int_scalar(s) => Some(self.lanes[0] & scalar_mask(s)),
            _ => None,
        }
    }
}

fn eval_int_unary(op: UnaryOp, scalar: ScalarType, bits: u64) -> Option<u64> {
    let width = scalar_bit_width(scalar);
    let mask = scalar_mask(scalar);
    let v = bits & mask;
    let signed = is_signed_int_scalar(scalar);
    match op {
        UnaryOp::Neg => Some((0u64.wrapping_sub(v)) & mask),
        UnaryOp::Abs => {
            if signed {
                let sv = sign_extend(v, width);
                Some(i64_to_bits(sv.wrapping_abs(), mask))
            } else {
                None
            }
        }
        UnaryOp::Not => Some((!v) & mask),
        UnaryOp::BitCount => Some(u64::from(v.count_ones()) & mask),
        UnaryOp::BitReverse => {
            let rev = v.reverse_bits().wrapping_shr(64 - width);
            Some(rev & mask)
        }
        UnaryOp::FindLsb => {
            if v == 0 {
                Some(mask)
            } else {
                Some(u64::from(v.trailing_zeros()) & mask)
            }
        }
        UnaryOp::FindMsb => {
            if signed {
                let sv = sign_extend(v, width);
                if sv == 0 || sv == -1 {
                    Some(mask)
                } else {
                    let eff = if sv < 0 { (!v) & mask } else { v };
                    let leading = eff.leading_zeros() - (64 - width);
                    Some(u64::from(width - 1 - leading) & mask)
                }
            } else if v == 0 {
                Some(mask)
            } else {
                let leading = v.leading_zeros() - (64 - width);
                Some(u64::from(width - 1 - leading) & mask)
            }
        }
        UnaryOp::Clz => {
            if v == 0 {
                Some(mask)
            } else {
                let leading = v.leading_zeros() - (64 - width);
                Some(u64::from(leading) & mask)
            }
        }
        _ => None,
    }
}

fn eval_int_binary(op: BinaryOp, scalar: ScalarType, lhs: u64, rhs: u64) -> Option<u64> {
    let width = scalar_bit_width(scalar);
    let mask = scalar_mask(scalar);
    let a = lhs & mask;
    let b = rhs & mask;
    let signed = is_signed_int_scalar(scalar);
    match op {
        BinaryOp::Add => Some(a.wrapping_add(b) & mask),
        BinaryOp::Sub => Some(a.wrapping_sub(b) & mask),
        BinaryOp::Mul => Some(a.wrapping_mul(b) & mask),
        BinaryOp::MulHigh => {
            if signed {
                let sa = i128::from(sign_extend(a, width));
                let sb = i128::from(sign_extend(b, width));
                let prod = sa.wrapping_mul(sb).wrapping_shr(width);
                let low = u64::from_ne_bytes(prod.to_ne_bytes()[0..8].try_into().ok()?);
                Some(low & mask)
            } else {
                let prod = u128::from(a)
                    .wrapping_mul(u128::from(b))
                    .wrapping_shr(width);
                let low = u64::from_ne_bytes(prod.to_ne_bytes()[0..8].try_into().ok()?);
                Some(low & mask)
            }
        }
        BinaryOp::Div | BinaryOp::Rem => {
            if b == 0 {
                return None;
            }
            if signed {
                let sa = sign_extend(a, width);
                let sb = sign_extend(b, width);
                let min_val = sign_extend(1u64 << (width - 1), width);
                if sa == min_val && sb == -1 {
                    return None;
                }
                let res = if op == BinaryOp::Div {
                    sa / sb
                } else {
                    sa % sb
                };
                Some(i64_to_bits(res, mask))
            } else {
                let res = if op == BinaryOp::Div { a / b } else { a % b };
                Some(res & mask)
            }
        }
        BinaryOp::Min | BinaryOp::Max => {
            if signed {
                let sa = sign_extend(a, width);
                let sb = sign_extend(b, width);
                let res = if op == BinaryOp::Min {
                    sa.min(sb)
                } else {
                    sa.max(sb)
                };
                Some(i64_to_bits(res, mask))
            } else {
                let res = if op == BinaryOp::Min {
                    a.min(b)
                } else {
                    a.max(b)
                };
                Some(res & mask)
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
            if sh >= width {
                return None;
            }
            let sa = sign_extend(a, width);
            Some(i64_to_bits(sa.wrapping_shr(sh), mask))
        }
        BinaryOp::MulLegacy => None,
    }
}

pub(crate) fn eval_unary(op: UnaryOp, val: ConstValue) -> Option<ConstValue> {
    let scalar = type_scalar(val.ty)?;
    let count = usize::from(type_lanes(val.ty)?);
    let mut lanes = [0u64; 4];
    for (dst, &src) in lanes.iter_mut().zip(val.lanes.iter()).take(count) {
        *dst = if scalar == ScalarType::Bool {
            match op {
                UnaryOp::Not => (src & 1) ^ 1,
                _ => return None,
            }
        } else if is_int_scalar(scalar) {
            eval_int_unary(op, scalar, src)?
        } else {
            eval_float_unary(op, scalar, src)?
        };
    }
    Some(ConstValue { ty: val.ty, lanes })
}

pub(crate) fn eval_binary(op: BinaryOp, lhs: ConstValue, rhs: ConstValue) -> Option<ConstValue> {
    if lhs.ty != rhs.ty {
        return None;
    }
    let scalar = type_scalar(lhs.ty)?;
    let count = usize::from(type_lanes(lhs.ty)?);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(count) {
        let a = lhs.lanes[i];
        let b = rhs.lanes[i];
        *slot = if scalar == ScalarType::Bool {
            match op {
                BinaryOp::BitAnd => (a & b) & 1,
                BinaryOp::BitOr => (a | b) & 1,
                BinaryOp::BitXor => (a ^ b) & 1,
                _ => return None,
            }
        } else if is_int_scalar(scalar) {
            eval_int_binary(op, scalar, a, b)?
        } else {
            eval_float_binary(op, scalar, a, b)?
        };
    }
    Some(ConstValue { ty: lhs.ty, lanes })
}

pub(crate) fn eval_fma(a: ConstValue, b: ConstValue, c: ConstValue) -> Option<ConstValue> {
    if a.ty != b.ty || a.ty != c.ty {
        return None;
    }
    let scalar = type_scalar(a.ty)?;
    let count = usize::from(type_lanes(a.ty)?);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(count) {
        *slot = eval_float_fma(scalar, a.lanes[i], b.lanes[i], c.lanes[i])?;
    }
    Some(ConstValue { ty: a.ty, lanes })
}

pub(crate) fn eval_const_op(
    op: &IrOp,
    result_type: IrType,
    lookup: impl Fn(ValueId) -> Option<ConstValue>,
) -> Option<ConstValue> {
    match op {
        IrOp::Const { bits } => ConstValue::from_const_op(result_type, *bits),
        IrOp::Unary { op: uop, value } => eval_unary(*uop, lookup(*value)?),
        IrOp::Binary { op: bop, lhs, rhs } => eval_binary(*bop, lookup(*lhs)?, lookup(*rhs)?),
        IrOp::Fma { a, b, c } => eval_fma(lookup(*a)?, lookup(*b)?, lookup(*c)?),
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        } => eval_bitfield_extract(lookup(*value)?, lookup(*offset)?, lookup(*count)?, *signed),
        IrOp::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => eval_bitfield_insert(
            lookup(*base)?,
            lookup(*insert)?,
            lookup(*offset)?,
            lookup(*count)?,
        ),
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => eval_compare(*predicate, lookup(*lhs)?, lookup(*rhs)?, result_type),
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => eval_select(lookup(*cond)?, lookup(*if_true)?, lookup(*if_false)?),
        IrOp::Convert { value } => eval_convert(lookup(*value)?, result_type),
        IrOp::Bitcast { value } => eval_bitcast(lookup(*value)?, result_type),
        IrOp::Construct { elements } => {
            let mut lanes = [0u64; 4];
            for (slot, &elem) in lanes.iter_mut().zip(elements.iter()) {
                *slot = lookup(elem)?.lanes[0];
            }
            Some(ConstValue {
                ty: result_type,
                lanes,
            })
        }
        IrOp::Extract { vector, index } => {
            let vec_val = lookup(*vector)?;
            let idx = usize::try_from(*index).ok()?;
            let mut lanes = [0u64; 4];
            lanes[0] = *vec_val.lanes.get(idx)?;
            Some(ConstValue {
                ty: result_type,
                lanes,
            })
        }
        IrOp::Insert {
            vector,
            element,
            index,
        } => {
            let mut vec_val = lookup(*vector)?;
            let elem_val = lookup(*element)?;
            let idx = usize::try_from(*index).ok()?;
            *vec_val.lanes.get_mut(idx)? = elem_val.lanes[0];
            Some(vec_val)
        }
        _ => None,
    }
}
