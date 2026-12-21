// SPDX-License-Identifier: MIT

use crate::ir::{ComparePredicate, IrType, ScalarType};
use crate::ir_cfg::{
    is_float_scalar, is_int_scalar, is_signed_int_scalar, scalar_bit_width, type_lanes, type_scalar,
};
use crate::ir_const_eval::{ConstValue, i64_to_bits, scalar_mask, sign_extend};
use crate::ir_const_float::{encode_u64_to_ieee_float, eval_float_compare, eval_float_to_int};

fn extract_field_bounds(
    ty: IrType,
    offset: ConstValue,
    count: ConstValue,
) -> Option<(u32, u64, u32, u32)> {
    let scalar = type_scalar(ty)?;
    if !is_int_scalar(scalar) {
        return None;
    }
    let width = scalar_bit_width(scalar);
    let mask = scalar_mask(scalar);
    let off = u32::try_from(offset.as_u64()?).ok()?;
    let cnt = u32::try_from(count.as_u64()?).ok()?;
    Some((width, mask, off, cnt))
}

pub(crate) fn eval_bitfield_extract(
    val: ConstValue,
    offset: ConstValue,
    count: ConstValue,
    signed: bool,
) -> Option<ConstValue> {
    let (width, mask, off, cnt) = extract_field_bounds(val.ty, offset, count)?;
    if cnt == 0 {
        return ConstValue::from_const_op(val.ty, 0);
    }
    if off >= width || cnt > width || off.saturating_add(cnt) > width {
        return None;
    }
    let field_mask = if cnt == 64 {
        u64::MAX
    } else {
        (1u64 << cnt) - 1
    };
    let lane_count = usize::from(type_lanes(val.ty)?);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(lane_count) {
        let extracted = (val.lanes[i] >> off) & field_mask;
        *slot = if signed {
            i64_to_bits(sign_extend(extracted, cnt), mask)
        } else {
            extracted & mask
        };
    }
    Some(ConstValue { ty: val.ty, lanes })
}

pub(crate) fn eval_bitfield_insert(
    base: ConstValue,
    insert: ConstValue,
    offset: ConstValue,
    count: ConstValue,
) -> Option<ConstValue> {
    if base.ty != insert.ty {
        return None;
    }
    let (width, mask, off, cnt) = extract_field_bounds(base.ty, offset, count)?;
    if cnt == 0 {
        return Some(base);
    }
    if off >= width || cnt > width || off.saturating_add(cnt) > width {
        return None;
    }
    let field_mask = if cnt == 64 {
        u64::MAX
    } else {
        (1u64 << cnt) - 1
    };
    let shifted_mask = (field_mask << off) & mask;
    let lane_count = usize::from(type_lanes(base.ty)?);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(lane_count) {
        let ins_bits = ((insert.lanes[i] & field_mask) << off) & mask;
        *slot = ((base.lanes[i] & !shifted_mask) | ins_bits) & mask;
    }
    Some(ConstValue { ty: base.ty, lanes })
}

pub(crate) fn eval_compare(
    pred: ComparePredicate,
    lhs: ConstValue,
    rhs: ConstValue,
    res_ty: IrType,
) -> Option<ConstValue> {
    if lhs.ty != rhs.ty {
        return None;
    }
    let scalar = type_scalar(lhs.ty)?;
    let count = usize::from(type_lanes(lhs.ty)?);
    let width = scalar_bit_width(scalar);
    let mask = scalar_mask(scalar);
    let signed = is_signed_int_scalar(scalar);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(count) {
        let a = lhs.lanes[i] & mask;
        let b = rhs.lanes[i] & mask;
        let bit = if is_float_scalar(scalar) {
            eval_float_compare(pred, scalar, a, b)?
        } else if scalar == ScalarType::Bool {
            match pred {
                ComparePredicate::Eq
                | ComparePredicate::OrderedEq
                | ComparePredicate::UnorderedEq => a == b,
                ComparePredicate::Ne
                | ComparePredicate::OrderedNe
                | ComparePredicate::UnorderedNe => a != b,
                _ => return None,
            }
        } else if signed {
            let sa = sign_extend(a, width);
            let sb = sign_extend(b, width);
            compare_ord(pred, sa.cmp(&sb))
        } else {
            compare_ord(pred, a.cmp(&b))
        };
        *slot = u64::from(bit);
    }
    Some(ConstValue { ty: res_ty, lanes })
}

const fn compare_ord(pred: ComparePredicate, ord: std::cmp::Ordering) -> bool {
    use std::cmp::Ordering::{Equal, Greater, Less};
    match pred {
        ComparePredicate::Eq | ComparePredicate::OrderedEq | ComparePredicate::UnorderedEq => {
            matches!(ord, Equal)
        }
        ComparePredicate::Ne | ComparePredicate::OrderedNe | ComparePredicate::UnorderedNe => {
            !matches!(ord, Equal)
        }
        ComparePredicate::Lt | ComparePredicate::OrderedLt | ComparePredicate::UnorderedLt => {
            matches!(ord, Less)
        }
        ComparePredicate::Le | ComparePredicate::OrderedLe | ComparePredicate::UnorderedLe => {
            matches!(ord, Less | Equal)
        }
        ComparePredicate::Gt | ComparePredicate::OrderedGt | ComparePredicate::UnorderedGt => {
            matches!(ord, Greater)
        }
        ComparePredicate::Ge | ComparePredicate::OrderedGe | ComparePredicate::UnorderedGe => {
            matches!(ord, Greater | Equal)
        }
    }
}

pub(crate) fn eval_select(
    cond: ConstValue,
    if_true: ConstValue,
    if_false: ConstValue,
) -> Option<ConstValue> {
    if if_true.ty != if_false.ty {
        return None;
    }
    let count = usize::from(type_lanes(if_true.ty)?);
    let cond_scalar = cond.ty == IrType::Scalar(ScalarType::Bool);
    let mut lanes = [0u64; 4];
    for (i, slot) in lanes.iter_mut().enumerate().take(count) {
        let take_true = (cond.lanes[if cond_scalar { 0 } else { i }] & 1) != 0;
        *slot = if take_true {
            if_true.lanes[i]
        } else {
            if_false.lanes[i]
        };
    }
    Some(ConstValue {
        ty: if_true.ty,
        lanes,
    })
}

pub(crate) fn eval_convert(val: ConstValue, dst_ty: IrType) -> Option<ConstValue> {
    let (src_s, dst_s) = (type_scalar(val.ty)?, type_scalar(dst_ty)?);
    if src_s == ScalarType::Bool || dst_s == ScalarType::Bool {
        return None;
    }
    if val.ty == dst_ty {
        return Some(val);
    }
    let count = usize::from(type_lanes(val.ty)?);
    if type_lanes(dst_ty)? != type_lanes(val.ty)? {
        return None;
    }
    let mut lanes = [0u64; 4];
    for (slot, &src) in lanes.iter_mut().zip(val.lanes.iter()).take(count) {
        *slot = convert_scalar(src_s, dst_s, src)?;
    }
    Some(ConstValue { ty: dst_ty, lanes })
}

fn convert_scalar(src: ScalarType, dst: ScalarType, raw_bits: u64) -> Option<u64> {
    let (src_mask, dst_mask, src_w) = (scalar_mask(src), scalar_mask(dst), scalar_bit_width(src));
    let v = raw_bits & src_mask;
    if is_int_scalar(src) && is_int_scalar(dst) {
        return Some(if is_signed_int_scalar(src) {
            i64_to_bits(sign_extend(v, src_w), dst_mask)
        } else {
            v & dst_mask
        });
    }
    if is_int_scalar(src) && matches!(dst, ScalarType::F32 | ScalarType::F64) {
        let (sign, mag) = if is_signed_int_scalar(src) {
            let sv = sign_extend(v, src_w);
            (sv < 0, sv.unsigned_abs())
        } else {
            (false, v)
        };
        let (exp_bias, mant_bits) = if dst == ScalarType::F32 {
            (127, 23)
        } else {
            (1023, 52)
        };
        return Some(encode_u64_to_ieee_float(sign, mag, exp_bias, mant_bits));
    }
    if is_float_scalar(src) && is_int_scalar(dst) {
        return eval_float_to_int(src, scalar_bit_width(dst), is_signed_int_scalar(dst), v);
    }
    if src == ScalarType::F32 && dst == ScalarType::F64 {
        let f = f32::from_bits(u32::try_from(v).ok()?);
        return (!f.is_nan()).then(|| f64::from(f).to_bits());
    }
    None
}

pub(crate) fn eval_bitcast(val: ConstValue, dst_ty: IrType) -> Option<ConstValue> {
    if val.ty == dst_ty {
        return Some(val);
    }
    let (src_s, dst_s) = (type_scalar(val.ty)?, type_scalar(dst_ty)?);
    let (src_lanes, dst_lanes) = (
        usize::from(type_lanes(val.ty)?),
        usize::from(type_lanes(dst_ty)?),
    );
    if src_s == ScalarType::Bool || dst_s == ScalarType::Bool {
        return None;
    }
    if src_lanes == dst_lanes && scalar_bit_width(src_s) == scalar_bit_width(dst_s) {
        let dst_mask = scalar_mask(dst_s);
        let mut lanes = [0u64; 4];
        for (slot, &src) in lanes.iter_mut().zip(val.lanes.iter()).take(dst_lanes) {
            *slot = src & dst_mask;
        }
        return Some(ConstValue { ty: dst_ty, lanes });
    }
    None
}
