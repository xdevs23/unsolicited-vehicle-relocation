// SPDX-License-Identifier: MIT

use rustc_hash::FxHashSet;
use uvr_shader_core::{BinaryOp, InterpolationMode, IrInst, IrOp, ScalarType, SubgroupOp, ValueId};

use crate::texel_numeric::{
    Evidence, NumericUse, assembles_half_float, discards_half_exponent, integer_binary_evidence,
    is_bitwise, is_float, is_float_bit_add_sub, is_half_field_extract, is_half_field_shift,
    is_half_subnormal, is_plausible_float, is_shift, is_subnormal, merges_float_field, ordered_use,
    shifts_float_field, unary_evidence,
};
use crate::texel_walk::{RegisterBits, ValueDefs, is_packed_16bit_vector, scalar_of};

fn classify_constant(scalar: ScalarType, bits: u64, taken: RegisterBits) -> Option<Evidence> {
    let bits = u32::try_from(bits).ok()?;
    let numeric = match taken {
        RegisterBits::All if scalar != ScalarType::F16 => {
            if is_subnormal(bits) {
                NumericUse::Integer
            } else if is_plausible_float(bits) {
                NumericUse::Float
            } else {
                return None;
            }
        }
        _ => {
            let lane = if taken == RegisterBits::All {
                RegisterBits::Low
            } else {
                taken
            };
            return is_half_subnormal(lane.select(bits)).then(|| NumericUse::Integer.suggestive());
        }
    };
    Some(numeric.suggestive())
}

fn classify_float_origin(op: &IrOp, scalar: ScalarType, taken: RegisterBits) -> Option<Evidence> {
    let untyped = matches!(
        op,
        IrOp::BufferLoad { .. }
            | IrOp::SharedLoad { .. }
            | IrOp::GlobalLoad { .. }
            | IrOp::LoadInput {
                interpolation: InterpolationMode::Flat,
                ..
            }
    );
    let whole = taken == RegisterBits::All || scalar == ScalarType::F16;
    (whole && !untyped).then(|| NumericUse::Float.conclusive())
}

pub(crate) fn originates_from_float(defs: &ValueDefs<'_>, starts: &[ValueId]) -> bool {
    let mut stack = starts.to_vec();
    let mut visited: FxHashSet<ValueId> = starts.iter().copied().collect();
    while let Some(val) = stack.pop() {
        let Some(inst) = defs.inst(val) else {
            continue;
        };
        let Some(scalar) = scalar_of(inst.result_type) else {
            continue;
        };
        if is_float(scalar) {
            let computed_float = matches!(
                inst.op,
                IrOp::Unary { .. }
                    | IrOp::Binary { .. }
                    | IrOp::Fma { .. }
                    | IrOp::Convert { .. }
                    | IrOp::ImageSample { .. }
                    | IrOp::ImageGather { .. }
                    | IrOp::ImageQueryLod { .. }
            );
            if computed_float {
                return true;
            }
        }
        let mut push = |next: ValueId| {
            if visited.insert(next) {
                stack.push(next);
            }
        };
        match &inst.op {
            IrOp::Bitcast { value } => push(*value),
            IrOp::Extract { vector, .. } => push(*vector),
            IrOp::Select {
                if_true, if_false, ..
            } => {
                push(*if_true);
                if !defs.masked_writes.contains(val) {
                    push(*if_false);
                }
            }
            IrOp::Phi { incoming } => {
                for &(_, value) in incoming {
                    push(value);
                }
            }
            IrOp::Binary { op, lhs, rhs }
                if !is_float(scalar)
                    && matches!(
                        op,
                        BinaryOp::Add
                            | BinaryOp::Sub
                            | BinaryOp::Min
                            | BinaryOp::Max
                            | BinaryOp::ShrArith
                            | BinaryOp::ShrLogical
                            | BinaryOp::Shl
                            | BinaryOp::BitAnd
                            | BinaryOp::BitOr
                            | BinaryOp::BitXor
                    ) =>
            {
                push(*lhs);
                if matches!(
                    op,
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Min | BinaryOp::Max
                ) {
                    push(*rhs);
                }
            }
            _ => {}
        }
    }
    false
}

fn classify_half_integer_result(
    defs: &ValueDefs<'_>,
    op: BinaryOp,
    scalar: ScalarType,
    (lhs, rhs): (ValueId, ValueId),
    taken: RegisterBits,
) -> Option<Evidence> {
    if is_shift(op) {
        let shift = defs.constant(rhs);
        if shift.is_some_and(|amount| is_half_field_shift(taken, amount)) {
            return Some(NumericUse::Float.conclusive());
        }
        return match op {
            BinaryOp::ShrArith => {
                if taken == RegisterBits::Low && shift.is_some_and(|amount| amount >= 16) {
                    None
                } else {
                    Some(NumericUse::Signed.conclusive())
                }
            }
            _ => Some(NumericUse::Unsigned.suggestive()),
        };
    }
    if is_bitwise(op)
        && [lhs, rhs].into_iter().any(|operand| {
            defs.constant(operand)
                .is_some_and(|c| assembles_half_float(op, taken.select(c)))
        })
    {
        return Some(NumericUse::Float.conclusive());
    }
    let other = if defs.constant(lhs).is_some() {
        lhs
    } else {
        rhs
    };
    if op == BinaryOp::BitAnd
        && let Some(mask) = defs.constant(other).map(|c| taken.select(c))
    {
        return (mask != 0 && discards_half_exponent(mask)).then_some(Evidence {
            numeric: NumericUse::Integer,
            conclusive: mask != 1,
        });
    }
    integer_binary_evidence(defs, op, scalar, other).map(|evidence| Evidence {
        conclusive: true,
        ..evidence
    })
}

fn classify_integer_result(
    defs: &ValueDefs<'_>,
    op: BinaryOp,
    scalar: ScalarType,
    (lhs, rhs): (ValueId, ValueId),
    taken: RegisterBits,
) -> Option<Evidence> {
    if taken != RegisterBits::All {
        return classify_half_integer_result(defs, op, scalar, (lhs, rhs), taken);
    }
    let assembles_float = match op {
        BinaryOp::Shl | BinaryOp::ShrLogical | BinaryOp::ShrArith => shifts_float_field(defs, rhs),
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => [lhs, rhs]
            .iter()
            .any(|&operand| merges_float_field(defs, op, operand)),
        BinaryOp::Add | BinaryOp::Sub => is_float_bit_add_sub(defs, op, lhs, rhs),
        _ => false,
    };
    if assembles_float {
        return Some(NumericUse::Float.conclusive());
    }
    let feeds_from_float = matches!(
        op,
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::ShrArith | BinaryOp::ShrLogical | BinaryOp::Shl
    ) && (originates_from_float(defs, &[lhs])
        || (matches!(op, BinaryOp::Add | BinaryOp::Sub) && originates_from_float(defs, &[rhs])));
    if feeds_from_float {
        return Some(NumericUse::Float.conclusive());
    }
    let other = if defs.constant(lhs).is_some() {
        lhs
    } else {
        rhs
    };
    let evidence = integer_binary_evidence(defs, op, scalar, other)?;
    Some(Evidence {
        conclusive: op != BinaryOp::BitAnd || evidence.conclusive,
        ..evidence
    })
}

pub(crate) fn classify_origin(
    defs: &ValueDefs<'_>,
    inst: &IrInst,
    taken: RegisterBits,
) -> Option<Evidence> {
    if let IrOp::Extract { vector, .. } = inst.op {
        return classify_origin(defs, defs.inst(vector)?, taken);
    }
    let scalar = scalar_of(inst.result_type)?;
    match inst.op {
        IrOp::Const { bits } => classify_constant(scalar, bits, taken),
        IrOp::Bitcast { value }
            if taken == RegisterBits::All
                && defs
                    .inst(value)
                    .is_some_and(|src| is_packed_16bit_vector(src.result_type)) =>
        {
            Some(NumericUse::Unsigned.conclusive())
        }
        ref op if is_float(scalar) => classify_float_origin(op, scalar, taken),
        IrOp::Binary { op, lhs, rhs } => {
            classify_integer_result(defs, op, scalar, (lhs, rhs), taken)
        }
        IrOp::Unary { op, .. } => unary_evidence(op, scalar),
        IrOp::Convert { value } => {
            let src_scalar = defs.scalar(value)?;
            if is_float(src_scalar) {
                ordered_use(scalar).map(NumericUse::conclusive)
            } else if taken == RegisterBits::All
                && matches!(src_scalar, ScalarType::U16 | ScalarType::I16)
            {
                Some(NumericUse::Unsigned.conclusive())
            } else {
                None
            }
        }
        IrOp::BitFieldExtract {
            offset,
            count,
            signed,
            ..
        } => {
            if taken != RegisterBits::All
                && let Some((off, cnt)) = defs.constant(offset).zip(defs.constant(count))
            {
                let lane_off = if taken == RegisterBits::High {
                    off.checked_sub(16)
                } else {
                    (off < 16).then_some(off)
                };
                if lane_off.is_some_and(|o| is_half_field_extract(o, cnt)) {
                    return Some(NumericUse::Float.conclusive());
                }
            }
            if signed {
                Some(NumericUse::Signed.conclusive())
            } else {
                Some(NumericUse::Unsigned.conclusive())
            }
        }
        IrOp::BitFieldInsert { .. } => Some(NumericUse::Integer.suggestive()),
        IrOp::ImageQuerySize { .. }
        | IrOp::LoadBuiltIn(_)
        | IrOp::Subgroup {
            op: SubgroupOp::Ballot | SubgroupOp::LaneId,
            ..
        } => Some(NumericUse::Integer.conclusive()),
        IrOp::Subgroup {
            op: SubgroupOp::Reduce(_),
            ..
        } => ordered_use(scalar).map(NumericUse::suggestive),
        _ => None,
    }
}
