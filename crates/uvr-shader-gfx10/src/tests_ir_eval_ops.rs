// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    AtomicOp, BinaryOp, BuiltInKind, ComparePredicate, IrInst, IrOp, IrType, ScalarType,
    SubgroupOp, UnaryOp, ValueId,
};

#[derive(Clone)]
pub(crate) enum EvalValue {
    Scalar(u64),
    Vector(Vec<u64>),
}

impl EvalValue {
    pub(crate) fn as_scalar(&self) -> u64 {
        match self {
            Self::Scalar(bits) => *bits,
            Self::Vector(lanes) => {
                panic!("expected scalar value, got vector of len {}", lanes.len())
            }
        }
    }
}

pub(crate) const fn as_u16(bits: u64) -> u16 {
    let [b0, b1, ..] = bits.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

pub(crate) const fn as_u32(bits: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = bits.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

pub(crate) fn as_f32(bits: u64) -> f32 {
    f32::from_bits(as_u32(bits))
}

fn f32_bits_to_u32(bits: u32) -> u32 {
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

fn f16_to_f32(bits: u16) -> f32 {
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

pub(crate) fn scalar_of(ty: IrType) -> ScalarType {
    match ty {
        IrType::Scalar(scalar) | IrType::Vector { scalar, .. } => scalar,
        IrType::Void => panic!("void has no scalar type"),
    }
}

pub(crate) fn eval_unary(op: UnaryOp, scalar: ScalarType, v: u64) -> u64 {
    match (op, scalar) {
        (UnaryOp::Not, ScalarType::Bool) => u64::from(v == 0),
        (UnaryOp::Not, ScalarType::U32) => u64::from(!as_u32(v)),
        (UnaryOp::Not, ScalarType::U64) => !v,
        (UnaryOp::BitCount, ScalarType::U32) => u64::from(as_u32(v).count_ones()),
        (UnaryOp::Abs, ScalarType::F32) => u64::from(as_f32(v).abs().to_bits()),
        (UnaryOp::Neg, ScalarType::F32) => u64::from((-as_f32(v)).to_bits()),
        (UnaryOp::Saturate, ScalarType::F32) => u64::from(as_f32(v).clamp(0.0, 1.0).to_bits()),
        (UnaryOp::Abs, ScalarType::F16) => v & 0x7FFF,
        (UnaryOp::Neg, ScalarType::F16) => (v ^ 0x8000) & 0xFFFF,
        (UnaryOp::Saturate, ScalarType::F16) => {
            u64::from(f32_to_f16(f16_to_f32(as_u16(v)).clamp(0.0, 1.0)))
        }
        other => panic!("unexpected unary op {other:?}"),
    }
}

pub(crate) fn eval_binary(op: BinaryOp, scalar: ScalarType, lhs: u64, rhs: u64) -> u64 {
    match scalar {
        ScalarType::F32 => {
            let (a, b) = (as_f32(lhs), as_f32(rhs));
            let res = match op {
                BinaryOp::Add => a + b,
                BinaryOp::Sub => a - b,
                BinaryOp::Mul => a * b,
                BinaryOp::Min => a.min(b),
                BinaryOp::Max => a.max(b),
                other => panic!("unexpected f32 binary op {other:?}"),
            };
            u64::from(res.to_bits())
        }
        ScalarType::F16 => {
            let (a, b) = (f16_to_f32(as_u16(lhs)), f16_to_f32(as_u16(rhs)));
            let res = match op {
                BinaryOp::Add => a + b,
                BinaryOp::Sub => a - b,
                BinaryOp::Min => a.min(b),
                BinaryOp::Max => a.max(b),
                BinaryOp::Mul => a * b,
                other => panic!("unexpected f16 binary op {other:?}"),
            };
            u64::from(f32_to_f16(res))
        }
        ScalarType::Bool => u64::from(match op {
            BinaryOp::BitAnd => lhs != 0 && rhs != 0,
            BinaryOp::BitOr => lhs != 0 || rhs != 0,
            other => panic!("unexpected bool binary op {other:?}"),
        }),
        ScalarType::U32 | ScalarType::I32 => {
            let (a, b) = (as_u32(lhs), as_u32(rhs));
            u64::from(match op {
                BinaryOp::Add => a.wrapping_add(b),
                BinaryOp::Sub => a.wrapping_sub(b),
                BinaryOp::Mul => a.wrapping_mul(b),
                BinaryOp::BitAnd => a & b,
                BinaryOp::BitOr => a | b,
                BinaryOp::BitXor => a ^ b,
                BinaryOp::Shl => a.wrapping_shl(b),
                BinaryOp::ShrLogical => a.wrapping_shr(b),
                BinaryOp::ShrArith => a.cast_signed().wrapping_shr(b).cast_unsigned(),
                other => panic!("unexpected 32-bit binary op {other:?}"),
            })
        }
        ScalarType::I64 => match op {
            BinaryOp::Mul => lhs.wrapping_mul(rhs),
            BinaryOp::Add => lhs.wrapping_add(rhs),
            BinaryOp::Min => lhs.cast_signed().min(rhs.cast_signed()).cast_unsigned(),
            BinaryOp::Max => lhs.cast_signed().max(rhs.cast_signed()).cast_unsigned(),
            BinaryOp::ShrArith => lhs.cast_signed().wrapping_shr(as_u32(rhs)).cast_unsigned(),
            other => panic!("unexpected 64-bit signed binary op {other:?}"),
        },
        ScalarType::U64 => match op {
            BinaryOp::Mul => lhs.wrapping_mul(rhs),
            BinaryOp::Add => lhs.wrapping_add(rhs),
            BinaryOp::Min => lhs.min(rhs),
            BinaryOp::Max => lhs.max(rhs),
            BinaryOp::BitAnd => lhs & rhs,
            BinaryOp::BitOr => lhs | rhs,
            BinaryOp::BitXor => lhs ^ rhs,
            BinaryOp::Shl => {
                let shift = as_u32(rhs);
                if shift < 64 { lhs << shift } else { 0 }
            }
            BinaryOp::ShrLogical => {
                let shift = as_u32(rhs);
                if shift < 64 { lhs >> shift } else { 0 }
            }
            other => panic!("unexpected 64-bit binary op {other:?}"),
        },
        other => panic!("unexpected binary operand type {other:?}"),
    }
}

pub(crate) fn eval_compare(
    predicate: ComparePredicate,
    scalar: ScalarType,
    lhs: u64,
    rhs: u64,
) -> u64 {
    let matches = match scalar {
        ScalarType::F32 => {
            let (a, b) = (as_f32(lhs), as_f32(rhs));
            match predicate {
                ComparePredicate::Lt | ComparePredicate::OrderedLt => a < b,
                ComparePredicate::Le | ComparePredicate::OrderedLe => a <= b,
                ComparePredicate::Gt | ComparePredicate::OrderedGt => a > b,
                ComparePredicate::Ge | ComparePredicate::OrderedGe => a >= b,
                ComparePredicate::Ne | ComparePredicate::OrderedNe => {
                    a.partial_cmp(&b).is_some_and(|ord| !ord.is_eq())
                }
                other => panic!("unexpected float predicate {other:?}"),
            }
        }
        ScalarType::U32 => {
            let (a, b) = (as_u32(lhs), as_u32(rhs));
            match predicate {
                ComparePredicate::Eq => a == b,
                ComparePredicate::Ne => a != b,
                ComparePredicate::Lt => a < b,
                ComparePredicate::Le => a <= b,
                ComparePredicate::Gt => a > b,
                ComparePredicate::Ge => a >= b,
                other => panic!("unexpected unsigned predicate {other:?}"),
            }
        }
        ScalarType::I32 => {
            let (a, b) = (as_u32(lhs).cast_signed(), as_u32(rhs).cast_signed());
            match predicate {
                ComparePredicate::Eq => a == b,
                ComparePredicate::Ne => a != b,
                ComparePredicate::Lt => a < b,
                ComparePredicate::Le => a <= b,
                ComparePredicate::Gt => a > b,
                ComparePredicate::Ge => a >= b,
                other => panic!("unexpected signed predicate {other:?}"),
            }
        }
        ScalarType::U64 => match predicate {
            ComparePredicate::Eq => lhs == rhs,
            ComparePredicate::Ne => lhs != rhs,
            ComparePredicate::Lt => lhs < rhs,
            other => panic!("unexpected 64-bit predicate {other:?}"),
        },
        other => panic!("unexpected compare operand type {other:?}"),
    };
    u64::from(matches)
}

pub(crate) fn eval_convert(src: ScalarType, dst: ScalarType, bits: u64) -> u64 {
    match (src, dst) {
        (ScalarType::F32, ScalarType::U32) => u64::from(f32_bits_to_u32(as_u32(bits))),
        (ScalarType::F32, ScalarType::F16) => u64::from(f32_to_f16(as_f32(bits))),
        (ScalarType::F16, ScalarType::F32) => u64::from(f16_to_f32(as_u16(bits)).to_bits()),
        (ScalarType::U32, ScalarType::U16) | (ScalarType::U16, ScalarType::U32) => bits & 0xFFFF,
        (ScalarType::U32, ScalarType::U64)
        | (ScalarType::U64, ScalarType::U32)
        | (ScalarType::I64, ScalarType::I32) => u64::from(as_u32(bits)),
        (ScalarType::I32, ScalarType::I64) => i64::from(as_u32(bits).cast_signed()).cast_unsigned(),
        other => panic!("unexpected convert {other:?}"),
    }
}

pub(crate) fn eval_bitcast(src_ty: IrType, dst_ty: IrType, value: &EvalValue) -> EvalValue {
    match (src_ty, dst_ty, value) {
        (IrType::Scalar(_), IrType::Scalar(_), EvalValue::Scalar(bits)) => EvalValue::Scalar(*bits),
        (
            IrType::Scalar(ScalarType::U32),
            IrType::Vector {
                lanes: 2,
                scalar: ScalarType::F16 | ScalarType::U16 | ScalarType::I16,
            },
            EvalValue::Scalar(bits),
        ) => EvalValue::Vector(vec![bits & 0xFFFF, (bits >> 16) & 0xFFFF]),
        (
            IrType::Vector {
                lanes: 2,
                scalar: ScalarType::F16 | ScalarType::U16 | ScalarType::I16,
            },
            IrType::Scalar(ScalarType::U32),
            EvalValue::Vector(lanes),
        ) if lanes.len() == 2 => {
            EvalValue::Scalar((lanes[0] & 0xFFFF) | ((lanes[1] & 0xFFFF) << 16))
        }
        _ => panic!("unexpected bitcast {src_ty:?} -> {dst_ty:?}"),
    }
}

pub(crate) fn eval_bitfield_extract(value: u32, offset: u32, count: u32, signed: bool) -> u32 {
    assert!(
        offset.saturating_add(count) <= 32,
        "bitfield extract out of range: offset={offset} count={count}"
    );
    if count == 0 {
        return 0;
    }
    if signed {
        let left = 32 - offset - count;
        let shifted = value.wrapping_shl(left).cast_signed();
        shifted.wrapping_shr(32 - count).cast_unsigned()
    } else if count == 32 {
        value
    } else {
        (value >> offset) & ((1u32 << count) - 1)
    }
}

pub(crate) fn eval_atomic_u32(op: AtomicOp, old: u32, rhs: u32) -> u32 {
    match op {
        AtomicOp::Exchange => rhs,
        AtomicOp::Add => old.wrapping_add(rhs),
        AtomicOp::Sub => old.wrapping_sub(rhs),
        AtomicOp::And => old & rhs,
        AtomicOp::Or => old | rhs,
        AtomicOp::Xor => old ^ rhs,
        other => panic!("unexpected atomic op {other:?}"),
    }
}

pub(crate) fn lookup_val(
    vals: &BTreeMap<ValueId, (IrType, EvalValue)>,
    id: ValueId,
) -> &(IrType, EvalValue) {
    let Some(entry) = vals.get(&id) else {
        panic!("missing SSA value {id:?}");
    };
    entry
}

pub(crate) fn eval_inst(
    inst: &IrInst,
    lane_id: u32,
    vals: &BTreeMap<ValueId, (IrType, EvalValue)>,
) -> EvalValue {
    match inst.op {
        IrOp::Const { bits } => EvalValue::Scalar(bits),
        IrOp::Bitcast { value } => {
            let (src_ty, ref src_val) = *lookup_val(vals, value);
            eval_bitcast(src_ty, inst.result_type, src_val)
        }
        IrOp::Convert { value } => {
            let (src_ty, ref src_val) = *lookup_val(vals, value);
            EvalValue::Scalar(eval_convert(
                scalar_of(src_ty),
                scalar_of(inst.result_type),
                src_val.as_scalar(),
            ))
        }
        IrOp::Unary { op, value } => {
            let v = lookup_val(vals, value).1.as_scalar();
            EvalValue::Scalar(eval_unary(op, scalar_of(inst.result_type), v))
        }
        IrOp::Binary { op, lhs, rhs } => {
            let (l, r) = (
                lookup_val(vals, lhs).1.as_scalar(),
                lookup_val(vals, rhs).1.as_scalar(),
            );
            EvalValue::Scalar(eval_binary(op, scalar_of(inst.result_type), l, r))
        }
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => {
            let (lt, ref lv) = *lookup_val(vals, lhs);
            let rv = lookup_val(vals, rhs).1.as_scalar();
            EvalValue::Scalar(eval_compare(predicate, scalar_of(lt), lv.as_scalar(), rv))
        }
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => {
            if lookup_val(vals, cond).1.as_scalar() != 0 {
                lookup_val(vals, if_true).1.clone()
            } else {
                lookup_val(vals, if_false).1.clone()
            }
        }
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        } => EvalValue::Scalar(u64::from(eval_bitfield_extract(
            as_u32(lookup_val(vals, value).1.as_scalar()),
            as_u32(lookup_val(vals, offset).1.as_scalar()),
            as_u32(lookup_val(vals, count).1.as_scalar()),
            signed,
        ))),
        IrOp::Subgroup {
            op: SubgroupOp::Ballot,
            ref args,
        } => {
            let bit = u64::from(
                args.first()
                    .is_some_and(|&arg| lookup_val(vals, arg).1.as_scalar() != 0),
            );
            EvalValue::Scalar(bit << lane_id)
        }
        IrOp::Subgroup {
            op: SubgroupOp::All,
            ref args,
        } => {
            let ok = args
                .first()
                .is_some_and(|&arg| lookup_val(vals, arg).1.as_scalar() != 0);
            EvalValue::Scalar(u64::from(ok))
        }
        IrOp::Subgroup {
            op: SubgroupOp::LaneId,
            ..
        } => EvalValue::Scalar(u64::from(lane_id)),
        IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId) => {
            EvalValue::Vector(vec![u64::from(lane_id), 0, 0])
        }
        IrOp::IsHelperInvocation => EvalValue::Scalar(0),
        IrOp::LoadBuiltIn(_) => match inst.result_type {
            IrType::Scalar(_) => EvalValue::Scalar(0),
            IrType::Vector { lanes, .. } => EvalValue::Vector(vec![0; usize::from(lanes)]),
            IrType::Void => panic!("LoadBuiltIn cannot have void type"),
        },
        IrOp::Construct { ref elements } => EvalValue::Vector(
            elements
                .iter()
                .map(|&id| lookup_val(vals, id).1.as_scalar())
                .collect(),
        ),
        IrOp::Extract { vector, index } => eval_extract(vector, index, vals),
        ref other => panic!("unexpected IR op {other:?}"),
    }
}

pub(crate) fn eval_extract(
    vector: ValueId,
    index: u32,
    vals: &BTreeMap<ValueId, (IrType, EvalValue)>,
) -> EvalValue {
    let Some((_, EvalValue::Vector(lanes))) = vals.get(&vector) else {
        panic!("Extract operand must be a vector");
    };
    let Ok(lane_idx) = usize::try_from(index) else {
        panic!("Extract index {index} overflow");
    };
    let Some(&lane) = lanes.get(lane_idx) else {
        panic!(
            "Extract index {index} out of bounds for len {}",
            lanes.len()
        );
    };
    EvalValue::Scalar(lane)
}
