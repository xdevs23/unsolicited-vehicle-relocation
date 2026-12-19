// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrInst, IrModule, IrOp, IrType, ScalarType, SubgroupOp,
    UnaryOp, ValueId,
};

#[derive(Clone)]
enum EvalValue {
    Scalar(u64),
    Vector(Vec<u64>),
}

impl EvalValue {
    fn as_scalar(&self) -> u64 {
        match self {
            Self::Scalar(bits) => *bits,
            Self::Vector(lanes) => {
                panic!("expected scalar value, got vector of len {}", lanes.len())
            }
        }
    }
}

pub(crate) fn vop1_mov_lit(vdst: u8, lit: u32) -> [u32; 2] {
    [0x7E00_02FFu32 | (u32::from(vdst) << 17), lit]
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

fn scalar_of(ty: IrType) -> ScalarType {
    match ty {
        IrType::Scalar(scalar) | IrType::Vector { scalar, .. } => scalar,
        IrType::Void => panic!("void has no scalar type"),
    }
}

fn eval_unary(op: UnaryOp, scalar: ScalarType, v: u64) -> u64 {
    match (op, scalar) {
        (UnaryOp::Not, ScalarType::Bool) => u64::from(v == 0),
        (UnaryOp::Not, ScalarType::U32) => u64::from(!as_u32(v)),
        (UnaryOp::BitCount, ScalarType::U32) => u64::from(as_u32(v).count_ones()),
        (UnaryOp::Abs, ScalarType::F32) => u64::from(as_f32(v).abs().to_bits()),
        (UnaryOp::Neg, ScalarType::F32) => u64::from((-as_f32(v)).to_bits()),
        (UnaryOp::Abs, ScalarType::F16) => v & 0x7FFF,
        (UnaryOp::Neg, ScalarType::F16) => (v ^ 0x8000) & 0xFFFF,
        (UnaryOp::Saturate, ScalarType::F16) => {
            u64::from(f32_to_f16(f16_to_f32(as_u16(v)).clamp(0.0, 1.0)))
        }
        other => panic!("unexpected unary op {other:?}"),
    }
}

fn eval_binary(op: BinaryOp, scalar: ScalarType, lhs: u64, rhs: u64) -> u64 {
    match scalar {
        ScalarType::F32 => {
            let (a, b) = (as_f32(lhs), as_f32(rhs));
            let res = match op {
                BinaryOp::Add => a + b,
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

fn eval_compare(predicate: ComparePredicate, scalar: ScalarType, lhs: u64, rhs: u64) -> u64 {
    let matches = match scalar {
        ScalarType::F32 => {
            let (a, b) = (as_f32(lhs), as_f32(rhs));
            match predicate {
                ComparePredicate::Lt => a < b,
                ComparePredicate::Ge | ComparePredicate::OrderedGe => a >= b,
                other => panic!("unexpected float predicate {other:?}"),
            }
        }
        ScalarType::U32 => {
            let (a, b) = (as_u32(lhs), as_u32(rhs));
            match predicate {
                ComparePredicate::Eq => a == b,
                ComparePredicate::Ne => a != b,
                ComparePredicate::Lt => a < b,
                ComparePredicate::Ge => a >= b,
                other => panic!("unexpected unsigned predicate {other:?}"),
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

fn eval_convert(src: ScalarType, dst: ScalarType, bits: u64) -> u64 {
    match (src, dst) {
        (ScalarType::F32, ScalarType::U32) => u64::from(f32_bits_to_u32(as_u32(bits))),
        (ScalarType::U32, ScalarType::U16) | (ScalarType::U16, ScalarType::U32) => bits & 0xFFFF,
        (ScalarType::U32, ScalarType::U64)
        | (ScalarType::U64, ScalarType::U32)
        | (ScalarType::I64, ScalarType::I32) => u64::from(as_u32(bits)),
        (ScalarType::I32, ScalarType::I64) => i64::from(as_u32(bits).cast_signed()).cast_unsigned(),
        other => panic!("unexpected convert {other:?}"),
    }
}

fn eval_bitcast(src_ty: IrType, dst_ty: IrType, value: &EvalValue) -> EvalValue {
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

fn eval_inst(inst: &IrInst, vals: &BTreeMap<ValueId, (IrType, EvalValue)>) -> EvalValue {
    let get = |id: ValueId| -> &(IrType, EvalValue) {
        let Some(entry) = vals.get(&id) else {
            panic!("missing SSA value {id:?}");
        };
        entry
    };
    match inst.op {
        IrOp::Const { bits } => EvalValue::Scalar(bits),
        IrOp::Bitcast { value } => {
            let (src_ty, ref src_val) = *get(value);
            eval_bitcast(src_ty, inst.result_type, src_val)
        }
        IrOp::Convert { value } => {
            let (src_ty, ref src_val) = *get(value);
            EvalValue::Scalar(eval_convert(
                scalar_of(src_ty),
                scalar_of(inst.result_type),
                src_val.as_scalar(),
            ))
        }
        IrOp::Unary { op, value } => {
            let v = get(value).1.as_scalar();
            EvalValue::Scalar(eval_unary(op, scalar_of(inst.result_type), v))
        }
        IrOp::Binary { op, lhs, rhs } => {
            let (l, r) = (get(lhs).1.as_scalar(), get(rhs).1.as_scalar());
            EvalValue::Scalar(eval_binary(op, scalar_of(inst.result_type), l, r))
        }
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => {
            let (lt, ref lv) = *get(lhs);
            let rv = get(rhs).1.as_scalar();
            EvalValue::Scalar(eval_compare(predicate, scalar_of(lt), lv.as_scalar(), rv))
        }
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => {
            if get(cond).1.as_scalar() != 0 {
                get(if_true).1.clone()
            } else {
                get(if_false).1.clone()
            }
        }
        IrOp::Subgroup {
            op: SubgroupOp::Ballot,
            ref args,
        } => EvalValue::Scalar(u64::from(
            args.first().is_some_and(|&arg| get(arg).1.as_scalar() != 0),
        )),
        IrOp::Subgroup {
            op: SubgroupOp::LaneId,
            ..
        } => EvalValue::Scalar(0),
        IrOp::LoadBuiltIn(_) => match inst.result_type {
            IrType::Scalar(_) => EvalValue::Scalar(0),
            IrType::Vector { lanes, .. } => EvalValue::Vector(vec![0; usize::from(lanes)]),
            IrType::Void => panic!("LoadBuiltIn cannot have void type"),
        },
        IrOp::Construct { ref elements } => {
            EvalValue::Vector(elements.iter().map(|&id| get(id).1.as_scalar()).collect())
        }
        IrOp::Extract { vector, index } => {
            let EvalValue::Vector(ref lanes) = get(vector).1 else {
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
        ref other => panic!("unexpected IR op {other:?}"),
    }
}

pub(crate) fn eval_module(module: &IrModule) -> BTreeMap<u32, u64> {
    let mut vals: BTreeMap<ValueId, (IrType, EvalValue)> = BTreeMap::new();
    let mut stores: BTreeMap<u32, u64> = BTreeMap::new();
    let mut cur_block = module.entry_block;
    let mut prev_block: Option<BlockId> = None;
    let max_steps = module.blocks.len().saturating_mul(64).max(64);
    for _ in 0..max_steps {
        let Ok(block_idx) = usize::try_from(cur_block.0) else {
            panic!("block id {cur_block:?} overflow");
        };
        let Some(block) = module.blocks.get(block_idx) else {
            panic!("missing block {cur_block:?}");
        };
        let mut phi_updates = Vec::new();
        let mut body_start = 0usize;
        for inst in &block.instructions {
            let IrOp::Phi { ref incoming } = inst.op else {
                break;
            };
            let Some(pred) = prev_block else {
                panic!("Phi in entry block {cur_block:?} without predecessor");
            };
            let Some(&(_, src_val)) = incoming.iter().find(|&&(b, _)| b == pred) else {
                panic!("Phi in {cur_block:?} missing incoming edge from {pred:?}");
            };
            let Some(res_id) = inst.result else {
                panic!("Phi must define a result");
            };
            let Some(entry) = vals.get(&src_val) else {
                panic!("missing SSA value {src_val:?} for Phi in {cur_block:?}");
            };
            phi_updates.push((res_id, entry.clone()));
            body_start += 1;
        }
        vals.extend(phi_updates);

        let mut next_block = None;
        for inst in &block.instructions[body_start..] {
            match inst.op {
                IrOp::BufferStore {
                    byte_offset,
                    value,
                    predicate,
                    ..
                } => {
                    let get = |id: ValueId| -> &(IrType, EvalValue) {
                        let Some(entry) = vals.get(&id) else {
                            panic!("missing SSA value {id:?}");
                        };
                        entry
                    };
                    if predicate.is_none_or(|pred| get(pred).1.as_scalar() != 0) {
                        let off = as_u32(get(byte_offset).1.as_scalar());
                        let val = get(value).1.as_scalar();
                        stores.extend([(off, val)]);
                    }
                }
                IrOp::LoopMerge { .. } => {}
                IrOp::Branch { target } => {
                    next_block = Some(target);
                    break;
                }
                IrOp::BranchConditional {
                    cond,
                    true_target,
                    false_target,
                    ..
                } => {
                    let Some(entry) = vals.get(&cond) else {
                        panic!("missing SSA condition {cond:?}");
                    };
                    next_block = Some(if entry.1.as_scalar() != 0 {
                        true_target
                    } else {
                        false_target
                    });
                    break;
                }
                IrOp::Return => return stores,
                IrOp::Unreachable => panic!("reached Unreachable in block {cur_block:?}"),
                _ => {
                    let Some(res_id) = inst.result else { continue };
                    let out = eval_inst(inst, &vals);
                    vals.extend([(res_id, (inst.result_type, out))]);
                }
            }
        }
        let Some(target) = next_block else {
            return stores;
        };
        prev_block = Some(cur_block);
        cur_block = target;
    }
    panic!("eval_module exceeded {max_steps} block steps");
}

pub(crate) fn stored(stores: &BTreeMap<u32, u64>, offset: u32) -> u64 {
    let Some(&value) = stores.get(&offset) else {
        panic!("missing store at offset {offset}");
    };
    value
}
