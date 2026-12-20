// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{
    BinaryOp, BuiltInKind, ComparePredicate, IrInst, IrModule, IrOp, IrType, ScalarType,
    SubgroupOp, UnaryOp, ValueId,
};

use crate::tests_ir_eval::{as_f32, as_u32};

#[derive(Clone)]
enum LaneVal {
    Scalar(Vec<u64>),
    Vec3([Vec<u64>; 3]),
}

impl LaneVal {
    fn lanes(&self) -> &[u64] {
        match self {
            Self::Scalar(v) => v,
            Self::Vec3(_) => panic!("expected scalar per-lane value"),
        }
    }
}

fn scalar_of(ty: IrType) -> ScalarType {
    match ty {
        IrType::Scalar(sc) | IrType::Vector { scalar: sc, .. } => sc,
        IrType::Void => panic!("void has no scalar type"),
    }
}

fn eval_wave_bin(op: BinaryOp, sc: ScalarType, a: u64, b: u64) -> u64 {
    match sc {
        ScalarType::F32 => {
            let (fa, fb) = (as_f32(a), as_f32(b));
            let res = match op {
                BinaryOp::Add => fa + fb,
                BinaryOp::Sub => fa - fb,
                BinaryOp::Mul => fa * fb,
                other => panic!("unexpected f32 op {other:?}"),
            };
            u64::from(res.to_bits())
        }
        ScalarType::Bool => u64::from(match op {
            BinaryOp::BitAnd => a != 0 && b != 0,
            BinaryOp::BitOr => a != 0 || b != 0,
            other => panic!("unexpected bool op {other:?}"),
        }),
        ScalarType::U32 | ScalarType::I32 => {
            let (ua, ub) = (as_u32(a), as_u32(b));
            u64::from(match op {
                BinaryOp::Add => ua.wrapping_add(ub),
                BinaryOp::Sub => ua.wrapping_sub(ub),
                BinaryOp::BitAnd => ua & ub,
                BinaryOp::BitOr => ua | ub,
                BinaryOp::BitXor => ua ^ ub,
                BinaryOp::Shl => ua.wrapping_shl(ub),
                BinaryOp::ShrLogical => ua.wrapping_shr(ub),
                other => panic!("unexpected u32 op {other:?}"),
            })
        }
        ScalarType::U64 => match op {
            BinaryOp::BitAnd => a & b,
            BinaryOp::BitOr => a | b,
            BinaryOp::Shl => a.checked_shl(as_u32(b)).unwrap_or(0),
            BinaryOp::ShrLogical => a.checked_shr(as_u32(b)).unwrap_or(0),
            other => panic!("unexpected u64 op {other:?}"),
        },
        other => panic!("unexpected binary scalar {other:?}"),
    }
}

fn eval_wave_cmp(predicate: ComparePredicate, sc: ScalarType, a: u64, b: u64) -> u64 {
    let matched = match (sc, predicate) {
        (ScalarType::U32, ComparePredicate::Eq) => as_u32(a) == as_u32(b),
        (ScalarType::U32, ComparePredicate::Ne) => as_u32(a) != as_u32(b),
        (ScalarType::U32, ComparePredicate::Lt) => as_u32(a) < as_u32(b),
        (ScalarType::U32, ComparePredicate::Ge) => as_u32(a) >= as_u32(b),
        (ScalarType::U64, ComparePredicate::Ne) => a != b,
        other => panic!("unexpected cmp {other:?}"),
    };
    u64::from(matched)
}

fn eval_wave_subgroup(
    op: SubgroupOp,
    args: &[ValueId],
    lanes: usize,
    active_mask: u64,
    vals: &BTreeMap<ValueId, (IrType, LaneVal)>,
) -> LaneVal {
    match op {
        SubgroupOp::LaneId => {
            LaneVal::Scalar((0..lanes).map(|i| u64::try_from(i).unwrap_or(0)).collect())
        }
        SubgroupOp::Ballot => {
            let cond = vals[&args[0]].1.lanes();
            let mut mask = 0u64;
            for (lane, &flag) in cond.iter().enumerate().take(lanes) {
                if ((active_mask >> lane) & 1) != 0 && flag != 0 {
                    mask |= 1u64 << lane;
                }
            }
            LaneVal::Scalar(vec![mask; lanes])
        }
        SubgroupOp::Shuffle => {
            let src = vals[&args[0]].1.lanes();
            let idx = vals[&args[1]].1.lanes();
            let out = (0..lanes)
                .map(|lane| {
                    let target = usize::try_from(as_u32(idx[lane])).unwrap_or(lanes);
                    assert!(
                        target < lanes,
                        "shuffle target {target} out of wave {lanes}"
                    );
                    src[target]
                })
                .collect();
            LaneVal::Scalar(out)
        }
        other => panic!("unexpected subgroup op {other:?}"),
    }
}

fn eval_wave_inst(
    inst: &IrInst,
    lanes: usize,
    active_mask: u64,
    workgroup_id: [u32; 3],
    vals: &BTreeMap<ValueId, (IrType, LaneVal)>,
) -> LaneVal {
    match inst.op {
        IrOp::Const { bits } => LaneVal::Scalar(vec![bits; lanes]),
        IrOp::Bitcast { value } => vals[&value].1.clone(),
        IrOp::Convert { value } => {
            let dst = scalar_of(inst.result_type);
            let mapped = vals[&value]
                .1
                .lanes()
                .iter()
                .map(|&v| match dst {
                    ScalarType::U64 | ScalarType::U32 => u64::from(as_u32(v)),
                    other => panic!("unexpected convert to {other:?}"),
                })
                .collect();
            LaneVal::Scalar(mapped)
        }
        IrOp::Unary { op, value } => {
            let sc = scalar_of(inst.result_type);
            let mapped = vals[&value]
                .1
                .lanes()
                .iter()
                .map(|&v| match (op, sc) {
                    (UnaryOp::Abs, ScalarType::F32) => u64::from(as_f32(v).abs().to_bits()),
                    (UnaryOp::Neg, ScalarType::F32) => u64::from((-as_f32(v)).to_bits()),
                    other => panic!("unexpected unary {other:?}"),
                })
                .collect();
            LaneVal::Scalar(mapped)
        }
        IrOp::Binary { op, lhs, rhs } => {
            let sc = scalar_of(inst.result_type);
            let (l, r) = (vals[&lhs].1.lanes(), vals[&rhs].1.lanes());
            LaneVal::Scalar(
                (0..lanes)
                    .map(|i| eval_wave_bin(op, sc, l[i], r[i]))
                    .collect(),
            )
        }
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } => {
            let (lt, ref lv) = vals[&lhs];
            let (l, r) = (lv.lanes(), vals[&rhs].1.lanes());
            let sc = scalar_of(lt);
            LaneVal::Scalar(
                (0..lanes)
                    .map(|i| eval_wave_cmp(predicate, sc, l[i], r[i]))
                    .collect(),
            )
        }
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => {
            let (c, t, f) = (
                vals[&cond].1.lanes(),
                vals[&if_true].1.lanes(),
                vals[&if_false].1.lanes(),
            );
            LaneVal::Scalar(
                (0..lanes)
                    .map(|i| if c[i] != 0 { t[i] } else { f[i] })
                    .collect(),
            )
        }
        IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationId) => LaneVal::Vec3([
            (0..lanes).map(|i| u64::try_from(i).unwrap_or(0)).collect(),
            vec![0; lanes],
            vec![0; lanes],
        ]),
        IrOp::LoadBuiltIn(BuiltInKind::WorkgroupId) => LaneVal::Vec3([
            vec![u64::from(workgroup_id[0]); lanes],
            vec![u64::from(workgroup_id[1]); lanes],
            vec![u64::from(workgroup_id[2]); lanes],
        ]),
        IrOp::Extract { vector, index } => {
            let LaneVal::Vec3(ref comps) = vals[&vector].1 else {
                panic!("expected Vec3");
            };
            LaneVal::Scalar(comps[usize::try_from(index).unwrap_or(0)].clone())
        }
        IrOp::Subgroup { op, ref args } => eval_wave_subgroup(op, args, lanes, active_mask, vals),
        ref other => panic!("unexpected op {other:?}"),
    }
}

pub(crate) fn eval_wave(
    module: &IrModule,
    active_mask: u64,
    workgroup_id: [u32; 3],
) -> BTreeMap<u32, Vec<u32>> {
    let lanes = usize::try_from(module.wave_size.lanes()).unwrap_or(32);
    let mut vals: BTreeMap<ValueId, (IrType, LaneVal)> = BTreeMap::new();
    let mut stores: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for inst in &module.blocks[0].instructions {
        match inst.op {
            IrOp::BufferStore {
                byte_offset,
                value,
                predicate,
                ..
            } => {
                let offs = vals[&byte_offset].1.lanes();
                let data = vals[&value].1.lanes();
                let preds = predicate.map(|p| vals[&p].1.lanes().to_vec());
                let entry = stores
                    .entry(as_u32(offs[0]))
                    .or_insert_with(|| vec![0; lanes]);
                for (lane, slot) in entry.iter_mut().enumerate().take(lanes) {
                    let active = ((active_mask >> lane) & 1) != 0;
                    let pred_ok = preds.as_ref().is_none_or(|p| p[lane] != 0);
                    if active && pred_ok {
                        *slot = as_u32(data[lane]);
                    }
                }
            }
            IrOp::Return => break,
            _ => {
                let Some(res_id) = inst.result else { continue };
                let out = eval_wave_inst(inst, lanes, active_mask, workgroup_id, &vals);
                vals.extend([(res_id, (inst.result_type, out))]);
            }
        }
    }
    stores
}
