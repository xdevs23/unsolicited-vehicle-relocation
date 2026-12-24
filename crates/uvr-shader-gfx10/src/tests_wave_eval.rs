// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{BuiltInKind, IrInst, IrModule, IrOp, IrType, SubgroupOp, ValueId};

use crate::tests_ir_eval::as_u32;
use crate::tests_ir_eval_ops::{
    eval_binary, eval_bitfield_extract, eval_compare, eval_convert, eval_unary, scalar_of,
};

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
        SubgroupOp::Shuffle | SubgroupOp::IntraHalfShuffle => {
            let src = vals[&args[0]].1.lanes();
            let idx = vals[&args[1]].1.lanes();
            let intra_half = op == SubgroupOp::IntraHalfShuffle;
            let out = (0..lanes)
                .map(|lane| {
                    let target = usize::try_from(as_u32(idx[lane])).unwrap_or(lanes);
                    assert!(
                        target < lanes,
                        "shuffle target {target} out of wave {lanes}"
                    );
                    if intra_half {
                        assert_eq!(
                            target / 32,
                            lane / 32,
                            "intra-half shuffle crossed 32-lane boundary: {lane} -> {target}"
                        );
                    }
                    src[target]
                })
                .collect();
            LaneVal::Scalar(out)
        }
        SubgroupOp::QuadSwapX | SubgroupOp::QuadSwapY | SubgroupOp::QuadSwapDiagonal => {
            let src = vals[&args[0]].1.lanes();
            let flipped = match op {
                SubgroupOp::QuadSwapX => 1,
                SubgroupOp::QuadSwapY => 2,
                _ => 3,
            };
            LaneVal::Scalar((0..lanes).map(|lane| src[lane ^ flipped]).collect())
        }
        SubgroupOp::QuadBroadcast => {
            let src = vals[&args[0]].1.lanes();
            let index = usize::try_from(vals[&args[1]].1.lanes()[0]).unwrap_or(lanes);
            LaneVal::Scalar((0..lanes).map(|lane| src[(lane & !3) | index]).collect())
        }
        SubgroupOp::Broadcast => {
            let source = vals[&args[0]].1.lanes();
            let lane = as_u32(vals[&args[1]].1.lanes()[0]);
            assert!(
                (active_mask >> lane) & 1 != 0,
                "broadcast reads inactive lane {lane}"
            );
            LaneVal::Scalar(vec![source[usize::try_from(lane).unwrap_or(lanes)]; lanes])
        }
        SubgroupOp::Reduce(reduce_op) => {
            let (ty, source) = &vals[&args[0]];
            let scalar = scalar_of(*ty);
            let reduced = source
                .lanes()
                .iter()
                .enumerate()
                .filter(|&(lane, _)| (active_mask >> lane) & 1 != 0)
                .map(|(_, &value)| value)
                .reduce(|a, b| eval_binary(reduce_op.binary(), scalar, a, b));
            LaneVal::Scalar(vec![reduced.unwrap_or(0); lanes])
        }
        other => panic!("unexpected subgroup op {other:?}"),
    }
}

fn eval_wave_bfe(
    value: ValueId,
    offset: ValueId,
    count: ValueId,
    signed: bool,
    lanes: usize,
    vals: &BTreeMap<ValueId, (IrType, LaneVal)>,
) -> LaneVal {
    let (v, o, c) = (
        vals[&value].1.lanes(),
        vals[&offset].1.lanes(),
        vals[&count].1.lanes(),
    );
    LaneVal::Scalar(
        (0..lanes)
            .map(|i| {
                u64::from(eval_bitfield_extract(
                    as_u32(v[i]),
                    as_u32(o[i]),
                    as_u32(c[i]),
                    signed,
                ))
            })
            .collect(),
    )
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
            let (src_ty, ref src_val) = vals[&value];
            let src = scalar_of(src_ty);
            let dst = scalar_of(inst.result_type);
            let mapped = src_val
                .lanes()
                .iter()
                .map(|&v| eval_convert(src, dst, v))
                .collect();
            LaneVal::Scalar(mapped)
        }
        IrOp::Unary { op, value } => {
            let sc = scalar_of(inst.result_type);
            let mapped = vals[&value]
                .1
                .lanes()
                .iter()
                .map(|&v| eval_unary(op, sc, v))
                .collect();
            LaneVal::Scalar(mapped)
        }
        IrOp::Binary { op, lhs, rhs } => {
            let sc = scalar_of(inst.result_type);
            let (l, r) = (vals[&lhs].1.lanes(), vals[&rhs].1.lanes());
            LaneVal::Scalar(
                (0..lanes)
                    .map(|i| eval_binary(op, sc, l[i], r[i]))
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
                    .map(|i| eval_compare(predicate, sc, l[i], r[i]))
                    .collect(),
            )
        }
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        } => eval_wave_bfe(value, offset, count, signed, lanes, vals),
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
