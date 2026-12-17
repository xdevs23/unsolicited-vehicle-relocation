// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{
    BlockId, BuiltInKind, ImageOffset, ImageSampleLod, IrModule, IrOp, SubgroupOp, ValueId,
};

use crate::cfg_order::order_blocks_rpo;

fn lod_is_dual(lod: ImageSampleLod, dual: &BTreeSet<ValueId>) -> bool {
    match lod {
        ImageSampleLod::Implicit => false,
        ImageSampleLod::Explicit(v) | ImageSampleLod::Bias(v) => dual.contains(&v),
        ImageSampleLod::Grad { dx, dy } => dual.contains(&dx) || dual.contains(&dy),
    }
}

fn opt_is_dual(val: Option<ValueId>, dual: &BTreeSet<ValueId>) -> bool {
    val.is_some_and(|id| dual.contains(&id))
}

fn subgroup_op_produces_dual(
    sub_op: SubgroupOp,
    args: &[ValueId],
    dual: &BTreeSet<ValueId>,
) -> bool {
    match sub_op {
        SubgroupOp::LaneId
        | SubgroupOp::QuadSwapX
        | SubgroupOp::QuadSwapY
        | SubgroupOp::QuadSwapDiagonal
        | SubgroupOp::QuadBroadcast => true,
        SubgroupOp::Ballot | SubgroupOp::Any | SubgroupOp::All | SubgroupOp::BroadcastFirst => {
            false
        }
        SubgroupOp::Broadcast | SubgroupOp::Shuffle => {
            args.get(1).is_some_and(|lane| dual.contains(lane))
        }
    }
}

fn any_dual(ids: &[ValueId], dual: &BTreeSet<ValueId>) -> bool {
    ids.iter().any(|id| dual.contains(id))
}

fn image_sample_dual(
    coords: ValueId,
    lod: ImageSampleLod,
    dref: Option<ValueId>,
    dual: &BTreeSet<ValueId>,
) -> bool {
    dual.contains(&coords) || lod_is_dual(lod, dual) || opt_is_dual(dref, dual)
}

fn image_access_dual(
    is_msaa: bool,
    ids: &[ValueId],
    sample: Option<ValueId>,
    predicate: Option<ValueId>,
    dual: &BTreeSet<ValueId>,
) -> bool {
    any_dual(ids, dual) || (is_msaa && opt_is_dual(sample, dual)) || opt_is_dual(predicate, dual)
}

fn image_op_produces_dual(op: &IrOp, dual: &BTreeSet<ValueId>) -> bool {
    match op {
        IrOp::ImageQuerySize { dim, lod, .. } => !dim.is_msaa() && dual.contains(lod),
        IrOp::ImageLoad {
            dim,
            coords,
            sample,
            ..
        } => image_access_dual(dim.is_msaa(), &[*coords], *sample, None, dual),
        IrOp::ImageAtomic {
            dim,
            coords,
            sample,
            value,
            predicate,
            ..
        } => image_access_dual(dim.is_msaa(), &[*coords, *value], *sample, *predicate, dual),
        IrOp::ImageAtomicCompareExchange {
            dim,
            coords,
            sample,
            comparator,
            value,
            predicate,
            ..
        } => image_access_dual(
            dim.is_msaa(),
            &[*coords, *comparator, *value],
            *sample,
            *predicate,
            dual,
        ),
        IrOp::ImageSample {
            coords, lod, dref, ..
        } => image_sample_dual(*coords, *lod, *dref, dual),
        IrOp::ImageGather {
            coords,
            dref,
            offset,
            ..
        } => {
            dual.contains(coords)
                || opt_is_dual(*dref, dual)
                || matches!(offset, ImageOffset::Dynamic(id) if dual.contains(id))
        }
        _ => false,
    }
}

fn atomic_op_produces_dual(op: &IrOp, dual: &BTreeSet<ValueId>) -> bool {
    match op {
        IrOp::BufferAtomic {
            byte_offset,
            value,
            predicate,
            ..
        }
        | IrOp::SharedAtomic {
            byte_offset,
            value,
            predicate,
            ..
        } => any_dual(&[*byte_offset, *value], dual) || opt_is_dual(*predicate, dual),
        IrOp::BufferAtomicCompareExchange {
            byte_offset,
            comparator,
            value,
            predicate,
            ..
        }
        | IrOp::SharedAtomicCompareExchange {
            byte_offset,
            comparator,
            value,
            predicate,
        } => any_dual(&[*byte_offset, *comparator, *value], dual) || opt_is_dual(*predicate, dual),
        _ => false,
    }
}

fn op_produces_dual(
    op: &IrOp,
    dual: &BTreeSet<ValueId>,
    reachable_blocks: &BTreeSet<BlockId>,
) -> bool {
    match op {
        IrOp::LoadBuiltIn(kind) => matches!(
            kind,
            BuiltInKind::LocalInvocationId
                | BuiltInKind::GlobalInvocationId
                | BuiltInKind::LocalInvocationIndex
                | BuiltInKind::SubgroupLocalInvocationId
        ),
        IrOp::Subgroup { op: sub_op, args } => subgroup_op_produces_dual(*sub_op, args, dual),
        IrOp::Unary { value, .. }
        | IrOp::Convert { value }
        | IrOp::Bitcast { value }
        | IrOp::Extract { vector: value, .. }
        | IrOp::BufferLoad {
            byte_offset: value, ..
        }
        | IrOp::SharedLoad { byte_offset: value } => dual.contains(value),
        IrOp::Binary { lhs, rhs, .. }
        | IrOp::Compare { lhs, rhs, .. }
        | IrOp::Insert {
            vector: lhs,
            element: rhs,
            ..
        } => any_dual(&[*lhs, *rhs], dual),
        IrOp::Fma { a, b, c }
        | IrOp::BitFieldExtract {
            value: a,
            offset: b,
            count: c,
            ..
        }
        | IrOp::Select {
            cond: a,
            if_true: b,
            if_false: c,
        } => any_dual(&[*a, *b, *c], dual),
        IrOp::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => any_dual(&[*base, *insert, *offset, *count], dual),
        IrOp::Construct { elements } => any_dual(elements, dual),
        IrOp::Phi { incoming } => incoming
            .iter()
            .any(|(pred, id)| reachable_blocks.contains(pred) && dual.contains(id)),
        IrOp::BufferAtomic { .. }
        | IrOp::SharedAtomic { .. }
        | IrOp::BufferAtomicCompareExchange { .. }
        | IrOp::SharedAtomicCompareExchange { .. } => atomic_op_produces_dual(op, dual),
        IrOp::ImageQuerySize { .. }
        | IrOp::ImageLoad { .. }
        | IrOp::ImageAtomic { .. }
        | IrOp::ImageAtomicCompareExchange { .. }
        | IrOp::ImageSample { .. }
        | IrOp::ImageGather { .. } => image_op_produces_dual(op, dual),
        IrOp::Const { .. }
        | IrOp::LoadInput { .. }
        | IrOp::BufferStore { .. }
        | IrOp::ImageStore { .. }
        | IrOp::SharedStore { .. }
        | IrOp::StoreOutput { .. }
        | IrOp::StoreBuiltIn { .. }
        | IrOp::Barrier { .. }
        | IrOp::LoopMerge { .. }
        | IrOp::Branch { .. }
        | IrOp::BranchConditional { .. }
        | IrOp::Demote { .. }
        | IrOp::Return
        | IrOp::Unreachable => false,
    }
}

#[must_use]
pub fn compute_dual_values(module: &IrModule) -> BTreeSet<ValueId> {
    let blocks = order_blocks_rpo(module);
    let reachable_blocks: BTreeSet<BlockId> = blocks.iter().map(|b| b.id).collect();
    let mut dual = BTreeSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for block in &blocks {
            for inst in &block.instructions {
                if let Some(res_id) = inst.result
                    && !dual.contains(&res_id)
                    && op_produces_dual(&inst.op, &dual, &reachable_blocks)
                {
                    changed |= dual.insert(res_id);
                }
            }
        }
    }
    dual
}
