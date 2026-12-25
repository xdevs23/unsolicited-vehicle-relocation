// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_shader_core::{
    BlockId, BuiltInKind, ImageOffset, ImageSampleLod, IrModule, IrOp, ResourceRef, SamplerRef,
    SubgroupOp, ValueId,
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
        SubgroupOp::Ballot
        | SubgroupOp::Any
        | SubgroupOp::All
        | SubgroupOp::BroadcastFirst
        | SubgroupOp::Reduce(_) => false,
        SubgroupOp::Broadcast | SubgroupOp::Shuffle => {
            args.get(1).is_some_and(|lane| dual.contains(lane))
        }
        SubgroupOp::IntraHalfShuffle => any_dual(args, dual),
    }
}

fn any_dual(ids: &[ValueId], dual: &BTreeSet<ValueId>) -> bool {
    ids.iter().any(|id| dual.contains(id))
}

fn sampler_is_dual(sampler: SamplerRef, dual: &BTreeSet<ValueId>) -> bool {
    matches!(sampler, SamplerRef::Heap { index, .. } if dual.contains(&index))
}

fn resource_is_dual(resource: ResourceRef, dual: &BTreeSet<ValueId>) -> bool {
    matches!(resource, ResourceRef::Heap { index, .. } if dual.contains(&index))
}

fn image_sample_dual(
    texture: ResourceRef,
    sampler: SamplerRef,
    coords: ValueId,
    lod: ImageSampleLod,
    dref: Option<ValueId>,
    min_lod: Option<ValueId>,
    dual: &BTreeSet<ValueId>,
) -> bool {
    resource_is_dual(texture, dual)
        || sampler_is_dual(sampler, dual)
        || dual.contains(&coords)
        || lod_is_dual(lod, dual)
        || opt_is_dual(dref, dual)
        || opt_is_dual(min_lod, dual)
}

fn image_op_produces_dual(op: &IrOp, dual: &BTreeSet<ValueId>) -> bool {
    match op {
        IrOp::ImageQuerySize { texture, dim, lod } => {
            resource_is_dual(*texture, dual) || (!dim.is_msaa() && dual.contains(lod))
        }
        IrOp::ImageQueryLod {
            texture,
            sampler,
            coords,
            ..
        } => {
            resource_is_dual(*texture, dual)
                || sampler_is_dual(*sampler, dual)
                || dual.contains(coords)
        }
        IrOp::ImageLoad {
            texture,
            dim,
            coords,
            sample,
            lod,
            ..
        } => {
            let texel_selector = if dim.is_msaa() { *sample } else { *lod };
            resource_is_dual(*texture, dual)
                || dual.contains(coords)
                || opt_is_dual(texel_selector, dual)
        }
        IrOp::ImageSample {
            texture,
            sampler,
            coords,
            lod,
            dref,
            min_lod,
            ..
        } => image_sample_dual(*texture, *sampler, *coords, *lod, *dref, *min_lod, dual),
        IrOp::ImageGather {
            texture,
            sampler,
            coords,
            dref,
            offset,
            ..
        } => {
            resource_is_dual(*texture, dual)
                || sampler_is_dual(*sampler, dual)
                || dual.contains(coords)
                || opt_is_dual(*dref, dual)
                || matches!(offset, ImageOffset::Dynamic(id) if dual.contains(id))
        }
        _ => false,
    }
}

fn op_produces_dual(
    op: &IrOp,
    dual: &BTreeSet<ValueId>,
    reachable_blocks: &BTreeSet<BlockId>,
    has_padded_tail: bool,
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
        | IrOp::LoadCodeData { byte_offset: value }
        | IrOp::Extract { vector: value, .. } => dual.contains(value),
        IrOp::BufferLoad {
            buffer,
            byte_offset,
            ..
        }
        | IrOp::BufferFormatLoad {
            buffer,
            byte_offset,
            ..
        } => resource_is_dual(*buffer, dual) || dual.contains(byte_offset),
        IrOp::BufferStride { buffer, .. }
        | IrOp::BufferByteLength { buffer }
        | IrOp::BufferGuestAddress { buffer } => resource_is_dual(*buffer, dual),
        IrOp::SharedLoad { byte_offset }
        | IrOp::GlobalLoad {
            addr: byte_offset, ..
        } => has_padded_tail || dual.contains(byte_offset),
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
        | IrOp::GlobalAtomic { .. }
        | IrOp::BufferAtomicCompareExchange { .. }
        | IrOp::SharedAtomicCompareExchange { .. }
        | IrOp::GlobalAtomicCompareExchange { .. }
        | IrOp::ImageAtomic { .. }
        | IrOp::ImageAtomicCompareExchange { .. } => true,
        IrOp::ImageQuerySize { .. }
        | IrOp::ImageQueryLod { .. }
        | IrOp::ImageLoad { .. }
        | IrOp::ImageSample { .. }
        | IrOp::ImageGather { .. } => image_op_produces_dual(op, dual),
        IrOp::Const { .. }
        | IrOp::LoadRootConstant { .. }
        | IrOp::LoadInput { .. }
        | IrOp::IsHelperInvocation
        | IrOp::BufferStore { .. }
        | IrOp::BufferMaskedStore { .. }
        | IrOp::BufferFormatStore { .. }
        | IrOp::GlobalStore { .. }
        | IrOp::ImageStore { .. }
        | IrOp::SharedStore { .. }
        | IrOp::StoreOutput { .. }
        | IrOp::StoreBuiltIn { .. }
        | IrOp::SetMeshOutputs { .. }
        | IrOp::StoreMeshPosition { .. }
        | IrOp::StoreMeshOutput { .. }
        | IrOp::StoreMeshPrimitive { .. }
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
pub fn compute_dual_values(module: &IrModule, has_padded_tail: bool) -> BTreeSet<ValueId> {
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
                    && op_produces_dual(&inst.op, &dual, &reachable_blocks, has_padded_tail)
                {
                    changed |= dual.insert(res_id);
                }
            }
        }
    }
    dual
}
