// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::ir_cfg::block_successors;
use uvr_shader_core::{
    AtomicOp, BlockId, IrBlock, IrModule, IrOp, IrType, ResourceRef, ScalarType, SubgroupOp,
    ValueId,
};

pub fn collect_const_scalars(ordered_blocks: &[&IrBlock]) -> BTreeMap<ValueId, (ScalarType, u64)> {
    let mut const_ints = BTreeMap::new();
    for block in ordered_blocks {
        for inst in &block.instructions {
            if let Some(res_id) = inst.result
                && let IrOp::Const { bits } = inst.op
                && let IrType::Scalar(scalar) = inst.result_type
            {
                const_ints.extend([(res_id, (scalar, bits))]);
            }
        }
    }
    const_ints
}

pub(crate) const fn atomic_uses_cas_loop(op: AtomicOp) -> bool {
    matches!(
        op,
        AtomicOp::CSub | AtomicOp::IncWrap | AtomicOp::DecWrap | AtomicOp::FMin | AtomicOp::FMax
    )
}

use crate::policy::LoweringPlan;

pub fn block_splits_inline(block: &IrBlock, plan: &LoweringPlan) -> bool {
    let has_padded_tail = plan.wave_lowering.padded_tail_threads().is_some();
    block.instructions.iter().any(|inst| match &inst.op {
        IrOp::BufferStore { predicate, .. }
        | IrOp::BufferAtomicCompareExchange { predicate, .. }
        | IrOp::ImageStore { predicate, .. }
        | IrOp::ImageAtomicCompareExchange { predicate, .. }
        | IrOp::SharedStore { predicate, .. }
        | IrOp::SharedAtomicCompareExchange { predicate, .. } => {
            predicate.is_some() || has_padded_tail
        }
        IrOp::StoreOutput { predicate, .. }
        | IrOp::StoreBuiltIn { predicate, .. }
        | IrOp::StoreMeshPosition { predicate, .. }
        | IrOp::StoreMeshOutput { predicate, .. }
        | IrOp::StoreMeshPrimitive { predicate, .. } => predicate.is_some(),
        IrOp::BufferAtomic { op, predicate, .. }
        | IrOp::SharedAtomic { op, predicate, .. }
        | IrOp::ImageAtomic { op, predicate, .. } => {
            predicate.is_some() || has_padded_tail || atomic_uses_cas_loop(*op)
        }
        IrOp::SharedLoad { .. } => has_padded_tail,
        IrOp::BufferMaskedStore { .. }
        | IrOp::BufferFormatStore { .. }
        | IrOp::BufferFormatLoad {
            buffer: ResourceRef::Heap { .. },
            ..
        }
        | IrOp::GlobalLoad { .. }
        | IrOp::GlobalStore { .. }
        | IrOp::GlobalAtomic { .. }
        | IrOp::GlobalAtomicCompareExchange { .. } => true,
        IrOp::Subgroup {
            op: SubgroupOp::Reduce(_),
            ..
        } => !plan.use_subgroup_arithmetic(),
        IrOp::Demote { predicate } => predicate.is_some() || !plan.use_demote_ext(),
        IrOp::Select { .. } => plan.select_splits_inline(),
        _ => false,
    })
}

pub fn find_block_loop_merge(block: &IrBlock) -> Option<(BlockId, BlockId)> {
    block.instructions.iter().find_map(|inst| match inst.op {
        IrOp::LoopMerge {
            merge_block,
            continue_block,
        } => Some((merge_block, continue_block)),
        _ => None,
    })
}

fn block_merge_targets(block: &IrBlock) -> Vec<BlockId> {
    let mut targets = Vec::new();
    for inst in &block.instructions {
        match inst.op {
            IrOp::LoopMerge {
                merge_block,
                continue_block,
            } => {
                targets.push(merge_block);
                targets.push(continue_block);
            }
            IrOp::BranchConditional {
                merge_block: Some(merge),
                ..
            } => targets.push(merge),
            _ => {}
        }
    }
    targets
}

pub fn order_reachable_blocks_rpo(module: &IrModule) -> Vec<&IrBlock> {
    let by_id: BTreeMap<BlockId, &IrBlock> = module.blocks.iter().map(|b| (b.id, b)).collect();
    let mut visited = BTreeSet::new();
    let mut postorder = Vec::with_capacity(module.blocks.len());
    let mut stack: Vec<(BlockId, bool)> = Vec::new();

    if by_id.contains_key(&module.entry_block) {
        stack.push((module.entry_block, false));
    }
    while let Some((id, expanded)) = stack.pop() {
        if expanded {
            postorder.push(id);
            continue;
        }
        if !visited.insert(id) {
            continue;
        }
        stack.push((id, true));
        if let Some(block) = by_id.get(&id) {
            for succ in block_successors(block) {
                if by_id.contains_key(&succ) && !visited.contains(&succ) {
                    stack.push((succ, false));
                }
            }
        }
    }
    postorder.reverse();

    postorder
        .into_iter()
        .filter_map(|id| by_id.get(&id).copied())
        .collect()
}

pub fn order_blocks_rpo(module: &IrModule) -> Vec<&IrBlock> {
    let by_id: BTreeMap<BlockId, &IrBlock> = module.blocks.iter().map(|b| (b.id, b)).collect();
    let mut ordered = order_reachable_blocks_rpo(module);
    let mut visited: BTreeSet<BlockId> = ordered.iter().map(|b| b.id).collect();

    let mut idx = 0;
    while idx < ordered.len() {
        let block = ordered[idx];
        for target in block_merge_targets(block) {
            if visited.insert(target)
                && let Some(&b) = by_id.get(&target)
            {
                ordered.push(b);
            }
        }
        idx += 1;
    }
    ordered
}
