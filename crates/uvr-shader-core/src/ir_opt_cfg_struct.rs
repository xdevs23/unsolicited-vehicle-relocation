// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BlockId, IrBlock, IrModule, IrOp};
use crate::ir_cfg::{CfgAnalysis, block_loop_merge, block_successors};

pub(crate) fn collect_merge_targets(block: &IrBlock) -> Vec<BlockId> {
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

pub(crate) fn collect_all_protected_merge_targets(module: &IrModule) -> BTreeSet<BlockId> {
    let mut protected = BTreeSet::new();
    for block in &module.blocks {
        protected.extend(collect_merge_targets(block));
    }
    protected
}

fn has_interior_unmerged_branch(
    by_id: &BTreeMap<BlockId, &IrBlock>,
    header: BlockId,
    start: BlockId,
    stop_block: BlockId,
) -> bool {
    if start == stop_block || start == header {
        return false;
    }
    let mut visited = BTreeSet::from([header, stop_block]);
    let mut stack = vec![start];
    while let Some(blk_id) = stack.pop() {
        if !visited.insert(blk_id) {
            continue;
        }
        let Some(&block) = by_id.get(&blk_id) else {
            continue;
        };
        if block_loop_merge(block).is_none()
            && let Some(IrOp::BranchConditional {
                true_target,
                false_target,
                merge_block: None,
                ..
            }) = block.instructions.last().map(|i| &i.op)
            && true_target != false_target
        {
            return true;
        }
        for succ in block_successors(block) {
            if !visited.contains(&succ) {
                stack.push(succ);
            }
        }
    }
    false
}

pub(crate) fn can_fold_cond_branch(
    module: &IrModule,
    block_id: BlockId,
    target: BlockId,
    merge_block: Option<BlockId>,
) -> bool {
    if target == module.entry_block {
        return false;
    }
    if let Some(merge) = merge_block {
        let by_id: BTreeMap<BlockId, &IrBlock> = module.blocks.iter().map(|b| (b.id, b)).collect();
        if has_interior_unmerged_branch(&by_id, block_id, target, merge) {
            return false;
        }
    }
    true
}

pub(crate) fn fold_cond_branch_in_block(block: &mut IrBlock, target: BlockId) -> bool {
    let bypasses_loop = block_loop_merge(block).is_some_and(|(m, _)| m == target);
    let Some(last) = block.instructions.last_mut() else {
        return false;
    };
    if !matches!(last.op, IrOp::BranchConditional { .. }) {
        return false;
    }
    last.op = IrOp::Branch { target };
    if bypasses_loop {
        block
            .instructions
            .retain(|inst| !matches!(inst.op, IrOp::LoopMerge { .. }));
    }
    true
}

pub(crate) fn strip_stale_loop_merges(module: &mut IrModule) -> bool {
    let cfg = CfgAnalysis::analyze(module);
    let known_blocks: BTreeSet<BlockId> = module.blocks.iter().map(|b| b.id).collect();
    let by_id: BTreeMap<BlockId, &IrBlock> = module.blocks.iter().map(|b| (b.id, b)).collect();
    let mut merge_ref_counts: BTreeMap<BlockId, usize> = BTreeMap::new();
    for &blk_id in &cfg.rpo {
        if let Some(&block) = by_id.get(&blk_id) {
            for target in collect_merge_targets(block) {
                *merge_ref_counts.entry(target).or_insert(0) += 1;
            }
        }
    }

    let mut actions: BTreeMap<BlockId, Option<BlockId>> = BTreeMap::new();
    for &blk_id in &cfg.rpo {
        let Some(&block) = by_id.get(&blk_id) else {
            continue;
        };
        let Some((merge_block, continue_block)) = block_loop_merge(block) else {
            continue;
        };
        let has_backedge = cfg
            .preds
            .get(&blk_id)
            .is_some_and(|ps| ps.iter().any(|&p| cfg.dominates(blk_id, p)));
        if has_backedge
            && known_blocks.contains(&merge_block)
            && known_blocks.contains(&continue_block)
        {
            continue;
        }
        match block.instructions.last().map(|i| &i.op) {
            Some(IrOp::Branch { target }) => {
                if *target == merge_block
                    || !has_interior_unmerged_branch(&by_id, blk_id, *target, merge_block)
                {
                    actions.extend([(blk_id, None)]);
                }
            }
            Some(IrOp::BranchConditional {
                true_target,
                false_target,
                merge_block: sel_merge,
                ..
            }) => {
                let interior_unmerged =
                    has_interior_unmerged_branch(&by_id, blk_id, *true_target, merge_block)
                        || has_interior_unmerged_branch(&by_id, blk_id, *false_target, merge_block);
                if interior_unmerged {
                    continue;
                }
                if sel_merge.is_some() {
                    actions.extend([(blk_id, None)]);
                } else if merge_block != blk_id
                    && merge_block != module.entry_block
                    && known_blocks.contains(&merge_block)
                    && merge_ref_counts.get(&merge_block).copied() == Some(1)
                {
                    actions.extend([(blk_id, Some(merge_block))]);
                }
            }
            _ => {}
        }
    }

    if actions.is_empty() {
        return false;
    }
    let mut changed = false;
    for block in &mut module.blocks {
        let Some(&replacement_merge) = actions.get(&block.id) else {
            continue;
        };
        let before = block.instructions.len();
        block
            .instructions
            .retain(|inst| !matches!(inst.op, IrOp::LoopMerge { .. }));
        if block.instructions.len() != before {
            changed = true;
        }
        if let Some(new_merge) = replacement_merge
            && let Some(last) = block.instructions.last_mut()
            && let IrOp::BranchConditional { merge_block, .. } = &mut last.op
        {
            *merge_block = Some(new_merge);
            changed = true;
        }
    }
    changed
}
