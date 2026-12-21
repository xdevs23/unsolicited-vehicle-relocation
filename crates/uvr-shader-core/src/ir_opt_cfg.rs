// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BlockId, IrBlock, IrInst, IrModule, IrOp, IrType};
use crate::ir_cfg::{CfgAnalysis, block_loop_merge, trivial_phi_value};
pub(crate) use crate::ir_opt_cfg_struct::{can_fold_cond_branch, fold_cond_branch_in_block};
use crate::ir_opt_cfg_struct::{
    collect_all_protected_merge_targets, collect_merge_targets, strip_stale_loop_merges,
};
use crate::ir_rewrite::{remap_op_blocks, substitute_values};

fn is_unreachable_stub(block: &IrBlock) -> bool {
    block.instructions.len() == 1
        && block.instructions[0].result.is_none()
        && block.instructions[0].result_type == IrType::Void
        && matches!(block.instructions[0].op, IrOp::Unreachable)
}

fn fold_degenerate_cond_branches(module: &mut IrModule) -> bool {
    let mut folds = Vec::new();
    for block in &module.blocks {
        if let Some(IrOp::BranchConditional {
            true_target,
            false_target,
            merge_block,
            ..
        }) = block.instructions.last().map(|i| &i.op)
            && true_target == false_target
            && can_fold_cond_branch(module, block.id, *true_target, *merge_block)
        {
            folds.push((block.id, *true_target));
        }
    }
    let mut changed = false;
    for (blk_id, target) in folds {
        if let Some(block) = module.blocks.iter_mut().find(|b| b.id == blk_id)
            && fold_cond_branch_in_block(block, target)
        {
            changed = true;
        }
    }
    changed
}

pub(crate) fn normalize_cfg(module: &mut IrModule) -> bool {
    let mut changed = false;
    if fold_degenerate_cond_branches(module) {
        changed = true;
    }
    if strip_stale_loop_merges(module) {
        changed = true;
    }

    let cfg = CfgAnalysis::analyze(module);
    let reachable_set: BTreeSet<BlockId> = cfg.rpo.iter().copied().collect();
    let mut kept_order: Vec<BlockId> = cfg.rpo.clone();
    let mut kept_set: BTreeSet<BlockId> = reachable_set.clone();
    let by_id: BTreeMap<BlockId, usize> = module
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    for &blk_id in &cfg.rpo {
        if let Some(&pos) = by_id.get(&blk_id) {
            for target in collect_merge_targets(&module.blocks[pos]) {
                if by_id.contains_key(&target) && kept_set.insert(target) {
                    kept_order.push(target);
                }
            }
        }
    }

    let old_order: Vec<BlockId> = module.blocks.iter().map(|b| b.id).collect();
    if old_order != kept_order {
        let mut drained: BTreeMap<BlockId, IrBlock> =
            module.blocks.drain(..).map(|b| (b.id, b)).collect();
        for id in kept_order {
            if let Some(block) = drained.remove(&id) {
                module.blocks.push(block);
            }
        }
        changed = true;
    }

    for block in &mut module.blocks {
        if !reachable_set.contains(&block.id) && !is_unreachable_stub(block) {
            block.instructions = vec![IrInst {
                result: None,
                result_type: IrType::Void,
                op: IrOp::Unreachable,
            }];
            changed = true;
        }
    }

    let cfg_after = CfgAnalysis::analyze(module);
    for block in &mut module.blocks {
        let valid_preds: BTreeSet<BlockId> = cfg_after
            .preds
            .get(&block.id)
            .into_iter()
            .flatten()
            .copied()
            .collect();
        for inst in &mut block.instructions {
            if let IrOp::Phi { incoming } = &mut inst.op {
                let before = incoming.len();
                let mut seen = BTreeSet::new();
                incoming.retain(|&(pred, _)| valid_preds.contains(&pred) && seen.insert(pred));
                if incoming.len() != before {
                    changed = true;
                }
            }
        }
    }

    changed
}

fn fold_constant_cond_branches(module: &mut IrModule) -> bool {
    let mut const_bools = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result
                && let IrOp::Const { bits } = inst.op
            {
                const_bools.extend([(id, (bits & 1) != 0)]);
            }
        }
    }
    let mut folds = Vec::new();
    for block in &module.blocks {
        if let Some(IrOp::BranchConditional {
            cond,
            true_target,
            false_target,
            merge_block,
        }) = block.instructions.last().map(|i| &i.op)
            && let Some(&cond_val) = const_bools.get(cond)
        {
            let target = if cond_val {
                *true_target
            } else {
                *false_target
            };
            if can_fold_cond_branch(module, block.id, target, *merge_block) {
                folds.push((block.id, target));
            }
        }
    }
    let mut changed = false;
    for (blk_id, target) in folds {
        if let Some(block) = module.blocks.iter_mut().find(|b| b.id == blk_id)
            && fold_cond_branch_in_block(block, target)
        {
            changed = true;
        }
    }
    changed
}

pub(crate) fn simplify_trivial_phis(module: &mut IrModule) -> bool {
    let mut replacements = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            let Some(phi_id) = inst.result else {
                continue;
            };
            let IrOp::Phi { incoming } = &inst.op else {
                continue;
            };
            if let Some(rep) = trivial_phi_value(phi_id, incoming) {
                replacements.extend([(phi_id, rep)]);
            }
        }
    }
    if replacements.is_empty() {
        return false;
    }
    let mut changed = substitute_values(module, &replacements);
    for block in &mut module.blocks {
        let before = block.instructions.len();
        block
            .instructions
            .retain(|inst| inst.result.is_none_or(|id| !replacements.contains_key(&id)));
        if block.instructions.len() != before {
            changed = true;
        }
    }
    changed
}

fn thread_empty_jumps(module: &mut IrModule) -> bool {
    let cfg = CfgAnalysis::analyze(module);
    let protected = collect_all_protected_merge_targets(module);
    let loop_preheaders: BTreeSet<BlockId> = cfg
        .natural_loops(module)
        .into_iter()
        .filter_map(|l| l.preheader)
        .collect();
    let mut empty_targets = BTreeMap::new();
    for block in &module.blocks {
        if !cfg.is_reachable(block.id)
            || block.id == module.entry_block
            || protected.contains(&block.id)
            || loop_preheaders.contains(&block.id)
        {
            continue;
        }
        if block.instructions.len() == 1
            && let IrOp::Branch { target } = block.instructions[0].op
            && target != block.id
            && target != module.entry_block
        {
            empty_targets.extend([(block.id, target)]);
        }
    }
    if empty_targets.is_empty() {
        return false;
    }

    let blocks_with_phis: BTreeSet<BlockId> = module
        .blocks
        .iter()
        .filter(|b| {
            b.instructions
                .iter()
                .any(|i| matches!(i.op, IrOp::Phi { .. }))
        })
        .map(|b| b.id)
        .collect();

    let mut changed = false;
    for (empty_blk, target) in empty_targets {
        let preds = cfg.preds.get(&empty_blk).cloned().unwrap_or_default();
        if preds.is_empty() {
            continue;
        }
        let target_has_phis = blocks_with_phis.contains(&target);
        let conflict = target_has_phis
            && preds
                .iter()
                .any(|&p| cfg.succs.get(&p).is_some_and(|ss| ss.contains(&target)));
        if conflict {
            continue;
        }
        for block in &mut module.blocks {
            if preds.contains(&block.id)
                && let Some(last) = block.instructions.last_mut()
            {
                let mut rewrote = false;
                remap_op_blocks(&mut last.op, &mut |b| {
                    if b == empty_blk {
                        rewrote = true;
                        target
                    } else {
                        b
                    }
                });
                if rewrote {
                    changed = true;
                }
            }
        }
        if target_has_phis
            && let Some(target_blk) = module.blocks.iter_mut().find(|b| b.id == target)
        {
            for inst in &mut target_blk.instructions {
                if let IrOp::Phi { incoming } = &mut inst.op
                    && let Some(pos) = incoming.iter().position(|&(p, _)| p == empty_blk)
                {
                    let (_, val) = incoming.remove(pos);
                    for &p in &preds {
                        incoming.push((p, val));
                    }
                }
            }
        }
        if changed {
            return true;
        }
    }
    false
}

fn merge_straight_line_blocks(module: &mut IrModule) -> bool {
    let cfg = CfgAnalysis::analyze(module);
    let protected = collect_all_protected_merge_targets(module);
    let mut candidate: Option<(BlockId, BlockId)> = None;
    for block in &module.blocks {
        if !cfg.is_reachable(block.id) || block_loop_merge(block).is_some() {
            continue;
        }
        let Some(IrOp::Branch { target }) = block.instructions.last().map(|i| &i.op) else {
            continue;
        };
        let target = *target;
        if !cfg.is_reachable(target)
            || target == block.id
            || target == module.entry_block
            || protected.contains(&target)
        {
            continue;
        }
        let single_pred = cfg
            .preds
            .get(&target)
            .is_some_and(|ps| ps.len() == 1 && ps[0] == block.id);
        if !single_pred {
            continue;
        }
        let target_blocked = module
            .blocks
            .iter()
            .find(|b| b.id == target)
            .is_some_and(|b| {
                block_loop_merge(b).is_some()
                    || b.instructions
                        .iter()
                        .any(|i| matches!(i.op, IrOp::Phi { .. }))
            });
        if target_blocked {
            continue;
        }
        candidate = Some((block.id, target));
        break;
    }

    let Some((pred_id, succ_id)) = candidate else {
        return false;
    };
    let Some(succ_pos) = module.blocks.iter().position(|b| b.id == succ_id) else {
        return false;
    };
    let succ_block = module.blocks.remove(succ_pos);
    if let Some(pred_block) = module.blocks.iter_mut().find(|b| b.id == pred_id) {
        let new_len = pred_block.instructions.len().saturating_sub(1);
        pred_block.instructions.truncate(new_len);
        pred_block.instructions.extend(succ_block.instructions);
    }
    for block in &mut module.blocks {
        for inst in &mut block.instructions {
            remap_op_blocks(&mut inst.op, &mut |b| {
                if b == succ_id { pred_id } else { b }
            });
        }
    }
    true
}

pub(crate) fn simplify_cfg(module: &mut IrModule) -> bool {
    let mut any_changed = false;
    loop {
        let mut iter_changed = false;
        if fold_constant_cond_branches(module) {
            iter_changed = true;
        }
        if normalize_cfg(module) {
            iter_changed = true;
        }
        if simplify_trivial_phis(module) {
            iter_changed = true;
        }
        if thread_empty_jumps(module) {
            iter_changed = true;
        }
        if merge_straight_line_blocks(module) {
            iter_changed = true;
        }
        if !iter_changed {
            break;
        }
        any_changed = true;
    }
    any_changed
}
