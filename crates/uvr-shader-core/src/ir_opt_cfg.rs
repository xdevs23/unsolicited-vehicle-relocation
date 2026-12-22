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

fn collect_empty_jump_targets(module: &IrModule, cfg: &CfgAnalysis) -> BTreeMap<BlockId, BlockId> {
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
    empty_targets
}

fn thread_empty_jumps(module: &mut IrModule) -> bool {
    let cfg = CfgAnalysis::analyze(module);
    let empty_targets = collect_empty_jump_targets(module, &cfg);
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

    let by_id: BTreeMap<BlockId, usize> = module
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut touched = BTreeSet::new();
    let mut any_changed = false;
    for (empty_blk, target) in empty_targets {
        if touched.contains(&empty_blk) || touched.contains(&target) {
            continue;
        }
        let Some(preds) = cfg.preds.get(&empty_blk).filter(|ps| !ps.is_empty()) else {
            continue;
        };
        if preds.iter().any(|p| touched.contains(p)) {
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
        let mut rewrote_any = false;
        for &p in preds {
            if let Some(&p_idx) = by_id.get(&p)
                && let Some(last) = module.blocks[p_idx].instructions.last_mut()
            {
                remap_op_blocks(&mut last.op, &mut |b| {
                    if b == empty_blk {
                        rewrote_any = true;
                        target
                    } else {
                        b
                    }
                });
            }
        }
        if !rewrote_any {
            continue;
        }
        if target_has_phis && let Some(&t_idx) = by_id.get(&target) {
            for inst in &mut module.blocks[t_idx].instructions {
                if let IrOp::Phi { incoming } = &mut inst.op
                    && let Some(pos) = incoming.iter().position(|&(p, _)| p == empty_blk)
                {
                    let (_, val) = incoming.remove(pos);
                    for &p in preds {
                        incoming.push((p, val));
                    }
                }
            }
        }
        if let Some(&e_idx) = by_id.get(&empty_blk) {
            module.blocks[e_idx].instructions = vec![IrInst {
                result: None,
                result_type: IrType::Void,
                op: IrOp::Unreachable,
            }];
        }
        touched.extend([empty_blk, target]);
        touched.extend(preds.iter().copied());
        any_changed = true;
    }
    any_changed
}

fn merge_straight_line_blocks(module: &mut IrModule) -> bool {
    let cfg = CfgAnalysis::analyze(module);
    let protected = collect_all_protected_merge_targets(module);
    let by_id: BTreeMap<BlockId, usize> = module
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut merge_next: BTreeMap<BlockId, BlockId> = BTreeMap::new();
    let mut is_succ: BTreeSet<BlockId> = BTreeSet::new();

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
        let Some(&target_idx) = by_id.get(&target) else {
            continue;
        };
        let target_blk = &module.blocks[target_idx];
        let target_blocked = block_loop_merge(target_blk).is_some()
            || target_blk
                .instructions
                .iter()
                .any(|i| matches!(i.op, IrOp::Phi { .. }));
        if target_blocked {
            continue;
        }
        merge_next.extend([(block.id, target)]);
        is_succ.extend([target]);
    }

    if merge_next.is_empty() {
        return false;
    }

    let mut remap: BTreeMap<BlockId, BlockId> = BTreeMap::new();
    for &head_id in merge_next.keys() {
        if is_succ.contains(&head_id) {
            continue;
        }
        let Some(&head_idx) = by_id.get(&head_id) else {
            continue;
        };
        let mut cur = head_id;
        while let Some(&next_id) = merge_next.get(&cur) {
            if next_id == head_id || remap.contains_key(&next_id) {
                break;
            }
            let Some(&next_idx) = by_id.get(&next_id) else {
                break;
            };
            let next_insts = std::mem::take(&mut module.blocks[next_idx].instructions);
            let new_len = module.blocks[head_idx].instructions.len().saturating_sub(1);
            module.blocks[head_idx].instructions.truncate(new_len);
            module.blocks[head_idx].instructions.extend(next_insts);
            remap.extend([(next_id, head_id)]);
            cur = next_id;
        }
    }

    if remap.is_empty() {
        return false;
    }

    module.blocks.retain(|b| !remap.contains_key(&b.id));
    for block in &mut module.blocks {
        for inst in &mut block.instructions {
            remap_op_blocks(&mut inst.op, &mut |b| remap.get(&b).copied().unwrap_or(b));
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
