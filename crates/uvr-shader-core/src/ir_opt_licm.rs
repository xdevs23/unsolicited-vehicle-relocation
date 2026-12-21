// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use crate::ir::{BlockId, IrInst, IrModule, IrOp, ValueId};
use crate::ir_cfg::{CfgAnalysis, is_pure_trap_free, is_terminator};

fn collect_def_blocks(module: &IrModule) -> BTreeMap<ValueId, BlockId> {
    let mut defs = BTreeMap::new();
    for block in &module.blocks {
        for inst in &block.instructions {
            if let Some(id) = inst.result {
                defs.extend([(id, block.id)]);
            }
        }
    }
    defs
}

fn is_loop_invariant(
    inst: &IrInst,
    loop_body: &std::collections::BTreeSet<BlockId>,
    preheader: BlockId,
    cfg: &CfgAnalysis,
    def_blocks: &BTreeMap<ValueId, BlockId>,
) -> bool {
    if is_terminator(&inst.op) || matches!(inst.op, IrOp::Phi { .. } | IrOp::LoopMerge { .. }) {
        return false;
    }
    if !is_pure_trap_free(inst) {
        return false;
    }
    let mut invariant = true;
    inst.op.visit_uses(&mut |val| {
        if !invariant {
            return;
        }
        let Some(&def_blk) = def_blocks.get(&val) else {
            invariant = false;
            return;
        };
        if loop_body.contains(&def_blk) || !cfg.dominates(def_blk, preheader) {
            invariant = false;
        }
    });
    invariant
}

pub(crate) fn run_licm(module: &mut IrModule) -> bool {
    let cfg = CfgAnalysis::analyze(module);
    let loops = cfg.natural_loops(module);
    if loops.is_empty() {
        return false;
    }
    let pos_by_id: BTreeMap<BlockId, usize> = module
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut def_blocks = collect_def_blocks(module);
    let mut any_changed = false;

    for nat_loop in &loops {
        let Some(preheader) = nat_loop.preheader else {
            continue;
        };
        let Some(&preheader_idx) = pos_by_id.get(&preheader) else {
            continue;
        };
        loop {
            let mut hoisted = Vec::new();
            for &blk_id in &cfg.rpo {
                if !nat_loop.body.contains(&blk_id) {
                    continue;
                }
                let Some(&blk_idx) = pos_by_id.get(&blk_id) else {
                    continue;
                };
                let old_insts = std::mem::take(&mut module.blocks[blk_idx].instructions);
                let mut kept = Vec::with_capacity(old_insts.len());
                for inst in old_insts {
                    if is_loop_invariant(&inst, &nat_loop.body, preheader, &cfg, &def_blocks) {
                        if let Some(res_id) = inst.result {
                            def_blocks.extend([(res_id, preheader)]);
                        }
                        hoisted.push(inst);
                    } else {
                        kept.push(inst);
                    }
                }
                module.blocks[blk_idx].instructions = kept;
            }
            if hoisted.is_empty() {
                break;
            }
            let pre_insts = &mut module.blocks[preheader_idx].instructions;
            let insert_at = pre_insts.len().saturating_sub(1);
            let tail = pre_insts.split_off(insert_at);
            pre_insts.extend(hoisted);
            pre_insts.extend(tail);
            any_changed = true;
        }
    }

    any_changed
}
