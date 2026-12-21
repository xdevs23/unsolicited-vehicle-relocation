// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ir::{IrInst, IrModule, IrOp, IrType, ValueId};
use crate::ir_cfg::{CfgAnalysis, is_dce_root, trivial_phi_value};
use crate::ir_const_eval::{ConstValue, eval_const_op};
use crate::ir_rewrite::{remap_op_uses, resolve_replacement, substitute_values};

fn try_copy_source(
    inst: &IrInst,
    types: &BTreeMap<ValueId, IrType>,
    consts: &BTreeMap<ValueId, ConstValue>,
) -> Option<ValueId> {
    let res_id = inst.result?;
    match &inst.op {
        IrOp::Convert { value } | IrOp::Bitcast { value } => {
            (types.get(value).copied() == Some(inst.result_type)).then_some(*value)
        }
        IrOp::Select {
            cond,
            if_true,
            if_false,
        } => {
            if if_true == if_false {
                return Some(*if_true);
            }
            match consts.get(cond).and_then(|c| c.as_bool()) {
                Some(true) => Some(*if_true),
                Some(false) => Some(*if_false),
                None => None,
            }
        }
        IrOp::Phi { incoming } => trivial_phi_value(res_id, incoming),
        _ => None,
    }
}

pub(crate) fn propagate_copies_and_constants(module: &mut IrModule) -> bool {
    let cfg = CfgAnalysis::analyze(module);
    let mut types = BTreeMap::new();
    let mut consts = BTreeMap::new();
    let mut replacements = BTreeMap::new();
    let mut changed = false;

    let pos_by_id: BTreeMap<_, _> = module
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    for &block_id in &cfg.rpo {
        let Some(&blk_idx) = pos_by_id.get(&block_id) else {
            continue;
        };
        for inst in &mut module.blocks[blk_idx].instructions {
            remap_op_uses(&mut inst.op, &mut |id| {
                let rep = resolve_replacement(&replacements, id);
                if rep != id {
                    changed = true;
                }
                rep
            });
            let Some(res_id) = inst.result else {
                continue;
            };
            types.extend([(res_id, inst.result_type)]);

            if let Some(src) = try_copy_source(inst, &types, &consts) {
                replacements.extend([(res_id, src)]);
                if let Some(&cv) = consts.get(&src) {
                    consts.extend([(res_id, cv)]);
                }
                changed = true;
                continue;
            }

            if let Some(cv) =
                eval_const_op(&inst.op, inst.result_type, |id| consts.get(&id).copied())
            {
                consts.extend([(res_id, cv)]);
                if !matches!(inst.op, IrOp::Const { .. })
                    && let Some(bits) = cv.splat_bits()
                {
                    inst.op = IrOp::Const { bits };
                    changed = true;
                }
            }
        }
    }

    if !replacements.is_empty() {
        if substitute_values(module, &replacements) {
            changed = true;
        }
        for block in &mut module.blocks {
            let before = block.instructions.len();
            block
                .instructions
                .retain(|inst| inst.result.is_none_or(|id| !replacements.contains_key(&id)));
            if block.instructions.len() != before {
                changed = true;
            }
        }
    }
    changed
}

pub(crate) fn eliminate_dead_code(module: &mut IrModule) -> bool {
    let mut def_loc: BTreeMap<ValueId, (usize, usize)> = BTreeMap::new();
    let mut live: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut worklist: VecDeque<(usize, usize)> = VecDeque::new();

    for (b_idx, block) in module.blocks.iter().enumerate() {
        for (i_idx, inst) in block.instructions.iter().enumerate() {
            if let Some(id) = inst.result {
                def_loc.extend([(id, (b_idx, i_idx))]);
            }
            if is_dce_root(inst) && live.insert((b_idx, i_idx)) {
                worklist.push_back((b_idx, i_idx));
            }
        }
    }

    while let Some((b_idx, i_idx)) = worklist.pop_front() {
        module.blocks[b_idx].instructions[i_idx]
            .op
            .visit_uses(&mut |val| {
                if let Some(&loc) = def_loc.get(&val)
                    && live.insert(loc)
                {
                    worklist.push_back(loc);
                }
            });
    }

    let mut changed = false;
    for (b_idx, block) in module.blocks.iter_mut().enumerate() {
        let before = block.instructions.len();
        let mut idx = 0usize;
        block.instructions.retain(|_| {
            let keep = live.contains(&(b_idx, idx));
            idx += 1;
            keep
        });
        if block.instructions.len() != before {
            changed = true;
        }
    }
    changed
}
