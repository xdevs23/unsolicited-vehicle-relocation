// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BlockId, IrBlock, IrModule, IrOp, IrType, ValueId};
use crate::ir_cfg::{CfgAnalysis, block_successors, is_terminator};
use crate::ir_verify_buffer::verify_code_data_load;
pub use crate::ir_verify_error::IrVerifyError;
use crate::ir_verify_types::verify_inst_types;

#[derive(Clone, Copy)]
pub(crate) struct DefSite {
    pub block: BlockId,
    pub index: usize,
    pub ty: IrType,
}

enum ResultRule {
    VoidOnly,
    RequiredValue,
    OptionalValue,
}

const fn op_result_rule(op: &IrOp) -> ResultRule {
    match op {
        IrOp::BufferStore { .. }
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
        | IrOp::Unreachable => ResultRule::VoidOnly,
        IrOp::BufferAtomic { .. }
        | IrOp::BufferAtomicCompareExchange { .. }
        | IrOp::GlobalAtomic { .. }
        | IrOp::GlobalAtomicCompareExchange { .. }
        | IrOp::ImageAtomic { .. }
        | IrOp::ImageAtomicCompareExchange { .. }
        | IrOp::SharedAtomic { .. }
        | IrOp::SharedAtomicCompareExchange { .. } => ResultRule::OptionalValue,
        _ => ResultRule::RequiredValue,
    }
}

fn verify_branch_target(
    block: BlockId,
    target: BlockId,
    entry_block: BlockId,
    known_blocks: &BTreeSet<BlockId>,
) -> Result<(), IrVerifyError> {
    if !known_blocks.contains(&target) {
        return Err(IrVerifyError::InvalidBranchTarget { block, target });
    }
    if target == entry_block {
        return Err(IrVerifyError::BranchToEntryBlock { block });
    }
    Ok(())
}

fn verify_targets(
    block: BlockId,
    inst_index: usize,
    result: Option<ValueId>,
    op: &IrOp,
    entry_block: BlockId,
    known_blocks: &BTreeSet<BlockId>,
) -> Result<(), IrVerifyError> {
    match op {
        IrOp::Branch { target } => verify_branch_target(block, *target, entry_block, known_blocks),
        IrOp::BranchConditional {
            true_target,
            false_target,
            merge_block,
            ..
        } => {
            verify_branch_target(block, *true_target, entry_block, known_blocks)?;
            verify_branch_target(block, *false_target, entry_block, known_blocks)?;
            if let Some(merge) = merge_block {
                if !known_blocks.contains(merge) {
                    return Err(IrVerifyError::InvalidMergeTarget {
                        block,
                        target: *merge,
                    });
                }
                if *merge == block || *merge == entry_block {
                    return Err(IrVerifyError::InvalidStructuredMerge { block });
                }
            }
            Ok(())
        }
        IrOp::LoopMerge {
            merge_block,
            continue_block,
        } => {
            if !known_blocks.contains(merge_block) {
                return Err(IrVerifyError::InvalidMergeTarget {
                    block,
                    target: *merge_block,
                });
            }
            if !known_blocks.contains(continue_block) {
                return Err(IrVerifyError::InvalidMergeTarget {
                    block,
                    target: *continue_block,
                });
            }
            if *merge_block == *continue_block
                || *merge_block == block
                || *continue_block == block
                || *merge_block == entry_block
                || *continue_block == entry_block
            {
                return Err(IrVerifyError::InvalidStructuredMerge { block });
            }
            Ok(())
        }
        IrOp::Phi { incoming } => {
            let Some(value) = result else {
                return Err(IrVerifyError::ResultPresenceMismatch { block, inst_index });
            };
            for &(pred, _) in incoming {
                if !known_blocks.contains(&pred) {
                    return Err(IrVerifyError::InvalidPhiPredecessor { block, pred, value });
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn verify_block_structure(
    block: &IrBlock,
    entry_block: BlockId,
    known_blocks: &BTreeSet<BlockId>,
    defs: &mut BTreeMap<ValueId, DefSite>,
) -> Result<(), IrVerifyError> {
    if block.instructions.is_empty() {
        return Err(IrVerifyError::MissingTerminator { block: block.id });
    }
    let last_idx = block.instructions.len() - 1;
    let mut saw_non_phi = false;
    for (idx, inst) in block.instructions.iter().enumerate() {
        if let IrType::Vector { lanes, .. } = inst.result_type
            && !(2..=4).contains(&lanes)
        {
            return Err(IrVerifyError::InvalidVectorLanes {
                block: block.id,
                inst_index: idx,
                lanes,
            });
        }
        match op_result_rule(&inst.op) {
            ResultRule::VoidOnly => {
                if inst.result.is_some() || inst.result_type != IrType::Void {
                    return Err(IrVerifyError::ResultPresenceMismatch {
                        block: block.id,
                        inst_index: idx,
                    });
                }
            }
            ResultRule::RequiredValue => {
                if inst.result.is_none() || inst.result_type == IrType::Void {
                    return Err(IrVerifyError::ResultPresenceMismatch {
                        block: block.id,
                        inst_index: idx,
                    });
                }
            }
            ResultRule::OptionalValue => {
                if inst.result.is_some() && inst.result_type == IrType::Void {
                    return Err(IrVerifyError::ResultPresenceMismatch {
                        block: block.id,
                        inst_index: idx,
                    });
                }
            }
        }
        if let Some(val_id) = inst.result {
            if defs.contains_key(&val_id) {
                return Err(IrVerifyError::DuplicateValueId {
                    block: block.id,
                    value: val_id,
                });
            }
            defs.extend([(
                val_id,
                DefSite {
                    block: block.id,
                    index: idx,
                    ty: inst.result_type,
                },
            )]);
        }
        if matches!(inst.op, IrOp::Phi { .. }) {
            if saw_non_phi {
                return Err(IrVerifyError::MisplacedPhi {
                    block: block.id,
                    inst_index: idx,
                });
            }
        } else {
            saw_non_phi = true;
        }
        if matches!(inst.op, IrOp::LoopMerge { .. }) {
            let valid_pos = idx + 1 == last_idx
                && matches!(
                    block.instructions[last_idx].op,
                    IrOp::Branch { .. } | IrOp::BranchConditional { .. }
                );
            if !valid_pos {
                return Err(IrVerifyError::MisplacedLoopMerge {
                    block: block.id,
                    inst_index: idx,
                });
            }
        }
        if is_terminator(&inst.op) && idx != last_idx {
            return Err(IrVerifyError::TerminatorNotLast {
                block: block.id,
                inst_index: idx,
            });
        }
        verify_targets(
            block.id,
            idx,
            inst.result,
            &inst.op,
            entry_block,
            known_blocks,
        )?;
    }
    if !is_terminator(&block.instructions[last_idx].op) {
        return Err(IrVerifyError::MissingTerminator { block: block.id });
    }
    Ok(())
}

fn collect_all_predecessors(module: &IrModule) -> BTreeMap<BlockId, BTreeSet<BlockId>> {
    let mut preds: BTreeMap<BlockId, BTreeSet<BlockId>> = module
        .blocks
        .iter()
        .map(|b| (b.id, BTreeSet::new()))
        .collect();
    for block in &module.blocks {
        for succ in block_successors(block) {
            if let Some(pred_set) = preds.get_mut(&succ) {
                pred_set.extend([block.id]);
            }
        }
    }
    preds
}

fn verify_block_uses_and_phis(
    cfg: &CfgAnalysis,
    all_preds: &BTreeMap<BlockId, BTreeSet<BlockId>>,
    defs: &BTreeMap<ValueId, DefSite>,
    block: &IrBlock,
) -> Result<(), IrVerifyError> {
    let block_preds = all_preds.get(&block.id);
    let reachable = cfg.is_reachable(block.id);
    for (idx, inst) in block.instructions.iter().enumerate() {
        if let IrOp::Phi { incoming } = &inst.op {
            if block.id == cfg.entry {
                return Err(IrVerifyError::EntryBlockHasPhi { block: block.id });
            }
            let Some(phi_val) = inst.result else {
                return Err(IrVerifyError::ResultPresenceMismatch {
                    block: block.id,
                    inst_index: idx,
                });
            };
            let mut seen = BTreeSet::new();
            for &(pred, val) in incoming {
                if !seen.insert(pred) {
                    return Err(IrVerifyError::DuplicatePhiPredecessor {
                        block: block.id,
                        pred,
                        value: phi_val,
                    });
                }
                if !block_preds.is_some_and(|ps| ps.contains(&pred)) {
                    return Err(IrVerifyError::InvalidPhiPredecessor {
                        block: block.id,
                        pred,
                        value: phi_val,
                    });
                }
                let Some(def) = defs.get(&val) else {
                    return Err(IrVerifyError::UndefinedValue {
                        block: block.id,
                        value: val,
                    });
                };
                if reachable && cfg.is_reachable(pred) && !cfg.dominates(def.block, pred) {
                    return Err(IrVerifyError::UseNotDominatedByDef {
                        block: pred,
                        value: val,
                        def_block: def.block,
                    });
                }
            }
            if let Some(expected_preds) = block_preds {
                for &pred in expected_preds {
                    if !seen.contains(&pred) {
                        return Err(IrVerifyError::MissingPhiPredecessor {
                            block: block.id,
                            pred,
                            value: phi_val,
                        });
                    }
                }
            }
            continue;
        }

        let mut use_err: Option<IrVerifyError> = None;
        inst.op.visit_uses(&mut |val| {
            if use_err.is_some() {
                return;
            }
            let Some(def) = defs.get(&val) else {
                use_err = Some(IrVerifyError::UndefinedValue {
                    block: block.id,
                    value: val,
                });
                return;
            };
            if reachable {
                let dominated = if def.block == block.id {
                    def.index < idx
                } else {
                    cfg.dominates(def.block, block.id)
                };
                if !dominated {
                    use_err = Some(IrVerifyError::UseNotDominatedByDef {
                        block: block.id,
                        value: val,
                        def_block: def.block,
                    });
                }
            }
        });
        if let Some(err) = use_err {
            return Err(err);
        }
    }
    Ok(())
}

pub fn verify_module(module: &IrModule) -> Result<(), IrVerifyError> {
    if module.blocks.is_empty() {
        return Err(IrVerifyError::EmptyModule);
    }
    let mut known_blocks = BTreeSet::new();
    for block in &module.blocks {
        if !known_blocks.insert(block.id) {
            return Err(IrVerifyError::DuplicateBlockId { block: block.id });
        }
    }
    if !known_blocks.contains(&module.entry_block) {
        return Err(IrVerifyError::MissingEntryBlock {
            entry: module.entry_block,
        });
    }

    let mut defs = BTreeMap::new();
    for block in &module.blocks {
        verify_block_structure(block, module.entry_block, &known_blocks, &mut defs)?;
    }

    let cfg = CfgAnalysis::analyze(module);
    let all_preds = collect_all_predecessors(module);
    for block in &module.blocks {
        verify_block_uses_and_phis(&cfg, &all_preds, &defs, block)?;
        for (idx, inst) in block.instructions.iter().enumerate() {
            verify_inst_types(module.stage, &defs, block.id, idx, inst)?;
            verify_code_data_load(module.code_data.as_ref(), &defs, block.id, idx, inst)?;
        }
    }
    Ok(())
}
