// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};

use uvr_shader_core::{BlockId, DecodeErrorKind, IrErrorKind, ShaderError};

use crate::cfg_dom::{compute_dominators, compute_post_dominators, verify_reducible};
use crate::cfg_execz_fold::find_foldable_execz_branches;
use crate::cfg_graph::compute_rpo_from_succs;
use crate::cfg_ladder::structurize_with_guard_ladders;
use crate::cfg_merge::{
    annotate_loops_and_selections, normalize_loop_latches, split_selection_loop_headers,
};
use crate::cfg_reduce::dispatch_cycle_entries;
use crate::cfg_struct::{rebuild_edges, reindex_blocks_rpo};
use crate::decoder::{DecodedProgram, Gfx10InstKind};
use crate::opcodes::{
    SOPP_OP_BRANCH, SOPP_OP_CBRANCH_EXECNZ, SOPP_OP_CBRANCH_EXECZ, SOPP_OP_CBRANCH_SCC0,
    SOPP_OP_CBRANCH_SCC1, SOPP_OP_CBRANCH_VCCNZ, SOPP_OP_CBRANCH_VCCZ, is_sopp_endpgm,
};

pub use crate::cfg_graph::{
    BranchCondKind, CfgBlock, CfgRouteWrite, CfgTerminator, ControlFlowGraph, block_id_from_usize,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SoppBranchKind {
    Unconditional,
    Conditional(BranchCondKind),
}

pub(crate) const fn classify_sopp_branch(op: u8) -> Option<SoppBranchKind> {
    match op {
        SOPP_OP_BRANCH => Some(SoppBranchKind::Unconditional),
        SOPP_OP_CBRANCH_SCC0 => Some(SoppBranchKind::Conditional(BranchCondKind::Scc0)),
        SOPP_OP_CBRANCH_SCC1 => Some(SoppBranchKind::Conditional(BranchCondKind::Scc1)),
        SOPP_OP_CBRANCH_VCCZ => Some(SoppBranchKind::Conditional(BranchCondKind::Vccz)),
        SOPP_OP_CBRANCH_VCCNZ => Some(SoppBranchKind::Conditional(BranchCondKind::Vccnz)),
        SOPP_OP_CBRANCH_EXECZ => Some(SoppBranchKind::Conditional(BranchCondKind::Execz)),
        SOPP_OP_CBRANCH_EXECNZ => Some(SoppBranchKind::Conditional(BranchCondKind::Execnz)),
        _ => None,
    }
}

pub(crate) fn resolve_branch_target(
    pc: usize,
    simm16: i16,
    pc_to_idx: &BTreeMap<usize, usize>,
) -> Result<usize, ShaderError> {
    let pc_i64 = i64::try_from(pc).map_err(|_| ShaderError::DecodeFailed {
        offset: pc,
        reason: DecodeErrorKind::InvalidBranchOffset { target_pc: -1 },
    })?;
    let target_pc_i64 = pc_i64 + 4 + i64::from(simm16) * 4;
    let target_pc = usize::try_from(target_pc_i64).map_err(|_| ShaderError::DecodeFailed {
        offset: pc,
        reason: DecodeErrorKind::InvalidBranchOffset {
            target_pc: target_pc_i64,
        },
    })?;
    pc_to_idx
        .get(&target_pc)
        .copied()
        .ok_or(ShaderError::DecodeFailed {
            offset: pc,
            reason: DecodeErrorKind::InvalidBranchOffset {
                target_pc: target_pc_i64,
            },
        })
}

pub(crate) fn build_pc_to_idx(program: &DecodedProgram) -> BTreeMap<usize, usize> {
    let mut pc_to_idx = BTreeMap::new();
    for (idx, inst) in program.instructions.iter().enumerate() {
        let prev = pc_to_idx.insert(inst.pc, idx);
        debug_assert!(prev.is_none());
    }
    pc_to_idx
}

pub(crate) enum RawTerm {
    Branch(usize),
    CondBranch {
        cond: BranchCondKind,
        taken: usize,
        fallthrough: usize,
    },
    Endpgm,
    Missing,
}

pub(crate) struct RawBlock {
    pub(crate) inst_start: usize,
    pub(crate) inst_end: usize,
    pub(crate) term: RawTerm,
}

pub(crate) struct RawBlockMap {
    pub(crate) blocks: Vec<RawBlock>,
    pub(crate) start_to_block: BTreeMap<usize, usize>,
    pub(crate) entry_is_branch_target: bool,
}

fn classify_block_terminator(
    program: &DecodedProgram,
    block_idx: usize,
    inst_end: usize,
    leader_count: usize,
    pc_to_idx: &BTreeMap<usize, usize>,
    start_to_block: &BTreeMap<usize, usize>,
) -> Result<RawTerm, ShaderError> {
    let last_idx = inst_end - 1;
    let last_inst = &program.instructions[last_idx];
    let fallthrough = if block_idx + 1 < leader_count {
        RawTerm::Branch(block_idx + 1)
    } else {
        RawTerm::Missing
    };
    let Gfx10InstKind::Sopp { op, simm16 } = last_inst.kind else {
        return Ok(fallthrough);
    };
    if let Some(branch_kind) = classify_sopp_branch(op) {
        let target_inst = resolve_branch_target(last_inst.pc, simm16, pc_to_idx)?;
        let block_id = block_id_from_usize(block_idx)?;
        let Some(&target_block) = start_to_block.get(&target_inst) else {
            return Err(ShaderError::InvalidIr {
                block: block_id,
                reason: IrErrorKind::InvalidBranchTarget {
                    target_block: block_id,
                },
            });
        };
        return Ok(match branch_kind {
            SoppBranchKind::Unconditional => RawTerm::Branch(target_block),
            SoppBranchKind::Conditional(cond) => {
                if block_idx + 1 < leader_count {
                    RawTerm::CondBranch {
                        cond,
                        taken: target_block,
                        fallthrough: block_idx + 1,
                    }
                } else {
                    RawTerm::Missing
                }
            }
        });
    }
    if is_sopp_endpgm(op) {
        return Ok(RawTerm::Endpgm);
    }
    Ok(fallthrough)
}

pub(crate) fn discover_raw_block_map(
    program: &DecodedProgram,
    pc_to_idx: &BTreeMap<usize, usize>,
    folded_execz: &HashSet<usize>,
) -> Result<RawBlockMap, ShaderError> {
    let mut leaders = vec![0usize];
    let mut entry_is_branch_target = false;
    for (idx, inst) in program.instructions.iter().enumerate() {
        if folded_execz.contains(&idx) {
            continue;
        }
        if let Gfx10InstKind::Sopp { op, simm16 } = inst.kind {
            if classify_sopp_branch(op).is_some() {
                let target_idx = resolve_branch_target(inst.pc, simm16, pc_to_idx)?;
                if target_idx == 0 {
                    entry_is_branch_target = true;
                }
                leaders.push(target_idx);
                if idx + 1 < program.instructions.len() {
                    leaders.push(idx + 1);
                }
            } else if is_sopp_endpgm(op) && idx + 1 < program.instructions.len() {
                leaders.push(idx + 1);
            }
        }
    }
    leaders.sort_unstable();
    leaders.dedup();

    let mut start_to_block = BTreeMap::new();
    for (block_idx, &start) in leaders.iter().enumerate() {
        let prev = start_to_block.insert(start, block_idx);
        debug_assert!(prev.is_none());
    }

    let mut blocks = Vec::with_capacity(leaders.len() + usize::from(entry_is_branch_target));
    for (block_idx, &inst_start) in leaders.iter().enumerate() {
        let inst_end = leaders
            .get(block_idx + 1)
            .copied()
            .unwrap_or(program.instructions.len());
        let term = classify_block_terminator(
            program,
            block_idx,
            inst_end,
            leaders.len(),
            pc_to_idx,
            &start_to_block,
        )?;
        blocks.push(RawBlock {
            inst_start,
            inst_end,
            term,
        });
    }

    Ok(RawBlockMap {
        blocks,
        start_to_block,
        entry_is_branch_target,
    })
}

fn discover_raw_blocks(
    program: &DecodedProgram,
    pc_to_idx: &BTreeMap<usize, usize>,
    folded_execz: &HashSet<usize>,
) -> Result<Vec<RawBlock>, ShaderError> {
    let RawBlockMap {
        blocks: mut raw_blocks,
        entry_is_branch_target,
        ..
    } = discover_raw_block_map(program, pc_to_idx, folded_execz)?;

    if entry_is_branch_target {
        for block in &mut raw_blocks {
            match &mut block.term {
                RawTerm::Branch(t) => *t += 1,
                RawTerm::CondBranch {
                    taken, fallthrough, ..
                } => {
                    *taken += 1;
                    *fallthrough += 1;
                }
                RawTerm::Endpgm | RawTerm::Missing => {}
            }
        }
        raw_blocks.insert(
            0,
            RawBlock {
                inst_start: 0,
                inst_end: 0,
                term: RawTerm::Branch(1),
            },
        );
    }

    Ok(raw_blocks)
}

fn build_initial_rpo_blocks(raw_blocks: &[RawBlock]) -> Result<Vec<CfgBlock>, ShaderError> {
    let raw_succs: Vec<Vec<usize>> = raw_blocks
        .iter()
        .map(|b| match b.term {
            RawTerm::Branch(t) => vec![t],
            RawTerm::CondBranch {
                taken, fallthrough, ..
            } => {
                if taken == fallthrough {
                    vec![taken]
                } else {
                    vec![taken, fallthrough]
                }
            }
            RawTerm::Endpgm | RawTerm::Missing => Vec::new(),
        })
        .collect();
    let rpo = compute_rpo_from_succs(&raw_succs);

    let mut old_to_new = vec![None; raw_blocks.len()];
    for (new_idx, &old_idx) in rpo.iter().enumerate() {
        old_to_new[old_idx] = Some(new_idx);
    }

    let mut blocks = Vec::with_capacity(rpo.len());
    for (new_idx, &old_idx) in rpo.iter().enumerate() {
        let block_id = block_id_from_usize(new_idx)?;
        let raw = &raw_blocks[old_idx];
        let terminator = match raw.term {
            RawTerm::Branch(old_t) => {
                let t = old_to_new[old_t].ok_or(ShaderError::InvalidIr {
                    block: block_id,
                    reason: IrErrorKind::InvalidBranchTarget {
                        target_block: block_id,
                    },
                })?;
                CfgTerminator::Branch {
                    target: block_id_from_usize(t)?,
                }
            }
            RawTerm::CondBranch {
                cond,
                taken,
                fallthrough,
            } => {
                let t = old_to_new[taken].ok_or(ShaderError::InvalidIr {
                    block: block_id,
                    reason: IrErrorKind::InvalidBranchTarget {
                        target_block: block_id,
                    },
                })?;
                let f = old_to_new[fallthrough].ok_or(ShaderError::InvalidIr {
                    block: block_id,
                    reason: IrErrorKind::InvalidBranchTarget {
                        target_block: block_id,
                    },
                })?;
                CfgTerminator::CondBranch {
                    cond,
                    true_target: block_id_from_usize(t)?,
                    false_target: block_id_from_usize(f)?,
                    merge_block: None,
                }
            }
            RawTerm::Endpgm => CfgTerminator::Endpgm,
            RawTerm::Missing => {
                return Err(ShaderError::InvalidIr {
                    block: block_id,
                    reason: IrErrorKind::MissingTerminator,
                });
            }
        };
        blocks.push(CfgBlock {
            id: block_id,
            inst_start: raw.inst_start,
            inst_end: raw.inst_end,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator,
            loop_header: None,
            cfg_route_writes: Vec::new(),
        });
    }
    Ok(blocks)
}

fn unify_endpgm_blocks(blocks: &mut Vec<CfgBlock>) -> Result<(), ShaderError> {
    let endpgm_count = blocks
        .iter()
        .filter(|b| matches!(b.terminator, CfgTerminator::Endpgm))
        .count();
    if endpgm_count < 2 {
        return Ok(());
    }
    let exit_id = block_id_from_usize(blocks.len())?;
    for block in blocks.iter_mut() {
        if matches!(block.terminator, CfgTerminator::Endpgm) {
            block.terminator = CfgTerminator::Branch { target: exit_id };
        }
    }
    blocks.push(CfgBlock {
        id: exit_id,
        inst_start: 0,
        inst_end: 0,
        preds: Vec::new(),
        succs: Vec::new(),
        terminator: CfgTerminator::Endpgm,
        loop_header: None,
        cfg_route_writes: Vec::new(),
    });
    Ok(())
}

fn reindex_and_analyze(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &mut Vec<Vec<usize>>,
    succs_idx: &mut Vec<Vec<usize>>,
    idom: &mut Vec<usize>,
) -> Result<(), ShaderError> {
    *blocks = reindex_blocks_rpo(blocks, BTreeMap::new(), HashSet::new())?.blocks;
    (*preds_idx, *succs_idx) = rebuild_edges(blocks);
    *idom = compute_dominators(blocks.len(), preds_idx)?;
    Ok(())
}

fn reduce_and_normalize_latches(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &mut Vec<Vec<usize>>,
    succs_idx: &mut Vec<Vec<usize>>,
    idom: &mut Vec<usize>,
    next_route_slot: &mut u32,
) -> Result<(), ShaderError> {
    let max_rounds = blocks.len().saturating_add(1).max(2);
    let mut converged = false;
    for _ in 0..max_rounds {
        let reduced = dispatch_cycle_entries(blocks, preds_idx, succs_idx, next_route_slot)?;
        if reduced {
            reindex_and_analyze(blocks, preds_idx, succs_idx, idom)?;
        }
        let normalized = normalize_loop_latches(blocks, succs_idx, idom)?;
        if normalized {
            reindex_and_analyze(blocks, preds_idx, succs_idx, idom)?;
        }
        if !reduced && !normalized {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(ShaderError::InvalidIr {
            block: BlockId(0),
            reason: IrErrorKind::IrreducibleControlFlow,
        });
    }
    verify_reducible(succs_idx, idom)
}

pub fn build_cfg(program: &DecodedProgram) -> Result<ControlFlowGraph, ShaderError> {
    if program.instructions.is_empty() {
        return Err(ShaderError::DecodeFailed {
            offset: 0,
            reason: DecodeErrorKind::EmptyProgram,
        });
    }
    let pc_to_idx = build_pc_to_idx(program);
    let folded_execz = find_foldable_execz_branches(program, &pc_to_idx)?;
    let raw_blocks = discover_raw_blocks(program, &pc_to_idx, &folded_execz)?;
    let mut blocks = build_initial_rpo_blocks(&raw_blocks)?;
    unify_endpgm_blocks(&mut blocks)?;
    let mut next_route_slot = 0u32;

    let (mut preds_idx, mut succs_idx) = rebuild_edges(&mut blocks);
    let mut idom = compute_dominators(blocks.len(), &preds_idx)?;
    reduce_and_normalize_latches(
        &mut blocks,
        &mut preds_idx,
        &mut succs_idx,
        &mut idom,
        &mut next_route_slot,
    )?;

    if structurize_with_guard_ladders(
        &mut blocks,
        &preds_idx,
        &succs_idx,
        &idom,
        &mut next_route_slot,
    )? {
        reindex_and_analyze(&mut blocks, &mut preds_idx, &mut succs_idx, &mut idom)?;
        reduce_and_normalize_latches(
            &mut blocks,
            &mut preds_idx,
            &mut succs_idx,
            &mut idom,
            &mut next_route_slot,
        )?;
    }

    let mut post_dom = compute_post_dominators(blocks.len(), &succs_idx)?;

    if split_selection_loop_headers(&mut blocks, &preds_idx, &succs_idx, &idom, &post_dom)? {
        reindex_and_analyze(&mut blocks, &mut preds_idx, &mut succs_idx, &mut idom)?;
        reduce_and_normalize_latches(
            &mut blocks,
            &mut preds_idx,
            &mut succs_idx,
            &mut idom,
            &mut next_route_slot,
        )?;
        post_dom = compute_post_dominators(blocks.len(), &succs_idx)?;
    }

    let orig_len = blocks.len();
    let back_edge_preds =
        annotate_loops_and_selections(&mut blocks, &preds_idx, &succs_idx, &idom, &post_dom)?;

    let folded_execz_pcs = folded_execz
        .into_iter()
        .map(|idx| program.instructions[idx].pc)
        .collect();
    if blocks.len() == orig_len {
        Ok(ControlFlowGraph {
            blocks,
            back_edge_preds,
            folded_execz_pcs,
        })
    } else {
        reindex_blocks_rpo(&blocks, back_edge_preds, folded_execz_pcs)
    }
}
