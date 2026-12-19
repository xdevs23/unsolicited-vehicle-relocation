// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg_graph::{
    CfgBlock, CfgTerminator, ControlFlowGraph, LoopHeaderInfo, block_id_from_usize,
    compute_rpo_from_succs,
};

fn collect_succs(blocks: &[CfgBlock]) -> Vec<Vec<usize>> {
    let mut succs_idx = vec![Vec::new(); blocks.len()];
    for (idx, block) in blocks.iter().enumerate() {
        match block.terminator {
            CfgTerminator::Branch { target } => {
                succs_idx[idx].push(usize::try_from(target.0).unwrap_or(0));
            }
            CfgTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                let t = usize::try_from(true_target.0).unwrap_or(0);
                let f = usize::try_from(false_target.0).unwrap_or(0);
                succs_idx[idx].push(t);
                if f != t {
                    succs_idx[idx].push(f);
                }
            }
            CfgTerminator::Endpgm | CfgTerminator::Unreachable => {}
        }
    }
    succs_idx
}

pub fn rebuild_edges(blocks: &mut [CfgBlock]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = blocks.len();
    let succs_idx = collect_succs(blocks);
    let mut preds_idx = vec![Vec::new(); n];
    for (idx, succs) in succs_idx.iter().enumerate() {
        for &s in succs {
            preds_idx[s].push(idx);
        }
    }
    for idx in 0..n {
        blocks[idx].preds = preds_idx[idx]
            .iter()
            .map(|&p| BlockId(u32::try_from(p).unwrap_or(0)))
            .collect();
        blocks[idx].succs = succs_idx[idx]
            .iter()
            .map(|&s| BlockId(u32::try_from(s).unwrap_or(0)))
            .collect();
    }
    (preds_idx, succs_idx)
}

fn append_referenced_merge_blocks(blocks: &[CfgBlock], rpo: &mut Vec<usize>) {
    let mut in_rpo = vec![false; blocks.len()];
    for &idx in rpo.iter() {
        in_rpo[idx] = true;
    }
    let mut cursor = 0usize;
    while cursor < rpo.len() {
        let b = &blocks[rpo[cursor]];
        let mut refs = [None; 3];
        let mut count = 0usize;
        if let Some(info) = b.loop_header {
            refs[count] = Some(info.merge_block);
            count += 1;
            refs[count] = Some(info.continue_block);
            count += 1;
        }
        if let CfgTerminator::CondBranch {
            merge_block: Some(m),
            ..
        } = b.terminator
        {
            refs[count] = Some(m);
            count += 1;
        }
        for id in refs.into_iter().take(count).flatten() {
            if let Ok(target_idx) = usize::try_from(id.0)
                && target_idx < blocks.len()
                && !in_rpo[target_idx]
            {
                in_rpo[target_idx] = true;
                rpo.push(target_idx);
            }
        }
        cursor += 1;
    }
}

pub fn reindex_blocks_rpo(
    blocks: &[CfgBlock],
    back_edge_preds: BTreeMap<BlockId, Vec<BlockId>>,
    folded_execz_pcs: HashSet<usize>,
) -> Result<ControlFlowGraph, ShaderError> {
    let succs = collect_succs(blocks);
    let mut rpo = compute_rpo_from_succs(&succs);
    append_referenced_merge_blocks(blocks, &mut rpo);
    let mut old_to_new: Vec<Option<BlockId>> = vec![None; blocks.len()];
    for (new_idx, &old_idx) in rpo.iter().enumerate() {
        old_to_new[old_idx] = Some(block_id_from_usize(new_idx)?);
    }
    let remap = |src: BlockId, id: BlockId| -> Result<BlockId, ShaderError> {
        let old_idx = usize::try_from(id.0).map_err(|_| ShaderError::InvalidIr {
            block: src,
            reason: IrErrorKind::InvalidBranchTarget { target_block: id },
        })?;
        old_to_new
            .get(old_idx)
            .and_then(|opt| *opt)
            .ok_or(ShaderError::InvalidIr {
                block: src,
                reason: IrErrorKind::InvalidBranchTarget { target_block: id },
            })
    };

    let mut out_blocks = Vec::with_capacity(rpo.len());
    for (new_idx, &old_idx) in rpo.iter().enumerate() {
        let old = &blocks[old_idx];
        let src = old.id;
        let terminator = match old.terminator {
            CfgTerminator::Branch { target } => CfgTerminator::Branch {
                target: remap(src, target)?,
            },
            CfgTerminator::CondBranch {
                cond,
                true_target,
                false_target,
                merge_block,
            } => CfgTerminator::CondBranch {
                cond,
                true_target: remap(src, true_target)?,
                false_target: remap(src, false_target)?,
                merge_block: match merge_block {
                    Some(m) => Some(remap(src, m)?),
                    None => None,
                },
            },
            CfgTerminator::Endpgm => CfgTerminator::Endpgm,
            CfgTerminator::Unreachable => CfgTerminator::Unreachable,
        };
        let loop_header = match old.loop_header {
            Some(info) => Some(LoopHeaderInfo {
                merge_block: remap(src, info.merge_block)?,
                continue_block: remap(src, info.continue_block)?,
            }),
            None => None,
        };
        out_blocks.push(CfgBlock {
            id: block_id_from_usize(new_idx)?,
            inst_start: old.inst_start,
            inst_end: old.inst_end,
            body_end: old.body_end,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator,
            loop_header,
            cfg_route_writes: old.cfg_route_writes.clone(),
        });
    }
    let (reindexed_preds, reindexed_succs) = rebuild_edges(&mut out_blocks);
    debug_assert_eq!(reindexed_preds.len(), out_blocks.len());
    debug_assert_eq!(reindexed_succs.len(), out_blocks.len());

    let mut out_back_edges = BTreeMap::new();
    for (h, latches) in back_edge_preds {
        let new_h = remap(h, h)?;
        let mut new_latches = Vec::with_capacity(latches.len());
        for l in latches {
            new_latches.push(remap(h, l)?);
        }
        let prev = out_back_edges.insert(new_h, new_latches);
        debug_assert!(prev.is_none());
    }
    Ok(ControlFlowGraph {
        blocks: out_blocks,
        back_edge_preds: out_back_edges,
        folded_execz_pcs,
    })
}
