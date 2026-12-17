// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg::{
    BranchCondKind, CfgBlock, CfgTerminator, ControlFlowGraph, LoopHeaderInfo, block_id_from_usize,
};
use crate::cfg_dom::{
    collect_loop_body, dominates, find_back_edges_by_header, find_loop_merge_outside,
};

pub fn compute_rpo_from_succs(succs: &[Vec<usize>]) -> Vec<usize> {
    let mut visited = vec![false; succs.len()];
    let mut postorder = Vec::new();
    let mut stack = vec![(0usize, false)];
    while let Some((node, expanded)) = stack.pop() {
        if expanded {
            postorder.push(node);
            continue;
        }
        if visited[node] {
            continue;
        }
        visited[node] = true;
        stack.push((node, true));
        for &next in succs[node].iter().rev() {
            if !visited[next] {
                stack.push((next, false));
            }
        }
    }
    postorder.reverse();
    postorder
}

pub fn rebuild_edges(blocks: &mut [CfgBlock]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = blocks.len();
    let mut preds_idx = vec![Vec::new(); n];
    let mut succs_idx = vec![Vec::new(); n];
    for (idx, block) in blocks.iter().enumerate() {
        match block.terminator {
            CfgTerminator::Branch { target } => {
                let t = usize::try_from(target.0).unwrap_or(0);
                succs_idx[idx].push(t);
                preds_idx[t].push(idx);
            }
            CfgTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                let t = usize::try_from(true_target.0).unwrap_or(0);
                let f = usize::try_from(false_target.0).unwrap_or(0);
                succs_idx[idx].push(t);
                preds_idx[t].push(idx);
                if f != t {
                    succs_idx[idx].push(f);
                    preds_idx[f].push(idx);
                }
            }
            CfgTerminator::Endpgm | CfgTerminator::Unreachable => {}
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
    mut blocks: Vec<CfgBlock>,
    back_edge_preds: BTreeMap<BlockId, Vec<BlockId>>,
) -> Result<ControlFlowGraph, ShaderError> {
    let (_, succs) = rebuild_edges(&mut blocks);
    let mut rpo = compute_rpo_from_succs(&succs);
    append_referenced_merge_blocks(&blocks, &mut rpo);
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
            preds: Vec::new(),
            succs: Vec::new(),
            terminator,
            loop_header,
            cfg_route_write: old.cfg_route_write,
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
    })
}

struct LoopSummary {
    header: usize,
    in_body: Vec<bool>,
    merge: Option<usize>,
    latch: usize,
}

fn summarize_loops(
    preds_idx: &[Vec<usize>],
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    post_dom: &[Option<usize>],
) -> Vec<LoopSummary> {
    let by_header = find_back_edges_by_header(succs_idx, idom);
    let mut loops = Vec::with_capacity(by_header.len());
    for (header, latches) in by_header {
        let Some(&latch) = latches.first() else {
            continue;
        };
        let in_body = collect_loop_body(header, &latches, preds_idx);
        let merge = find_loop_merge_outside(header, &in_body, succs_idx, post_dom);
        loops.push(LoopSummary {
            header,
            in_body,
            merge,
            latch,
        });
    }
    loops
}

fn is_innermost_loop_exit(enclosing_node: usize, target: usize, loops: &[LoopSummary]) -> bool {
    let innermost = loops
        .iter()
        .filter(|l| l.in_body[enclosing_node])
        .max_by_key(|l| l.header);
    innermost.is_some_and(|l| l.merge == Some(target) || l.latch == target)
}

fn find_shared_tail_violations(
    blocks: &[CfgBlock],
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    post_dom: &[Option<usize>],
    loops: &[LoopSummary],
) -> Vec<usize> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for b in 0..blocks.len() {
        if loops.iter().any(|l| l.header == b) {
            continue;
        }
        let CfgTerminator::CondBranch {
            true_target,
            false_target,
            ..
        } = blocks[b].terminator
        else {
            continue;
        };
        if true_target == false_target {
            continue;
        }
        let m_b = post_dom[b];
        let m_dominated_by_b = m_b.is_some_and(|m| dominates(idom, b, m));
        for (u, u_succs) in succs_idx.iter().enumerate() {
            if !dominates(idom, b, u) {
                continue;
            }
            if let Some(m) = m_b
                && (u == m || (m_dominated_by_b && dominates(idom, m, u)))
            {
                continue;
            }
            for &v in u_succs {
                if dominates(idom, v, u)
                    || dominates(idom, b, v)
                    || m_b == Some(v)
                    || is_innermost_loop_exit(b, v, loops)
                {
                    continue;
                }
                if seen.insert(v) {
                    out.push(v);
                }
            }
        }
    }
    out
}

fn push_route_trampoline(
    blocks: &mut Vec<CfgBlock>,
    dispatch_entry: BlockId,
    slot: u32,
    value: u32,
) -> Result<BlockId, ShaderError> {
    let tramp_id = block_id_from_usize(blocks.len())?;
    blocks.push(CfgBlock {
        id: tramp_id,
        inst_start: 0,
        inst_end: 0,
        preds: Vec::new(),
        succs: Vec::new(),
        terminator: CfgTerminator::Branch {
            target: dispatch_entry,
        },
        loop_header: None,
        cfg_route_write: Some((slot, value)),
    });
    Ok(tramp_id)
}

fn emit_route_dispatch_and_trampolines(
    blocks: &mut Vec<CfgBlock>,
    pre_region: &[bool],
    exit_targets: &[usize],
    slot: u32,
) -> Result<(), ShaderError> {
    let dispatch_base = blocks.len();
    let dispatch_entry = block_id_from_usize(dispatch_base)?;
    let last_idx = exit_targets.len() - 1;
    for i in 0..last_idx {
        let d_id = block_id_from_usize(dispatch_base + i)?;
        let true_target = block_id_from_usize(exit_targets[i])?;
        let false_target = if i + 1 == last_idx {
            block_id_from_usize(exit_targets[last_idx])?
        } else {
            block_id_from_usize(dispatch_base + i + 1)?
        };
        let value = u32::try_from(i).map_err(|_| ShaderError::InvalidIr {
            block: d_id,
            reason: IrErrorKind::IrreducibleControlFlow,
        })?;
        blocks.push(CfgBlock {
            id: d_id,
            inst_start: 0,
            inst_end: 0,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator: CfgTerminator::CondBranch {
                cond: BranchCondKind::CfgRouteEq { slot, value },
                true_target,
                false_target,
                merge_block: None,
            },
            loop_header: None,
            cfg_route_write: None,
        });
    }

    let mut target_to_val: BTreeMap<BlockId, u32> = BTreeMap::new();
    for (idx, &target_idx) in exit_targets.iter().enumerate() {
        let target_id = block_id_from_usize(target_idx)?;
        let val = u32::try_from(idx).map_err(|_| ShaderError::InvalidIr {
            block: target_id,
            reason: IrErrorKind::IrreducibleControlFlow,
        })?;
        target_to_val.extend([(target_id, val)]);
    }

    for (u, &in_region) in pre_region.iter().enumerate() {
        if !in_region {
            continue;
        }
        match blocks[u].terminator {
            CfgTerminator::Branch { target } => {
                if let Some(&val) = target_to_val.get(&target) {
                    let tramp = push_route_trampoline(blocks, dispatch_entry, slot, val)?;
                    blocks[u].terminator = CfgTerminator::Branch { target: tramp };
                }
            }
            CfgTerminator::CondBranch {
                cond,
                true_target,
                false_target,
                merge_block,
            } => {
                let new_true = if let Some(&val) = target_to_val.get(&true_target) {
                    push_route_trampoline(blocks, dispatch_entry, slot, val)?
                } else {
                    true_target
                };
                let new_false = if false_target == true_target {
                    new_true
                } else if let Some(&val) = target_to_val.get(&false_target) {
                    push_route_trampoline(blocks, dispatch_entry, slot, val)?
                } else {
                    false_target
                };
                blocks[u].terminator = CfgTerminator::CondBranch {
                    cond,
                    true_target: new_true,
                    false_target: new_false,
                    merge_block,
                };
            }
            CfgTerminator::Endpgm | CfgTerminator::Unreachable => {}
        }
    }
    Ok(())
}

fn collect_region_exits(
    orig_len: usize,
    target_j: usize,
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    post_dom: &[Option<usize>],
    loops: &[LoopSummary],
) -> (usize, Vec<bool>, Vec<usize>) {
    let h = idom[target_j];
    let m_h = post_dom[h];
    let mut pre_region = vec![false; orig_len];
    pre_region[h] = true;
    let mut stack = vec![h];
    while let Some(u) = stack.pop() {
        for &v in &succs_idx[u] {
            if v == target_j || m_h == Some(v) || v == h || !dominates(idom, h, v) {
                continue;
            }
            if !pre_region[v] {
                pre_region[v] = true;
                stack.push(v);
            }
        }
    }
    let mut exit_targets_set: BTreeSet<usize> = BTreeSet::new();
    for (u, &in_region) in pre_region.iter().enumerate() {
        if !in_region {
            continue;
        }
        for &v in &succs_idx[u] {
            if pre_region[v] || v == h {
                continue;
            }
            if !dominates(idom, h, v) && is_innermost_loop_exit(h, v, loops) {
                continue;
            }
            exit_targets_set.extend([v]);
        }
    }
    (h, pre_region, exit_targets_set.into_iter().collect())
}

pub fn structurize_shared_tails(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &[Vec<usize>],
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    post_dom: &[Option<usize>],
    next_route_slot: &mut u32,
) -> Result<bool, ShaderError> {
    let loops = summarize_loops(preds_idx, succs_idx, idom, post_dom);
    let orig_len = blocks.len();
    for target_j in find_shared_tail_violations(blocks, succs_idx, idom, post_dom, &loops) {
        let (h, pre_region, exit_targets) =
            collect_region_exits(orig_len, target_j, succs_idx, idom, post_dom, &loops);
        if exit_targets.len() < 2 {
            continue;
        }
        let slot = *next_route_slot;
        *next_route_slot = next_route_slot
            .checked_add(1)
            .ok_or(ShaderError::InvalidIr {
                block: block_id_from_usize(h)?,
                reason: IrErrorKind::IrreducibleControlFlow,
            })?;
        emit_route_dispatch_and_trampolines(blocks, &pre_region, &exit_targets, slot)?;
        return Ok(true);
    }
    Ok(false)
}
