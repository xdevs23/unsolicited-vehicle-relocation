// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg::{CfgBlock, CfgTerminator, ControlFlowGraph, LoopHeaderInfo, block_id_from_usize};
use crate::cfg_dom::{
    DomTree, collect_loop_body, find_back_edges_by_header, find_loop_merge_outside,
};
use crate::cfg_reduce::emit_route_dispatch_and_trampolines;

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
    dom_tree: &DomTree,
    post_dom: &[Option<usize>],
    loops: &[LoopSummary],
) -> Vec<usize> {
    let mut is_loop_header = vec![false; blocks.len()];
    let mut innermost_loop: Vec<Option<usize>> = vec![None; blocks.len()];
    for (loop_idx, l) in loops.iter().enumerate() {
        is_loop_header[l.header] = true;
        for (node, &present) in l.in_body.iter().enumerate() {
            if present {
                innermost_loop[node] = Some(loop_idx);
            }
        }
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for (u, edges) in succs_idx.iter().enumerate() {
        for &v in edges {
            if seen.contains(&v) || dom_tree.dominates(v, u) {
                continue;
            }
            let mut b = u;
            while !dom_tree.dominates(b, v) {
                let is_cond = !is_loop_header[b]
                    && matches!(
                        blocks[b].terminator,
                        CfgTerminator::CondBranch {
                            true_target,
                            false_target,
                            ..
                        } if true_target != false_target
                    );
                if is_cond {
                    let m_b = post_dom[b];
                    let in_selection = !m_b.is_some_and(|m| {
                        u == m || (dom_tree.dominates(b, m) && dom_tree.dominates(m, u))
                    });
                    let enclosing = innermost_loop[b].map(|idx| &loops[idx]);
                    let allowed_loop_exit =
                        enclosing.is_some_and(|l| l.merge == Some(v) || l.latch == v);
                    if in_selection && m_b != Some(v) && !allowed_loop_exit {
                        if seen.insert(v) {
                            out.push(v);
                        }
                        break;
                    }
                }
                if b == 0 || idom[b] == b {
                    break;
                }
                b = idom[b];
            }
        }
    }
    out
}

struct RegionScratch {
    stamp: Vec<u32>,
    epoch: u32,
}

impl RegionScratch {
    fn new(len: usize) -> Self {
        Self {
            stamp: vec![0; len],
            epoch: 0,
        }
    }

    fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.epoch = 1;
        }
        self.epoch
    }

    fn walk_dominated_subgraph(
        &mut self,
        start: usize,
        h: usize,
        stop: impl Fn(usize, &[u32]) -> bool,
        succs_idx: &[Vec<usize>],
        dom_tree: &DomTree,
    ) -> (u32, Vec<usize>) {
        let mark = self.next_epoch();
        self.stamp[start] = mark;
        let mut nodes = vec![start];
        let mut cursor = 0usize;
        while cursor < nodes.len() {
            let u = nodes[cursor];
            cursor += 1;
            for &v in &succs_idx[u] {
                if v == h
                    || !dom_tree.dominates(h, v)
                    || self.stamp[v] == mark
                    || stop(v, &self.stamp)
                {
                    continue;
                }
                self.stamp[v] = mark;
                nodes.push(v);
            }
        }
        (mark, nodes)
    }
}

fn collect_region_exits(
    scratch: &mut RegionScratch,
    h: usize,
    target_j: usize,
    succs_idx: &[Vec<usize>],
    dom_tree: &DomTree,
    post_dom: &[Option<usize>],
    loops: &[LoopSummary],
) -> (Vec<usize>, Vec<usize>) {
    let m_h = post_dom[h];
    let (down_mark, _) =
        scratch.walk_dominated_subgraph(target_j, h, |v, _| m_h == Some(v), succs_idx, dom_tree);
    let (pre_mark, pre_nodes) = scratch.walk_dominated_subgraph(
        h,
        h,
        |v, stamp| stamp[v] == down_mark || m_h == Some(v),
        succs_idx,
        dom_tree,
    );
    let mut exit_targets_set: BTreeSet<usize> = BTreeSet::new();
    for &u in &pre_nodes {
        for &v in &succs_idx[u] {
            if scratch.stamp[v] == pre_mark || v == h {
                continue;
            }
            if !dom_tree.dominates(h, v) && is_innermost_loop_exit(h, v, loops) {
                continue;
            }
            exit_targets_set.extend([v]);
        }
    }
    (pre_nodes, exit_targets_set.into_iter().collect())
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
    let dom_tree = DomTree::build(idom);
    let orig_len = blocks.len();
    let mut violations =
        find_shared_tail_violations(blocks, succs_idx, idom, &dom_tree, post_dom, &loops);
    violations.sort_unstable_by(|&a, &b| idom[b].cmp(&idom[a]).then_with(|| b.cmp(&a)));
    let mut scratch = RegionScratch::new(orig_len);
    let mut touched = vec![false; orig_len];
    let mut changed = false;
    for target_j in violations {
        let h = idom[target_j];
        if touched[h] || touched[target_j] {
            continue;
        }
        let (pre_nodes, exit_targets) = collect_region_exits(
            &mut scratch,
            h,
            target_j,
            succs_idx,
            &dom_tree,
            post_dom,
            &loops,
        );
        if exit_targets.len() < 2 {
            continue;
        }
        let overlaps =
            pre_nodes.iter().any(|&u| touched[u]) || exit_targets.iter().any(|&v| touched[v]);
        if overlaps {
            continue;
        }
        for &u in &pre_nodes {
            touched[u] = true;
        }
        for &v in &exit_targets {
            touched[v] = true;
        }
        let slot = *next_route_slot;
        *next_route_slot = next_route_slot
            .checked_add(1)
            .ok_or(ShaderError::InvalidIr {
                block: block_id_from_usize(h)?,
                reason: IrErrorKind::IrreducibleControlFlow,
            })?;
        emit_route_dispatch_and_trampolines(blocks, &pre_nodes, &exit_targets, slot)?;
        changed = true;
    }
    Ok(changed)
}
