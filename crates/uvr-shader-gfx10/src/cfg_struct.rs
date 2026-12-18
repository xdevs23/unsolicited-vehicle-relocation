// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg_dom::{
    DomTree, collect_loop_body, find_back_edges_by_header, find_loop_merge_outside,
};
use crate::cfg_graph::{
    CfgBlock, CfgTerminator, ControlFlowGraph, LoopHeaderInfo, block_id_from_usize,
    compute_rpo_from_succs,
};
use crate::cfg_route::{allocate_route_slot, emit_route_dispatch_and_trampolines};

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
    merge: Option<usize>,
    latch: usize,
}

struct LoopNest {
    loops: Vec<LoopSummary>,
    is_loop_header: Vec<bool>,
    innermost_loop: Vec<Option<usize>>,
}

impl LoopNest {
    fn build(
        num_blocks: usize,
        preds_idx: &[Vec<usize>],
        succs_idx: &[Vec<usize>],
        idom: &[usize],
        post_dom: &[Option<usize>],
    ) -> Self {
        let by_header = find_back_edges_by_header(succs_idx, idom);
        let mut loops = Vec::with_capacity(by_header.len());
        let mut is_loop_header = vec![false; num_blocks];
        let mut innermost_loop = vec![None; num_blocks];
        for (header, latches) in by_header {
            let Some(&latch) = latches.first() else {
                continue;
            };
            let in_body = collect_loop_body(header, &latches, preds_idx);
            let merge = find_loop_merge_outside(header, &in_body, succs_idx, post_dom);
            let loop_idx = loops.len();
            is_loop_header[header] = true;
            for (node, &present) in in_body.iter().enumerate() {
                if present {
                    innermost_loop[node] = Some(loop_idx);
                }
            }
            loops.push(LoopSummary { merge, latch });
        }
        Self {
            loops,
            is_loop_header,
            innermost_loop,
        }
    }

    fn is_innermost_loop_exit(&self, enclosing_node: usize, target: usize) -> bool {
        self.innermost_loop[enclosing_node]
            .map(|idx| &self.loops[idx])
            .is_some_and(|l| l.merge == Some(target) || l.latch == target)
    }
}

fn find_shared_tail_violations(
    blocks: &[CfgBlock],
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    dom_tree: &DomTree,
    post_dom: &[Option<usize>],
    loop_nest: &LoopNest,
) -> Vec<usize> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for (u, edges) in succs_idx.iter().enumerate() {
        for &v in edges {
            if seen.contains(&v) || dom_tree.dominates(v, u) {
                continue;
            }
            let mut b = u;
            while !dom_tree.dominates(b, v) {
                let is_cond = !loop_nest.is_loop_header[b]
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
                    if in_selection && m_b != Some(v) && !loop_nest.is_innermost_loop_exit(b, v) {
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
    queue: Vec<usize>,
    epoch: u32,
}

impl RegionScratch {
    fn new(len: usize) -> Self {
        Self {
            stamp: vec![0; len],
            queue: Vec::new(),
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

    fn mark_dominated_subgraph(
        &mut self,
        start: usize,
        h: usize,
        stop: impl Fn(usize, &[u32]) -> bool,
        succs_idx: &[Vec<usize>],
        dom_tree: &DomTree,
    ) -> u32 {
        let mark = self.next_epoch();
        self.stamp[start] = mark;
        self.queue.clear();
        self.queue.push(start);
        let mut cursor = 0usize;
        while cursor < self.queue.len() {
            let u = self.queue[cursor];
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
                self.queue.push(v);
            }
        }
        mark
    }

    fn collect_dominated_subgraph(
        &mut self,
        start: usize,
        h: usize,
        stop: impl Fn(usize, &[u32]) -> bool,
        succs_idx: &[Vec<usize>],
        dom_tree: &DomTree,
    ) -> (u32, Vec<usize>) {
        let mark = self.mark_dominated_subgraph(start, h, stop, succs_idx, dom_tree);
        (mark, self.queue.clone())
    }
}

fn collect_region_exits(
    scratch: &mut RegionScratch,
    h: usize,
    target_j: usize,
    succs_idx: &[Vec<usize>],
    dom_tree: &DomTree,
    post_dom: &[Option<usize>],
    loop_nest: &LoopNest,
) -> (Vec<usize>, Vec<usize>) {
    let m_h = post_dom[h];
    let down_mark =
        scratch.mark_dominated_subgraph(target_j, h, |v, _| m_h == Some(v), succs_idx, dom_tree);
    let (pre_mark, pre_nodes) = scratch.collect_dominated_subgraph(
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
            if !dom_tree.dominates(h, v) && loop_nest.is_innermost_loop_exit(h, v) {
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
    let orig_len = blocks.len();
    let loop_nest = LoopNest::build(orig_len, preds_idx, succs_idx, idom, post_dom);
    let dom_tree = DomTree::build(idom);
    let mut violations =
        find_shared_tail_violations(blocks, succs_idx, idom, &dom_tree, post_dom, &loop_nest);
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
            &loop_nest,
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
        let slot = allocate_route_slot(next_route_slot, block_id_from_usize(h)?)?;
        emit_route_dispatch_and_trampolines(blocks, &pre_nodes, &exit_targets, slot)?;
        changed = true;
    }
    Ok(changed)
}
