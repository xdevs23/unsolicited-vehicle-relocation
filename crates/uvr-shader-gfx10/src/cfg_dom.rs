// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg::{CfgBlock, CfgTerminator, LoopHeaderInfo, block_id_from_usize};
use crate::cfg_struct::compute_rpo_from_succs;

fn intersect_dom(idom: &[Option<usize>], mut a: usize, mut b: usize) -> Option<usize> {
    while a != b {
        while a > b {
            a = idom[a]?;
        }
        while b > a {
            b = idom[b]?;
        }
    }
    Some(a)
}

pub fn compute_dominators(
    num_blocks: usize,
    preds: &[Vec<usize>],
) -> Result<Vec<usize>, ShaderError> {
    let mut idom: Vec<Option<usize>> = vec![None; num_blocks];
    idom[0] = Some(0);
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..num_blocks {
            let mut new_idom: Option<usize> = None;
            for &p in &preds[b] {
                if idom[p].is_some() {
                    new_idom = match new_idom {
                        None => Some(p),
                        Some(curr) => intersect_dom(&idom, p, curr),
                    };
                }
            }
            if new_idom != idom[b] {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    let mut resolved = Vec::with_capacity(num_blocks);
    for (idx, opt) in idom.into_iter().enumerate() {
        let parent = opt.ok_or(ShaderError::InvalidIr {
            block: block_id_from_usize(idx)?,
            reason: IrErrorKind::IrreducibleControlFlow,
        })?;
        resolved.push(parent);
    }
    Ok(resolved)
}

#[must_use]
pub fn dominates(idom: &[usize], dominator: usize, mut node: usize) -> bool {
    loop {
        if node == dominator {
            return true;
        }
        if node == 0 {
            return false;
        }
        let next = idom[node];
        if next == node {
            return false;
        }
        node = next;
    }
}

pub fn verify_reducible(succs: &[Vec<usize>], idom: &[usize]) -> Result<(), ShaderError> {
    let mut state = vec![0u8; succs.len()];
    let mut stack = vec![(0usize, 0usize)];
    state[0] = 1;
    while let Some((node, edge_idx)) = stack.last_mut() {
        let u = *node;
        if *edge_idx < succs[u].len() {
            let v = succs[u][*edge_idx];
            *edge_idx += 1;
            if state[v] == 0 {
                state[v] = 1;
                stack.push((v, 0));
            } else if state[v] == 1 && !dominates(idom, v, u) {
                return Err(ShaderError::InvalidIr {
                    block: block_id_from_usize(v)?,
                    reason: IrErrorKind::IrreducibleControlFlow,
                });
            }
        } else {
            state[u] = 2;
            let popped = stack.pop();
            debug_assert!(popped.is_some());
        }
    }
    Ok(())
}

pub fn compute_post_dominators(
    num_blocks: usize,
    succs: &[Vec<usize>],
) -> Result<Vec<Option<usize>>, ShaderError> {
    let exit = num_blocks;
    let total = num_blocks + 1;
    let mut rev_succs = vec![Vec::new(); total];
    for (u, edges) in succs.iter().enumerate() {
        if edges.is_empty() {
            rev_succs[exit].push(u);
        } else {
            for &v in edges {
                rev_succs[v].push(u);
            }
        }
    }

    let mut visited = vec![false; total];
    let mut postorder = Vec::new();
    let mut stack = vec![(exit, false)];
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
        for &next in &rev_succs[node] {
            if !visited[next] {
                stack.push((next, false));
            }
        }
    }
    postorder.reverse();

    let mut rev_rpo_index = vec![None; total];
    for (rpo_idx, &orig) in postorder.iter().enumerate() {
        rev_rpo_index[orig] = Some(rpo_idx);
    }

    let rpo_len = postorder.len();
    let mut rev_preds = vec![Vec::new(); rpo_len];
    for (orig, edges) in rev_succs.iter().enumerate() {
        if let Some(u_rpo) = rev_rpo_index[orig] {
            for &v in edges {
                if let Some(v_rpo) = rev_rpo_index[v] {
                    rev_preds[v_rpo].push(u_rpo);
                }
            }
        }
    }

    let pdom_rpo = compute_dominators(rpo_len, &rev_preds)?;
    let mut ipdom = vec![None; num_blocks];
    for b in 0..num_blocks {
        if let Some(rpo_idx) = rev_rpo_index[b] {
            let parent_orig = postorder[pdom_rpo[rpo_idx]];
            if parent_orig < num_blocks && parent_orig != b {
                ipdom[b] = Some(parent_orig);
            }
        }
    }
    Ok(ipdom)
}

#[must_use]
pub fn collect_loop_body(header: usize, latches: &[usize], preds: &[Vec<usize>]) -> Vec<bool> {
    let mut in_body = vec![false; preds.len()];
    in_body[header] = true;
    let mut worklist = Vec::new();
    for &latch in latches {
        if !in_body[latch] {
            in_body[latch] = true;
            worklist.push(latch);
        }
    }
    while let Some(node) = worklist.pop() {
        for &p in &preds[node] {
            if !in_body[p] {
                in_body[p] = true;
                worklist.push(p);
            }
        }
    }
    in_body
}

#[must_use]
pub fn find_back_edges_by_header(
    succs_idx: &[Vec<usize>],
    idom: &[usize],
) -> BTreeMap<usize, Vec<usize>> {
    let mut by_header: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (u, edges) in succs_idx.iter().enumerate() {
        for &h in edges {
            if dominates(idom, h, u) {
                by_header.entry(h).or_default().push(u);
            }
        }
    }
    by_header
}

pub(crate) fn find_loop_merge_outside(
    header: usize,
    in_body: &[bool],
    succs_idx: &[Vec<usize>],
    post_dom: &[Option<usize>],
) -> Option<usize> {
    let mut exits = BTreeSet::new();
    for (member, &present) in in_body.iter().enumerate() {
        if !present {
            continue;
        }
        for &succ in &succs_idx[member] {
            if !in_body[succ] {
                let inserted = exits.insert(succ);
                debug_assert!(inserted || exits.contains(&succ));
            }
        }
    }
    if exits.is_empty() {
        return None;
    }
    if exits.len() == 1 {
        return exits.into_iter().next();
    }
    let mut cursor = post_dom[header];
    let mut steps = 0usize;
    while let Some(candidate) = cursor {
        if !in_body[candidate] {
            return Some(candidate);
        }
        steps += 1;
        if steps > post_dom.len() {
            return None;
        }
        cursor = post_dom[candidate];
    }
    None
}

pub fn redirect_edge(block: &mut CfgBlock, old_target: BlockId, new_target: BlockId) {
    match &mut block.terminator {
        CfgTerminator::Branch { target } => {
            if *target == old_target {
                *target = new_target;
            }
        }
        CfgTerminator::CondBranch {
            true_target,
            false_target,
            ..
        } => {
            if *true_target == old_target {
                *true_target = new_target;
            }
            if *false_target == old_target {
                *false_target = new_target;
            }
        }
        CfgTerminator::Endpgm => {}
    }
}

fn resolve_redirected_merge(
    idx: usize,
    orig_m: BlockId,
    idom: &[usize],
    redirected_merges: &BTreeMap<(usize, BlockId), BlockId>,
) -> BlockId {
    let mut walk = idx;
    while walk != 0 {
        let parent = idom[walk];
        if parent == walk {
            break;
        }
        if let Some(&landing) = redirected_merges.get(&(parent, orig_m)) {
            return landing;
        }
        walk = parent;
    }
    orig_m
}

fn push_synthetic_landing(
    blocks: &mut Vec<CfgBlock>,
    landing_owner: &mut Vec<Option<usize>>,
    owner: usize,
    target: BlockId,
) -> Result<(usize, BlockId), ShaderError> {
    let landing_idx = blocks.len();
    let landing_id = block_id_from_usize(landing_idx)?;
    blocks.push(CfgBlock {
        id: landing_id,
        inst_start: 0,
        inst_end: 0,
        preds: Vec::new(),
        succs: Vec::new(),
        terminator: CfgTerminator::Branch { target },
        loop_header: None,
        cfg_route_write: None,
    });
    landing_owner.push(Some(owner));
    Ok((landing_idx, landing_id))
}

fn assign_unique_merges(
    blocks: &mut Vec<CfgBlock>,
    orig_len: usize,
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    post_dom: &[Option<usize>],
    loop_bodies: &BTreeMap<usize, Vec<bool>>,
) -> Result<(), ShaderError> {
    let mut used_merges: BTreeSet<BlockId> = BTreeSet::new();
    let mut redirected_merges: BTreeMap<(usize, BlockId), BlockId> = BTreeMap::new();
    let mut landing_owner: Vec<Option<usize>> = vec![None; orig_len];

    for idx in compute_rpo_from_succs(succs_idx) {
        if idx >= orig_len {
            continue;
        }
        if let Some(info) = blocks[idx].loop_header {
            let orig_m = info.merge_block;
            let target_m = resolve_redirected_merge(idx, orig_m, idom, &redirected_merges);
            let assigned_merge = if used_merges.insert(target_m) {
                target_m
            } else {
                let (landing_idx, landing_id) =
                    push_synthetic_landing(blocks, &mut landing_owner, idx, target_m)?;
                if let Some(in_body) = loop_bodies.get(&idx) {
                    for cand in 0..landing_idx {
                        let owned = if cand < orig_len {
                            in_body[cand]
                        } else {
                            landing_owner[cand].is_some_and(|owner| in_body[owner])
                        };
                        if owned {
                            redirect_edge(&mut blocks[cand], target_m, landing_id);
                        }
                    }
                }
                let prev = redirected_merges.insert((idx, orig_m), landing_id);
                debug_assert!(prev.is_none());
                let inserted = used_merges.insert(landing_id);
                debug_assert!(inserted);
                landing_id
            };
            blocks[idx].loop_header = Some(LoopHeaderInfo {
                merge_block: assigned_merge,
                continue_block: info.continue_block,
            });
            continue;
        }

        let CfgTerminator::CondBranch {
            true_target,
            false_target,
            ..
        } = blocks[idx].terminator
        else {
            continue;
        };
        if true_target == false_target {
            continue;
        }
        let Some(m_idx) = post_dom[idx] else {
            continue;
        };
        if m_idx == idx {
            continue;
        }
        let orig_m = block_id_from_usize(m_idx)?;
        let target_m = resolve_redirected_merge(idx, orig_m, idom, &redirected_merges);
        let assigned_merge = if used_merges.insert(target_m) {
            target_m
        } else {
            let (landing_idx, landing_id) =
                push_synthetic_landing(blocks, &mut landing_owner, idx, target_m)?;
            let m_dominated_by_idx = dominates(idom, idx, m_idx);
            let in_selection = |node: usize| -> bool {
                node != m_idx
                    && dominates(idom, idx, node)
                    && !(m_dominated_by_idx && dominates(idom, m_idx, node))
            };
            for cand in 0..landing_idx {
                let owned = if cand < orig_len {
                    in_selection(cand)
                } else {
                    landing_owner[cand].is_some_and(in_selection)
                };
                if owned {
                    redirect_edge(&mut blocks[cand], target_m, landing_id);
                }
            }
            let prev = redirected_merges.insert((idx, orig_m), landing_id);
            debug_assert!(prev.is_none());
            let inserted = used_merges.insert(landing_id);
            debug_assert!(inserted);
            landing_id
        };
        if let CfgTerminator::CondBranch { merge_block, .. } = &mut blocks[idx].terminator {
            *merge_block = Some(assigned_merge);
        }
    }
    Ok(())
}

pub fn annotate_loops_and_selections(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &[Vec<usize>],
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    post_dom: &[Option<usize>],
) -> Result<BTreeMap<BlockId, Vec<BlockId>>, ShaderError> {
    let orig_len = blocks.len();
    let by_header = find_back_edges_by_header(succs_idx, idom);
    let mut back_edge_preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    let mut loop_bodies: BTreeMap<usize, Vec<bool>> = BTreeMap::new();

    for (h, latches) in by_header {
        let header_id = block_id_from_usize(h)?;
        if latches.len() != 1 {
            return Err(ShaderError::InvalidIr {
                block: header_id,
                reason: IrErrorKind::IrreducibleControlFlow,
            });
        }
        let latch_id = block_id_from_usize(latches[0])?;
        let in_body = collect_loop_body(h, &latches, preds_idx);
        let merge_idx = find_loop_merge_outside(h, &in_body, succs_idx, post_dom).ok_or(
            ShaderError::InvalidIr {
                block: header_id,
                reason: IrErrorKind::IrreducibleControlFlow,
            },
        )?;
        blocks[h].loop_header = Some(LoopHeaderInfo {
            merge_block: block_id_from_usize(merge_idx)?,
            continue_block: latch_id,
        });
        let prev_preds = back_edge_preds.insert(header_id, vec![latch_id]);
        debug_assert!(prev_preds.is_none());
        let prev_body = loop_bodies.insert(h, in_body);
        debug_assert!(prev_body.is_none());
    }

    assign_unique_merges(blocks, orig_len, succs_idx, idom, post_dom, &loop_bodies)?;
    Ok(back_edge_preds)
}
