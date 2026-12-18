// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg::{CfgBlock, CfgTerminator, LoopHeaderInfo, block_id_from_usize};
use crate::cfg_dom::{
    DomTree, collect_loop_body, dominates, find_back_edges_by_header, find_loop_merge_outside,
};
use crate::cfg_reduce::emit_route_dispatch_and_trampolines;
use crate::cfg_struct::compute_rpo_from_succs;

pub fn redirect_edge(block: &mut CfgBlock, old_target: BlockId, new_target: BlockId) -> bool {
    let mut changed = false;
    match &mut block.terminator {
        CfgTerminator::Branch { target } => {
            if *target == old_target {
                *target = new_target;
                changed = true;
            }
        }
        CfgTerminator::CondBranch {
            true_target,
            false_target,
            ..
        } => {
            if *true_target == old_target {
                *true_target = new_target;
                changed = true;
            }
            if *false_target == old_target {
                *false_target = new_target;
                changed = true;
            }
        }
        CfgTerminator::Endpgm | CfgTerminator::Unreachable => {}
    }
    changed
}

pub fn normalize_loop_latches(
    blocks: &mut Vec<CfgBlock>,
    succs_idx: &[Vec<usize>],
    idom: &[usize],
) -> Result<bool, ShaderError> {
    let by_header = find_back_edges_by_header(succs_idx, idom);
    let mut changed = false;
    for (h, latches) in by_header {
        let needs_cont = latches.len() > 1
            || (latches.len() == 1
                && latches[0] != h
                && matches!(
                    blocks[latches[0]].terminator,
                    CfgTerminator::CondBranch {
                        true_target,
                        false_target,
                        ..
                    } if true_target != false_target
                ));
        if !needs_cont {
            continue;
        }
        let header_id = block_id_from_usize(h)?;
        let cont_id = block_id_from_usize(blocks.len())?;
        blocks.push(CfgBlock {
            id: cont_id,
            inst_start: 0,
            inst_end: 0,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator: CfgTerminator::Branch { target: header_id },
            loop_header: None,
            cfg_route_write: None,
        });
        for latch in latches {
            let redirected = redirect_edge(&mut blocks[latch], header_id, cont_id);
            debug_assert!(redirected);
        }
        changed = true;
    }
    Ok(changed)
}

pub fn split_selection_loop_headers(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &[Vec<usize>],
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    post_dom: &[Option<usize>],
) -> Result<bool, ShaderError> {
    let by_header = find_back_edges_by_header(succs_idx, idom);
    let mut changed = false;
    for (h, latches) in by_header {
        let Some(&latch) = latches.first() else {
            continue;
        };
        let CfgTerminator::CondBranch {
            true_target,
            false_target,
            ..
        } = blocks[h].terminator
        else {
            continue;
        };
        if true_target == false_target {
            continue;
        }
        let in_body = collect_loop_body(h, &latches, preds_idx);
        let Some(merge_idx) = find_loop_merge_outside(h, &in_body, succs_idx, post_dom) else {
            continue;
        };
        let header_id = block_id_from_usize(h)?;
        let latch_id = block_id_from_usize(latch)?;
        let merge_id = block_id_from_usize(merge_idx)?;
        let direct_loop_edge = [true_target, false_target]
            .into_iter()
            .any(|t| t == header_id || t == merge_id || t == latch_id);
        if direct_loop_edge {
            continue;
        }
        let body_id = block_id_from_usize(blocks.len())?;
        let orig = blocks[h].clone();
        blocks[h].inst_end = blocks[h].inst_start;
        blocks[h].terminator = CfgTerminator::Branch { target: body_id };
        blocks[h].cfg_route_write = None;
        blocks.push(CfgBlock {
            id: body_id,
            inst_start: orig.inst_start,
            inst_end: orig.inst_end,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator: orig.terminator,
            loop_header: None,
            cfg_route_write: orig.cfg_route_write,
        });
        changed = true;
    }
    Ok(changed)
}

fn loop_has_unstructured_exit(
    header: usize,
    merge_idx: usize,
    succs_idx: &[Vec<usize>],
    dom_tree: &DomTree,
) -> bool {
    let m_dom = dom_tree.dominates(header, merge_idx);
    let in_construct = |node: usize| {
        node != merge_idx
            && dom_tree.dominates(header, node)
            && !(m_dom && dom_tree.dominates(merge_idx, node))
    };
    let mut found = false;
    dom_tree.for_each_dominated_excluding(header, Some(merge_idx), |u| {
        if found {
            return;
        }
        for &v in &succs_idx[u] {
            if v != merge_idx && !in_construct(v) {
                found = true;
                return;
            }
        }
    });
    found
}

pub fn dispatch_unmergeable_loop_exits(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &[Vec<usize>],
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    post_dom: &[Option<usize>],
    next_route_slot: &mut u32,
) -> Result<bool, ShaderError> {
    let dom_tree = DomTree::build(idom);
    for (header, latches) in find_back_edges_by_header(succs_idx, idom) {
        let in_body = collect_loop_body(header, &latches, preds_idx);
        let mut exits = BTreeSet::new();
        for (member, &present) in in_body.iter().enumerate() {
            if present {
                exits.extend(
                    succs_idx[member]
                        .iter()
                        .copied()
                        .filter(|&succ| !in_body[succ]),
                );
            }
        }
        if exits.len() < 2 {
            continue;
        }
        if let Some(merge_idx) = find_loop_merge_outside(header, &in_body, succs_idx, post_dom)
            && !loop_has_unstructured_exit(header, merge_idx, succs_idx, &dom_tree)
        {
            continue;
        }
        let slot = *next_route_slot;
        *next_route_slot = next_route_slot
            .checked_add(1)
            .ok_or(ShaderError::InvalidIr {
                block: block_id_from_usize(header)?,
                reason: IrErrorKind::IrreducibleControlFlow,
            })?;
        let body_nodes: Vec<usize> = in_body
            .iter()
            .enumerate()
            .filter_map(|(node, &present)| present.then_some(node))
            .collect();
        let exit_targets: Vec<usize> = exits.into_iter().collect();
        emit_route_dispatch_and_trampolines(blocks, &body_nodes, &exit_targets, slot)?;
        return Ok(true);
    }
    Ok(false)
}

fn resolve_redirected_merge(
    idx: usize,
    orig_m: BlockId,
    idom: &[usize],
    redirected_merges: &BTreeMap<(usize, BlockId), (BlockId, Vec<bool>)>,
) -> BlockId {
    let mut walk = idx;
    while walk != 0 {
        let parent = idom[walk];
        if parent == walk {
            break;
        }
        if let Some((landing, region)) = redirected_merges.get(&(parent, orig_m))
            && region.get(idx).copied().unwrap_or(false)
        {
            return *landing;
        }
        walk = parent;
    }
    orig_m
}

fn push_synthetic_block(
    blocks: &mut Vec<CfgBlock>,
    landing_owner: &mut Vec<Option<usize>>,
    owner: usize,
    terminator: CfgTerminator,
) -> Result<(usize, BlockId), ShaderError> {
    let landing_idx = blocks.len();
    let landing_id = block_id_from_usize(landing_idx)?;
    blocks.push(CfgBlock {
        id: landing_id,
        inst_start: 0,
        inst_end: 0,
        preds: Vec::new(),
        succs: Vec::new(),
        terminator,
        loop_header: None,
        cfg_route_write: None,
    });
    landing_owner.push(Some(owner));
    Ok((landing_idx, landing_id))
}

fn build_construct_region(
    orig_len: usize,
    header: usize,
    merge_idx: usize,
    dom_tree: &DomTree,
    extra: Option<&[bool]>,
) -> Vec<bool> {
    let mut region = extra.map_or_else(|| vec![false; orig_len], <[bool]>::to_vec);
    dom_tree.for_each_dominated_excluding(header, Some(merge_idx), |node| {
        region[node] = true;
    });
    region
}

struct MergeState {
    used_merges: BTreeSet<BlockId>,
    redirected_merges: BTreeMap<(usize, BlockId), (BlockId, Vec<bool>)>,
    landing_owner: Vec<Option<usize>>,
}

fn claim_or_redirect_merge(
    blocks: &mut Vec<CfgBlock>,
    state: &mut MergeState,
    idx: usize,
    orig_m_idx: usize,
    idom: &[usize],
    region: Vec<bool>,
) -> Result<BlockId, ShaderError> {
    let orig_len = region.len();
    let orig_m = block_id_from_usize(orig_m_idx)?;
    let target_m = resolve_redirected_merge(idx, orig_m, idom, &state.redirected_merges);
    if target_m == orig_m && dominates(idom, idx, orig_m_idx) && state.used_merges.insert(target_m)
    {
        return Ok(target_m);
    }
    let (landing_idx, landing_id) = push_synthetic_block(
        blocks,
        &mut state.landing_owner,
        idx,
        CfgTerminator::Branch { target: target_m },
    )?;
    let mut redirected_any = false;
    for cand in 0..landing_idx {
        let owned = if cand < orig_len {
            region[cand]
        } else {
            state.landing_owner[cand].is_some_and(|owner| region[owner])
        };
        if owned {
            redirected_any |= redirect_edge(&mut blocks[cand], target_m, landing_id);
        }
    }
    if !redirected_any {
        blocks[landing_idx].terminator = CfgTerminator::Unreachable;
    }
    let prev = state
        .redirected_merges
        .insert((idx, orig_m), (landing_id, region));
    debug_assert!(prev.is_none());
    let inserted = state.used_merges.insert(landing_id);
    debug_assert!(inserted);
    Ok(landing_id)
}

fn assign_unique_merges(
    blocks: &mut Vec<CfgBlock>,
    orig_len: usize,
    succs_idx: &[Vec<usize>],
    idom: &[usize],
    post_dom: &[Option<usize>],
    loop_bodies: &BTreeMap<usize, (Option<usize>, Vec<bool>)>,
    back_edge_latches: &BTreeSet<usize>,
) -> Result<(), ShaderError> {
    let mut state = MergeState {
        used_merges: BTreeSet::new(),
        redirected_merges: BTreeMap::new(),
        landing_owner: vec![None; orig_len],
    };
    for block in blocks.iter().take(orig_len) {
        if let Some(info) = block.loop_header {
            state.used_merges.extend([info.continue_block]);
        }
    }

    let dom_tree = DomTree::build(idom);
    for idx in compute_rpo_from_succs(succs_idx) {
        if idx >= orig_len {
            continue;
        }
        if let Some(info) = blocks[idx].loop_header {
            let Some((orig_m_opt, body)) = loop_bodies.get(&idx) else {
                return Err(ShaderError::InvalidIr {
                    block: block_id_from_usize(idx)?,
                    reason: IrErrorKind::IrreducibleControlFlow,
                });
            };
            let assigned_merge = if let Some(orig_m_idx) = *orig_m_opt {
                let region =
                    build_construct_region(orig_len, idx, orig_m_idx, &dom_tree, Some(body));
                claim_or_redirect_merge(blocks, &mut state, idx, orig_m_idx, idom, region)?
            } else {
                let (_, unreach_id) = push_synthetic_block(
                    blocks,
                    &mut state.landing_owner,
                    idx,
                    CfgTerminator::Unreachable,
                )?;
                let inserted = state.used_merges.insert(unreach_id);
                debug_assert!(inserted);
                unreach_id
            };
            blocks[idx].loop_header = Some(LoopHeaderInfo {
                merge_block: assigned_merge,
                continue_block: info.continue_block,
            });
            continue;
        }

        if back_edge_latches.contains(&idx) {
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
        let assigned_merge = if let Some(m_idx) = post_dom[idx] {
            if m_idx == idx {
                continue;
            }
            let region = build_construct_region(orig_len, idx, m_idx, &dom_tree, None);
            claim_or_redirect_merge(blocks, &mut state, idx, m_idx, idom, region)?
        } else {
            let (_, unreach_id) = push_synthetic_block(
                blocks,
                &mut state.landing_owner,
                idx,
                CfgTerminator::Unreachable,
            )?;
            let inserted = state.used_merges.insert(unreach_id);
            debug_assert!(inserted);
            unreach_id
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
    let mut loop_bodies: BTreeMap<usize, (Option<usize>, Vec<bool>)> = BTreeMap::new();
    let mut back_edge_latches: BTreeSet<usize> = BTreeSet::new();

    for (h, latches) in by_header {
        let header_id = block_id_from_usize(h)?;
        if latches.len() != 1 {
            return Err(ShaderError::InvalidIr {
                block: header_id,
                reason: IrErrorKind::IrreducibleControlFlow,
            });
        }
        let latch_idx = latches[0];
        back_edge_latches.extend([latch_idx]);
        let latch_id = block_id_from_usize(latch_idx)?;
        let in_body = collect_loop_body(h, &latches, preds_idx);
        let merge_opt = find_loop_merge_outside(h, &in_body, succs_idx, post_dom);
        let has_exits = in_body
            .iter()
            .enumerate()
            .any(|(m, &present)| present && succs_idx[m].iter().any(|&s| !in_body[s]));
        let placeholder_merge = match merge_opt {
            Some(merge_idx) => block_id_from_usize(merge_idx)?,
            None if !has_exits => header_id,
            None => {
                return Err(ShaderError::InvalidIr {
                    block: header_id,
                    reason: IrErrorKind::IrreducibleControlFlow,
                });
            }
        };
        blocks[h].loop_header = Some(LoopHeaderInfo {
            merge_block: placeholder_merge,
            continue_block: latch_id,
        });
        let prev_preds = back_edge_preds.insert(header_id, vec![latch_id]);
        debug_assert!(prev_preds.is_none());
        let prev_body = loop_bodies.insert(h, (merge_opt, in_body));
        debug_assert!(prev_body.is_none());
    }

    assign_unique_merges(
        blocks,
        orig_len,
        succs_idx,
        idom,
        post_dom,
        &loop_bodies,
        &back_edge_latches,
    )?;
    Ok(back_edge_preds)
}
