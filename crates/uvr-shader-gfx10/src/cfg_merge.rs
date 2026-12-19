// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, HashMap};

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg_dom::{
    DomTree, collect_loop_body, find_back_edges_by_header, find_loop_merge_outside,
};
use crate::cfg_graph::{
    CfgBlock, CfgTerminator, LoopHeaderInfo, block_id_from_usize, compute_rpo_from_succs,
};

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
            cfg_route_writes: Vec::new(),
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
        let merge_id = match find_loop_merge_outside(h, &in_body, succs_idx, post_dom) {
            Some(merge_idx) => Some(block_id_from_usize(merge_idx)?),
            None => None,
        };
        let header_id = block_id_from_usize(h)?;
        let latch_id = block_id_from_usize(latch)?;
        let direct_loop_edge = [true_target, false_target]
            .into_iter()
            .any(|t| t == header_id || Some(t) == merge_id || t == latch_id);
        if direct_loop_edge {
            continue;
        }
        let body_id = block_id_from_usize(blocks.len())?;
        let orig = blocks[h].clone();
        blocks[h].inst_end = blocks[h].inst_start;
        blocks[h].terminator = CfgTerminator::Branch { target: body_id };
        blocks[h].cfg_route_writes.clear();
        blocks.push(CfgBlock {
            id: body_id,
            inst_start: orig.inst_start,
            inst_end: orig.inst_end,
            preds: Vec::new(),
            succs: Vec::new(),
            terminator: orig.terminator,
            loop_header: None,
            cfg_route_writes: orig.cfg_route_writes,
        });
        changed = true;
    }
    Ok(changed)
}

fn resolve_redirected_merge(
    idx: usize,
    orig_m: BlockId,
    idom: &[usize],
    redirected_merges: &BTreeMap<(usize, BlockId), (BlockId, Vec<usize>)>,
) -> BlockId {
    let mut walk = idx;
    while walk != 0 {
        let parent = idom[walk];
        if parent == walk {
            break;
        }
        if let Some((landing, region)) = redirected_merges.get(&(parent, orig_m))
            && region.binary_search(&idx).is_ok()
        {
            return *landing;
        }
        walk = parent;
    }
    orig_m
}

fn push_synthetic_block(
    blocks: &mut Vec<CfgBlock>,
    terminator: CfgTerminator,
) -> Result<BlockId, ShaderError> {
    let landing_id = block_id_from_usize(blocks.len())?;
    blocks.push(CfgBlock {
        id: landing_id,
        inst_start: 0,
        inst_end: 0,
        preds: Vec::new(),
        succs: Vec::new(),
        terminator,
        loop_header: None,
        cfg_route_writes: Vec::new(),
    });
    Ok(landing_id)
}

fn push_unreachable_merge(
    blocks: &mut Vec<CfgBlock>,
    state: &mut MergeState,
) -> Result<BlockId, ShaderError> {
    let unreach_id = push_synthetic_block(blocks, CfgTerminator::Unreachable)?;
    let inserted = state.used_merges.insert(unreach_id);
    debug_assert!(inserted);
    Ok(unreach_id)
}

struct LoopMergeInfo {
    merge: Option<usize>,
    continue_block: usize,
    body: Vec<usize>,
}

struct MergeContext<'a> {
    orig_len: usize,
    preds_idx: &'a [Vec<usize>],
    succs_idx: &'a [Vec<usize>],
    idom: &'a [usize],
    dom_tree: &'a DomTree,
    post_dom: &'a [Option<usize>],
    loops: &'a BTreeMap<usize, LoopMergeInfo>,
}

fn build_construct_region(
    ctx: &MergeContext<'_>,
    header: usize,
    merge_idx: usize,
    extra: Option<&[usize]>,
) -> Vec<usize> {
    let mut region = extra.map_or_else(Vec::new, <[usize]>::to_vec);
    ctx.dom_tree
        .for_each_dominated_excluding(header, Some(merge_idx), |node| {
            region.push(node);
        });
    region.sort_unstable();
    region.dedup();
    region
}

struct MergeState {
    used_merges: BTreeSet<BlockId>,
    redirected_merges: BTreeMap<(usize, BlockId), (BlockId, Vec<usize>)>,
    owner_landings: HashMap<usize, Vec<usize>>,
}

fn claim_or_redirect_merge(
    blocks: &mut Vec<CfgBlock>,
    state: &mut MergeState,
    ctx: &MergeContext<'_>,
    idx: usize,
    orig_m_idx: usize,
    extra: Option<&[usize]>,
) -> Result<BlockId, ShaderError> {
    let orig_m = block_id_from_usize(orig_m_idx)?;
    let target_m = resolve_redirected_merge(idx, orig_m, ctx.idom, &state.redirected_merges);
    if target_m == orig_m
        && ctx.dom_tree.dominates(idx, orig_m_idx)
        && state.used_merges.insert(target_m)
    {
        return Ok(target_m);
    }
    let region = build_construct_region(ctx, idx, orig_m_idx, extra);
    let landing_idx = blocks.len();
    let landing_id = push_synthetic_block(blocks, CfgTerminator::Branch { target: target_m })?;
    let mut redirected_any = false;
    for &node in &region {
        redirected_any |= redirect_edge(&mut blocks[node], target_m, landing_id);
        if let Some(landings) = state.owner_landings.get(&node) {
            for &cand in landings {
                redirected_any |= redirect_edge(&mut blocks[cand], target_m, landing_id);
            }
        }
    }
    if redirected_any {
        state
            .owner_landings
            .entry(idx)
            .or_default()
            .push(landing_idx);
    } else {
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

fn find_enclosing_loop<'a>(idx: usize, ctx: &'a MergeContext<'_>) -> Option<&'a LoopMergeInfo> {
    let mut walk = idx;
    while walk != 0 {
        let parent = ctx.idom[walk];
        if parent == walk {
            break;
        }
        if let Some(info) = ctx.loops.get(&parent) {
            let past_merge = info.merge.is_some_and(|m| {
                ctx.dom_tree.dominates(parent, m) && ctx.dom_tree.dominates(m, idx)
            });
            if !past_merge {
                return Some(info);
            }
        }
        walk = parent;
    }
    None
}

fn choose_selection_merge(
    idx: usize,
    ctx: &MergeContext<'_>,
) -> Result<Option<usize>, ShaderError> {
    let pdom = ctx.post_dom[idx];
    let Some(enclosing) = find_enclosing_loop(idx, ctx) else {
        return Ok(pdom);
    };
    let loop_merge = enclosing.merge;
    let loop_continue = enclosing.continue_block;
    let mut non_loop_exit = None;
    let mut ambiguous_non_loop_exit = false;
    let mut has_nested_join = false;
    ctx.dom_tree.for_each_dominated_excluding(idx, pdom, |u| {
        if u != idx && u != loop_continue && ctx.dom_tree.is_forward_join(u, &ctx.preds_idx[u]) {
            has_nested_join = true;
        }
        for &v in &ctx.succs_idx[u] {
            if !ctx.dom_tree.dominates(v, u)
                && !ctx.dom_tree.dominates(idx, v)
                && Some(v) != loop_merge
                && v != loop_continue
            {
                match non_loop_exit {
                    None => non_loop_exit = Some(v),
                    Some(prev) if prev != v => ambiguous_non_loop_exit = true,
                    Some(_) => {}
                }
            }
        }
    });
    if ambiguous_non_loop_exit {
        return Err(ShaderError::InvalidIr {
            block: block_id_from_usize(idx)?,
            reason: IrErrorKind::IrreducibleControlFlow,
        });
    }
    if let Some(exit) = non_loop_exit {
        return Ok(Some(exit));
    }
    if let Some(m) = pdom {
        let is_loop_break_target = Some(m) == loop_merge;
        let is_hijacked_continue =
            m == loop_continue && (!ctx.dom_tree.dominates(idx, m) || has_nested_join);
        if is_loop_break_target || is_hijacked_continue {
            return Ok(None);
        }
    }
    Ok(pdom)
}

fn assign_unique_merges(
    blocks: &mut Vec<CfgBlock>,
    ctx: &MergeContext<'_>,
    back_edge_latches: &BTreeSet<usize>,
) -> Result<(), ShaderError> {
    let mut state = MergeState {
        used_merges: BTreeSet::new(),
        redirected_merges: BTreeMap::new(),
        owner_landings: HashMap::new(),
    };
    for block in blocks.iter().take(ctx.orig_len) {
        if let Some(info) = block.loop_header {
            state.used_merges.extend([info.continue_block]);
        }
    }

    for idx in compute_rpo_from_succs(ctx.succs_idx) {
        if idx >= ctx.orig_len {
            continue;
        }
        if let Some(info) = blocks[idx].loop_header {
            let Some(loop_info) = ctx.loops.get(&idx) else {
                return Err(ShaderError::InvalidIr {
                    block: block_id_from_usize(idx)?,
                    reason: IrErrorKind::IrreducibleControlFlow,
                });
            };
            let assigned_merge = if let Some(orig_m_idx) = loop_info.merge {
                claim_or_redirect_merge(
                    blocks,
                    &mut state,
                    ctx,
                    idx,
                    orig_m_idx,
                    Some(&loop_info.body),
                )?
            } else {
                push_unreachable_merge(blocks, &mut state)?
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
        let assigned_merge = if let Some(m_idx) = choose_selection_merge(idx, ctx)? {
            if m_idx == idx {
                continue;
            }
            claim_or_redirect_merge(blocks, &mut state, ctx, idx, m_idx, None)?
        } else {
            push_unreachable_merge(blocks, &mut state)?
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
    let mut loops: BTreeMap<usize, LoopMergeInfo> = BTreeMap::new();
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
        let body: Vec<usize> = in_body
            .iter()
            .enumerate()
            .filter_map(|(node, &present)| present.then_some(node))
            .collect();
        let prev_loop = loops.insert(
            h,
            LoopMergeInfo {
                merge: merge_opt,
                continue_block: latch_idx,
                body,
            },
        );
        debug_assert!(prev_loop.is_none());
    }

    let dom_tree = DomTree::build(idom);
    let ctx = MergeContext {
        orig_len,
        preds_idx,
        succs_idx,
        idom,
        dom_tree: &dom_tree,
        post_dom,
        loops: &loops,
    };
    assign_unique_merges(blocks, &ctx, &back_edge_latches)?;
    Ok(back_edge_preds)
}
