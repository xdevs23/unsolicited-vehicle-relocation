// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::BlockId;

use crate::cfg::{BranchCondKind, CfgBlock, CfgRouteWrite, CfgTerminator, ControlFlowGraph};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EdgeSide {
    Unconditional,
    True,
    False,
}

type RouteKey = Vec<(u32, u32)>;

fn writes_slot_on_edge(writes: &[CfgRouteWrite], slot: u32, side: EdgeSide) -> bool {
    writes.iter().any(|&write| match write {
        CfgRouteWrite::Always { slot: s, .. } => s == slot,
        CfgRouteWrite::CondEdge {
            slot: s,
            true_value,
            false_value,
        } if s == slot => match side {
            EdgeSide::True => true_value.is_some(),
            EdgeSide::False => false_value.is_some(),
            EdgeSide::Unconditional => false,
        },
        CfgRouteWrite::CondEdge { .. } => false,
    })
}

fn block_edges(terminator: CfgTerminator) -> [Option<(BlockId, EdgeSide)>; 2] {
    match terminator {
        CfgTerminator::Branch { target } => [Some((target, EdgeSide::Unconditional)), None],
        CfgTerminator::CondBranch {
            true_target,
            false_target,
            ..
        } => [
            Some((true_target, EdgeSide::True)),
            Some((false_target, EdgeSide::False)),
        ],
        CfgTerminator::Endpgm | CfgTerminator::Unreachable => [None, None],
    }
}

fn compute_live_route_slots(cfg: &ControlFlowGraph) -> Vec<Vec<u32>> {
    let block_count = cfg.blocks.len();
    let has_route_guards = cfg.blocks.iter().any(|block| {
        matches!(
            block.terminator,
            CfgTerminator::CondBranch {
                cond: BranchCondKind::CfgRouteEq { .. },
                ..
            }
        )
    });
    if !has_route_guards {
        return vec![Vec::new(); block_count];
    }

    let mut live_in: Vec<Vec<u32>> = vec![Vec::new(); block_count];
    let mut changed = true;
    while changed {
        changed = false;
        for idx in (0..block_count).rev() {
            let block = &cfg.blocks[idx];
            let mut needed = BTreeSet::new();
            for edge in block_edges(block.terminator).into_iter().flatten() {
                let (target, side) = edge;
                let Ok(target_idx) = usize::try_from(target.0) else {
                    continue;
                };
                let Some(target_live) = live_in.get(target_idx) else {
                    continue;
                };
                for &slot in target_live {
                    if !writes_slot_on_edge(&block.cfg_route_writes, slot, side) {
                        needed.extend([slot]);
                    }
                }
            }
            if let CfgTerminator::CondBranch {
                cond: BranchCondKind::CfgRouteEq { slot, .. },
                ..
            } = block.terminator
            {
                needed.extend([slot]);
            }
            let next: Vec<u32> = needed.into_iter().collect();
            if next != live_in[idx] {
                live_in[idx] = next;
                changed = true;
            }
        }
    }
    live_in
}

fn route_lookup(route: &[(u32, u32)], slot: u32) -> Option<u32> {
    route
        .binary_search_by_key(&slot, |&(s, _)| s)
        .ok()
        .map(|pos| route[pos].1)
}

fn route_set(route: &mut RouteKey, slot: u32, value: u32) {
    match route.binary_search_by_key(&slot, |&(s, _)| s) {
        Ok(pos) => route[pos].1 = value,
        Err(pos) => route.insert(pos, (slot, value)),
    }
}

fn apply_route_writes(route: &mut RouteKey, writes: &[CfgRouteWrite], side: EdgeSide) {
    for &write in writes {
        match write {
            CfgRouteWrite::Always { slot, value } => route_set(route, slot, value),
            CfgRouteWrite::CondEdge {
                slot,
                true_value,
                false_value,
            } => {
                let edge_value = match side {
                    EdgeSide::True => true_value,
                    EdgeSide::False => false_value,
                    EdgeSide::Unconditional => None,
                };
                if let Some(value) = edge_value {
                    route_set(route, slot, value);
                }
            }
        }
    }
}

fn project_route(route: &[(u32, u32)], live_slots: &[u32]) -> RouteKey {
    if live_slots.is_empty() || route.is_empty() {
        return Vec::new();
    }
    route
        .iter()
        .copied()
        .filter(|(slot, _)| live_slots.binary_search(slot).is_ok())
        .collect()
}

fn refine_edge_route(
    block: &CfgBlock,
    route: &[(u32, u32)],
    side: EdgeSide,
    target_live: &[u32],
) -> Option<RouteKey> {
    let mut next = route.to_vec();
    if let CfgTerminator::CondBranch {
        cond: BranchCondKind::CfgRouteEq { slot, value },
        ..
    } = block.terminator
    {
        let actual = route_lookup(route, slot).unwrap_or(0);
        match side {
            EdgeSide::True if actual != value => return None,
            EdgeSide::False if actual == value => return None,
            _ => {}
        }
    }
    apply_route_writes(&mut next, &block.cfg_route_writes, side);
    Some(project_route(&next, target_live))
}

fn merge_target_state<K: Ord, S: Clone + PartialEq>(
    target_entries: &mut BTreeMap<K, S>,
    key: K,
    incoming: &S,
    meet: &impl Fn(&S, &S) -> S,
) -> bool {
    if let Some(existing) = target_entries.get_mut(&key) {
        let merged = meet(existing, incoming);
        if merged == *existing {
            false
        } else {
            *existing = merged;
            true
        }
    } else {
        target_entries.extend([(key, incoming.clone())]);
        true
    }
}

pub(crate) struct RoutedFlowResult<S> {
    pub(crate) states: Vec<Vec<S>>,
    pub(crate) edges: Vec<Vec<Vec<(EdgeSide, usize, usize)>>>,
}

fn collect_routed_edges<S: Clone, K: Ord>(
    cfg: &ControlFlowGraph,
    live_in: &[Vec<u32>],
    entries: &[BTreeMap<(RouteKey, K), S>],
    transfer: &mut impl FnMut(usize, &mut S),
    transfer_edge: &mut impl FnMut(usize, EdgeSide, usize, &S, &S) -> Option<(S, K)>,
) -> Vec<Vec<Vec<(EdgeSide, usize, usize)>>> {
    let block_count = cfg.blocks.len();
    let key_indices: Vec<BTreeMap<&(RouteKey, K), usize>> = entries
        .iter()
        .map(|map| map.keys().enumerate().map(|(i, k)| (k, i)).collect())
        .collect();
    let mut edges = vec![Vec::new(); block_count];
    for idx in 0..block_count {
        let block = &cfg.blocks[idx];
        let mut block_edges_out = Vec::with_capacity(entries[idx].len());
        for ((route, _), entry_st) in &entries[idx] {
            let mut exit_st = entry_st.clone();
            transfer(idx, &mut exit_st);
            let mut route_edges = Vec::new();
            for (target, side) in block_edges(block.terminator).into_iter().flatten() {
                let Ok(target_idx) = usize::try_from(target.0) else {
                    continue;
                };
                if target_idx >= block_count {
                    continue;
                }
                let Some(next_route) = refine_edge_route(block, route, side, &live_in[target_idx])
                else {
                    continue;
                };
                let Some((_, extra_key)) = transfer_edge(idx, side, target_idx, entry_st, &exit_st)
                else {
                    continue;
                };
                if let Some(&target_route_idx) =
                    key_indices[target_idx].get(&(next_route, extra_key))
                {
                    route_edges.push((side, target_idx, target_route_idx));
                }
            }
            block_edges_out.push(route_edges);
        }
        edges[idx] = block_edges_out;
    }
    edges
}

pub(crate) fn solve_routed_flow_routes<S: Clone + PartialEq, K: Ord + Clone>(
    cfg: &ControlFlowGraph,
    entry_state: S,
    entry_extra_key: K,
    meet: impl Fn(&S, &S) -> S,
    mut transfer: impl FnMut(usize, &mut S),
    mut transfer_edge: impl FnMut(usize, EdgeSide, usize, &S, &S) -> Option<(S, K)>,
) -> RoutedFlowResult<S> {
    let block_count = cfg.blocks.len();
    if block_count == 0 {
        return RoutedFlowResult {
            states: Vec::new(),
            edges: Vec::new(),
        };
    }
    let live_in = compute_live_route_slots(cfg);
    let mut entries: Vec<BTreeMap<(RouteKey, K), S>> = vec![BTreeMap::new(); block_count];
    let mut dirty = vec![false; block_count];
    let entry_route: RouteKey = live_in[0].iter().map(|&slot| (slot, 0)).collect();
    entries[0].extend([((entry_route, entry_extra_key), entry_state)]);
    dirty[0] = true;

    let mut any_dirty = true;
    while any_dirty {
        any_dirty = false;
        for idx in 0..block_count {
            if !dirty[idx] {
                continue;
            }
            dirty[idx] = false;
            let block = &cfg.blocks[idx];
            let incoming: Vec<((RouteKey, K), S)> = entries[idx]
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            for ((route, _), entry_st) in incoming {
                let mut exit_st = entry_st.clone();
                transfer(idx, &mut exit_st);
                for (target, side) in block_edges(block.terminator).into_iter().flatten() {
                    let Ok(target_idx) = usize::try_from(target.0) else {
                        continue;
                    };
                    if target_idx >= block_count {
                        continue;
                    }
                    let Some(next_route) =
                        refine_edge_route(block, &route, side, &live_in[target_idx])
                    else {
                        continue;
                    };
                    let Some((edge_state, extra_key)) =
                        transfer_edge(idx, side, target_idx, &entry_st, &exit_st)
                    else {
                        continue;
                    };
                    if merge_target_state(
                        &mut entries[target_idx],
                        (next_route, extra_key),
                        &edge_state,
                        &meet,
                    ) {
                        dirty[target_idx] = true;
                        any_dirty = true;
                    }
                }
            }
        }
    }

    let edges = collect_routed_edges(cfg, &live_in, &entries, &mut transfer, &mut transfer_edge);
    let states = entries
        .into_iter()
        .map(|map| map.into_values().collect())
        .collect();
    RoutedFlowResult { states, edges }
}

pub(crate) fn solve_routed_flow<S: Clone + PartialEq>(
    cfg: &ControlFlowGraph,
    entry_state: S,
    meet: impl Fn(&S, &S) -> S,
    transfer: impl FnMut(usize, &mut S),
) -> Vec<Option<S>> {
    solve_routed_flow_routes(
        cfg,
        entry_state,
        (),
        &meet,
        transfer,
        |_, _, _, _, exit_st| Some((exit_st.clone(), ())),
    )
    .states
    .into_iter()
    .map(|states| states.into_iter().reduce(|acc, st| meet(&acc, &st)))
    .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet, HashSet};

    use uvr_shader_core::BlockId;

    use crate::cfg::{BranchCondKind, CfgBlock, CfgRouteWrite, CfgTerminator, ControlFlowGraph};
    use crate::cfg_flow::solve_routed_flow;
    use crate::cfg_struct::rebuild_edges;

    fn run_reach(
        mut blocks: Vec<CfgBlock>,
        back_edge_preds: BTreeMap<BlockId, Vec<BlockId>>,
    ) -> Vec<Option<BTreeSet<u32>>> {
        let (preds, succs) = rebuild_edges(&mut blocks);
        assert_eq!(preds.len(), blocks.len());
        assert_eq!(succs.len(), blocks.len());
        let cfg = ControlFlowGraph {
            blocks,
            back_edge_preds,
            folded_execz_pcs: HashSet::new(),
        };
        solve_routed_flow(
            &cfg,
            BTreeSet::from([0u32]),
            |a, b| a.union(b).copied().collect(),
            |idx, state| {
                if let Ok(tag) = u32::try_from(idx) {
                    state.extend([tag]);
                }
            },
        )
    }

    #[test]
    fn respects_cond_edge_read_before_write_and_unwritten_zero_default() {
        let blocks = vec![
            CfgBlock {
                cfg_route_writes: vec![CfgRouteWrite::CondEdge {
                    slot: 0,
                    true_value: Some(1),
                    false_value: Some(2),
                }],
                ..CfgBlock::synthetic(
                    BlockId(0),
                    CfgTerminator::CondBranch {
                        cond: BranchCondKind::Scc0,
                        true_target: BlockId(1),
                        false_target: BlockId(1),
                        merge_block: None,
                    },
                )
            },
            CfgBlock {
                cfg_route_writes: vec![CfgRouteWrite::CondEdge {
                    slot: 0,
                    true_value: Some(3),
                    false_value: None,
                }],
                ..CfgBlock::synthetic(
                    BlockId(1),
                    CfgTerminator::CondBranch {
                        cond: BranchCondKind::CfgRouteEq { slot: 0, value: 1 },
                        true_target: BlockId(2),
                        false_target: BlockId(3),
                        merge_block: None,
                    },
                )
            },
            CfgBlock::synthetic(
                BlockId(2),
                CfgTerminator::CondBranch {
                    cond: BranchCondKind::CfgRouteEq { slot: 0, value: 3 },
                    true_target: BlockId(4),
                    false_target: BlockId(5),
                    merge_block: None,
                },
            ),
            CfgBlock::synthetic(
                BlockId(3),
                CfgTerminator::CondBranch {
                    cond: BranchCondKind::CfgRouteEq { slot: 1, value: 7 },
                    true_target: BlockId(6),
                    false_target: BlockId(8),
                    merge_block: None,
                },
            ),
            CfgBlock::synthetic(BlockId(4), CfgTerminator::Endpgm),
            CfgBlock::synthetic(BlockId(5), CfgTerminator::Endpgm),
            CfgBlock::synthetic(BlockId(6), CfgTerminator::Endpgm),
            CfgBlock::synthetic(BlockId(7), CfgTerminator::Endpgm),
            CfgBlock::synthetic(BlockId(8), CfgTerminator::Endpgm),
        ];
        let states = run_reach(blocks, BTreeMap::new());
        assert_eq!(states[4], Some(BTreeSet::from([0, 1, 2])));
        assert_eq!(states[5], None);
        assert_eq!(states[6], None);
        assert_eq!(states[8], Some(BTreeSet::from([0, 1, 3])));
    }

    #[test]
    fn tracks_route_slot_across_loop_back_edge() {
        let mut blocks = vec![
            CfgBlock::synthetic(BlockId(0), CfgTerminator::Branch { target: BlockId(1) }),
            CfgBlock::synthetic(
                BlockId(1),
                CfgTerminator::CondBranch {
                    cond: BranchCondKind::CfgRouteEq { slot: 0, value: 1 },
                    true_target: BlockId(2),
                    false_target: BlockId(3),
                    merge_block: None,
                },
            ),
            CfgBlock::synthetic(BlockId(2), CfgTerminator::Endpgm),
            CfgBlock::synthetic(BlockId(3), CfgTerminator::Branch { target: BlockId(1) }),
        ];
        blocks[3]
            .cfg_route_writes
            .push(CfgRouteWrite::Always { slot: 0, value: 1 });
        let states = run_reach(blocks, BTreeMap::from([(BlockId(1), vec![BlockId(3)])]));
        assert_eq!(states[2], Some(BTreeSet::from([0, 1, 3])));
        assert_eq!(states[3], Some(BTreeSet::from([0, 1])));
    }
}
