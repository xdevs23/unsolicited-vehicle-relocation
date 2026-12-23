// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::Arc;

use crate::cfg::ControlFlowGraph;
use crate::cfg_flow::{
    EdgeSide, RouteKey, block_edges, compute_live_route_slots, refine_edge_route,
};

pub(crate) struct RoutedFlowResult<S> {
    pub(crate) states: Vec<Vec<S>>,
    pub(crate) edges: Vec<Vec<Vec<(EdgeSide, usize, usize)>>>,
}

type FlowKey<K> = (RouteKey, K);

struct RoutedEntry<S, K> {
    state: S,
    needs_visit: bool,
    out_edges: Vec<(EdgeSide, usize, FlowKey<K>)>,
}

type BlockEntries<S, K> = BTreeMap<FlowKey<K>, RoutedEntry<S, K>>;

fn merge_target_state<S: PartialEq, K: Ord>(
    target_entries: &mut BlockEntries<S, K>,
    key: FlowKey<K>,
    incoming: S,
    meet: &impl Fn(&S, &S) -> S,
) -> bool {
    match target_entries.entry(key) {
        Entry::Vacant(slot) => {
            slot.insert(RoutedEntry {
                state: incoming,
                needs_visit: true,
                out_edges: Vec::new(),
            })
            .needs_visit
        }
        Entry::Occupied(slot) => {
            let existing = slot.into_mut();
            let merged = meet(&existing.state, &incoming);
            if merged == existing.state {
                false
            } else {
                existing.state = merged;
                existing.needs_visit = true;
                true
            }
        }
    }
}

fn index_edges<S, K: Ord>(
    entries: &[BlockEntries<S, K>],
) -> Vec<Vec<Vec<(EdgeSide, usize, usize)>>> {
    let entry_indices: Vec<BTreeMap<&FlowKey<K>, usize>> = entries
        .iter()
        .map(|block| block.keys().enumerate().map(|(i, k)| (k, i)).collect())
        .collect();
    let index_entry_edges = |entry: &RoutedEntry<S, K>| {
        entry
            .out_edges
            .iter()
            .filter_map(|(side, target, key)| {
                let route_index = entry_indices[*target].get(key)?;
                Some((*side, *target, *route_index))
            })
            .collect()
    };
    entries
        .iter()
        .map(|block| block.values().map(index_entry_edges).collect())
        .collect()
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
    let mut entries: Vec<BlockEntries<S, K>> = (0..block_count).map(|_| BTreeMap::new()).collect();
    let entry_route: RouteKey = live_in[0].iter().map(|&slot| (slot, 0)).collect();
    let mut block_pending = vec![false; block_count];
    block_pending[0] = merge_target_state(
        &mut entries[0],
        (entry_route, entry_extra_key),
        entry_state,
        &meet,
    );

    while block_pending.contains(&true) {
        for (idx, block) in cfg.blocks.iter().enumerate() {
            if !std::mem::take(&mut block_pending[idx]) {
                continue;
            }
            let changed: Vec<(FlowKey<K>, S)> = entries[idx]
                .iter_mut()
                .filter_map(|(key, entry)| {
                    std::mem::take(&mut entry.needs_visit)
                        .then(|| (key.clone(), entry.state.clone()))
                })
                .collect();
            for (key, entry_st) in changed {
                let mut exit_st = entry_st.clone();
                transfer(idx, &mut exit_st);
                let mut out_edges = Vec::new();
                for (target, side) in block_edges(block.terminator).into_iter().flatten() {
                    let Some(target_idx) =
                        usize::try_from(target.0).ok().filter(|&t| t < block_count)
                    else {
                        continue;
                    };
                    let Some(next_route) =
                        refine_edge_route(block, &key.0, side, &live_in[target_idx])
                    else {
                        continue;
                    };
                    let Some((edge_state, extra_key)) =
                        transfer_edge(idx, side, target_idx, &entry_st, &exit_st)
                    else {
                        continue;
                    };
                    let target_key = (next_route, extra_key);
                    out_edges.push((side, target_idx, target_key.clone()));
                    if merge_target_state(&mut entries[target_idx], target_key, edge_state, &meet) {
                        block_pending[target_idx] = true;
                    }
                }
                if let Some(entry) = entries[idx].get_mut(&key) {
                    entry.out_edges = out_edges;
                }
            }
        }
    }

    let edges = index_edges(&entries);
    let states = entries
        .into_iter()
        .map(|block| block.into_values().map(|entry| entry.state).collect())
        .collect();
    RoutedFlowResult { states, edges }
}

pub(crate) fn solve_routed_flow<S: Clone + Eq>(
    cfg: &ControlFlowGraph,
    entry_state: S,
    meet: impl Fn(&S, &S) -> S,
    mut transfer: impl FnMut(usize, &mut S),
) -> Vec<Option<S>> {
    let meet_shared = |a: &Arc<S>, b: &Arc<S>| {
        if a == b {
            Arc::clone(a)
        } else {
            Arc::new(meet(a, b))
        }
    };
    solve_routed_flow_routes(
        cfg,
        Arc::new(entry_state),
        (),
        meet_shared,
        |idx, state| transfer(idx, Arc::make_mut(state)),
        |_, _, _, _, exit_st| Some((Arc::clone(exit_st), ())),
    )
    .states
    .into_iter()
    .map(|states| {
        states
            .into_iter()
            .reduce(|acc, st| meet_shared(&acc, &st))
            .map(Arc::unwrap_or_clone)
    })
    .collect()
}
