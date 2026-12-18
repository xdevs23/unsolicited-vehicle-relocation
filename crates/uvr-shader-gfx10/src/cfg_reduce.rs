// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg::{BranchCondKind, CfgBlock, CfgTerminator, block_id_from_usize};
use crate::cfg_dom::{compute_dominators, verify_reducible};
use crate::cfg_merge::normalize_loop_latches;
use crate::cfg_struct::{rebuild_edges, reindex_blocks_rpo};

const UNVISITED: usize = usize::MAX;

fn strongly_connected_components(succs: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let count = succs.len();
    let mut index = vec![UNVISITED; count];
    let mut low = vec![0usize; count];
    let mut on_stack = vec![false; count];
    let mut pending = Vec::new();
    let mut next_index = 0usize;
    let mut components = Vec::new();

    for root in 0..count {
        if index[root] != UNVISITED {
            continue;
        }
        let mut path = vec![(root, 0usize)];
        while let Some((node_ref, edge)) = path.last_mut() {
            let node = *node_ref;
            if index[node] == UNVISITED {
                index[node] = next_index;
                low[node] = next_index;
                next_index += 1;
                pending.push(node);
                on_stack[node] = true;
            }
            if *edge < succs[node].len() {
                let next = succs[node][*edge];
                *edge += 1;
                if index[next] == UNVISITED {
                    path.push((next, 0));
                } else if on_stack[next] {
                    low[node] = low[node].min(index[next]);
                }
            } else {
                let Some((finished, _)) = path.pop() else {
                    break;
                };
                if let Some((parent, _)) = path.last() {
                    low[*parent] = low[*parent].min(low[finished]);
                }
                if low[finished] == index[finished] {
                    let mut component = Vec::new();
                    while let Some(member) = pending.pop() {
                        on_stack[member] = false;
                        component.push(member);
                        if member == finished {
                            break;
                        }
                    }
                    components.push(component);
                }
            }
        }
    }
    components
}

fn local_successors(
    region: &[usize],
    succs: &[Vec<usize>],
    position: &mut [usize],
) -> Vec<Vec<usize>> {
    for (local, &node) in region.iter().enumerate() {
        position[node] = local;
    }
    let local_succs = region
        .iter()
        .map(|&node| {
            succs[node]
                .iter()
                .filter_map(|&succ| (position[succ] != UNVISITED).then_some(position[succ]))
                .collect()
        })
        .collect();
    for &node in region {
        position[node] = UNVISITED;
    }
    local_succs
}

fn find_multi_entry_cycle(preds: &[Vec<usize>], succs: &[Vec<usize>]) -> Option<Vec<usize>> {
    let mut position = vec![UNVISITED; succs.len()];
    let mut component_of = vec![0usize; succs.len()];
    let mut next_component = 0usize;
    let mut regions = vec![(0..succs.len()).collect::<Vec<_>>()];

    while let Some(region) = regions.pop() {
        if region.len() < 2 {
            continue;
        }
        let local_succs = local_successors(&region, succs, &mut position);
        for component in strongly_connected_components(&local_succs) {
            if component.len() < 2 {
                continue;
            }
            next_component += 1;
            for &local in &component {
                component_of[region[local]] = next_component;
            }
            let mut entries: Vec<usize> = component
                .iter()
                .map(|&local| region[local])
                .filter(|&node| {
                    preds[node]
                        .iter()
                        .any(|&pred| component_of[pred] != next_component)
                })
                .collect();
            entries.sort_unstable();
            match entries.as_slice() {
                [] => {}
                [header] => {
                    let header = *header;
                    regions.push(
                        component
                            .iter()
                            .map(|&local| region[local])
                            .filter(|&node| node != header)
                            .collect(),
                    );
                }
                _ => return Some(entries),
            }
        }
    }
    None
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

pub(crate) fn emit_route_dispatch_and_trampolines(
    blocks: &mut Vec<CfgBlock>,
    source_nodes: &[usize],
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

    for &u in source_nodes {
        match blocks[u].terminator {
            CfgTerminator::Branch { target } => {
                if let Some(&val) = target_to_val.get(&target) {
                    if blocks[u].cfg_route_write.is_none() {
                        blocks[u].cfg_route_write = Some((slot, val));
                        blocks[u].terminator = CfgTerminator::Branch {
                            target: dispatch_entry,
                        };
                    } else {
                        let tramp = push_route_trampoline(blocks, dispatch_entry, slot, val)?;
                        blocks[u].terminator = CfgTerminator::Branch { target: tramp };
                    }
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

fn dispatch_cycle_entries(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &[Vec<usize>],
    succs_idx: &[Vec<usize>],
    next_route_slot: &mut u32,
) -> Result<bool, ShaderError> {
    let Some(entries) = find_multi_entry_cycle(preds_idx, succs_idx) else {
        return Ok(false);
    };
    let mut sources: Vec<usize> = entries
        .iter()
        .flat_map(|&entry| preds_idx[entry].iter().copied())
        .collect();
    sources.sort_unstable();
    sources.dedup();
    let slot = *next_route_slot;
    *next_route_slot = next_route_slot
        .checked_add(1)
        .ok_or(ShaderError::InvalidIr {
            block: block_id_from_usize(blocks.len())?,
            reason: IrErrorKind::IrreducibleControlFlow,
        })?;
    emit_route_dispatch_and_trampolines(blocks, &sources, &entries, slot)?;
    Ok(true)
}

pub fn reindex_and_analyze(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &mut Vec<Vec<usize>>,
    succs_idx: &mut Vec<Vec<usize>>,
    idom: &mut Vec<usize>,
) -> Result<(), ShaderError> {
    *blocks = reindex_blocks_rpo(std::mem::take(blocks), BTreeMap::new())?.blocks;
    (*preds_idx, *succs_idx) = rebuild_edges(blocks);
    *idom = compute_dominators(blocks.len(), preds_idx)?;
    Ok(())
}

pub fn make_reducible(
    blocks: &mut Vec<CfgBlock>,
    preds_idx: &mut Vec<Vec<usize>>,
    succs_idx: &mut Vec<Vec<usize>>,
    idom: &mut Vec<usize>,
    next_route_slot: &mut u32,
) -> Result<(), ShaderError> {
    let max_rounds = blocks.len().max(1);
    let mut converged = false;
    for _ in 0..max_rounds {
        if !dispatch_cycle_entries(blocks, preds_idx, succs_idx, next_route_slot)? {
            converged = true;
            break;
        }
        reindex_and_analyze(blocks, preds_idx, succs_idx, idom)?;
        if normalize_loop_latches(blocks, succs_idx, idom)? {
            reindex_and_analyze(blocks, preds_idx, succs_idx, idom)?;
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
