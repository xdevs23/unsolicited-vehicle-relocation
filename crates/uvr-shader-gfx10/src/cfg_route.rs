// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg_graph::{
    BranchCondKind, CfgBlock, CfgRouteWrite, CfgTerminator, block_id_from_usize,
};

pub(crate) fn allocate_route_slot(
    next_route_slot: &mut u32,
    block: BlockId,
) -> Result<u32, ShaderError> {
    let slot = *next_route_slot;
    *next_route_slot = next_route_slot
        .checked_add(1)
        .ok_or(ShaderError::InvalidIr {
            block,
            reason: IrErrorKind::IrreducibleControlFlow,
        })?;
    Ok(slot)
}

fn record_cond_route_writes(
    writes: &mut Vec<CfgRouteWrite>,
    true_route: Option<(u32, u32)>,
    false_route: Option<(u32, u32)>,
) {
    match (true_route, false_route) {
        (Some((t_slot, t_val)), Some((f_slot, f_val))) if t_slot == f_slot => {
            if t_val == f_val {
                writes.push(CfgRouteWrite::Always {
                    slot: t_slot,
                    value: t_val,
                });
            } else {
                writes.push(CfgRouteWrite::CondEdge {
                    slot: t_slot,
                    true_value: Some(t_val),
                    false_value: Some(f_val),
                });
            }
        }
        (t, f) => {
            if let Some((slot, val)) = t {
                writes.push(CfgRouteWrite::CondEdge {
                    slot,
                    true_value: Some(val),
                    false_value: None,
                });
            }
            if let Some((slot, val)) = f {
                writes.push(CfgRouteWrite::CondEdge {
                    slot,
                    true_value: None,
                    false_value: Some(val),
                });
            }
        }
    }
}

pub(crate) fn redirect_block_routed_edges(
    blocks: &mut [CfgBlock],
    u: usize,
    mut resolve: impl FnMut(BlockId) -> Result<Option<(BlockId, u32, u32)>, ShaderError>,
) -> Result<bool, ShaderError> {
    let mut changed = false;
    match blocks[u].terminator {
        CfgTerminator::Branch { target } => {
            if let Some((dest, slot, value)) = resolve(target)? {
                blocks[u]
                    .cfg_route_writes
                    .push(CfgRouteWrite::Always { slot, value });
                blocks[u].terminator = CfgTerminator::Branch { target: dest };
                changed = true;
            }
        }
        CfgTerminator::CondBranch {
            cond,
            true_target,
            false_target,
            merge_block,
        } => {
            let t_res = resolve(true_target)?;
            let f_res = if false_target == true_target {
                t_res
            } else {
                resolve(false_target)?
            };
            let new_true = t_res.map_or(true_target, |(dest, _, _)| dest);
            let new_false = f_res.map_or(false_target, |(dest, _, _)| dest);
            if t_res.is_some() || f_res.is_some() {
                record_cond_route_writes(
                    &mut blocks[u].cfg_route_writes,
                    t_res.map(|(_, slot, val)| (slot, val)),
                    f_res.map(|(_, slot, val)| (slot, val)),
                );
                blocks[u].terminator = CfgTerminator::CondBranch {
                    cond,
                    true_target: new_true,
                    false_target: new_false,
                    merge_block,
                };
                changed = true;
            }
        }
        CfgTerminator::Endpgm | CfgTerminator::Unreachable => {}
    }
    Ok(changed)
}

pub(crate) fn emit_route_dispatch(
    blocks: &mut Vec<CfgBlock>,
    source_nodes: &[usize],
    exit_targets: &[usize],
    slot: u32,
) -> Result<(), ShaderError> {
    let dispatch_base = blocks.len();
    let dispatch_entry = block_id_from_usize(dispatch_base)?;
    if exit_targets.len() < 2 {
        return Err(ShaderError::InvalidIr {
            block: dispatch_entry,
            reason: IrErrorKind::IrreducibleControlFlow,
        });
    }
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
            cfg_route_writes: Vec::new(),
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

    let mut redirected_any = false;
    for &u in source_nodes {
        redirected_any |= redirect_block_routed_edges(blocks, u, |target| {
            Ok(target_to_val
                .get(&target)
                .map(|&val| (dispatch_entry, slot, val)))
        })?;
    }
    debug_assert!(redirected_any || source_nodes.is_empty());
    Ok(())
}
