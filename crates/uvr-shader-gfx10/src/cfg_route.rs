// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_shader_core::{BlockId, IrErrorKind, ShaderError};

use crate::cfg_graph::{BranchCondKind, CfgBlock, CfgTerminator, block_id_from_usize};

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
