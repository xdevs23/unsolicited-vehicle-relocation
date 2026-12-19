// SPDX-License-Identifier: MIT

use uvr_shader_core::{IrErrorKind, IrOp, IrType, ScalarType, ShaderError, ValueId};

use crate::cfg::{CfgBlock, CfgRouteWrite, CfgTerminator};
use crate::lift::LiftContext;
use crate::ssa::RegKey;

fn emit_cfg_route_writes(
    ctx: &mut LiftContext<'_>,
    cfg_block: &CfgBlock,
    cond_val: Option<ValueId>,
) -> Result<(), ShaderError> {
    for &write in &cfg_block.cfg_route_writes {
        match write {
            CfgRouteWrite::Always { slot, value } => {
                let route_val = ctx.ssa.emit_const(ScalarType::U32, u64::from(value));
                ctx.ssa
                    .write_reg(RegKey::CfgRoute(slot), cfg_block.id, route_val);
            }
            CfgRouteWrite::CondEdge {
                slot,
                true_value,
                false_value,
            } => {
                let Some(cond) = cond_val else {
                    return Err(ShaderError::InvalidIr {
                        block: cfg_block.id,
                        reason: IrErrorKind::IrreducibleControlFlow,
                    });
                };
                let if_true = match true_value {
                    Some(v) => ctx.ssa.emit_const(ScalarType::U32, u64::from(v)),
                    None => ctx.ssa.read_reg(RegKey::CfgRoute(slot), cfg_block.id),
                };
                let if_false = match false_value {
                    Some(v) => ctx.ssa.emit_const(ScalarType::U32, u64::from(v)),
                    None => ctx.ssa.read_reg(RegKey::CfgRoute(slot), cfg_block.id),
                };
                let selected = ctx.ssa.emit(
                    cfg_block.id,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Select {
                        cond,
                        if_true,
                        if_false,
                    },
                );
                ctx.ssa
                    .write_reg(RegKey::CfgRoute(slot), cfg_block.id, selected);
            }
        }
    }
    Ok(())
}

pub(crate) fn emit_cfg_terminator(
    ctx: &mut LiftContext<'_>,
    cfg_block: &CfgBlock,
) -> Result<(), ShaderError> {
    let terminator_op = match cfg_block.terminator {
        CfgTerminator::Branch { target } => {
            emit_cfg_route_writes(ctx, cfg_block, None)?;
            IrOp::Branch { target }
        }
        CfgTerminator::CondBranch {
            cond,
            true_target,
            false_target,
            merge_block,
        } => {
            if true_target == false_target {
                if merge_block.is_some() {
                    return Err(ShaderError::InvalidIr {
                        block: cfg_block.id,
                        reason: IrErrorKind::InvalidBranchTarget {
                            target_block: true_target,
                        },
                    });
                }
                let cond_val = cfg_block
                    .cfg_route_writes
                    .iter()
                    .any(|w| matches!(w, CfgRouteWrite::CondEdge { .. }))
                    .then(|| ctx.eval_branch_cond(cfg_block.id, cond));
                emit_cfg_route_writes(ctx, cfg_block, cond_val)?;
                IrOp::Branch {
                    target: true_target,
                }
            } else {
                let cond_val = ctx.eval_branch_cond(cfg_block.id, cond);
                emit_cfg_route_writes(ctx, cfg_block, Some(cond_val))?;
                IrOp::BranchConditional {
                    cond: cond_val,
                    true_target,
                    false_target,
                    merge_block,
                }
            }
        }
        CfgTerminator::Endpgm => {
            emit_cfg_route_writes(ctx, cfg_block, None)?;
            IrOp::Return
        }
        CfgTerminator::Unreachable => {
            emit_cfg_route_writes(ctx, cfg_block, None)?;
            IrOp::Unreachable
        }
    };
    if let Some(loop_info) = cfg_block.loop_header {
        ctx.ssa.emit_void(
            cfg_block.id,
            IrOp::LoopMerge {
                merge_block: loop_info.merge_block,
                continue_block: loop_info.continue_block,
            },
        );
    }
    ctx.ssa.emit_void(cfg_block.id, terminator_op);
    Ok(())
}
