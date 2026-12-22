// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, IrErrorKind, IrOp, IrType, ScalarType, ShaderError, ValueId};

use crate::cfg::{CfgBlock, CfgRouteWrite, CfgTerminator};
use crate::lift::LiftContext;
use crate::ssa::RegKey;

fn emit_cfg_route_writes(
    ctx: &mut LiftContext<'_>,
    cfg_block: &CfgBlock,
    cur_block: BlockId,
    cond_val: Option<ValueId>,
) -> Result<(), ShaderError> {
    for &write in &cfg_block.cfg_route_writes {
        match write {
            CfgRouteWrite::Always { slot, value } => {
                let route_val = ctx.ssa.emit_const(ScalarType::U32, u64::from(value));
                ctx.ssa
                    .write_reg(RegKey::CfgRoute(slot), cur_block, route_val);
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
                    None => ctx.ssa.read_reg(RegKey::CfgRoute(slot), cur_block),
                };
                let if_false = match false_value {
                    Some(v) => ctx.ssa.emit_const(ScalarType::U32, u64::from(v)),
                    None => ctx.ssa.read_reg(RegKey::CfgRoute(slot), cur_block),
                };
                let selected = ctx.ssa.emit(
                    cur_block,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Select {
                        cond,
                        if_true,
                        if_false,
                    },
                );
                ctx.ssa
                    .write_reg(RegKey::CfgRoute(slot), cur_block, selected);
            }
        }
    }
    Ok(())
}

fn finalize_split_block_preds(
    ctx: &mut LiftContext<'_>,
    cfg_block: &CfgBlock,
    cur_block: BlockId,
    synth_cont: Option<BlockId>,
) {
    if let Some(cont_blk) = synth_cont {
        ctx.ssa.set_block_preds(cont_blk, vec![cur_block]);
        ctx.ssa.seal_block(cont_blk);
        ctx.ssa.emit_void(
            cont_blk,
            IrOp::Branch {
                target: cfg_block.id,
            },
        );
        ctx.ssa.replace_pred(cfg_block.id, cfg_block.id, cont_blk);
    }
    if cur_block != cfg_block.id {
        match cfg_block.terminator {
            CfgTerminator::Branch { target } if target != cfg_block.id => {
                ctx.ssa.replace_pred(target, cfg_block.id, cur_block);
            }
            CfgTerminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                if true_target != cfg_block.id {
                    ctx.ssa.replace_pred(true_target, cfg_block.id, cur_block);
                }
                if false_target != cfg_block.id && false_target != true_target {
                    ctx.ssa.replace_pred(false_target, cfg_block.id, cur_block);
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn emit_cfg_terminator(
    ctx: &mut LiftContext<'_>,
    cfg_block: &CfgBlock,
    cur_block: BlockId,
) -> Result<(), ShaderError> {
    let active_lh = ctx.active_loop_header.take();
    let loop_split_done = active_lh.is_some_and(|lh| lh.split_done);
    let synth_cont = match active_lh.and_then(|lh| lh.synthetic_continue) {
        Some(cont) => Some(cont),
        None if !loop_split_done
            && cfg_block
                .loop_header
                .is_some_and(|lh| lh.continue_block == cfg_block.id) =>
        {
            Some(ctx.ssa.alloc_block(Vec::new(), false)?)
        }
        None => None,
    };
    let redirect = |target: BlockId| {
        if target == cfg_block.id {
            synth_cont.unwrap_or(target)
        } else {
            target
        }
    };

    let terminator_op = match cfg_block.terminator {
        CfgTerminator::Branch { target } => {
            emit_cfg_route_writes(ctx, cfg_block, cur_block, None)?;
            IrOp::Branch {
                target: redirect(target),
            }
        }
        CfgTerminator::CondBranch {
            cond,
            true_target,
            false_target,
            merge_block,
        } => {
            let t = redirect(true_target);
            let f = redirect(false_target);
            if t == f {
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
                    .then(|| ctx.eval_branch_cond(cur_block, cond));
                emit_cfg_route_writes(ctx, cfg_block, cur_block, cond_val)?;
                IrOp::Branch { target: t }
            } else {
                let cond_val = ctx.eval_branch_cond(cur_block, cond);
                emit_cfg_route_writes(ctx, cfg_block, cur_block, Some(cond_val))?;
                IrOp::BranchConditional {
                    cond: cond_val,
                    true_target: t,
                    false_target: f,
                    merge_block,
                }
            }
        }
        CfgTerminator::Endpgm => {
            emit_cfg_route_writes(ctx, cfg_block, cur_block, None)?;
            IrOp::Return
        }
        CfgTerminator::Unreachable => {
            emit_cfg_route_writes(ctx, cfg_block, cur_block, None)?;
            IrOp::Unreachable
        }
    };
    if let Some(loop_info) = cfg_block.loop_header
        && !loop_split_done
    {
        ctx.ssa.emit_void(
            cur_block,
            IrOp::LoopMerge {
                merge_block: loop_info.merge_block,
                continue_block: synth_cont.unwrap_or(loop_info.continue_block),
            },
        );
    }
    ctx.ssa.emit_void(cur_block, terminator_op);
    finalize_split_block_preds(ctx, cfg_block, cur_block, synth_cont);
    Ok(())
}
