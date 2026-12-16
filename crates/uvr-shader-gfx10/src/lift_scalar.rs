// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, MemoryScope, ScalarType, ShaderError,
    UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::opcodes::{
    SOP1_OP_ABS_I32, SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_BC1_I32_B32,
    SOP1_OP_BREV_B32, SOP1_OP_CMOV_B32, SOP1_OP_CMOV_B64, SOP1_OP_FF1_I32_B32,
    SOP1_OP_FLBIT_I32_B32, SOP1_OP_GETPC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP1_OP_NOT_B32,
    SOP1_OP_NOT_B64, SOP1_OP_SETPC_B64, SOP1_OP_SWAPPC_B64, SOP1_OP_WQM_B32, SOP1_OP_WQM_B64,
    SOP1_OP_XNOR_SAVEEXEC_B32, SOP1_OP_XNOR_SAVEEXEC_B64, SOPK_OP_ADDK_I32, SOPK_OP_CMOVK_I32,
    SOPK_OP_CMPK_EQ_I32, SOPK_OP_CMPK_EQ_U32, SOPK_OP_CMPK_GE_I32, SOPK_OP_CMPK_GE_U32,
    SOPK_OP_CMPK_GT_I32, SOPK_OP_CMPK_GT_U32, SOPK_OP_CMPK_LE_I32, SOPK_OP_CMPK_LE_U32,
    SOPK_OP_CMPK_LG_I32, SOPK_OP_CMPK_LG_U32, SOPK_OP_CMPK_LT_I32, SOPK_OP_CMPK_LT_U32,
    SOPK_OP_GETREG_B32, SOPK_OP_MOVK_I32, SOPK_OP_MULK_I32, SOPK_OP_SETREG_B32,
    SOPK_OP_SETREG_IMM32_B32, SOPK_OP_WAITCNT_VSCNT, SOPP_OP_BARRIER, SOPP_OP_CLAUSE,
    SOPP_OP_DENORM_MODE, SOPP_OP_INST_PREFETCH, SOPP_OP_NOP, SOPP_OP_ROUND_MODE, SOPP_OP_SENDMSG,
    SOPP_OP_SETHALT, SOPP_OP_SETPRIO, SOPP_OP_SLEEP, SOPP_OP_WAITCNT, SOPP_OP_WAITCNT_DEPCTR,
};
use crate::operand::{ScalarDst, SrcOperand};
use crate::ssa::RegKey;

const fn sdst_to_src(dst: ScalarDst) -> SrcOperand {
    match dst {
        ScalarDst::Sgpr(r) => SrcOperand::Sgpr(r),
        ScalarDst::VccLo => SrcOperand::VccLo,
        ScalarDst::VccHi => SrcOperand::VccHi,
        ScalarDst::Ttmp(r) => SrcOperand::Ttmp(r),
        ScalarDst::M0 => SrcOperand::M0,
        ScalarDst::Null => SrcOperand::Null,
        ScalarDst::ExecLo => SrcOperand::ExecLo,
        ScalarDst::ExecHi => SrcOperand::ExecHi,
    }
}

pub fn lift_sopp_body(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    pc: usize,
) -> Result<(), ShaderError> {
    match op {
        SOPP_OP_BARRIER => {
            ctx.ssa.emit_void(
                block,
                IrOp::Barrier {
                    execution: Some(MemoryScope::Workgroup),
                    memory: MemoryScope::Workgroup,
                },
            );
            Ok(())
        }
        SOPP_OP_NOP
        | SOPP_OP_WAITCNT
        | SOPP_OP_WAITCNT_DEPCTR
        | SOPP_OP_INST_PREFETCH
        | SOPP_OP_CLAUSE
        | SOPP_OP_SETHALT
        | SOPP_OP_SLEEP
        | SOPP_OP_SETPRIO
        | SOPP_OP_SENDMSG
        | SOPP_OP_ROUND_MODE
        | SOPP_OP_DENORM_MODE => Ok(()),
        other => Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(other),
            offset: pc,
        }),
    }
}

pub fn emit_scc_nonzero(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    val: ValueId,
    scalar: ScalarType,
) {
    let zero = ctx.ssa.emit_const(block, scalar, 0);
    let nz = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::Bool),
        IrOp::Compare {
            predicate: ComparePredicate::Ne,
            lhs: val,
            rhs: zero,
        },
    );
    ctx.ssa.write_reg(RegKey::Scc, block, nz);
}

pub fn combine_bitwise(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    scalar: ScalarType,
    lhs: ValueId,
    rhs: ValueId,
    kind: u8,
) -> ValueId {
    let ty = IrType::Scalar(scalar);
    let (bop, negate_rhs, negate_output) = match kind {
        0 => (BinaryOp::BitAnd, false, false),
        1 => (BinaryOp::BitOr, false, false),
        2 => (BinaryOp::BitXor, false, false),
        3 => (BinaryOp::BitAnd, true, false),
        4 => (BinaryOp::BitOr, true, false),
        5 => (BinaryOp::BitAnd, false, true),
        6 => (BinaryOp::BitOr, false, true),
        _ => (BinaryOp::BitXor, false, true),
    };
    let effective_rhs = if negate_rhs {
        ctx.ssa.emit(
            block,
            ty,
            IrOp::Unary {
                op: UnaryOp::Not,
                value: rhs,
            },
        )
    } else {
        rhs
    };
    let combined = ctx.ssa.emit(
        block,
        ty,
        IrOp::Binary {
            op: bop,
            lhs,
            rhs: effective_rhs,
        },
    );
    if negate_output {
        ctx.ssa.emit(
            block,
            ty,
            IrOp::Unary {
                op: UnaryOp::Not,
                value: combined,
            },
        )
    } else {
        combined
    }
}

fn lift_sop1_saveexec(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    sdst: ScalarDst,
    src0: SrcOperand,
) -> bool {
    match op {
        SOP1_OP_AND_SAVEEXEC_B64..=SOP1_OP_XNOR_SAVEEXEC_B64 => {
            let kind = op - SOP1_OP_AND_SAVEEXEC_B64;
            let old_exec = ctx.read_pair_u64(block, RegKey::ExecLo, RegKey::ExecHi);
            ctx.write_sdst_pair64(block, sdst, old_exec);
            let rhs = ctx.eval_src(block, src0, ScalarType::U64);
            let new_exec = combine_bitwise(ctx, block, ScalarType::U64, rhs, old_exec, kind);
            let (lo, hi) = ctx.split_u64(block, new_exec);
            ctx.ssa.write_reg(RegKey::ExecLo, block, lo);
            ctx.ssa.write_reg(RegKey::ExecHi, block, hi);
            emit_scc_nonzero(ctx, block, new_exec, ScalarType::U64);
            true
        }
        SOP1_OP_AND_SAVEEXEC_B32..=SOP1_OP_XNOR_SAVEEXEC_B32 => {
            let kind = op - SOP1_OP_AND_SAVEEXEC_B32;
            let old_exec = ctx.ssa.read_reg(RegKey::ExecLo, block);
            ctx.write_sdst(block, sdst, old_exec);
            let rhs = ctx.eval_src(block, src0, ScalarType::U32);
            let new_exec = combine_bitwise(ctx, block, ScalarType::U32, rhs, old_exec, kind);
            ctx.ssa.write_reg(RegKey::ExecLo, block, new_exec);
            emit_scc_nonzero(ctx, block, new_exec, ScalarType::U32);
            true
        }
        _ => false,
    }
}

fn lift_sop1_cmov(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    sdst: ScalarDst,
    src0: SrcOperand,
    wide: bool,
) {
    let scalar = if wide {
        ScalarType::U64
    } else {
        ScalarType::U32
    };
    let cond = ctx.ssa.read_reg(RegKey::Scc, block);
    let if_true = ctx.eval_src(block, src0, scalar);
    let old = ctx.eval_src(block, sdst_to_src(sdst), scalar);
    let val = ctx.ssa.emit(
        block,
        IrType::Scalar(scalar),
        IrOp::Select {
            cond,
            if_true,
            if_false: old,
        },
    );
    if wide {
        ctx.write_sdst_pair64(block, sdst, val);
    } else {
        ctx.write_sdst(block, sdst, val);
    }
}

pub fn lift_sop1(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    sdst: ScalarDst,
    src0: SrcOperand,
    pc: usize,
) -> Result<(), ShaderError> {
    if lift_sop1_saveexec(ctx, block, op, sdst, src0) {
        return Ok(());
    }
    match op {
        SOP1_OP_MOV_B32 | SOP1_OP_WQM_B32 => {
            let val = ctx.eval_src(block, src0, ScalarType::U32);
            ctx.write_sdst(block, sdst, val);
        }
        SOP1_OP_MOV_B64 | SOP1_OP_WQM_B64 => {
            let val = ctx.eval_src(block, src0, ScalarType::U64);
            ctx.write_sdst_pair64(block, sdst, val);
        }
        SOP1_OP_CMOV_B32 => lift_sop1_cmov(ctx, block, sdst, src0, false),
        SOP1_OP_CMOV_B64 => lift_sop1_cmov(ctx, block, sdst, src0, true),
        SOP1_OP_NOT_B32 => {
            let v = ctx.eval_src(block, src0, ScalarType::U32);
            let res = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::Unary {
                    op: UnaryOp::Not,
                    value: v,
                },
            );
            ctx.write_sdst(block, sdst, res);
            emit_scc_nonzero(ctx, block, res, ScalarType::U32);
        }
        SOP1_OP_NOT_B64 => {
            let v = ctx.eval_src(block, src0, ScalarType::U64);
            let res = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U64),
                IrOp::Unary {
                    op: UnaryOp::Not,
                    value: v,
                },
            );
            ctx.write_sdst_pair64(block, sdst, res);
            emit_scc_nonzero(ctx, block, res, ScalarType::U64);
        }
        SOP1_OP_BREV_B32
        | SOP1_OP_BC1_I32_B32
        | SOP1_OP_FF1_I32_B32
        | SOP1_OP_FLBIT_I32_B32
        | SOP1_OP_ABS_I32 => {
            let (scalar, uop) = match op {
                SOP1_OP_BREV_B32 => (ScalarType::U32, UnaryOp::BitReverse),
                SOP1_OP_BC1_I32_B32 => (ScalarType::U32, UnaryOp::BitCount),
                SOP1_OP_FF1_I32_B32 => (ScalarType::U32, UnaryOp::FindLsb),
                SOP1_OP_FLBIT_I32_B32 => (ScalarType::U32, UnaryOp::Clz),
                _ => (ScalarType::I32, UnaryOp::Abs),
            };
            let v = ctx.eval_src(block, src0, scalar);
            let res = ctx.ssa.emit(
                block,
                IrType::Scalar(scalar),
                IrOp::Unary { op: uop, value: v },
            );
            ctx.write_sdst(block, sdst, res);
        }
        SOP1_OP_GETPC_B64 | SOP1_OP_SWAPPC_B64 => {
            let next_pc = u64::try_from(pc.saturating_add(4)).unwrap_or(0);
            let val = ctx.ssa.emit_const(block, ScalarType::U64, next_pc);
            ctx.write_sdst_pair64(block, sdst, val);
        }
        SOP1_OP_SETPC_B64 => {}
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(op),
                offset: pc,
            });
        }
    }
    Ok(())
}

pub fn lift_sopc(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    src0: SrcOperand,
    src1: SrcOperand,
    pc: usize,
) -> Result<(), ShaderError> {
    let (scalar, predicate) = match op {
        0 => (ScalarType::I32, ComparePredicate::Eq),
        1 => (ScalarType::I32, ComparePredicate::Ne),
        2 => (ScalarType::I32, ComparePredicate::Gt),
        3 => (ScalarType::I32, ComparePredicate::Ge),
        4 => (ScalarType::I32, ComparePredicate::Lt),
        5 => (ScalarType::I32, ComparePredicate::Le),
        6 => (ScalarType::U32, ComparePredicate::Eq),
        7 => (ScalarType::U32, ComparePredicate::Ne),
        8 => (ScalarType::U32, ComparePredicate::Gt),
        9 => (ScalarType::U32, ComparePredicate::Ge),
        10 => (ScalarType::U32, ComparePredicate::Lt),
        11 => (ScalarType::U32, ComparePredicate::Le),
        18 => (ScalarType::U64, ComparePredicate::Eq),
        19 => (ScalarType::U64, ComparePredicate::Ne),
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(op),
                offset: pc,
            });
        }
    };
    let lhs = ctx.eval_src(block, src0, scalar);
    let rhs = ctx.eval_src(block, src1, scalar);
    let cmp = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::Bool),
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        },
    );
    ctx.ssa.write_reg(RegKey::Scc, block, cmp);
    Ok(())
}

pub fn lift_sopk(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    sdst: ScalarDst,
    simm16: i16,
    pc: usize,
) -> Result<(), ShaderError> {
    let signed_imm = u64::from(u32::from_ne_bytes(i32::from(simm16).to_ne_bytes()));
    let unsigned_imm = u64::from(u16::from_ne_bytes(simm16.to_ne_bytes()));
    match op {
        SOPK_OP_MOVK_I32 => {
            let val = ctx.ssa.emit_const(block, ScalarType::I32, signed_imm);
            ctx.write_sdst(block, sdst, val);
        }
        SOPK_OP_CMOVK_I32 => {
            let cond = ctx.ssa.read_reg(RegKey::Scc, block);
            let imm = ctx.ssa.emit_const(block, ScalarType::I32, signed_imm);
            let old = ctx.eval_src(block, sdst_to_src(sdst), ScalarType::I32);
            let val = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::I32),
                IrOp::Select {
                    cond,
                    if_true: imm,
                    if_false: old,
                },
            );
            ctx.write_sdst(block, sdst, val);
        }
        SOPK_OP_CMPK_EQ_I32..=SOPK_OP_CMPK_LE_U32 => {
            let (sc, pred, bits) = match op {
                SOPK_OP_CMPK_EQ_I32 => (ScalarType::I32, ComparePredicate::Eq, signed_imm),
                SOPK_OP_CMPK_LG_I32 => (ScalarType::I32, ComparePredicate::Ne, signed_imm),
                SOPK_OP_CMPK_GT_I32 => (ScalarType::I32, ComparePredicate::Gt, signed_imm),
                SOPK_OP_CMPK_GE_I32 => (ScalarType::I32, ComparePredicate::Ge, signed_imm),
                SOPK_OP_CMPK_LT_I32 => (ScalarType::I32, ComparePredicate::Lt, signed_imm),
                SOPK_OP_CMPK_LE_I32 => (ScalarType::I32, ComparePredicate::Le, signed_imm),
                SOPK_OP_CMPK_EQ_U32 => (ScalarType::U32, ComparePredicate::Eq, unsigned_imm),
                SOPK_OP_CMPK_LG_U32 => (ScalarType::U32, ComparePredicate::Ne, unsigned_imm),
                SOPK_OP_CMPK_GT_U32 => (ScalarType::U32, ComparePredicate::Gt, unsigned_imm),
                SOPK_OP_CMPK_GE_U32 => (ScalarType::U32, ComparePredicate::Ge, unsigned_imm),
                SOPK_OP_CMPK_LT_U32 => (ScalarType::U32, ComparePredicate::Lt, unsigned_imm),
                _ => (ScalarType::U32, ComparePredicate::Le, unsigned_imm),
            };
            let lhs = ctx.eval_src(block, sdst_to_src(sdst), sc);
            let rhs = ctx.ssa.emit_const(block, sc, bits);
            let cmp = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::Bool),
                IrOp::Compare {
                    predicate: pred,
                    lhs,
                    rhs,
                },
            );
            ctx.ssa.write_reg(RegKey::Scc, block, cmp);
        }
        SOPK_OP_ADDK_I32 | SOPK_OP_MULK_I32 => {
            let lhs = ctx.eval_src(block, sdst_to_src(sdst), ScalarType::I32);
            let rhs = ctx.ssa.emit_const(block, ScalarType::I32, signed_imm);
            let bop = if op == SOPK_OP_ADDK_I32 {
                BinaryOp::Add
            } else {
                BinaryOp::Mul
            };
            let res = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::I32),
                IrOp::Binary { op: bop, lhs, rhs },
            );
            ctx.write_sdst(block, sdst, res);
        }
        SOPK_OP_GETREG_B32 => {
            let zero = ctx.ssa.emit_const(block, ScalarType::U32, 0);
            ctx.write_sdst(block, sdst, zero);
        }
        SOPK_OP_SETREG_B32 | SOPK_OP_SETREG_IMM32_B32 | SOPK_OP_WAITCNT_VSCNT => {}
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(op),
                offset: pc,
            });
        }
    }
    Ok(())
}
