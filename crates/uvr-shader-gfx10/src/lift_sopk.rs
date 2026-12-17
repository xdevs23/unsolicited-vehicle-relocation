// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, ShaderError};

use crate::lift::LiftContext;
use crate::lift_scalar::{emit_scc_signed_add_overflow, sdst_to_src};
use crate::lift_vop_ext::emit_bin;
use crate::opcodes::{
    SOPK_OP_ADDK_I32, SOPK_OP_CMOVK_I32, SOPK_OP_CMPK_EQ_I32, SOPK_OP_CMPK_EQ_U32,
    SOPK_OP_CMPK_GE_I32, SOPK_OP_CMPK_GE_U32, SOPK_OP_CMPK_GT_I32, SOPK_OP_CMPK_GT_U32,
    SOPK_OP_CMPK_LE_I32, SOPK_OP_CMPK_LE_U32, SOPK_OP_CMPK_LG_I32, SOPK_OP_CMPK_LG_U32,
    SOPK_OP_CMPK_LT_I32, SOPK_OP_CMPK_LT_U32, SOPK_OP_GETREG_B32, SOPK_OP_MOVK_I32,
    SOPK_OP_MULK_I32, SOPK_OP_SETREG_B32, SOPK_OP_SETREG_IMM32_B32, SOPK_OP_WAITCNT_VSCNT,
};
use crate::operand::ScalarDst;
use crate::ssa::RegKey;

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
            let res = emit_bin(ctx, block, ScalarType::I32, bop, lhs, rhs);
            ctx.write_sdst(block, sdst, res);
            if op == SOPK_OP_ADDK_I32 {
                emit_scc_signed_add_overflow(ctx, block, lhs, rhs, res);
            }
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
