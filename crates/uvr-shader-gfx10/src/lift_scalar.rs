// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, MemoryScope, ScalarType, ShaderError,
    ShaderStage, UnaryOp, ValueId,
};

use crate::descriptor_track::{BitwiseOp, sop1_is_64bit};
use crate::lift::LiftContext;
use crate::lift_sop1_wrexec::lift_sop1_wrexec;
use crate::lift_vop_ext::{emit_bin, emit_cmp, emit_sel};
use crate::opcodes::{
    SOP1_OP_ABS_I32, SOP1_OP_BC0_I32_B32, SOP1_OP_BC0_I32_B64, SOP1_OP_BC1_I32_B32,
    SOP1_OP_BC1_I32_B64, SOP1_OP_BITSET0_B32, SOP1_OP_BITSET0_B64, SOP1_OP_BITSET1_B32,
    SOP1_OP_BITSET1_B64, SOP1_OP_BREV_B32, SOP1_OP_CMOV_B32, SOP1_OP_CMOV_B64, SOP1_OP_FF1_I32_B32,
    SOP1_OP_FF1_I32_B64, SOP1_OP_FLBIT_I32_B32, SOP1_OP_FLBIT_I32_B64, SOP1_OP_GETPC_B64,
    SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP1_OP_NOT_B32, SOP1_OP_NOT_B64, SOP1_OP_SWAPPC_B64,
    SOP1_OP_WQM_B32, SOP1_OP_WQM_B64, SOPP_OP_BARRIER, SOPP_OP_CLAUSE, SOPP_OP_DENORM_MODE,
    SOPP_OP_INST_PREFETCH, SOPP_OP_NOP, SOPP_OP_ROUND_MODE, SOPP_OP_SENDMSG, SOPP_OP_SETHALT,
    SOPP_OP_SETPRIO, SOPP_OP_SLEEP, SOPP_OP_WAITCNT, SOPP_OP_WAITCNT_DEPCTR,
};
use crate::operand::{ScalarDst, SrcOperand};
use crate::ssa::RegKey;

pub(crate) const fn sdst_to_src(dst: ScalarDst) -> SrcOperand {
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
    simm16: i16,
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
        SOPP_OP_SENDMSG => {
            if ctx.container.stage == ShaderStage::Mesh && (simm16 & 0xF) == 9 {
                let m0 = ctx.ssa.read_reg(RegKey::M0, block);
                let mask_10 = ctx.ssa.emit_const(ScalarType::U32, 0x3FF);
                let vertex_count =
                    emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, m0, mask_10);
                let shift_12 = ctx.ssa.emit_const(ScalarType::U32, 12);
                let shifted = emit_bin(
                    ctx,
                    block,
                    ScalarType::U32,
                    BinaryOp::ShrLogical,
                    m0,
                    shift_12,
                );
                let primitive_count = emit_bin(
                    ctx,
                    block,
                    ScalarType::U32,
                    BinaryOp::BitAnd,
                    shifted,
                    mask_10,
                );
                ctx.ssa.emit_void(
                    block,
                    IrOp::SetMeshOutputs {
                        vertex_count,
                        primitive_count,
                    },
                );
            }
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
        | SOPP_OP_ROUND_MODE
        | SOPP_OP_DENORM_MODE => Ok(()),
        other => Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(other),
            offset: pc,
        }),
    }
}

fn emit_unary(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    scalar: ScalarType,
    op: UnaryOp,
    value: ValueId,
) -> ValueId {
    ctx.ssa
        .emit(block, IrType::Scalar(scalar), IrOp::Unary { op, value })
}

pub fn emit_scc_nonzero(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    val: ValueId,
    scalar: ScalarType,
) {
    let zero = ctx.ssa.emit_const(scalar, 0);
    let nz = emit_cmp(ctx, block, ComparePredicate::Ne, val, zero);
    ctx.ssa.write_reg(RegKey::Scc, block, nz);
}

pub fn emit_scc_signed_add_overflow(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    lhs: ValueId,
    rhs: ValueId,
    res: ValueId,
) {
    let lhs_diff = emit_bin(ctx, block, ScalarType::I32, BinaryOp::BitXor, lhs, res);
    let rhs_diff = emit_bin(ctx, block, ScalarType::I32, BinaryOp::BitXor, rhs, res);
    let overflow_bits = emit_bin(
        ctx,
        block,
        ScalarType::I32,
        BinaryOp::BitAnd,
        lhs_diff,
        rhs_diff,
    );
    let zero = ctx.ssa.emit_const(ScalarType::I32, 0);
    let overflow = emit_cmp(ctx, block, ComparePredicate::Lt, overflow_bits, zero);
    ctx.ssa.write_reg(RegKey::Scc, block, overflow);
}

pub fn emit_scc_signed_sub_overflow(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    lhs: ValueId,
    rhs: ValueId,
    res: ValueId,
) {
    let operand_diff = emit_bin(ctx, block, ScalarType::I32, BinaryOp::BitXor, lhs, rhs);
    let result_diff = emit_bin(ctx, block, ScalarType::I32, BinaryOp::BitXor, lhs, res);
    let overflow_bits = emit_bin(
        ctx,
        block,
        ScalarType::I32,
        BinaryOp::BitAnd,
        operand_diff,
        result_diff,
    );
    let zero = ctx.ssa.emit_const(ScalarType::I32, 0);
    let overflow = emit_cmp(ctx, block, ComparePredicate::Lt, overflow_bits, zero);
    ctx.ssa.write_reg(RegKey::Scc, block, overflow);
}

pub(crate) fn combine_bitwise(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    scalar: ScalarType,
    lhs: ValueId,
    rhs: ValueId,
    op: BitwiseOp,
) -> ValueId {
    let (bop, negate_rhs, negate_output) = match op {
        BitwiseOp::And => (BinaryOp::BitAnd, false, false),
        BitwiseOp::Or => (BinaryOp::BitOr, false, false),
        BitwiseOp::Xor => (BinaryOp::BitXor, false, false),
        BitwiseOp::Andn2 => (BinaryOp::BitAnd, true, false),
        BitwiseOp::Orn2 => (BinaryOp::BitOr, true, false),
        BitwiseOp::Nand => (BinaryOp::BitAnd, false, true),
        BitwiseOp::Nor => (BinaryOp::BitOr, false, true),
        BitwiseOp::Xnor => (BinaryOp::BitXor, false, true),
    };
    let effective_rhs = if negate_rhs {
        emit_unary(ctx, block, scalar, UnaryOp::Not, rhs)
    } else {
        rhs
    };
    let combined = emit_bin(ctx, block, scalar, bop, lhs, effective_rhs);
    if negate_output {
        emit_unary(ctx, block, scalar, UnaryOp::Not, combined)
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
    let Some(bit_op) = BitwiseOp::from_saveexec(op) else {
        return false;
    };
    if sop1_is_64bit(op) {
        let old_exec = ctx.read_pair_u64(block, RegKey::ExecLo, RegKey::ExecHi);
        let rhs = ctx.eval_src(block, src0, ScalarType::U64);
        let new_exec = combine_bitwise(ctx, block, ScalarType::U64, rhs, old_exec, bit_op);
        ctx.write_sdst_pair64(block, sdst, old_exec);
        let (lo, hi) = ctx.split_u64(block, new_exec);
        ctx.ssa.write_reg(RegKey::ExecLo, block, lo);
        ctx.ssa.write_reg(RegKey::ExecHi, block, hi);
        emit_scc_nonzero(ctx, block, new_exec, ScalarType::U64);
    } else {
        let old_exec = ctx.ssa.read_reg(RegKey::ExecLo, block);
        let rhs = ctx.eval_src(block, src0, ScalarType::U32);
        let new_exec = combine_bitwise(ctx, block, ScalarType::U32, rhs, old_exec, bit_op);
        ctx.write_sdst(block, sdst, old_exec);
        ctx.ssa.write_reg(RegKey::ExecLo, block, new_exec);
        emit_scc_nonzero(ctx, block, new_exec, ScalarType::U32);
    }
    true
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
    let val = emit_sel(ctx, block, scalar, cond, if_true, old);
    if wide {
        ctx.write_sdst_pair64(block, sdst, val);
    } else {
        ctx.write_sdst(block, sdst, val);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalarWidth {
    Bits32,
    Bits64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BitCountTarget {
    Zeros,
    Ones,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BitSetAction {
    Clear,
    Set,
}

fn lift_sop1_bcnt(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    sdst: ScalarDst,
    src0: SrcOperand,
    width: ScalarWidth,
    target: BitCountTarget,
) {
    let ones = match width {
        ScalarWidth::Bits64 => {
            let v = ctx.eval_src(block, src0, ScalarType::U64);
            let (lo, hi) = ctx.split_u64(block, v);
            let c_lo = emit_unary(ctx, block, ScalarType::U32, UnaryOp::BitCount, lo);
            let c_hi = emit_unary(ctx, block, ScalarType::U32, UnaryOp::BitCount, hi);
            emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, c_lo, c_hi)
        }
        ScalarWidth::Bits32 => {
            let v = ctx.eval_src(block, src0, ScalarType::U32);
            emit_unary(ctx, block, ScalarType::U32, UnaryOp::BitCount, v)
        }
    };
    let res = match target {
        BitCountTarget::Zeros => {
            let bits = match width {
                ScalarWidth::Bits64 => 64,
                ScalarWidth::Bits32 => 32,
            };
            let total = ctx.ssa.emit_const(ScalarType::U32, bits);
            emit_bin(ctx, block, ScalarType::U32, BinaryOp::Sub, total, ones)
        }
        BitCountTarget::Ones => ones,
    };
    ctx.write_sdst(block, sdst, res);
    emit_scc_nonzero(ctx, block, res, ScalarType::U32);
}

fn lift_sop1_bitset(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    sdst: ScalarDst,
    src0: SrcOperand,
    width: ScalarWidth,
    action: BitSetAction,
) {
    let (scalar, mask_bits) = match width {
        ScalarWidth::Bits64 => (ScalarType::U64, 0x3F),
        ScalarWidth::Bits32 => (ScalarType::U32, 0x1F),
    };
    let ty = IrType::Scalar(scalar);
    let bit_raw = ctx.eval_src(block, src0, ScalarType::U32);
    let mask_const = ctx.ssa.emit_const(ScalarType::U32, mask_bits);
    let shift32 = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        bit_raw,
        mask_const,
    );
    let shift = match width {
        ScalarWidth::Bits64 => ctx.ssa.emit(block, ty, IrOp::Convert { value: shift32 }),
        ScalarWidth::Bits32 => shift32,
    };
    let one = ctx.ssa.emit_const(scalar, 1);
    let bit = emit_bin(ctx, block, scalar, BinaryOp::Shl, one, shift);
    let old = ctx.eval_src(block, sdst_to_src(sdst), scalar);
    let res = match action {
        BitSetAction::Set => emit_bin(ctx, block, scalar, BinaryOp::BitOr, old, bit),
        BitSetAction::Clear => {
            let inv = emit_unary(ctx, block, scalar, UnaryOp::Not, bit);
            emit_bin(ctx, block, scalar, BinaryOp::BitAnd, old, inv)
        }
    };
    match width {
        ScalarWidth::Bits64 => ctx.write_sdst_pair64(block, sdst, res),
        ScalarWidth::Bits32 => ctx.write_sdst(block, sdst, res),
    }
}

fn lift_sop1_find_bit64(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    sdst: ScalarDst,
    src0: SrcOperand,
    uop: UnaryOp,
    hi_first: bool,
) {
    let v = ctx.eval_src(block, src0, ScalarType::U64);
    let (lo, hi) = ctx.split_u64(block, v);
    let (first, second) = if hi_first { (hi, lo) } else { (lo, hi) };
    let first_idx = emit_unary(ctx, block, ScalarType::U32, uop, first);
    let second_idx = emit_unary(ctx, block, ScalarType::U32, uop, second);
    let zero = ctx.ssa.emit_const(ScalarType::U32, 0);
    let c32 = ctx.ssa.emit_const(ScalarType::U32, 32);
    let neg1 = ctx.ssa.emit_const(ScalarType::U32, u64::from(u32::MAX));
    let first_nz = emit_cmp(ctx, block, ComparePredicate::Ne, first, zero);
    let second_nz = emit_cmp(ctx, block, ComparePredicate::Ne, second, zero);
    let second_shifted = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, second_idx, c32);
    let second_or_none = emit_sel(ctx, block, ScalarType::U32, second_nz, second_shifted, neg1);
    let res = emit_sel(
        ctx,
        block,
        ScalarType::U32,
        first_nz,
        first_idx,
        second_or_none,
    );
    ctx.write_sdst(block, sdst, res);
}

fn lift_sop1_bit_op(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    sdst: ScalarDst,
    src0: SrcOperand,
) -> bool {
    if matches!(op, SOP1_OP_FF1_I32_B64 | SOP1_OP_FLBIT_I32_B64) {
        let (uop, hi_first) = if op == SOP1_OP_FF1_I32_B64 {
            (UnaryOp::FindLsb, false)
        } else {
            (UnaryOp::Clz, true)
        };
        lift_sop1_find_bit64(ctx, block, sdst, src0, uop, hi_first);
        return true;
    }
    let bcnt = match op {
        SOP1_OP_BC0_I32_B32 => Some((ScalarWidth::Bits32, BitCountTarget::Zeros)),
        SOP1_OP_BC0_I32_B64 => Some((ScalarWidth::Bits64, BitCountTarget::Zeros)),
        SOP1_OP_BC1_I32_B32 => Some((ScalarWidth::Bits32, BitCountTarget::Ones)),
        SOP1_OP_BC1_I32_B64 => Some((ScalarWidth::Bits64, BitCountTarget::Ones)),
        _ => None,
    };
    if let Some((width, target)) = bcnt {
        lift_sop1_bcnt(ctx, block, sdst, src0, width, target);
        return true;
    }
    let bitset = match op {
        SOP1_OP_BITSET0_B32 => Some((ScalarWidth::Bits32, BitSetAction::Clear)),
        SOP1_OP_BITSET0_B64 => Some((ScalarWidth::Bits64, BitSetAction::Clear)),
        SOP1_OP_BITSET1_B32 => Some((ScalarWidth::Bits32, BitSetAction::Set)),
        SOP1_OP_BITSET1_B64 => Some((ScalarWidth::Bits64, BitSetAction::Set)),
        _ => None,
    };
    if let Some((width, action)) = bitset {
        lift_sop1_bitset(ctx, block, sdst, src0, width, action);
        return true;
    }
    false
}

pub fn lift_sop1(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    sdst: ScalarDst,
    src0: SrcOperand,
    pc: usize,
) -> Result<(), ShaderError> {
    if lift_sop1_saveexec(ctx, block, op, sdst, src0)
        || lift_sop1_wrexec(ctx, block, op, sdst, src0)
        || lift_sop1_bit_op(ctx, block, op, sdst, src0)
    {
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
            let res = emit_unary(ctx, block, ScalarType::U32, UnaryOp::Not, v);
            ctx.write_sdst(block, sdst, res);
            emit_scc_nonzero(ctx, block, res, ScalarType::U32);
        }
        SOP1_OP_NOT_B64 => {
            let v = ctx.eval_src(block, src0, ScalarType::U64);
            let res = emit_unary(ctx, block, ScalarType::U64, UnaryOp::Not, v);
            ctx.write_sdst_pair64(block, sdst, res);
            emit_scc_nonzero(ctx, block, res, ScalarType::U64);
        }
        SOP1_OP_BREV_B32 | SOP1_OP_FF1_I32_B32 | SOP1_OP_FLBIT_I32_B32 | SOP1_OP_ABS_I32 => {
            let (scalar, uop) = match op {
                SOP1_OP_BREV_B32 => (ScalarType::U32, UnaryOp::BitReverse),
                SOP1_OP_FF1_I32_B32 => (ScalarType::U32, UnaryOp::FindLsb),
                SOP1_OP_FLBIT_I32_B32 => (ScalarType::U32, UnaryOp::Clz),
                _ => (ScalarType::I32, UnaryOp::Abs),
            };
            let v = ctx.eval_src(block, src0, scalar);
            let res = emit_unary(ctx, block, scalar, uop, v);
            ctx.write_sdst(block, sdst, res);
        }
        SOP1_OP_GETPC_B64 | SOP1_OP_SWAPPC_B64 => {
            let next_pc = u64::try_from(pc.saturating_add(4)).unwrap_or(0);
            let val = ctx.ssa.emit_const(ScalarType::U64, next_pc);
            ctx.write_sdst_pair64(block, sdst, val);
        }
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(op),
                offset: pc,
            });
        }
    }
    Ok(())
}
