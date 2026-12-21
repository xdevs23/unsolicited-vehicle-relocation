// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, ShaderError, ValueId,
};

use crate::descriptor_track::BitwiseOp;
use crate::lift::LiftContext;
use crate::lift_scalar::{
    combine_bitwise, emit_scc_nonzero, emit_scc_signed_add_overflow, emit_scc_signed_sub_overflow,
};
use crate::lift_scalar_bit::lift_sop2_bfe64;
use crate::lift_vop_ext::{emit_bin, emit_cmp};
use crate::opcodes::{
    SOP2_OP_ADD_I32, SOP2_OP_ADD_U32, SOP2_OP_ADDC_U32, SOP2_OP_ASHR_I32, SOP2_OP_ASHR_I64,
    SOP2_OP_BFE_I32, SOP2_OP_BFE_I64, SOP2_OP_BFE_U32, SOP2_OP_BFE_U64, SOP2_OP_BFM_B32,
    SOP2_OP_CSELECT_B32, SOP2_OP_CSELECT_B64, SOP2_OP_LSHL_B32, SOP2_OP_LSHL_B64,
    SOP2_OP_LSHL1_ADD_U32, SOP2_OP_LSHL4_ADD_U32, SOP2_OP_LSHR_B32, SOP2_OP_LSHR_B64,
    SOP2_OP_MAX_I32, SOP2_OP_MAX_U32, SOP2_OP_MIN_I32, SOP2_OP_MIN_U32, SOP2_OP_MUL_HI_I32,
    SOP2_OP_MUL_HI_U32, SOP2_OP_MUL_I32, SOP2_OP_SUB_I32, SOP2_OP_SUB_U32, SOP2_OP_SUBB_U32,
    SOPC_OP_BITCMP0_B32, SOPC_OP_BITCMP0_B64, SOPC_OP_BITCMP1_B32, SOPC_OP_BITCMP1_B64,
};
use crate::operand::{ScalarDst, SrcOperand};
use crate::ssa::RegKey;

fn mask_shift_u32(ctx: &mut LiftContext<'_>, block: BlockId, amt: ValueId, mask: u64) -> ValueId {
    let m = ctx.ssa.emit_const(ScalarType::U32, mask);
    emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, amt, m)
}

fn lift_sop2_add_sub_carry(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    sdst: ScalarDst,
    src0: SrcOperand,
    src1: SrcOperand,
) -> bool {
    let (is_sub, with_carry_in) = match op {
        SOP2_OP_ADD_U32 => (false, false),
        SOP2_OP_ADDC_U32 => (false, true),
        SOP2_OP_SUB_U32 => (true, false),
        SOP2_OP_SUBB_U32 => (true, true),
        _ => return false,
    };
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let bool_ty = IrType::Scalar(ScalarType::Bool);
    let bop = if is_sub { BinaryOp::Sub } else { BinaryOp::Add };
    let a = ctx.eval_src(block, src0, ScalarType::U32);
    let b = ctx.eval_src(block, src1, ScalarType::U32);
    let step1 = ctx.ssa.emit(
        block,
        u32_ty,
        IrOp::Binary {
            op: bop,
            lhs: a,
            rhs: b,
        },
    );
    let (c1_lhs, c1_rhs) = if is_sub { (a, b) } else { (step1, a) };
    let c1 = ctx.ssa.emit(
        block,
        bool_ty,
        IrOp::Compare {
            predicate: ComparePredicate::Lt,
            lhs: c1_lhs,
            rhs: c1_rhs,
        },
    );
    let (result, carry) = if with_carry_in {
        let scc = ctx.ssa.read_reg(RegKey::Scc, block);
        let ci = ctx.bool_to_u32(block, scc);
        let step2 = ctx.ssa.emit(
            block,
            u32_ty,
            IrOp::Binary {
                op: bop,
                lhs: step1,
                rhs: ci,
            },
        );
        let (c2_lhs, c2_rhs) = if is_sub { (step1, ci) } else { (step2, step1) };
        let c2 = ctx.ssa.emit(
            block,
            bool_ty,
            IrOp::Compare {
                predicate: ComparePredicate::Lt,
                lhs: c2_lhs,
                rhs: c2_rhs,
            },
        );
        let combined = ctx.ssa.emit(
            block,
            bool_ty,
            IrOp::Binary {
                op: BinaryOp::BitOr,
                lhs: c1,
                rhs: c2,
            },
        );
        (step2, combined)
    } else {
        (step1, c1)
    };
    ctx.write_sdst(block, sdst, result);
    ctx.ssa.write_reg(RegKey::Scc, block, carry);
    true
}

fn lift_sop2_shifts(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    sdst: ScalarDst,
    src0: SrcOperand,
    src1: SrcOperand,
) -> bool {
    match op {
        SOP2_OP_LSHL_B32 | SOP2_OP_LSHR_B32 | SOP2_OP_ASHR_I32 => {
            let (sc, bop) = match op {
                SOP2_OP_LSHL_B32 => (ScalarType::U32, BinaryOp::Shl),
                SOP2_OP_LSHR_B32 => (ScalarType::U32, BinaryOp::ShrLogical),
                _ => (ScalarType::I32, BinaryOp::ShrArith),
            };
            let lhs = ctx.eval_src(block, src0, sc);
            let amt_raw = ctx.eval_src(block, src1, ScalarType::U32);
            let amt = mask_shift_u32(ctx, block, amt_raw, 0x1F);
            let rhs = ctx.ensure_scalar(block, amt, sc);
            let res = ctx.ssa.emit(
                block,
                IrType::Scalar(sc),
                IrOp::Binary { op: bop, lhs, rhs },
            );
            ctx.write_sdst(block, sdst, res);
            emit_scc_nonzero(ctx, block, res, sc);
            true
        }
        SOP2_OP_LSHL_B64 | SOP2_OP_LSHR_B64 | SOP2_OP_ASHR_I64 => {
            let (sc, bop) = match op {
                SOP2_OP_LSHL_B64 => (ScalarType::U64, BinaryOp::Shl),
                SOP2_OP_LSHR_B64 => (ScalarType::U64, BinaryOp::ShrLogical),
                _ => (ScalarType::I64, BinaryOp::ShrArith),
            };
            let lhs = ctx.eval_src(block, src0, sc);
            let amt_raw = ctx.eval_src(block, src1, ScalarType::U32);
            let amt32 = mask_shift_u32(ctx, block, amt_raw, 0x3F);
            let amt64 = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U64),
                IrOp::Convert { value: amt32 },
            );
            let rhs = ctx.ensure_scalar(block, amt64, sc);
            let res = ctx.ssa.emit(
                block,
                IrType::Scalar(sc),
                IrOp::Binary { op: bop, lhs, rhs },
            );
            ctx.write_sdst_pair64(block, sdst, res);
            emit_scc_nonzero(ctx, block, res, sc);
            true
        }
        _ => false,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sop2SccKind {
    None,
    SignedAddOverflow,
    SignedSubOverflow,
    Compare(ComparePredicate),
}

const fn classify_sop2_simple(op: u8) -> Option<(ScalarType, BinaryOp, Sop2SccKind)> {
    match op {
        SOP2_OP_ADD_I32 => Some((
            ScalarType::I32,
            BinaryOp::Add,
            Sop2SccKind::SignedAddOverflow,
        )),
        SOP2_OP_SUB_I32 => Some((
            ScalarType::I32,
            BinaryOp::Sub,
            Sop2SccKind::SignedSubOverflow,
        )),
        SOP2_OP_MIN_I32 => Some((
            ScalarType::I32,
            BinaryOp::Min,
            Sop2SccKind::Compare(ComparePredicate::Lt),
        )),
        SOP2_OP_MAX_I32 => Some((
            ScalarType::I32,
            BinaryOp::Max,
            Sop2SccKind::Compare(ComparePredicate::Gt),
        )),
        SOP2_OP_MUL_I32 => Some((ScalarType::I32, BinaryOp::Mul, Sop2SccKind::None)),
        SOP2_OP_MUL_HI_I32 => Some((ScalarType::I32, BinaryOp::MulHigh, Sop2SccKind::None)),
        SOP2_OP_MIN_U32 => Some((
            ScalarType::U32,
            BinaryOp::Min,
            Sop2SccKind::Compare(ComparePredicate::Lt),
        )),
        SOP2_OP_MAX_U32 => Some((
            ScalarType::U32,
            BinaryOp::Max,
            Sop2SccKind::Compare(ComparePredicate::Gt),
        )),
        SOP2_OP_MUL_HI_U32 => Some((ScalarType::U32, BinaryOp::MulHigh, Sop2SccKind::None)),
        _ => None,
    }
}

fn lift_sop2_bfe(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    signed: bool,
    src0: SrcOperand,
    src1: SrcOperand,
) -> (ScalarType, ValueId) {
    let sc = if signed {
        ScalarType::I32
    } else {
        ScalarType::U32
    };
    let value = ctx.eval_src(block, src0, sc);
    let packed = ctx.eval_src(block, src1, ScalarType::U32);
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let offset = mask_shift_u32(ctx, block, packed, 0x1F);
    let shift16 = ctx.ssa.emit_const(ScalarType::U32, 16);
    let hi = ctx.ssa.emit(
        block,
        u32_ty,
        IrOp::Binary {
            op: BinaryOp::ShrLogical,
            lhs: packed,
            rhs: shift16,
        },
    );
    let count = mask_shift_u32(ctx, block, hi, 0x7F);
    let val = ctx.ssa.emit(
        block,
        IrType::Scalar(sc),
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        },
    );
    (sc, val)
}

fn lift_sop2_select(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    is_64: bool,
    sdst: ScalarDst,
    src0: SrcOperand,
    src1: SrcOperand,
) {
    let sc = if is_64 {
        ScalarType::U64
    } else {
        ScalarType::U32
    };
    let cond = ctx.ssa.read_reg(RegKey::Scc, block);
    let if_true = ctx.eval_src(block, src0, sc);
    let if_false = ctx.eval_src(block, src1, sc);
    let val = ctx.ssa.emit(
        block,
        IrType::Scalar(sc),
        IrOp::Select {
            cond,
            if_true,
            if_false,
        },
    );
    if is_64 {
        ctx.write_sdst_pair64(block, sdst, val);
    } else {
        ctx.write_sdst(block, sdst, val);
    }
}

pub fn lift_sop2(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    sdst: ScalarDst,
    src0: SrcOperand,
    src1: SrcOperand,
    pc: usize,
) -> Result<(), ShaderError> {
    if lift_sop2_add_sub_carry(ctx, block, op, sdst, src0, src1)
        || lift_sop2_shifts(ctx, block, op, sdst, src0, src1)
    {
        return Ok(());
    }
    if let Some((scalar, bop, scc_kind)) = classify_sop2_simple(op) {
        let lhs = ctx.eval_src(block, src0, scalar);
        let rhs = ctx.eval_src(block, src1, scalar);
        let res = ctx.ssa.emit(
            block,
            IrType::Scalar(scalar),
            IrOp::Binary { op: bop, lhs, rhs },
        );
        ctx.write_sdst(block, sdst, res);
        match scc_kind {
            Sop2SccKind::None => {}
            Sop2SccKind::SignedAddOverflow => {
                emit_scc_signed_add_overflow(ctx, block, lhs, rhs, res);
            }
            Sop2SccKind::SignedSubOverflow => {
                emit_scc_signed_sub_overflow(ctx, block, lhs, rhs, res);
            }
            Sop2SccKind::Compare(predicate) => {
                let cmp = emit_cmp(ctx, block, predicate, lhs, rhs);
                ctx.ssa.write_reg(RegKey::Scc, block, cmp);
            }
        }
        return Ok(());
    }

    if let Some(bit_op) = BitwiseOp::from_sop2(op) {
        let is_64 = (op & 1) == 1;
        let sc = if is_64 {
            ScalarType::U64
        } else {
            ScalarType::U32
        };
        let a = ctx.eval_src(block, src0, sc);
        let b = ctx.eval_src(block, src1, sc);
        let res = combine_bitwise(ctx, block, sc, a, b, bit_op);
        if is_64 {
            ctx.write_sdst_pair64(block, sdst, res);
        } else {
            ctx.write_sdst(block, sdst, res);
        }
        emit_scc_nonzero(ctx, block, res, sc);
        return Ok(());
    }

    match op {
        SOP2_OP_CSELECT_B32 | SOP2_OP_CSELECT_B64 => {
            lift_sop2_select(ctx, block, op == SOP2_OP_CSELECT_B64, sdst, src0, src1);
        }
        SOP2_OP_BFM_B32 => {
            let width = ctx.eval_src(block, src0, ScalarType::U32);
            let offset = ctx.eval_src(block, src1, ScalarType::U32);
            let val = ctx.emit_bfm_u32(block, width, offset);
            ctx.write_sdst(block, sdst, val);
        }
        SOP2_OP_BFE_U32 | SOP2_OP_BFE_I32 => {
            let (sc, val) = lift_sop2_bfe(ctx, block, op == SOP2_OP_BFE_I32, src0, src1);
            ctx.write_sdst(block, sdst, val);
            emit_scc_nonzero(ctx, block, val, sc);
        }
        SOP2_OP_BFE_U64 | SOP2_OP_BFE_I64 => {
            lift_sop2_bfe64(ctx, block, sdst, src0, src1, op == SOP2_OP_BFE_I64);
        }
        SOP2_OP_LSHL1_ADD_U32..=SOP2_OP_LSHL4_ADD_U32 => {
            let shift_amt = u64::from(op - SOP2_OP_LSHL1_ADD_U32 + 1);
            let a = ctx.eval_src(block, src0, ScalarType::U32);
            let b = ctx.eval_src(block, src1, ScalarType::U32);
            let sh = ctx.ssa.emit_const(ScalarType::U32, shift_amt);
            let u32_ty = IrType::Scalar(ScalarType::U32);
            let shifted = ctx.ssa.emit(
                block,
                u32_ty,
                IrOp::Binary {
                    op: BinaryOp::Shl,
                    lhs: a,
                    rhs: sh,
                },
            );
            let val = ctx.ssa.emit(
                block,
                u32_ty,
                IrOp::Binary {
                    op: BinaryOp::Add,
                    lhs: shifted,
                    rhs: b,
                },
            );
            ctx.write_sdst(block, sdst, val);
            emit_scc_nonzero(ctx, block, val, ScalarType::U32);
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

pub fn lift_sopc(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    src0: SrcOperand,
    src1: SrcOperand,
    pc: usize,
) -> Result<(), ShaderError> {
    if matches!(
        op,
        SOPC_OP_BITCMP0_B32 | SOPC_OP_BITCMP1_B32 | SOPC_OP_BITCMP0_B64 | SOPC_OP_BITCMP1_B64
    ) {
        let is_64 = matches!(op, SOPC_OP_BITCMP0_B64 | SOPC_OP_BITCMP1_B64);
        let want_one = matches!(op, SOPC_OP_BITCMP1_B32 | SOPC_OP_BITCMP1_B64);
        let sc = if is_64 {
            ScalarType::U64
        } else {
            ScalarType::U32
        };
        let val = ctx.eval_src(block, src0, sc);
        let idx32 = ctx.eval_src(block, src1, ScalarType::U32);
        let masked = mask_shift_u32(ctx, block, idx32, if is_64 { 0x3F } else { 0x1F });
        let shift = if is_64 {
            ctx.ssa
                .emit(block, IrType::Scalar(sc), IrOp::Convert { value: masked })
        } else {
            masked
        };
        let shifted = ctx.ssa.emit(
            block,
            IrType::Scalar(sc),
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: val,
                rhs: shift,
            },
        );
        let one = ctx.ssa.emit_const(sc, 1);
        let zero = ctx.ssa.emit_const(sc, 0);
        let bit = ctx.ssa.emit(
            block,
            IrType::Scalar(sc),
            IrOp::Binary {
                op: BinaryOp::BitAnd,
                lhs: shifted,
                rhs: one,
            },
        );
        let pred = if want_one {
            ComparePredicate::Ne
        } else {
            ComparePredicate::Eq
        };
        let cmp = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::Bool),
            IrOp::Compare {
                predicate: pred,
                lhs: bit,
                rhs: zero,
            },
        );
        ctx.ssa.write_reg(RegKey::Scc, block, cmp);
        return Ok(());
    }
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
