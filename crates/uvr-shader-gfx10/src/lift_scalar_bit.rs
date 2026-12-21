// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_scalar::{emit_scc_nonzero, emit_unary, lift_sop1_find_bit64_value, sdst_to_src};
use crate::lift_vop_ext::{emit_bin, emit_cmp, emit_msbit_dist_i32, emit_sel};
use crate::operand::{ScalarDst, SrcOperand};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarWidth {
    Bits32,
    Bits64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BitCountTarget {
    Zeros,
    Ones,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BitSetAction {
    Clear,
    Set,
}

pub(crate) fn lift_sop1_bcnt(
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

pub(crate) fn lift_sop1_bitset(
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

fn spread_bits_16_to_32(ctx: &mut LiftContext<'_>, block: BlockId, raw: ValueId) -> ValueId {
    let mut x = raw;
    for (shift, mask_bits) in [
        (8u64, 0x00FF_00FFu64),
        (4, 0x0F0F_0F0F),
        (2, 0x3333_3333),
        (1, 0x5555_5555),
    ] {
        let sh = ctx.ssa.emit_const(ScalarType::U32, shift);
        let shifted = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, x, sh);
        let ored = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitOr, x, shifted);
        let mask = ctx.ssa.emit_const(ScalarType::U32, mask_bits);
        x = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, ored, mask);
    }
    let one = ctx.ssa.emit_const(ScalarType::U32, 1);
    let dup = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, x, one);
    emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitOr, x, dup)
}

pub(crate) fn lift_sop1_bitreplicate_b64_b32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    sdst: ScalarDst,
    src0: SrcOperand,
) {
    let raw = ctx.eval_src(block, src0, ScalarType::U32);
    let mask16 = ctx.ssa.emit_const(ScalarType::U32, 0xFFFF);
    let c16 = ctx.ssa.emit_const(ScalarType::U32, 16);
    let lo16 = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, raw, mask16);
    let hi16 = emit_bin(ctx, block, ScalarType::U32, BinaryOp::ShrLogical, raw, c16);
    let lo32 = spread_bits_16_to_32(ctx, block, lo16);
    let hi32 = spread_bits_16_to_32(ctx, block, hi16);
    let packed = ctx.concat_u64(block, lo32, hi32);
    ctx.write_sdst_pair64(block, sdst, packed);
}

pub(crate) fn lift_sop1_ff0_i32_b32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    sdst: ScalarDst,
    src0: SrcOperand,
) {
    let val = ctx.eval_src(block, src0, ScalarType::U32);
    let inv = emit_unary(ctx, block, ScalarType::U32, UnaryOp::Not, val);
    let res = emit_unary(ctx, block, ScalarType::U32, UnaryOp::FindLsb, inv);
    ctx.write_sdst(block, sdst, res);
}

pub(crate) fn lift_sop1_ff0_i32_b64(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    sdst: ScalarDst,
    src0: SrcOperand,
) {
    let val = ctx.eval_src(block, src0, ScalarType::U64);
    let inv = emit_unary(ctx, block, ScalarType::U64, UnaryOp::Not, val);
    lift_sop1_find_bit64_value(ctx, block, sdst, inv, UnaryOp::FindLsb, false);
}

pub(crate) fn lift_sop1_flbit_i32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    sdst: ScalarDst,
    src0: SrcOperand,
) {
    let val = ctx.eval_src(block, src0, ScalarType::I32);
    let res = emit_msbit_dist_i32(ctx, block, val);
    ctx.write_sdst(block, sdst, res);
}

pub(crate) fn lift_sop1_flbit_i32_i64(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    sdst: ScalarDst,
    src0: SrcOperand,
) {
    let val = ctx.eval_src(block, src0, ScalarType::I64);
    let c63 = ctx.ssa.emit_const(ScalarType::I64, 63);
    let sign = emit_bin(ctx, block, ScalarType::I64, BinaryOp::ShrArith, val, c63);
    let flipped = emit_bin(ctx, block, ScalarType::I64, BinaryOp::BitXor, val, sign);
    let unsigned_flipped = ctx.ensure_scalar(block, flipped, ScalarType::U64);
    lift_sop1_find_bit64_value(ctx, block, sdst, unsigned_flipped, UnaryOp::Clz, true);
}

pub(crate) fn lift_sop2_bfe64(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    sdst: ScalarDst,
    src0: SrcOperand,
    src1: SrcOperand,
    signed: bool,
) {
    let sc = if signed {
        ScalarType::I64
    } else {
        ScalarType::U64
    };
    let shift_op = if signed {
        BinaryOp::ShrArith
    } else {
        BinaryOp::ShrLogical
    };
    let val = ctx.eval_src(block, src0, sc);
    let packed = ctx.eval_src(block, src1, ScalarType::U32);
    let mask_63 = ctx.ssa.emit_const(ScalarType::U32, 0x3F);
    let mask_127 = ctx.ssa.emit_const(ScalarType::U32, 0x7F);
    let c16 = ctx.ssa.emit_const(ScalarType::U32, 16);
    let c64 = ctx.ssa.emit_const(ScalarType::U32, 64);
    let zero_u32 = ctx.ssa.emit_const(ScalarType::U32, 0);
    let zero_sc = ctx.ssa.emit_const(sc, 0);

    let offset32 = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        packed,
        mask_63,
    );
    let width_raw = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::ShrLogical,
        packed,
        c16,
    );
    let width32 = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        width_raw,
        mask_127,
    );
    let sum32 = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::Add,
        offset32,
        width32,
    );

    let is_zero = emit_cmp(ctx, block, ComparePredicate::Eq, width32, zero_u32);
    let covers_top = emit_cmp(ctx, block, ComparePredicate::Ge, sum32, c64);

    let left_raw = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Sub, c64, sum32);
    let left_masked = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        left_raw,
        mask_63,
    );
    let right_raw = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Sub, c64, width32);
    let right_masked = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        right_raw,
        mask_63,
    );

    let u64_ty = IrType::Scalar(ScalarType::U64);
    let left_u64 = ctx
        .ssa
        .emit(block, u64_ty, IrOp::Convert { value: left_masked });
    let right_u64 = ctx.ssa.emit(
        block,
        u64_ty,
        IrOp::Convert {
            value: right_masked,
        },
    );
    let off_u64 = ctx
        .ssa
        .emit(block, u64_ty, IrOp::Convert { value: offset32 });

    let left_amt = ctx.ensure_scalar(block, left_u64, sc);
    let right_amt = ctx.ensure_scalar(block, right_u64, sc);
    let off_sc = ctx.ensure_scalar(block, off_u64, sc);

    let shifted_left = emit_bin(ctx, block, sc, BinaryOp::Shl, val, left_amt);
    let narrow = emit_bin(ctx, block, sc, shift_op, shifted_left, right_amt);
    let tail = emit_bin(ctx, block, sc, shift_op, val, off_sc);
    let extracted = emit_sel(ctx, block, sc, covers_top, tail, narrow);
    let res = emit_sel(ctx, block, sc, is_zero, zero_sc, extracted);
    ctx.write_sdst_pair64(block, sdst, res);
    emit_scc_nonzero(ctx, block, res, sc);
}
