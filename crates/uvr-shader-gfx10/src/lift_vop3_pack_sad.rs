// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, ShaderError, UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_vector::VopArgs;
use crate::lift_vop_ext::{emit_bin, emit_cmp, emit_sel, require_vop_src};
use crate::operand::SrcOperand;

fn extract_unsigned_lane(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    word: ValueId,
    width_bits: u64,
    lane: u64,
) -> ValueId {
    let offset = ctx.ssa.emit_const(ScalarType::U32, lane * width_bits);
    let count = ctx.ssa.emit_const(ScalarType::U32, width_bits);
    ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::BitFieldExtract {
            value: word,
            offset,
            count,
            signed: false,
        },
    )
}

fn abs_diff_u32(ctx: &mut LiftContext<'_>, block: BlockId, a: ValueId, b: ValueId) -> ValueId {
    let hi = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Max, a, b);
    let lo = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Min, a, b);
    emit_bin(ctx, block, ScalarType::U32, BinaryOp::Sub, hi, lo)
}

fn pack_halves_u32(ctx: &mut LiftContext<'_>, block: BlockId, lo: ValueId, hi: ValueId) -> ValueId {
    let mask = ctx.ssa.emit_const(ScalarType::U32, 0xFFFF);
    let c16 = ctx.ssa.emit_const(ScalarType::U32, 16);
    let lo_masked = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lo, mask);
    let hi_shifted = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, hi, c16);
    emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitOr,
        hi_shifted,
        lo_masked,
    )
}

pub(crate) fn lift_vop3_lerp_u8(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let src1 = require_vop_src(args.src1, args.op, pc)?;
    let src2 = require_vop_src(args.src2, args.op, pc)?;
    let a = ctx.eval_src(block, args.src0, ScalarType::U32);
    let b = ctx.eval_src(block, src1, ScalarType::U32);
    let c = ctx.eval_src(block, src2, ScalarType::U32);
    let c1 = ctx.ssa.emit_const(ScalarType::U32, 1);
    let mut acc = ctx.ssa.emit_const(ScalarType::U32, 0);
    for lane in 0..4u64 {
        let ba = extract_unsigned_lane(ctx, block, a, 8, lane);
        let bb = extract_unsigned_lane(ctx, block, b, 8, lane);
        let bc = extract_unsigned_lane(ctx, block, c, 8, lane);
        let carry = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, bc, c1);
        let sum_ab = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, ba, bb);
        let total = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, sum_ab, carry);
        let avg = emit_bin(ctx, block, ScalarType::U32, BinaryOp::ShrLogical, total, c1);
        let placed = if lane == 0 {
            avg
        } else {
            let sh = ctx.ssa.emit_const(ScalarType::U32, lane * 8);
            emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, avg, sh)
        };
        acc = if lane == 0 {
            placed
        } else {
            emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitOr, acc, placed)
        };
    }
    ctx.write_vgpr(block, args.vdst, acc);
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) enum SadMode {
    U8,
    HiU8,
    U16,
    U32,
}

pub(crate) fn lift_vop3_sad(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    mode: SadMode,
    pc: usize,
) -> Result<(), ShaderError> {
    let src1 = require_vop_src(args.src1, args.op, pc)?;
    let src2 = require_vop_src(args.src2, args.op, pc)?;
    let a = ctx.eval_src(block, args.src0, ScalarType::U32);
    let b = ctx.eval_src(block, src1, ScalarType::U32);
    let acc = ctx.eval_src(block, src2, ScalarType::U32);
    let diff = match mode {
        SadMode::U8 | SadMode::HiU8 => {
            let mut total = ctx.ssa.emit_const(ScalarType::U32, 0);
            for lane in 0..4u64 {
                let ba = extract_unsigned_lane(ctx, block, a, 8, lane);
                let bb = extract_unsigned_lane(ctx, block, b, 8, lane);
                let d = abs_diff_u32(ctx, block, ba, bb);
                total = if lane == 0 {
                    d
                } else {
                    emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, total, d)
                };
            }
            if matches!(mode, SadMode::HiU8) {
                let c16 = ctx.ssa.emit_const(ScalarType::U32, 16);
                emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, total, c16)
            } else {
                total
            }
        }
        SadMode::U16 => {
            let a0 = extract_unsigned_lane(ctx, block, a, 16, 0);
            let b0 = extract_unsigned_lane(ctx, block, b, 16, 0);
            let d0 = abs_diff_u32(ctx, block, a0, b0);
            let a1 = extract_unsigned_lane(ctx, block, a, 16, 1);
            let b1 = extract_unsigned_lane(ctx, block, b, 16, 1);
            let d1 = abs_diff_u32(ctx, block, a1, b1);
            emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, d0, d1)
        }
        SadMode::U32 => abs_diff_u32(ctx, block, a, b),
    };
    let sum = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, diff, acc);
    let out = if args.modifiers.clamp {
        let overflow = emit_cmp(ctx, block, ComparePredicate::Lt, sum, acc);
        let max_u32 = ctx.ssa.emit_const(ScalarType::U32, u64::from(u32::MAX));
        emit_sel(ctx, block, ScalarType::U32, overflow, max_u32, sum)
    } else {
        sum
    };
    ctx.write_vgpr(block, args.vdst, out);
    Ok(())
}

pub(crate) fn lift_vop3_cvt_pk_int16(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    signed: bool,
    pc: usize,
) -> Result<(), ShaderError> {
    let src1 = require_vop_src(args.src1, args.op, pc)?;
    let clamp_half = |ctx: &mut LiftContext<'_>, src: SrcOperand| {
        if signed {
            let v = ctx.eval_src(block, src, ScalarType::I32);
            let lo = ctx.ssa.emit_const(
                ScalarType::I32,
                u64::from(i32::from(i16::MIN).cast_unsigned()),
            );
            let hi = ctx.ssa.emit_const(
                ScalarType::I32,
                u64::from(i32::from(i16::MAX).cast_unsigned()),
            );
            let above_lo = emit_bin(ctx, block, ScalarType::I32, BinaryOp::Max, v, lo);
            let clamped = emit_bin(ctx, block, ScalarType::I32, BinaryOp::Min, above_lo, hi);
            ctx.ensure_scalar(block, clamped, ScalarType::U32)
        } else {
            let v = ctx.eval_src(block, src, ScalarType::U32);
            let hi = ctx.ssa.emit_const(ScalarType::U32, u64::from(u16::MAX));
            emit_bin(ctx, block, ScalarType::U32, BinaryOp::Min, v, hi)
        }
    };
    let lo = clamp_half(ctx, args.src0);
    let hi = clamp_half(ctx, src1);
    let packed = pack_halves_u32(ctx, block, lo, hi);
    ctx.write_vgpr(block, args.vdst, packed);
    Ok(())
}

fn quantize_f32_to_norm16(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    val: ValueId,
    signed: bool,
) -> ValueId {
    let f32_ty = IrType::Scalar(ScalarType::F32);
    let zero_f = ctx.ssa.emit_const(ScalarType::F32, 0);
    let is_not_nan = emit_cmp(ctx, block, ComparePredicate::OrderedEq, val, val);
    let (lo_f, scale_f, dst_sc) = if signed {
        let neg_one = ctx
            .ssa
            .emit_const(ScalarType::F32, u64::from((-1.0_f32).to_bits()));
        let scale = ctx
            .ssa
            .emit_const(ScalarType::F32, u64::from(32_767.0_f32.to_bits()));
        (neg_one, scale, ScalarType::I32)
    } else {
        let scale = ctx
            .ssa
            .emit_const(ScalarType::F32, u64::from(65_535.0_f32.to_bits()));
        (zero_f, scale, ScalarType::U32)
    };
    let one_f = ctx
        .ssa
        .emit_const(ScalarType::F32, u64::from(1.0_f32.to_bits()));
    let sanitized = emit_sel(ctx, block, ScalarType::F32, is_not_nan, val, zero_f);
    let above_lo = emit_bin(ctx, block, ScalarType::F32, BinaryOp::Max, sanitized, lo_f);
    let clamped = emit_bin(ctx, block, ScalarType::F32, BinaryOp::Min, above_lo, one_f);
    let scaled = emit_bin(ctx, block, ScalarType::F32, BinaryOp::Mul, clamped, scale_f);
    let rounded = ctx.ssa.emit(
        block,
        f32_ty,
        IrOp::Unary {
            op: UnaryOp::RoundEven,
            value: scaled,
        },
    );
    let converted = ctx.ssa.emit(
        block,
        IrType::Scalar(dst_sc),
        IrOp::Convert { value: rounded },
    );
    ctx.ensure_scalar(block, converted, ScalarType::U32)
}

pub(crate) fn lift_vop3_cvt_pknorm_f32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    signed: bool,
    pc: usize,
) -> Result<(), ShaderError> {
    let src1 = require_vop_src(args.src1, args.op, pc)?;
    let v0 = ctx.eval_src_mod(block, args.src0, ScalarType::F32, args.modifiers.src[0]);
    let v1 = ctx.eval_src_mod(block, src1, ScalarType::F32, args.modifiers.src[1]);
    let lo = quantize_f32_to_norm16(ctx, block, v0, signed);
    let hi = quantize_f32_to_norm16(ctx, block, v1, signed);
    let packed = pack_halves_u32(ctx, block, lo, hi);
    ctx.write_vgpr(block, args.vdst, packed);
    Ok(())
}
