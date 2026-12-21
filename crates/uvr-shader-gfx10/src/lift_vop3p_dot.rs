// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, BlockId, IrOp, IrType, ScalarType, UnaryOp, ValueId};

use crate::lift::LiftContext;
use crate::lift_vop_ext::emit_bin;
use crate::lift_vop3_bit_and_cvt::{inline_half16_bits, unpack_f16x2_as_f32};
use crate::lift_vop3p::Vop3pArgs;
use crate::operand::{SrcModifiers, SrcOperand};

fn unpack_16_halves(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    raw: ValueId,
    signed: bool,
) -> (ValueId, ValueId) {
    if signed {
        let val = ctx.ensure_scalar(block, raw, ScalarType::I32);
        let c16 = ctx.ssa.emit_const(ScalarType::I32, 16);
        let lo_sh = emit_bin(ctx, block, ScalarType::I32, BinaryOp::Shl, val, c16);
        let lo = emit_bin(ctx, block, ScalarType::I32, BinaryOp::ShrArith, lo_sh, c16);
        let hi = emit_bin(ctx, block, ScalarType::I32, BinaryOp::ShrArith, val, c16);
        (lo, hi)
    } else {
        let mask = ctx.ssa.emit_const(ScalarType::U32, 0xFFFF);
        let c16 = ctx.ssa.emit_const(ScalarType::U32, 16);
        let lo = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, raw, mask);
        let hi = emit_bin(ctx, block, ScalarType::U32, BinaryOp::ShrLogical, raw, c16);
        (lo, hi)
    }
}

fn emit_clamped_int32_total(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    scalar: ScalarType,
    terms: &[ValueId],
) -> ValueId {
    let signed = scalar == ScalarType::I32;
    let wide = if signed {
        ScalarType::I64
    } else {
        ScalarType::U64
    };
    let wide_ty = IrType::Scalar(wide);
    let mut iter = terms.iter().copied();
    let Some(first) = iter.next() else {
        return ctx.ssa.emit_const(scalar, 0);
    };
    let mut total = ctx.ssa.emit(block, wide_ty, IrOp::Convert { value: first });
    for term in iter {
        let widened = ctx.ssa.emit(block, wide_ty, IrOp::Convert { value: term });
        total = emit_bin(ctx, block, wide, BinaryOp::Add, total, widened);
    }
    let clamped = if signed {
        let lo = ctx
            .ssa
            .emit_const(wide, i64::from(i32::MIN).cast_unsigned());
        let hi = ctx
            .ssa
            .emit_const(wide, i64::from(i32::MAX).cast_unsigned());
        let above_lo = emit_bin(ctx, block, wide, BinaryOp::Max, total, lo);
        emit_bin(ctx, block, wide, BinaryOp::Min, above_lo, hi)
    } else {
        let hi = ctx.ssa.emit_const(wide, u64::from(u32::MAX));
        emit_bin(ctx, block, wide, BinaryOp::Min, total, hi)
    };
    ctx.ssa.emit(
        block,
        IrType::Scalar(scalar),
        IrOp::Convert { value: clamped },
    )
}

pub(crate) fn lift_dot2_int(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &Vop3pArgs,
    src2: SrcOperand,
    signed: bool,
) {
    let sc = if signed {
        ScalarType::I32
    } else {
        ScalarType::U32
    };
    let raw0 = ctx.eval_src(block, args.src0, ScalarType::U32);
    let raw1 = ctx.eval_src(block, args.src1, ScalarType::U32);
    let acc = ctx.eval_src(block, src2, sc);
    let (a_lo, a_hi) = unpack_16_halves(ctx, block, raw0, signed);
    let (b_lo, b_hi) = unpack_16_halves(ctx, block, raw1, signed);
    let a0 = if (args.opsel & 1) != 0 { a_hi } else { a_lo };
    let a1 = if (args.opsel_hi & 1) != 0 { a_hi } else { a_lo };
    let b0 = if (args.opsel & 2) != 0 { b_hi } else { b_lo };
    let b1 = if (args.opsel_hi & 2) != 0 { b_hi } else { b_lo };
    let p0 = emit_bin(ctx, block, sc, BinaryOp::Mul, a0, b0);
    let p1 = emit_bin(ctx, block, sc, BinaryOp::Mul, a1, b1);
    let out = if args.clamp {
        emit_clamped_int32_total(ctx, block, sc, &[p0, p1, acc])
    } else {
        let sum01 = emit_bin(ctx, block, sc, BinaryOp::Add, p0, p1);
        emit_bin(ctx, block, sc, BinaryOp::Add, sum01, acc)
    };
    ctx.write_vgpr(block, args.vdst, out);
}

fn eval_dot2_f16_pair(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    src: SrcOperand,
) -> (ValueId, ValueId) {
    if let (Some(lo_bits), Some(hi_bits)) = (
        inline_half16_bits(src, false),
        inline_half16_bits(src, true),
    ) {
        let to_f32 = |ctx: &mut LiftContext<'_>, bits: u64| {
            let half = ctx.ssa.emit_const(ScalarType::F16, bits);
            ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::F32),
                IrOp::Convert { value: half },
            )
        };
        return (to_f32(ctx, lo_bits), to_f32(ctx, hi_bits));
    }
    let raw = ctx.eval_src(block, src, ScalarType::U32);
    unpack_f16x2_as_f32(ctx, block, raw)
}

fn apply_optional_neg_f32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    val: ValueId,
    neg: bool,
) -> ValueId {
    if !neg {
        return val;
    }
    ctx.apply_src_mods(
        block,
        val,
        ScalarType::F32,
        SrcModifiers {
            abs: false,
            neg: true,
        },
    )
}

pub(crate) fn lift_dot2_f32_f16(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &Vop3pArgs,
    src2: SrcOperand,
) {
    let (a_lo, a_hi) = eval_dot2_f16_pair(ctx, block, args.src0);
    let (b_lo, b_hi) = eval_dot2_f16_pair(ctx, block, args.src1);
    let acc_raw = ctx.eval_src(block, src2, ScalarType::F32);
    let a0 = apply_optional_neg_f32(
        ctx,
        block,
        if (args.opsel & 1) != 0 { a_hi } else { a_lo },
        (args.neg & 1) != 0,
    );
    let a1 = apply_optional_neg_f32(
        ctx,
        block,
        if (args.opsel_hi & 1) != 0 { a_hi } else { a_lo },
        (args.neg_hi & 1) != 0,
    );
    let b0 = apply_optional_neg_f32(
        ctx,
        block,
        if (args.opsel & 2) != 0 { b_hi } else { b_lo },
        (args.neg & 2) != 0,
    );
    let b1 = apply_optional_neg_f32(
        ctx,
        block,
        if (args.opsel_hi & 2) != 0 { b_hi } else { b_lo },
        (args.neg_hi & 2) != 0,
    );
    let c = ctx.apply_src_mods(
        block,
        acc_raw,
        ScalarType::F32,
        SrcModifiers {
            abs: (args.neg_hi & 4) != 0,
            neg: (args.neg & 4) != 0,
        },
    );
    let f32_ty = IrType::Scalar(ScalarType::F32);
    let partial = ctx.ssa.emit(block, f32_ty, IrOp::Fma { a: a1, b: b1, c });
    let mut res = ctx.ssa.emit(
        block,
        f32_ty,
        IrOp::Fma {
            a: a0,
            b: b0,
            c: partial,
        },
    );
    if args.clamp {
        res = ctx.ssa.emit(
            block,
            f32_ty,
            IrOp::Unary {
                op: UnaryOp::Saturate,
                value: res,
            },
        );
    }
    ctx.write_vgpr(block, args.vdst, res);
}

pub(crate) fn lift_dot4_int8(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &Vop3pArgs,
    src2: SrcOperand,
    signed: bool,
) {
    let sc = if signed {
        ScalarType::I32
    } else {
        ScalarType::U32
    };
    let sc_ty = IrType::Scalar(sc);
    let raw0 = ctx.eval_src(block, args.src0, sc);
    let raw1 = ctx.eval_src(block, args.src1, sc);
    let acc = ctx.eval_src(block, src2, sc);
    let count = ctx.ssa.emit_const(ScalarType::U32, 8);
    let mut products = Vec::with_capacity(4);
    for lane in 0..4u64 {
        let offset = ctx.ssa.emit_const(ScalarType::U32, lane * 8);
        let a = ctx.ssa.emit(
            block,
            sc_ty,
            IrOp::BitFieldExtract {
                value: raw0,
                offset,
                count,
                signed,
            },
        );
        let b = ctx.ssa.emit(
            block,
            sc_ty,
            IrOp::BitFieldExtract {
                value: raw1,
                offset,
                count,
                signed,
            },
        );
        products.push(emit_bin(ctx, block, sc, BinaryOp::Mul, a, b));
    }
    let out = if args.clamp {
        products.push(acc);
        emit_clamped_int32_total(ctx, block, sc, &products)
    } else {
        let s01 = emit_bin(ctx, block, sc, BinaryOp::Add, products[0], products[1]);
        let s23 = emit_bin(ctx, block, sc, BinaryOp::Add, products[2], products[3]);
        let sum = emit_bin(ctx, block, sc, BinaryOp::Add, s01, s23);
        emit_bin(ctx, block, sc, BinaryOp::Add, sum, acc)
    };
    ctx.write_vgpr(block, args.vdst, out);
}
