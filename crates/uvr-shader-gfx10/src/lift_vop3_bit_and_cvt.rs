// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_vector::VopArgs;
use crate::lift_vop_ext::{emit_bin, emit_cmp, emit_sel};
use crate::opcodes::{
    VOP3_BFM_B32, VOP3_CVT_PK_U8_F32, VOP3_LSHRREV_B16, VOP3_MAX3_F16, VOP3_MED3_F16,
    VOP3_MIN3_F16, VOP3_XAD_U32,
};
use crate::operand::{SrcModifiers, SrcOperand};
use crate::ssa::RegKey;

fn inline_half16_bits(src: SrcOperand, select_high: bool) -> Option<u64> {
    match src {
        SrcOperand::InlineFloat(kind) => Some(if select_high {
            0
        } else {
            u64::from(kind.f16_bits())
        }),
        SrcOperand::InlineInt(val) => {
            let bits = u32::from_ne_bytes(val.to_ne_bytes());
            Some(u64::from(if select_high {
                bits >> 16
            } else {
                bits & 0xFFFF
            }))
        }
        SrcOperand::Literal(bits) => Some(u64::from(if select_high {
            bits >> 16
        } else {
            bits & 0xFFFF
        })),
        _ => None,
    }
}

fn eval_src_u16_in_u32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    src: SrcOperand,
    select_high: bool,
) -> ValueId {
    if ctx.active_sdwa.is_none()
        && let Some(bits) = inline_half16_bits(src, select_high)
    {
        return ctx.ssa.emit_const(ScalarType::U32, bits);
    }
    let raw = ctx.eval_src(block, src, ScalarType::U32);
    if select_high {
        let c16 = ctx.ssa.emit_const(ScalarType::U32, 16);
        emit_bin(ctx, block, ScalarType::U32, BinaryOp::ShrLogical, raw, c16)
    } else {
        let mask16 = ctx.ssa.emit_const(ScalarType::U32, 0xFFFF);
        emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, raw, mask16)
    }
}

pub(crate) fn eval_src_int16_in_32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    src: SrcOperand,
    select_high: bool,
    signed: bool,
) -> ValueId {
    if !signed {
        return eval_src_u16_in_u32(ctx, block, src, select_high);
    }
    if ctx.active_sdwa.is_none()
        && let Some(bits) = inline_half16_bits(src, select_high)
    {
        let low16 = (bits & 0xFFFF).to_le_bytes();
        let sext = i32::from(i16::from_le_bytes([low16[0], low16[1]]));
        return ctx
            .ssa
            .emit_const(ScalarType::I32, u64::from(sext.cast_unsigned()));
    }
    let raw = ctx.eval_src(block, src, ScalarType::I32);
    let offset = ctx
        .ssa
        .emit_const(ScalarType::U32, if select_high { 16 } else { 0 });
    let count = ctx.ssa.emit_const(ScalarType::U32, 16);
    ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::I32),
        IrOp::BitFieldExtract {
            value: raw,
            offset,
            count,
            signed: true,
        },
    )
}

pub(crate) fn eval_src_f16_opsel(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    src: SrcOperand,
    select_high: bool,
    mods: SrcModifiers,
) -> ValueId {
    let f16_val = if ctx.active_sdwa.is_none()
        && let Some(bits) = inline_half16_bits(src, select_high)
    {
        ctx.ssa.emit_const(ScalarType::F16, bits)
    } else if select_high {
        let raw = ctx.eval_src(block, src, ScalarType::U32);
        let c16 = ctx.ssa.emit_const(ScalarType::U32, 16);
        let hi_u32 = emit_bin(ctx, block, ScalarType::U32, BinaryOp::ShrLogical, raw, c16);
        ctx.ensure_scalar(block, hi_u32, ScalarType::F16)
    } else {
        ctx.eval_src(block, src, ScalarType::F16)
    };
    ctx.apply_src_mods(block, f16_val, ScalarType::F16, mods)
}

pub(crate) fn write_vgpr_half16(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vdst: u8,
    low16_u32: ValueId,
    dst_high: bool,
) {
    let old_raw = ctx.ssa.read_reg(RegKey::Vgpr(vdst), block);
    let old = ctx.ensure_scalar(block, old_raw, ScalarType::U32);
    let (keep_mask_bits, placed) = if dst_high {
        let c16 = ctx.ssa.emit_const(ScalarType::U32, 16);
        let hi = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, low16_u32, c16);
        (0x0000_FFFFu64, hi)
    } else {
        (0xFFFF_0000u64, low16_u32)
    };
    let keep_mask = ctx.ssa.emit_const(ScalarType::U32, keep_mask_bits);
    let preserved = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        old,
        keep_mask,
    );
    let merged = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitOr,
        preserved,
        placed,
    );
    ctx.write_vgpr(block, vdst, merged);
}

fn lift_vop3_xad_u32(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let a = ctx.eval_src(block, args.src0, ScalarType::U32);
    let b = ctx.eval_src(
        block,
        args.src1.unwrap_or(SrcOperand::Null),
        ScalarType::U32,
    );
    let c = ctx.eval_src(
        block,
        args.src2.unwrap_or(SrcOperand::Null),
        ScalarType::U32,
    );
    let xored = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitXor, a, b);
    let sum = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, xored, c);
    ctx.write_vgpr(block, args.vdst, sum);
}

fn lift_vop3_cvt_pk_u8_f32(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let src0 = ctx.eval_src_mod(block, args.src0, ScalarType::F32, args.modifiers.src[0]);
    let byte_sel = ctx.eval_src(
        block,
        args.src1.unwrap_or(SrcOperand::Null),
        ScalarType::U32,
    );
    let base = ctx.eval_src(
        block,
        args.src2.unwrap_or(SrcOperand::Null),
        ScalarType::U32,
    );
    let f_zero = ctx.ssa.emit_const(ScalarType::F32, 0);
    let f_255 = ctx
        .ssa
        .emit_const(ScalarType::F32, u64::from(255.0_f32.to_bits()));
    let ge_zero = emit_cmp(ctx, block, ComparePredicate::OrderedGe, src0, f_zero);
    let capped = emit_bin(ctx, block, ScalarType::F32, BinaryOp::Min, src0, f_255);
    let clamped = emit_sel(ctx, block, ScalarType::F32, ge_zero, capped, f_zero);
    let byte_u32 = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Convert { value: clamped },
    );
    let c_ff = ctx.ssa.emit_const(ScalarType::U32, 0xFF);
    let byte = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        byte_u32,
        c_ff,
    );
    let c3 = ctx.ssa.emit_const(ScalarType::U32, 3);
    let lane = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, byte_sel, c3);
    let shift = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, lane, c3);
    let slot_mask = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, c_ff, shift);
    let clear_mask = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Unary {
            op: UnaryOp::Not,
            value: slot_mask,
        },
    );
    let cleared = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        base,
        clear_mask,
    );
    let placed = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, byte, shift);
    let packed = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitOr,
        cleared,
        placed,
    );
    ctx.write_vgpr(block, args.vdst, packed);
}

fn lift_vop3_bfm_b32(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let width = ctx.eval_src(block, args.src0, ScalarType::U32);
    let offset = ctx.eval_src(
        block,
        args.src1.unwrap_or(SrcOperand::Null),
        ScalarType::U32,
    );
    let mask = ctx.emit_bfm_u32(block, width, offset);
    ctx.write_vgpr(block, args.vdst, mask);
}

#[derive(Clone, Copy)]
enum F16Order3Op {
    Min3,
    Max3,
    Med3,
}

fn lift_vop3_order3_f16(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    kind: F16Order3Op,
) {
    let opsel = args.modifiers.opsel;
    let a = eval_src_f16_opsel(
        ctx,
        block,
        args.src0,
        opsel & 0x1 != 0,
        args.modifiers.src[0],
    );
    let b = eval_src_f16_opsel(
        ctx,
        block,
        args.src1.unwrap_or(SrcOperand::Null),
        opsel & 0x2 != 0,
        args.modifiers.src[1],
    );
    let c = eval_src_f16_opsel(
        ctx,
        block,
        args.src2.unwrap_or(SrcOperand::Null),
        opsel & 0x4 != 0,
        args.modifiers.src[2],
    );
    let res = match kind {
        F16Order3Op::Min3 => {
            let min_ab = emit_bin(ctx, block, ScalarType::F16, BinaryOp::Min, a, b);
            emit_bin(ctx, block, ScalarType::F16, BinaryOp::Min, min_ab, c)
        }
        F16Order3Op::Max3 => {
            let max_ab = emit_bin(ctx, block, ScalarType::F16, BinaryOp::Max, a, b);
            emit_bin(ctx, block, ScalarType::F16, BinaryOp::Max, max_ab, c)
        }
        F16Order3Op::Med3 => {
            let min_ab = emit_bin(ctx, block, ScalarType::F16, BinaryOp::Min, a, b);
            let max_ab = emit_bin(ctx, block, ScalarType::F16, BinaryOp::Max, a, b);
            let max_min_c = emit_bin(ctx, block, ScalarType::F16, BinaryOp::Max, min_ab, c);
            emit_bin(
                ctx,
                block,
                ScalarType::F16,
                BinaryOp::Min,
                max_min_c,
                max_ab,
            )
        }
    };
    let out = ctx.apply_output_mods(
        block,
        res,
        ScalarType::F16,
        args.modifiers.omod,
        args.modifiers.clamp,
    );
    let out_u32 = ctx.ensure_scalar(block, out, ScalarType::U32);
    write_vgpr_half16(ctx, block, args.vdst, out_u32, opsel & 0x8 != 0);
}

fn lift_vop3_lshrrev_b16(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let opsel = args.modifiers.opsel;
    let raw_shift = eval_src_u16_in_u32(ctx, block, args.src0, opsel & 0x1 != 0);
    let val = eval_src_u16_in_u32(
        ctx,
        block,
        args.src1.unwrap_or(SrcOperand::Null),
        opsel & 0x2 != 0,
    );
    let mask15 = ctx.ssa.emit_const(ScalarType::U32, 0xF);
    let shift = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        raw_shift,
        mask15,
    );
    let shifted = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::ShrLogical,
        val,
        shift,
    );
    write_vgpr_half16(ctx, block, args.vdst, shifted, opsel & 0x8 != 0);
}

pub fn lift_vop3_bit_and_cvt(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> bool {
    match args.op {
        VOP3_XAD_U32 => lift_vop3_xad_u32(ctx, block, args),
        VOP3_CVT_PK_U8_F32 => lift_vop3_cvt_pk_u8_f32(ctx, block, args),
        VOP3_BFM_B32 => lift_vop3_bfm_b32(ctx, block, args),
        VOP3_MIN3_F16 => lift_vop3_order3_f16(ctx, block, args, F16Order3Op::Min3),
        VOP3_MAX3_F16 => lift_vop3_order3_f16(ctx, block, args, F16Order3Op::Max3),
        VOP3_MED3_F16 => lift_vop3_order3_f16(ctx, block, args, F16Order3Op::Med3),
        VOP3_LSHRREV_B16 => lift_vop3_lshrrev_b16(ctx, block, args),
        _ => return false,
    }
    true
}
