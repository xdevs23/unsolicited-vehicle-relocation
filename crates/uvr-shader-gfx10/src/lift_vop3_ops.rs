// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_vector::VopArgs;
use crate::lift_vector::emit_ballot_masked;
use crate::lift_vop_ext::{emit_bin, emit_cmp, emit_sel};
use crate::lift_vop3_bit_and_cvt::lift_vop3_bit_and_cvt;
use crate::opcodes::{
    VOP3_ALIGNBIT_B32, VOP3_ALIGNBYTE_B32, VOP3_ASHRREV_I64, VOP3_BCNT_U32_B32, VOP3_CUBEID_F32,
    VOP3_CUBEMA_F32, VOP3_CUBESC_F32, VOP3_CUBETC_F32, VOP3_LSHLREV_B64, VOP3_LSHRREV_B64,
    VOP3_MAD_I32_I24, VOP3_MAD_U32_U24, VOP3_MAD_U64_U32, VOP3_PACK_B32_F16,
};
use crate::operand::{ScalarDst, SrcModifiers, SrcOperand};

fn emit_convert_u64(ctx: &mut LiftContext<'_>, block: BlockId, value: ValueId) -> ValueId {
    ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U64),
        IrOp::Convert { value },
    )
}

fn emit_shift_count_u64(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    raw: ValueId,
    mask: u64,
) -> ValueId {
    let mask_const = ctx.ssa.emit_const(block, ScalarType::U32, mask);
    let masked = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        raw,
        mask_const,
    );
    emit_convert_u64(ctx, block, masked)
}

fn lift_vop3_mad24(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs, signed: bool) {
    let scalar = if signed {
        ScalarType::I32
    } else {
        ScalarType::U32
    };
    let eight = ctx.ssa.emit_const(block, scalar, 8);
    let low24 = |ctx: &mut LiftContext<'_>, src: SrcOperand| {
        let value = ctx.eval_src(block, src, scalar);
        if !signed {
            let mask24 = ctx.ssa.emit_const(block, ScalarType::U32, 0x00FF_FFFF);
            return emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, value, mask24);
        }
        let shifted = emit_bin(ctx, block, ScalarType::I32, BinaryOp::Shl, value, eight);
        emit_bin(
            ctx,
            block,
            ScalarType::I32,
            BinaryOp::ShrArith,
            shifted,
            eight,
        )
    };
    let lhs = low24(ctx, args.src0);
    let rhs = low24(ctx, args.src1.unwrap_or(SrcOperand::Null));
    let addend = ctx.eval_src(block, args.src2.unwrap_or(SrcOperand::Null), scalar);
    let out = if args.modifiers.clamp {
        let wide = if signed {
            ScalarType::I64
        } else {
            ScalarType::U64
        };
        let wide_ty = IrType::Scalar(wide);
        let lhs_w = ctx.ssa.emit(block, wide_ty, IrOp::Convert { value: lhs });
        let rhs_w = ctx.ssa.emit(block, wide_ty, IrOp::Convert { value: rhs });
        let addend_w = ctx
            .ssa
            .emit(block, wide_ty, IrOp::Convert { value: addend });
        let product_w = emit_bin(ctx, block, wide, BinaryOp::Mul, lhs_w, rhs_w);
        let sum_w = emit_bin(ctx, block, wide, BinaryOp::Add, product_w, addend_w);
        let clamped = if signed {
            let min_bits = u64::from_ne_bytes(i64::from(i32::MIN).to_ne_bytes());
            let max_bits = u64::from_ne_bytes(i64::from(i32::MAX).to_ne_bytes());
            let lo = ctx.ssa.emit_const(block, wide, min_bits);
            let hi = ctx.ssa.emit_const(block, wide, max_bits);
            let above_lo = emit_bin(ctx, block, wide, BinaryOp::Max, sum_w, lo);
            emit_bin(ctx, block, wide, BinaryOp::Min, above_lo, hi)
        } else {
            let hi = ctx.ssa.emit_const(block, wide, u64::from(u32::MAX));
            emit_bin(ctx, block, wide, BinaryOp::Min, sum_w, hi)
        };
        ctx.ssa.emit(
            block,
            IrType::Scalar(scalar),
            IrOp::Convert { value: clamped },
        )
    } else {
        let product = emit_bin(ctx, block, scalar, BinaryOp::Mul, lhs, rhs);
        emit_bin(ctx, block, scalar, BinaryOp::Add, product, addend)
    };
    ctx.write_vgpr(block, args.vdst, out);
}

fn lift_vop3_mad_u64_u32(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let raw_lhs = ctx.eval_src(block, args.src0, ScalarType::U32);
    let raw_rhs = ctx.eval_src(
        block,
        args.src1.unwrap_or(SrcOperand::Null),
        ScalarType::U32,
    );
    let lhs = emit_convert_u64(ctx, block, raw_lhs);
    let rhs = emit_convert_u64(ctx, block, raw_rhs);
    let addend = ctx.eval_src(
        block,
        args.src2.unwrap_or(SrcOperand::Null),
        ScalarType::U64,
    );
    let product = emit_bin(ctx, block, ScalarType::U64, BinaryOp::Mul, lhs, rhs);
    let sum = emit_bin(ctx, block, ScalarType::U64, BinaryOp::Add, product, addend);
    let carry = emit_cmp(ctx, block, ComparePredicate::Lt, sum, addend);
    ctx.write_vgpr(block, args.vdst, sum);
    let carry_mask = emit_ballot_masked(ctx, block, carry);
    ctx.write_sdst_lane_mask(block, args.sdst.unwrap_or(ScalarDst::VccLo), carry_mask);
}

fn lift_vop3_bcnt_u32_b32(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let value = ctx.eval_src(block, args.src0, ScalarType::U32);
    let addend = ctx.eval_src(
        block,
        args.src1.unwrap_or(SrcOperand::Null),
        ScalarType::U32,
    );
    let ones = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Unary {
            op: UnaryOp::BitCount,
            value,
        },
    );
    let sum = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, ones, addend);
    ctx.write_vgpr(block, args.vdst, sum);
}

fn lift_vop3_align(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs, byte_aligned: bool) {
    let high = ctx.eval_src(block, args.src0, ScalarType::U32);
    let low = ctx.eval_src(
        block,
        args.src1.unwrap_or(SrcOperand::Null),
        ScalarType::U32,
    );
    let raw_count = ctx.eval_src(
        block,
        args.src2.unwrap_or(SrcOperand::Null),
        ScalarType::U32,
    );
    let wide = ctx.concat_u64(block, low, high);
    let mask = if byte_aligned { 0x3 } else { 0x1F };
    let masked = emit_shift_count_u64(ctx, block, raw_count, mask);
    let count = if byte_aligned {
        let three = ctx.ssa.emit_const(block, ScalarType::U64, 3);
        emit_bin(ctx, block, ScalarType::U64, BinaryOp::Shl, masked, three)
    } else {
        masked
    };
    let shifted = emit_bin(
        ctx,
        block,
        ScalarType::U64,
        BinaryOp::ShrLogical,
        wide,
        count,
    );
    let (result, _) = ctx.split_u64(block, shifted);
    ctx.write_vgpr(block, args.vdst, result);
}

fn lift_vop3_shift64(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    scalar: ScalarType,
    shift: BinaryOp,
) {
    let raw_count = ctx.eval_src(block, args.src0, ScalarType::U32);
    let value = ctx.eval_src(block, args.src1.unwrap_or(SrcOperand::Null), scalar);
    let count = emit_shift_count_u64(ctx, block, raw_count, 0x3F);
    let typed_count = ctx.ensure_scalar(block, count, scalar);
    let shifted = emit_bin(ctx, block, scalar, shift, value, typed_count);
    ctx.write_vgpr(block, args.vdst, shifted);
}

fn lift_vop3_pack_b32_f16(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let half =
        |ctx: &mut LiftContext<'_>, src: SrcOperand, select_high: bool, mods: SrcModifiers| {
            let value = ctx.eval_src(block, src, ScalarType::U32);
            let extracted = if select_high {
                let sixteen = ctx.ssa.emit_const(block, ScalarType::U32, 16);
                emit_bin(
                    ctx,
                    block,
                    ScalarType::U32,
                    BinaryOp::ShrLogical,
                    value,
                    sixteen,
                )
            } else {
                value
            };
            let mask_bits = if mods.abs { 0x7FFF } else { 0xFFFF };
            let mask = ctx.ssa.emit_const(block, ScalarType::U32, mask_bits);
            let mut result = emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::BitAnd,
                extracted,
                mask,
            );
            if mods.neg {
                let sign = ctx.ssa.emit_const(block, ScalarType::U32, 0x8000);
                result = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitXor, result, sign);
            }
            result
        };
    let low = half(
        ctx,
        args.src0,
        args.modifiers.opsel & 0x1 != 0,
        args.modifiers.src[0],
    );
    let high = half(
        ctx,
        args.src1.unwrap_or(SrcOperand::Null),
        args.modifiers.opsel & 0x2 != 0,
        args.modifiers.src[1],
    );
    let sixteen = ctx.ssa.emit_const(block, ScalarType::U32, 16);
    let high_shifted = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, high, sixteen);
    let packed = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitOr,
        high_shifted,
        low,
    );
    ctx.write_vgpr(block, args.vdst, packed);
}

struct CubeAxes {
    x: ValueId,
    y: ValueId,
    z: ValueId,
    z_major: ValueId,
    y_major: ValueId,
}

fn eval_cube_axes(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> CubeAxes {
    let f32_ty = IrType::Scalar(ScalarType::F32);
    let axis = |ctx: &mut LiftContext<'_>, src: SrcOperand, index: usize| {
        let value = ctx.eval_src_mod(block, src, ScalarType::F32, args.modifiers.src[index]);
        let magnitude = ctx.ssa.emit(
            block,
            f32_ty,
            IrOp::Unary {
                op: UnaryOp::Abs,
                value,
            },
        );
        (value, magnitude)
    };
    let (x, abs_x) = axis(ctx, args.src0, 0);
    let (y, abs_y) = axis(ctx, args.src1.unwrap_or(SrcOperand::Null), 1);
    let (z, abs_z) = axis(ctx, args.src2.unwrap_or(SrcOperand::Null), 2);
    let z_ge_x = emit_cmp(ctx, block, ComparePredicate::Ge, abs_z, abs_x);
    let z_ge_y = emit_cmp(ctx, block, ComparePredicate::Ge, abs_z, abs_y);
    let z_major = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::Bool),
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs: z_ge_x,
            rhs: z_ge_y,
        },
    );
    let y_major = emit_cmp(ctx, block, ComparePredicate::Ge, abs_y, abs_x);
    CubeAxes {
        x,
        y,
        z,
        z_major,
        y_major,
    }
}

fn lift_vop3_cube_f32(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> bool {
    let CubeAxes {
        x,
        y,
        z,
        z_major,
        y_major,
    } = eval_cube_axes(ctx, block, args);
    let f32_ty = IrType::Scalar(ScalarType::F32);
    let neg = |ctx: &mut LiftContext<'_>, value: ValueId| {
        ctx.ssa.emit(
            block,
            f32_ty,
            IrOp::Unary {
                op: UnaryOp::Neg,
                value,
            },
        )
    };
    let pick_by_sign =
        |ctx: &mut LiftContext<'_>, value: ValueId, negative: ValueId, positive: ValueId| {
            let zero = ctx.ssa.emit_const(block, ScalarType::F32, 0);
            let is_negative = emit_cmp(ctx, block, ComparePredicate::Lt, value, zero);
            emit_sel(ctx, block, ScalarType::F32, is_negative, negative, positive)
        };
    let (z_axis, y_axis, x_axis) = match args.op {
        VOP3_CUBEID_F32 => {
            let face = |ctx: &mut LiftContext<'_>, id: f32| {
                ctx.ssa
                    .emit_const(block, ScalarType::F32, u64::from(id.to_bits()))
            };
            let z_negative = face(ctx, 5.0);
            let z_positive = face(ctx, 4.0);
            let y_negative = face(ctx, 3.0);
            let y_positive = face(ctx, 2.0);
            let x_negative = face(ctx, 1.0);
            let x_positive = face(ctx, 0.0);
            (
                pick_by_sign(ctx, z, z_negative, z_positive),
                pick_by_sign(ctx, y, y_negative, y_positive),
                pick_by_sign(ctx, x, x_negative, x_positive),
            )
        }
        VOP3_CUBESC_F32 => {
            let neg_x = neg(ctx, x);
            let neg_z = neg(ctx, z);
            (
                pick_by_sign(ctx, z, neg_x, x),
                x,
                pick_by_sign(ctx, x, z, neg_z),
            )
        }
        VOP3_CUBETC_F32 => {
            let neg_y = neg(ctx, y);
            let neg_z = neg(ctx, z);
            (neg_y, pick_by_sign(ctx, y, neg_z, z), neg_y)
        }
        VOP3_CUBEMA_F32 => {
            let two = ctx
                .ssa
                .emit_const(block, ScalarType::F32, u64::from(2.0_f32.to_bits()));
            let doubled = |ctx: &mut LiftContext<'_>, value: ValueId| {
                emit_bin(ctx, block, ScalarType::F32, BinaryOp::Mul, two, value)
            };
            (doubled(ctx, z), doubled(ctx, y), doubled(ctx, x))
        }
        _ => return false,
    };
    let other_axis = emit_sel(ctx, block, ScalarType::F32, y_major, y_axis, x_axis);
    let coord = emit_sel(ctx, block, ScalarType::F32, z_major, z_axis, other_axis);
    let out = ctx.apply_output_mods(
        block,
        coord,
        ScalarType::F32,
        args.modifiers.omod,
        args.modifiers.clamp,
    );
    ctx.write_vgpr(block, args.vdst, out);
    true
}

pub fn lift_vop3_ops(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> bool {
    match args.op {
        VOP3_MAD_U32_U24 => lift_vop3_mad24(ctx, block, args, false),
        VOP3_MAD_I32_I24 => lift_vop3_mad24(ctx, block, args, true),
        VOP3_BCNT_U32_B32 => lift_vop3_bcnt_u32_b32(ctx, block, args),
        VOP3_ALIGNBIT_B32 => lift_vop3_align(ctx, block, args, false),
        VOP3_ALIGNBYTE_B32 => lift_vop3_align(ctx, block, args, true),
        VOP3_LSHLREV_B64 => lift_vop3_shift64(ctx, block, args, ScalarType::U64, BinaryOp::Shl),
        VOP3_LSHRREV_B64 => {
            lift_vop3_shift64(ctx, block, args, ScalarType::U64, BinaryOp::ShrLogical);
        }
        VOP3_ASHRREV_I64 => {
            lift_vop3_shift64(ctx, block, args, ScalarType::I64, BinaryOp::ShrArith);
        }
        VOP3_PACK_B32_F16 => lift_vop3_pack_b32_f16(ctx, block, args),
        VOP3_CUBEID_F32 | VOP3_CUBESC_F32 | VOP3_CUBETC_F32 | VOP3_CUBEMA_F32 => {
            return lift_vop3_cube_f32(ctx, block, args);
        }
        VOP3_MAD_U64_U32 => lift_vop3_mad_u64_u32(ctx, block, args),
        _ => return lift_vop3_bit_and_cvt(ctx, block, args),
    }
    true
}
