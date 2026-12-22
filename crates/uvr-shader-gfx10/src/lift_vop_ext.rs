// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, BuiltInKind, ComparePredicate, IrOp, IrType, ScalarType, ShaderError,
    ShaderStage, SubgroupOp, UnaryOp, ValueId, WaveSize,
};

use crate::lift::LiftContext;
use crate::lift_vector::VopArgs;
use crate::opcodes::{
    VOP_FFBH_I32, VOP_MOVRELD_B32, VOP_MOVRELS_B32, VOP_MOVRELSD_B32, VOP3_FMA_LEGACY_F32,
    VOP3_MBCNT_HI_U32_B32, VOP3_MBCNT_LO_U32_B32, VOP3_PERMLANE16_B32, VOP3_PERMLANEX16_B32,
    VOP3_WRITELANE_B32,
};
use crate::operand::SrcOperand;
use crate::ssa::RegKey;

pub(crate) fn emit_bin(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    scalar: ScalarType,
    op: BinaryOp,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    ctx.ssa
        .emit(block, IrType::Scalar(scalar), IrOp::Binary { op, lhs, rhs })
}

pub(crate) fn emit_cmp(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    predicate: ComparePredicate,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::Bool),
        IrOp::Compare {
            predicate,
            lhs,
            rhs,
        },
    )
}

pub(crate) fn emit_sel(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    scalar: ScalarType,
    cond: ValueId,
    if_true: ValueId,
    if_false: ValueId,
) -> ValueId {
    ctx.ssa.emit(
        block,
        IrType::Scalar(scalar),
        IrOp::Select {
            cond,
            if_true,
            if_false,
        },
    )
}

pub fn eval_vopc_class(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    scalar: ScalarType,
) -> ValueId {
    let val = ctx.eval_src_mod(block, args.src0, scalar, args.modifiers.src[0]);
    let s1 = args.src1.unwrap_or(SrcOperand::Null);
    let mask = ctx.eval_src(block, s1, ScalarType::U32);
    let (int_sc, sign_shift, exp_shift, exp_max, mant_mask, qnan_bit) = match scalar {
        ScalarType::F16 => (ScalarType::U32, 15u64, 10u64, 0x1Fu64, 0x3FFu64, 0x200u64),
        ScalarType::F64 => (
            ScalarType::U64,
            63u64,
            52u64,
            0x7FFu64,
            0x000F_FFFF_FFFF_FFFFu64,
            0x0008_0000_0000_0000u64,
        ),
        _ => (
            ScalarType::U32,
            31u64,
            23u64,
            0xFFu64,
            0x7F_FFFFu64,
            0x40_0000u64,
        ),
    };
    let bits = ctx.ensure_scalar(block, val, int_sc);
    let zero_i = ctx.ssa.emit_const(int_sc, 0);
    let sh_sign = ctx.ssa.emit_const(int_sc, sign_shift);
    let sh_exp = ctx.ssa.emit_const(int_sc, exp_shift);
    let c_exp_max = ctx.ssa.emit_const(int_sc, exp_max);
    let c_mant_mask = ctx.ssa.emit_const(int_sc, mant_mask);
    let c_qnan = ctx.ssa.emit_const(int_sc, qnan_bit);

    let sign_bits = emit_bin(ctx, block, int_sc, BinaryOp::ShrLogical, bits, sh_sign);
    let sign = emit_cmp(ctx, block, ComparePredicate::Ne, sign_bits, zero_i);
    let exp_shifted = emit_bin(ctx, block, int_sc, BinaryOp::ShrLogical, bits, sh_exp);
    let exp = emit_bin(ctx, block, int_sc, BinaryOp::BitAnd, exp_shifted, c_exp_max);
    let mant = emit_bin(ctx, block, int_sc, BinaryOp::BitAnd, bits, c_mant_mask);

    let is_exp_max = emit_cmp(ctx, block, ComparePredicate::Eq, exp, c_exp_max);
    let is_exp_zero = emit_cmp(ctx, block, ComparePredicate::Eq, exp, zero_i);
    let is_mant_zero = emit_cmp(ctx, block, ComparePredicate::Eq, mant, zero_i);
    let qnan_bits = emit_bin(ctx, block, int_sc, BinaryOp::BitAnd, mant, c_qnan);
    let is_qnan = emit_cmp(ctx, block, ComparePredicate::Ne, qnan_bits, zero_i);

    let [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9] =
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(|n| ctx.ssa.emit_const(ScalarType::U32, n));

    let nan_idx = emit_sel(ctx, block, ScalarType::U32, is_qnan, c1, c0);
    let inf_idx = emit_sel(ctx, block, ScalarType::U32, sign, c2, c9);
    let max_idx = emit_sel(ctx, block, ScalarType::U32, is_mant_zero, inf_idx, nan_idx);
    let zero_idx = emit_sel(ctx, block, ScalarType::U32, sign, c5, c6);
    let denorm_idx = emit_sel(ctx, block, ScalarType::U32, sign, c4, c7);
    let sub_idx = emit_sel(
        ctx,
        block,
        ScalarType::U32,
        is_mant_zero,
        zero_idx,
        denorm_idx,
    );
    let norm_idx = emit_sel(ctx, block, ScalarType::U32, sign, c3, c8);
    let non_max = emit_sel(ctx, block, ScalarType::U32, is_exp_zero, sub_idx, norm_idx);
    let class_idx = emit_sel(ctx, block, ScalarType::U32, is_exp_max, max_idx, non_max);
    let shifted = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::ShrLogical,
        mask,
        class_idx,
    );
    let bit = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, shifted, c1);
    emit_cmp(ctx, block, ComparePredicate::Ne, bit, c0)
}

pub(crate) fn require_vop_src(
    src: Option<SrcOperand>,
    op: u16,
    pc: usize,
) -> Result<SrcOperand, ShaderError> {
    src.ok_or(ShaderError::UnsupportedInstruction {
        opcode: u32::from(op),
        offset: pc,
    })
}

pub(crate) fn emit_msbit_dist_i32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    val: ValueId,
) -> ValueId {
    let msb = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::I32),
        IrOp::Unary {
            op: UnaryOp::FindMsb,
            value: val,
        },
    );
    let neg1 = ctx.ssa.emit_const(ScalarType::I32, u64::from(u32::MAX));
    let c31 = ctx.ssa.emit_const(ScalarType::I32, 31);
    let is_none = emit_cmp(ctx, block, ComparePredicate::Eq, msb, neg1);
    let dist = emit_bin(ctx, block, ScalarType::I32, BinaryOp::Sub, c31, msb);
    emit_sel(ctx, block, ScalarType::I32, is_none, neg1, dist)
}

fn lift_vop_ffbh_i32(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let v = ctx.eval_src(block, args.src0, ScalarType::I32);
    let res = emit_msbit_dist_i32(ctx, block, v);
    ctx.write_vgpr(block, args.vdst, res);
}

fn lift_vop_movrel(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let m0 = ctx.ssa.read_reg(RegKey::M0, block);
    let src_base = match args.src0 {
        SrcOperand::Vgpr(r) => r,
        _ => 0,
    };
    if let Some(bits) = ctx.ssa.const_bits(m0) {
        let off = u8::try_from(bits & 0xFF).unwrap_or(0);
        match args.op {
            VOP_MOVRELD_B32 => {
                let val = ctx.eval_src(block, args.src0, ScalarType::U32);
                ctx.write_vgpr(block, args.vdst.wrapping_add(off), val);
            }
            VOP_MOVRELS_B32 => {
                let val = ctx
                    .ssa
                    .read_reg(RegKey::Vgpr(src_base.wrapping_add(off)), block);
                ctx.write_vgpr(block, args.vdst, val);
            }
            _ => {
                let val = ctx
                    .ssa
                    .read_reg(RegKey::Vgpr(src_base.wrapping_add(off)), block);
                ctx.write_vgpr(block, args.vdst.wrapping_add(off), val);
            }
        }
        return;
    }

    let read_dynamic = |this: &mut LiftContext<'_>, base: u8| -> ValueId {
        let limit = this.max_vgpr.max(base.saturating_add(3));
        let mut acc = this.ssa.read_reg(RegKey::Vgpr(base), block);
        for reg in base.saturating_add(1)..=limit {
            let delta = u64::from(reg - base);
            let idx_c = this.ssa.emit_const(ScalarType::U32, delta);
            let eq = emit_cmp(this, block, ComparePredicate::Eq, m0, idx_c);
            let cand = this.ssa.read_reg(RegKey::Vgpr(reg), block);
            acc = emit_sel(this, block, ScalarType::U32, eq, cand, acc);
        }
        acc
    };

    let write_dynamic = |this: &mut LiftContext<'_>, base: u8, val: ValueId| {
        let limit = this.max_vgpr.max(base.saturating_add(3));
        for reg in base..=limit {
            let delta = u64::from(reg - base);
            let idx_c = this.ssa.emit_const(ScalarType::U32, delta);
            let eq = emit_cmp(this, block, ComparePredicate::Eq, m0, idx_c);
            let old = this.ssa.read_reg(RegKey::Vgpr(reg), block);
            let merged = emit_sel(this, block, ScalarType::U32, eq, val, old);
            this.write_vgpr(block, reg, merged);
        }
    };

    match args.op {
        VOP_MOVRELD_B32 => {
            let val = ctx.eval_src(block, args.src0, ScalarType::U32);
            write_dynamic(ctx, args.vdst, val);
        }
        VOP_MOVRELS_B32 => {
            let val = read_dynamic(ctx, src_base);
            ctx.write_vgpr(block, args.vdst, val);
        }
        _ => {
            let val = read_dynamic(ctx, src_base);
            write_dynamic(ctx, args.vdst, val);
        }
    }
}

fn is_all_ones_u32(ctx: &LiftContext<'_>, val: ValueId) -> bool {
    let full = u64::from(u32::MAX);
    if ctx.ssa.const_bits(val) == Some(full) {
        return true;
    }
    let Some(&IrOp::Convert { value: inner }) = ctx.ssa.inst_op(val) else {
        return false;
    };
    if let Some(bits) = ctx.ssa.const_bits(inner) {
        return (bits & full) == full;
    }
    matches!(
        ctx.ssa.inst_op(inner),
        Some(&IrOp::Binary { op: BinaryOp::ShrLogical, lhs, rhs })
            if ctx.ssa.const_bits(rhs) == Some(32)
                && ctx.ssa.const_bits(lhs).is_some_and(|b| (b >> 32) == full)
    )
}

fn is_mbcnt_lo_full_acc(ctx: &mut LiftContext<'_>, block: BlockId, src1: ValueId) -> bool {
    if ctx.ssa.is_mbcnt_lo_full(src1) {
        return true;
    }
    if let Some(&IrOp::Select { cond, if_true, .. }) = ctx.ssa.inst_op(src1)
        && ctx.ssa.is_mbcnt_lo_full(if_true)
    {
        return ctx.active_lane_predicate(block) == Some(cond);
    }
    false
}

fn lift_vop_mbcnt(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs, is_hi: bool) {
    let src0 = ctx.eval_src(block, args.src0, ScalarType::U32);
    let src1 = ctx.eval_src(
        block,
        args.src1.unwrap_or(SrcOperand::InlineInt(0)),
        ScalarType::U32,
    );
    let full_mask = is_all_ones_u32(ctx, src0);
    let zero_acc = ctx.ssa.const_bits(src1) == Some(0);
    if full_mask {
        if !is_hi && zero_acc && ctx.ssa.wave_size() == WaveSize::Wave32 {
            let lane = ctx.emit_lane_id();
            ctx.write_vgpr(block, args.vdst, lane);
            return;
        }
        if is_hi && is_mbcnt_lo_full_acc(ctx, block, src1) {
            let lane = if ctx.container.stage == ShaderStage::Mesh {
                ctx.ssa.emit(
                    block,
                    IrType::Scalar(ScalarType::U32),
                    IrOp::LoadBuiltIn(BuiltInKind::SubgroupLocalInvocationId),
                )
            } else {
                ctx.emit_lane_id()
            };
            ctx.write_vgpr(block, args.vdst, lane);
            return;
        }
    }
    let lane = ctx.emit_lane_id();
    let [c0, c1, c31, c32] = [0, 1, 31, 32].map(|n| ctx.ssa.emit_const(ScalarType::U32, n));
    let all_ones = ctx.ssa.emit_const(ScalarType::U32, u64::from(u32::MAX));
    let upper_half = emit_cmp(ctx, block, ComparePredicate::Ge, lane, c32);
    let shift = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lane, c31);
    let one_sh = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, c1, shift);
    let part_mask = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Sub, one_sh, c1);
    let mask = if is_hi {
        emit_sel(ctx, block, ScalarType::U32, upper_half, part_mask, c0)
    } else {
        emit_sel(ctx, block, ScalarType::U32, upper_half, all_ones, part_mask)
    };
    let masked = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, src0, mask);
    let count = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Unary {
            op: UnaryOp::BitCount,
            value: masked,
        },
    );
    let res = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Add, count, src1);
    if !is_hi && full_mask && zero_acc {
        ctx.ssa.record_mbcnt_lo_full(res);
    }
    ctx.write_vgpr(block, args.vdst, res);
}

fn lift_vop_permlane(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs, cross: bool) {
    let val = ctx.eval_src(block, args.src0, ScalarType::U32);
    let sel0 = ctx.eval_src(
        block,
        args.src1.unwrap_or(SrcOperand::InlineInt(0)),
        ScalarType::U32,
    );
    let sel1 = ctx.eval_src(
        block,
        args.src2.unwrap_or(SrcOperand::InlineInt(0)),
        ScalarType::U32,
    );
    let lane = ctx.emit_lane_id();
    let [c2, c7, c8, c15, c16] = [2, 7, 8, 15, 16].map(|n| ctx.ssa.emit_const(ScalarType::U32, n));
    let row_mask = ctx.ssa.emit_const(ScalarType::U32, u64::from(!15u32));

    let row_lane = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, lane, c15);
    let lo_half = emit_cmp(ctx, block, ComparePredicate::Lt, row_lane, c8);
    let sel_word = emit_sel(ctx, block, ScalarType::U32, lo_half, sel0, sel1);
    let nibble_idx = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, row_lane, c7);
    let shift = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, nibble_idx, c2);
    let shifted = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::ShrLogical,
        sel_word,
        shift,
    );
    let picked = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, shifted, c15);
    let base_lane = if cross {
        emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitXor, lane, c16)
    } else {
        lane
    };
    let row_base = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        base_lane,
        row_mask,
    );
    let src_lane = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitOr,
        row_base,
        picked,
    );
    let res = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Subgroup {
            op: SubgroupOp::IntraHalfShuffle,
            args: vec![val, src_lane],
        },
    );
    ctx.write_vgpr(block, args.vdst, res);
}

pub fn lift_vop_swap(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let SrcOperand::Vgpr(src_v) = args.src0 else {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    };
    let old_dst = ctx.ssa.read_reg(RegKey::Vgpr(args.vdst), block);
    let old_src = ctx.ssa.read_reg(RegKey::Vgpr(src_v), block);
    ctx.write_vgpr(block, args.vdst, old_src);
    ctx.write_vgpr(block, src_v, old_dst);
    Ok(())
}

pub fn lift_vop_ext(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> bool {
    match args.op {
        VOP3_FMA_LEGACY_F32 => {
            let s1 = args.src1.unwrap_or(SrcOperand::Null);
            let s2 = args.src2.unwrap_or(SrcOperand::Null);
            let a = ctx.eval_src_mod(block, args.src0, ScalarType::F32, args.modifiers.src[0]);
            let b = ctx.eval_src_mod(block, s1, ScalarType::F32, args.modifiers.src[1]);
            let c = ctx.eval_src_mod(block, s2, ScalarType::F32, args.modifiers.src[2]);
            let prod = emit_bin(ctx, block, ScalarType::F32, BinaryOp::MulLegacy, a, b);
            let sum = emit_bin(ctx, block, ScalarType::F32, BinaryOp::Add, prod, c);
            let out = ctx.apply_output_mods(
                block,
                sum,
                ScalarType::F32,
                args.modifiers.omod,
                args.modifiers.clamp,
            );
            ctx.write_vgpr(block, args.vdst, out);
            true
        }
        VOP_FFBH_I32 => {
            lift_vop_ffbh_i32(ctx, block, args);
            true
        }
        VOP_MOVRELD_B32 | VOP_MOVRELS_B32 | VOP_MOVRELSD_B32 => {
            lift_vop_movrel(ctx, block, args);
            true
        }
        VOP3_WRITELANE_B32 => {
            let val = ctx.eval_src(block, args.src0, ScalarType::U32);
            let lane_raw = ctx.eval_src(
                block,
                args.src1.unwrap_or(SrcOperand::InlineInt(0)),
                ScalarType::U32,
            );
            let lane_mask = ctx
                .ssa
                .emit_const(ScalarType::U32, u64::from(ctx.ssa.wave_size().lanes() - 1));
            let target_lane = emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::BitAnd,
                lane_raw,
                lane_mask,
            );
            let my_lane = ctx.emit_lane_id();
            let is_target = emit_cmp(ctx, block, ComparePredicate::Eq, my_lane, target_lane);
            let old = ctx.ssa.read_reg(RegKey::Vgpr(args.vdst), block);
            let next = emit_sel(ctx, block, ScalarType::U32, is_target, val, old);
            ctx.ssa.write_reg(RegKey::Vgpr(args.vdst), block, next);
            true
        }
        VOP3_MBCNT_LO_U32_B32 => {
            lift_vop_mbcnt(ctx, block, args, false);
            true
        }
        VOP3_MBCNT_HI_U32_B32 => {
            lift_vop_mbcnt(ctx, block, args, true);
            true
        }
        VOP3_PERMLANE16_B32 => {
            lift_vop_permlane(ctx, block, args, false);
            true
        }
        VOP3_PERMLANEX16_B32 => {
            lift_vop_permlane(ctx, block, args, true);
            true
        }
        _ => false,
    }
}
