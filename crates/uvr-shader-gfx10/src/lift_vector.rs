// SPDX-License-Identifier: MIT

use std::f32::consts::TAU;

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, ShaderError, SubgroupOp,
    UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_dpp::lower_dpp_src;
use crate::lift_sdwa::lower_sdwa_src;
use crate::lift_vop_ext::{emit_bin, emit_cmp, emit_sel, eval_vopc_class};
use crate::lift_vop3::lift_vop_special;
use crate::lift_vop3_bit_and_cvt::{eval_src_f16_opsel, eval_src_int16_in_32};
use crate::lift_vop3_ops::lift_vop3_ops;
use crate::opcodes::{
    VOP_ADD_CO_CI_U32, VOP_ADD_F16, VOP_ADD_F32, VOP_ADD_NC_U32, VOP_AND_B32, VOP_ASHRREV_I32,
    VOP_BFREV_B32, VOP_CEIL_F16, VOP_CEIL_F32, VOP_COS_F16, VOP_COS_F32, VOP_EXP_F16, VOP_EXP_F32,
    VOP_FFBH_U32, VOP_FFBL_B32, VOP_FLOOR_F16, VOP_FLOOR_F32, VOP_FRACT_F16, VOP_FRACT_F32,
    VOP_LOG_F16, VOP_LOG_F32, VOP_LSHLREV_B32, VOP_LSHRREV_B32, VOP_MAX_F16, VOP_MAX_F32,
    VOP_MAX_I32, VOP_MAX_U32, VOP_MIN_F16, VOP_MIN_F32, VOP_MIN_I32, VOP_MIN_U32, VOP_MOVRELD_B32,
    VOP_MOVRELS_B32, VOP_MOVRELSD_B32, VOP_MUL_F16, VOP_MUL_F32, VOP_MUL_I32_I24,
    VOP_MUL_LEGACY_F32, VOP_MUL_U32_U24, VOP_NOT_B32, VOP_OR_B32, VOP_RCP_F16, VOP_RCP_F32,
    VOP_RCP_IFLAG_F32, VOP_RNDNE_F16, VOP_RNDNE_F32, VOP_RSQ_F16, VOP_RSQ_F32, VOP_SIN_F16,
    VOP_SIN_F32, VOP_SQRT_F16, VOP_SQRT_F32, VOP_SUB_CO_CI_U32, VOP_SUB_F16, VOP_SUB_F32,
    VOP_SUB_NC_U32, VOP_SUBREV_CO_CI_U32, VOP_SUBREV_F16, VOP_SUBREV_F32, VOP_SUBREV_NC_U32,
    VOP_SWAP_B32, VOP_TRUNC_F16, VOP_TRUNC_F32, VOP_XOR_B32, VOP2_BASE, VOP3_ADD_CO_U32,
    VOP3_ADD_F64, VOP3_MUL_HI_I32, VOP3_MUL_HI_U32, VOP3_MUL_LO_U32, VOP3_SUB_CO_U32,
    VOP3_SUBREV_CO_U32, VopcKind, decode_vopc_op,
};
use crate::operand::{ScalarDst, SrcOperand, Vop3Modifiers};

#[derive(Clone)]
pub struct VopArgs {
    pub op: u16,
    pub vdst: u8,
    pub sdst: Option<ScalarDst>,
    pub src0: SrcOperand,
    pub src1: Option<SrcOperand>,
    pub src2: Option<SrcOperand>,
    pub literal: Option<u32>,
    pub modifiers: Vop3Modifiers,
}

pub(crate) fn emit_ballot_masked(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    cond: ValueId,
) -> ValueId {
    let gated = match ctx.active_dpp_write_mask() {
        Some(mask) => emit_bin(ctx, block, ScalarType::Bool, BinaryOp::BitAnd, cond, mask),
        None => cond,
    };
    let mask_scalar = ctx.ssa.lane_mask_scalar();
    let raw = ctx.ssa.emit(
        block,
        IrType::Scalar(mask_scalar),
        IrOp::Subgroup {
            op: SubgroupOp::Ballot,
            args: vec![gated],
        },
    );
    ctx.mask_ballot_with_exec(block, raw)
}

fn eval_vopc_operands(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    scalar: ScalarType,
) -> (ValueId, ValueId) {
    let s1 = args.src1.unwrap_or(SrcOperand::Null);
    let opsel = args.modifiers.opsel;
    match scalar {
        ScalarType::U16 | ScalarType::I16 => {
            let signed = scalar == ScalarType::I16;
            (
                eval_src_int16_in_32(ctx, block, args.src0, opsel & 0x1 != 0, signed),
                eval_src_int16_in_32(ctx, block, s1, opsel & 0x2 != 0, signed),
            )
        }
        ScalarType::F16 => (
            eval_src_f16_opsel(
                ctx,
                block,
                args.src0,
                opsel & 0x1 != 0,
                args.modifiers.src[0],
            ),
            eval_src_f16_opsel(ctx, block, s1, opsel & 0x2 != 0, args.modifiers.src[1]),
        ),
        _ => (
            ctx.eval_src_mod(block, args.src0, scalar, args.modifiers.src[0]),
            ctx.eval_src_mod(block, s1, scalar, args.modifiers.src[1]),
        ),
    }
}

fn lift_vopc(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let op_u8 = u8::try_from(args.op).unwrap_or(0);
    let Some(kind) = decode_vopc_op(op_u8) else {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    };
    let mask_scalar = ctx.ssa.lane_mask_scalar();
    let (masked, writes_exec) = match kind {
        VopcKind::Compare {
            scalar,
            predicate,
            writes_exec,
        } => {
            let (lhs, rhs) = eval_vopc_operands(ctx, block, args, scalar);
            let cmp = emit_cmp(ctx, block, predicate, lhs, rhs);
            (emit_ballot_masked(ctx, block, cmp), writes_exec)
        }
        VopcKind::FloatOrdered {
            scalar,
            unordered,
            writes_exec,
        } => {
            let (lhs, rhs) = eval_vopc_operands(ctx, block, args, scalar);
            let (predicate, combine) = if unordered {
                (ComparePredicate::UnorderedNe, BinaryOp::BitOr)
            } else {
                (ComparePredicate::OrderedEq, BinaryOp::BitAnd)
            };
            let lhs_test = emit_cmp(ctx, block, predicate, lhs, lhs);
            let rhs_test = emit_cmp(ctx, block, predicate, rhs, rhs);
            let cmp = emit_bin(ctx, block, ScalarType::Bool, combine, lhs_test, rhs_test);
            (emit_ballot_masked(ctx, block, cmp), writes_exec)
        }
        VopcKind::ConstBool { value, writes_exec } => {
            let masked = if value {
                if let Some(mask) = ctx.active_dpp_write_mask() {
                    emit_ballot_masked(ctx, block, mask)
                } else {
                    let raw = ctx.ssa.emit_const(mask_scalar, ctx.ssa.full_exec_bits());
                    ctx.mask_ballot_with_exec(block, raw)
                }
            } else {
                ctx.ssa.emit_const(mask_scalar, 0)
            };
            (masked, writes_exec)
        }
        VopcKind::Class {
            scalar,
            writes_exec,
        } => {
            let cmp = eval_vopc_class(ctx, block, args, scalar);
            (emit_ballot_masked(ctx, block, cmp), writes_exec)
        }
    };

    if writes_exec {
        ctx.write_exec_mask(block, masked);
    } else {
        ctx.write_sdst_lane_mask(block, args.sdst.unwrap_or(ScalarDst::VccLo), masked);
    }
    Ok(())
}

fn lift_vop_carry(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> bool {
    let (is_sub, reverse, has_carry_in) = match args.op {
        VOP3_ADD_CO_U32 => (false, false, false),
        VOP3_SUB_CO_U32 => (true, false, false),
        VOP3_SUBREV_CO_U32 => (true, true, false),
        VOP_ADD_CO_CI_U32 => (false, false, true),
        VOP_SUB_CO_CI_U32 => (true, false, true),
        VOP_SUBREV_CO_CI_U32 => (true, true, true),
        _ => return false,
    };
    let s1 = args.src1.unwrap_or(SrcOperand::Null);
    let a = ctx.eval_src(block, args.src0, ScalarType::U32);
    let b = ctx.eval_src(block, s1, ScalarType::U32);
    let (lhs, rhs) = if reverse { (b, a) } else { (a, b) };
    let bop = if is_sub { BinaryOp::Sub } else { BinaryOp::Add };

    let step1 = emit_bin(ctx, block, ScalarType::U32, bop, lhs, rhs);
    let c1 = if is_sub {
        emit_cmp(ctx, block, ComparePredicate::Lt, lhs, rhs)
    } else {
        emit_cmp(ctx, block, ComparePredicate::Lt, step1, lhs)
    };

    let (result, carry_out) = if has_carry_in {
        let mask_scalar = ctx.ssa.lane_mask_scalar();
        let ci_mask = match args.src2 {
            Some(src2) => ctx.eval_src(block, src2, mask_scalar),
            None => ctx.read_vcc_mask(block),
        };
        let ci_bool = ctx.emit_lane_mask_bit(block, ci_mask);
        let ci_u32 = ctx.bool_to_u32(block, ci_bool);
        let step2 = emit_bin(ctx, block, ScalarType::U32, bop, step1, ci_u32);
        let c2 = if is_sub {
            emit_cmp(ctx, block, ComparePredicate::Lt, step1, ci_u32)
        } else {
            emit_cmp(ctx, block, ComparePredicate::Lt, step2, step1)
        };
        let combined = emit_bin(ctx, block, ScalarType::Bool, BinaryOp::BitOr, c1, c2);
        (step2, combined)
    } else {
        (step1, c1)
    };

    ctx.write_vgpr(block, args.vdst, result);
    let carry_mask = emit_ballot_masked(ctx, block, carry_out);
    ctx.write_sdst_lane_mask(block, args.sdst.unwrap_or(ScalarDst::VccLo), carry_mask);
    true
}

fn lift_vop_mul24(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> bool {
    match args.op {
        VOP_MUL_U32_U24 => {
            let s1 = args.src1.unwrap_or(SrcOperand::Null);
            let a = ctx.eval_src(block, args.src0, ScalarType::U32);
            let b = ctx.eval_src(block, s1, ScalarType::U32);
            let mask24 = ctx.ssa.emit_const(ScalarType::U32, 0x00FF_FFFF);
            let ma = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, a, mask24);
            let mb = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, b, mask24);
            let res = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Mul, ma, mb);
            ctx.write_vgpr(block, args.vdst, res);
            true
        }
        VOP_MUL_I32_I24 => {
            let s1 = args.src1.unwrap_or(SrcOperand::Null);
            let a = ctx.eval_src(block, args.src0, ScalarType::I32);
            let b = ctx.eval_src(block, s1, ScalarType::I32);
            let sh8 = ctx.ssa.emit_const(ScalarType::I32, 8);
            let a_sh = emit_bin(ctx, block, ScalarType::I32, BinaryOp::Shl, a, sh8);
            let a_sext = emit_bin(ctx, block, ScalarType::I32, BinaryOp::ShrArith, a_sh, sh8);
            let b_sh = emit_bin(ctx, block, ScalarType::I32, BinaryOp::Shl, b, sh8);
            let b_sext = emit_bin(ctx, block, ScalarType::I32, BinaryOp::ShrArith, b_sh, sh8);
            let res = emit_bin(ctx, block, ScalarType::I32, BinaryOp::Mul, a_sext, b_sext);
            ctx.write_vgpr(block, args.vdst, res);
            true
        }
        _ => false,
    }
}

fn lift_vop_unary(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    scalar: ScalarType,
    uop: UnaryOp,
    scale_turns: bool,
) {
    let mut val = ctx.eval_src_mod(block, args.src0, scalar, args.modifiers.src[0]);
    if scale_turns {
        let tau_bits = match scalar {
            ScalarType::F16 => 0x4648,
            _ => u64::from(TAU.to_bits()),
        };
        let tau = ctx.ssa.emit_const(scalar, tau_bits);
        val = ctx.ssa.emit(
            block,
            IrType::Scalar(scalar),
            IrOp::Binary {
                op: BinaryOp::Mul,
                lhs: val,
                rhs: tau,
            },
        );
    }
    let res = ctx.ssa.emit(
        block,
        IrType::Scalar(scalar),
        IrOp::Unary {
            op: uop,
            value: val,
        },
    );
    let out = ctx.apply_output_mods(
        block,
        res,
        scalar,
        args.modifiers.omod,
        args.modifiers.clamp,
    );
    ctx.write_vgpr(block, args.vdst, out);
}

fn lift_vop_binary(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    scalar: ScalarType,
    bop: BinaryOp,
    reverse: bool,
) {
    let s1 = args.src1.unwrap_or(SrcOperand::Null);
    let a = ctx.eval_src_mod(block, args.src0, scalar, args.modifiers.src[0]);
    let b = ctx.eval_src_mod(block, s1, scalar, args.modifiers.src[1]);
    let (lhs, mut rhs) = if reverse { (b, a) } else { (a, b) };
    if matches!(
        bop,
        BinaryOp::Shl | BinaryOp::ShrLogical | BinaryOp::ShrArith
    ) {
        let mask = ctx.ssa.emit_const(scalar, 0x1F);
        rhs = emit_bin(ctx, block, scalar, BinaryOp::BitAnd, rhs, mask);
    }
    let mut res = emit_bin(ctx, block, scalar, bop, lhs, rhs);
    if args.modifiers.clamp {
        res = match args.op {
            VOP_ADD_NC_U32 => {
                let overflow = emit_cmp(ctx, block, ComparePredicate::Lt, res, lhs);
                let max = ctx.ssa.emit_const(ScalarType::U32, u64::from(u32::MAX));
                emit_sel(ctx, block, ScalarType::U32, overflow, max, res)
            }
            VOP_SUB_NC_U32 | VOP_SUBREV_NC_U32 => {
                let underflow = emit_cmp(ctx, block, ComparePredicate::Lt, lhs, rhs);
                let zero = ctx.ssa.emit_const(ScalarType::U32, 0);
                emit_sel(ctx, block, ScalarType::U32, underflow, zero, res)
            }
            _ => res,
        };
    }
    let out = ctx.apply_output_mods(
        block,
        res,
        scalar,
        args.modifiers.omod,
        args.modifiers.clamp,
    );
    ctx.write_vgpr(block, args.vdst, out);
}

pub(crate) const fn classify_vop_binary(op: u16) -> Option<(ScalarType, BinaryOp, bool)> {
    match op {
        VOP_ADD_F32 => Some((ScalarType::F32, BinaryOp::Add, false)),
        VOP_SUB_F32 => Some((ScalarType::F32, BinaryOp::Sub, false)),
        VOP_SUBREV_F32 => Some((ScalarType::F32, BinaryOp::Sub, true)),
        VOP_MUL_F32 => Some((ScalarType::F32, BinaryOp::Mul, false)),
        VOP_MUL_LEGACY_F32 => Some((ScalarType::F32, BinaryOp::MulLegacy, false)),
        VOP_MIN_F32 => Some((ScalarType::F32, BinaryOp::Min, false)),
        VOP_MAX_F32 => Some((ScalarType::F32, BinaryOp::Max, false)),
        VOP_ADD_F16 => Some((ScalarType::F16, BinaryOp::Add, false)),
        VOP_SUB_F16 => Some((ScalarType::F16, BinaryOp::Sub, false)),
        VOP_SUBREV_F16 => Some((ScalarType::F16, BinaryOp::Sub, true)),
        VOP_MUL_F16 => Some((ScalarType::F16, BinaryOp::Mul, false)),
        VOP_MIN_F16 => Some((ScalarType::F16, BinaryOp::Min, false)),
        VOP_MAX_F16 => Some((ScalarType::F16, BinaryOp::Max, false)),
        VOP_MIN_I32 => Some((ScalarType::I32, BinaryOp::Min, false)),
        VOP_MAX_I32 => Some((ScalarType::I32, BinaryOp::Max, false)),
        VOP_MIN_U32 => Some((ScalarType::U32, BinaryOp::Min, false)),
        VOP_MAX_U32 => Some((ScalarType::U32, BinaryOp::Max, false)),
        VOP_AND_B32 => Some((ScalarType::U32, BinaryOp::BitAnd, false)),
        VOP_OR_B32 => Some((ScalarType::U32, BinaryOp::BitOr, false)),
        VOP_XOR_B32 => Some((ScalarType::U32, BinaryOp::BitXor, false)),
        VOP_LSHLREV_B32 => Some((ScalarType::U32, BinaryOp::Shl, true)),
        VOP_LSHRREV_B32 => Some((ScalarType::U32, BinaryOp::ShrLogical, true)),
        VOP_ASHRREV_I32 => Some((ScalarType::I32, BinaryOp::ShrArith, true)),
        VOP_ADD_NC_U32 => Some((ScalarType::U32, BinaryOp::Add, false)),
        VOP_SUB_NC_U32 => Some((ScalarType::U32, BinaryOp::Sub, false)),
        VOP_SUBREV_NC_U32 => Some((ScalarType::U32, BinaryOp::Sub, true)),
        VOP3_ADD_F64 => Some((ScalarType::F64, BinaryOp::Add, false)),
        VOP3_MUL_LO_U32 => Some((ScalarType::U32, BinaryOp::Mul, false)),
        VOP3_MUL_HI_U32 => Some((ScalarType::U32, BinaryOp::MulHigh, false)),
        VOP3_MUL_HI_I32 => Some((ScalarType::I32, BinaryOp::MulHigh, false)),
        _ => None,
    }
}

pub(crate) const fn classify_vop_unary(op: u16) -> Option<(ScalarType, UnaryOp, bool)> {
    match op {
        VOP_RCP_F32 | VOP_RCP_IFLAG_F32 => Some((ScalarType::F32, UnaryOp::Rcp, false)),
        VOP_RSQ_F32 => Some((ScalarType::F32, UnaryOp::Rsq, false)),
        VOP_SQRT_F32 => Some((ScalarType::F32, UnaryOp::Sqrt, false)),
        VOP_EXP_F32 => Some((ScalarType::F32, UnaryOp::Exp2, false)),
        VOP_LOG_F32 => Some((ScalarType::F32, UnaryOp::Log2, false)),
        VOP_SIN_F32 => Some((ScalarType::F32, UnaryOp::Sin, true)),
        VOP_COS_F32 => Some((ScalarType::F32, UnaryOp::Cos, true)),
        VOP_FLOOR_F32 => Some((ScalarType::F32, UnaryOp::Floor, false)),
        VOP_CEIL_F32 => Some((ScalarType::F32, UnaryOp::Ceil, false)),
        VOP_TRUNC_F32 => Some((ScalarType::F32, UnaryOp::Trunc, false)),
        VOP_FRACT_F32 => Some((ScalarType::F32, UnaryOp::Fract, false)),
        VOP_RNDNE_F32 => Some((ScalarType::F32, UnaryOp::RoundEven, false)),
        VOP_RCP_F16 => Some((ScalarType::F16, UnaryOp::Rcp, false)),
        VOP_RSQ_F16 => Some((ScalarType::F16, UnaryOp::Rsq, false)),
        VOP_SQRT_F16 => Some((ScalarType::F16, UnaryOp::Sqrt, false)),
        VOP_EXP_F16 => Some((ScalarType::F16, UnaryOp::Exp2, false)),
        VOP_LOG_F16 => Some((ScalarType::F16, UnaryOp::Log2, false)),
        VOP_SIN_F16 => Some((ScalarType::F16, UnaryOp::Sin, true)),
        VOP_COS_F16 => Some((ScalarType::F16, UnaryOp::Cos, true)),
        VOP_FLOOR_F16 => Some((ScalarType::F16, UnaryOp::Floor, false)),
        VOP_CEIL_F16 => Some((ScalarType::F16, UnaryOp::Ceil, false)),
        VOP_TRUNC_F16 => Some((ScalarType::F16, UnaryOp::Trunc, false)),
        VOP_FRACT_F16 => Some((ScalarType::F16, UnaryOp::Fract, false)),
        VOP_RNDNE_F16 => Some((ScalarType::F16, UnaryOp::RoundEven, false)),
        VOP_NOT_B32 => Some((ScalarType::U32, UnaryOp::Not, false)),
        VOP_BFREV_B32 => Some((ScalarType::U32, UnaryOp::BitReverse, false)),
        VOP_FFBH_U32 => Some((ScalarType::U32, UnaryOp::Clz, false)),
        VOP_FFBL_B32 => Some((ScalarType::U32, UnaryOp::FindLsb, false)),
        _ => None,
    }
}

fn lift_vop_body(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    if args.op < VOP2_BASE {
        return lift_vopc(ctx, block, args, pc);
    }
    if lift_vop_carry(ctx, block, args) || lift_vop_mul24(ctx, block, args) {
        return Ok(());
    }
    if let Some((scalar, bop, reverse)) = classify_vop_binary(args.op) {
        lift_vop_binary(ctx, block, args, scalar, bop, reverse);
        return Ok(());
    }
    if let Some((scalar, uop, scale_turns)) = classify_vop_unary(args.op) {
        lift_vop_unary(ctx, block, args, scalar, uop, scale_turns);
        return Ok(());
    }
    if lift_vop3_ops(ctx, block, args, pc)? {
        return Ok(());
    }
    lift_vop_special(ctx, block, args, pc)
}

pub fn lift_vop(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    if matches!(args.src0, SrcOperand::Dpp16(_) | SrcOperand::Dpp8(_))
        && matches!(
            args.op,
            VOP_SWAP_B32 | VOP_MOVRELS_B32 | VOP_MOVRELSD_B32 | VOP_MOVRELD_B32
        )
    {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    }
    if let Some(lowered) = lower_sdwa_src(ctx, block, args, pc)? {
        let mut sdwa_args = args.clone();
        sdwa_args.modifiers.src[0] = lowered.src0_mods;
        sdwa_args.modifiers.src[1] = lowered.src1_mods;
        sdwa_args.modifiers.omod = lowered.omod;
        sdwa_args.modifiers.clamp = lowered.clamp;
        ctx.active_sdwa = Some(lowered.active);
        let res = lift_vop_body(ctx, block, &sdwa_args, pc);
        ctx.active_sdwa = None;
        return res;
    }
    if let Some(lowered) = lower_dpp_src(ctx, block, args.src0, args.op, pc)? {
        let mut dpp_args = args.clone();
        dpp_args.modifiers.src[0] = lowered.src0_mods;
        dpp_args.modifiers.src[1] = lowered.src1_mods;
        ctx.active_dpp = Some(lowered.active);
        let res = lift_vop_body(ctx, block, &dpp_args, pc);
        ctx.active_dpp = None;
        return res;
    }
    lift_vop_body(ctx, block, args, pc)
}
