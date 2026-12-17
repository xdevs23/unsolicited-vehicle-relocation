// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, IrOp, IrType, ScalarType, ShaderError, SubgroupOp, UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_vector::VopArgs;
use crate::lift_vop_ext::{lift_vop_ext, lift_vop_swap};
use crate::lift_vop3p::{lift_vop_cvt_pkrtz, lift_vop_cvt_ubyte, lift_vop_perm};
use crate::opcodes::{
    VOP_CNDMASK_B32, VOP_CVT_F16_F32, VOP_CVT_F32_F16, VOP_CVT_F32_F64, VOP_CVT_F32_I32,
    VOP_CVT_F32_U32, VOP_CVT_F32_UBYTE0, VOP_CVT_F32_UBYTE3, VOP_CVT_F64_F32, VOP_CVT_I32_F32,
    VOP_CVT_PKRTZ_F16_F32, VOP_CVT_U32_F32, VOP_FMAAK_F16, VOP_FMAAK_F32, VOP_FMAC_F16,
    VOP_FMAC_F32, VOP_FMAC_LEGACY_F32, VOP_FMAMK_F16, VOP_FMAMK_F32, VOP_MAC_F32, VOP_MADAK_F32,
    VOP_MADMK_F32, VOP_MOV_B32, VOP_NOP, VOP_READFIRSTLANE_B32, VOP_SWAP_B32, VOP_XNOR_B32,
    VOP3_ADD_LSHL_U32, VOP3_ADD3_U32, VOP3_AND_OR_B32, VOP3_BFE_I32, VOP3_BFE_U32, VOP3_BFI_B32,
    VOP3_FMA_F16, VOP3_FMA_F32, VOP3_LSHL_ADD_U32, VOP3_LSHL_OR_B32, VOP3_MAD_F32, VOP3_MAX3_F32,
    VOP3_MAX3_I32, VOP3_MAX3_U32, VOP3_MED3_F32, VOP3_MED3_I32, VOP3_MED3_U32, VOP3_MIN3_F32,
    VOP3_MIN3_I32, VOP3_MIN3_U32, VOP3_OR3_B32, VOP3_PERM_B32, VOP3_READLANE_B32,
};
use crate::operand::{OutputModifier, ScalarDst, SrcOperand};
use crate::ssa::RegKey;
use crate::wave_detect::validate_const_lane_index;

fn mask_u32_31(ctx: &mut LiftContext<'_>, block: BlockId, val: ValueId) -> ValueId {
    let m = ctx.ssa.emit_const(block, ScalarType::U32, 0x1F);
    ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs: val,
            rhs: m,
        },
    )
}

fn lift_vop_fma(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> bool {
    let sc = match args.op {
        VOP_FMAC_F16 | VOP_FMAMK_F16 | VOP_FMAAK_F16 | VOP3_FMA_F16 => ScalarType::F16,
        VOP_MAC_F32 | VOP_MADMK_F32 | VOP_MADAK_F32 | VOP_FMAC_F32 | VOP_FMAC_LEGACY_F32
        | VOP_FMAMK_F32 | VOP_FMAAK_F32 | VOP3_FMA_F32 | VOP3_MAD_F32 => ScalarType::F32,
        _ => return false,
    };
    let s1 = args.src1.unwrap_or(SrcOperand::Null);
    let (a, b, c) = match args.op {
        VOP_MAC_F32 | VOP_FMAC_F32 | VOP_FMAC_LEGACY_F32 | VOP_FMAC_F16 => {
            let a = ctx.eval_src_mod(block, args.src0, sc, args.modifiers.src[0]);
            let b = ctx.eval_src_mod(block, s1, sc, args.modifiers.src[1]);
            let c_raw = ctx.ssa.read_reg(RegKey::Vgpr(args.vdst), block);
            (a, b, ctx.ensure_scalar(block, c_raw, sc))
        }
        VOP_MADMK_F32 | VOP_FMAMK_F32 | VOP_FMAMK_F16 => {
            let a = ctx.eval_src(block, args.src0, sc);
            let b = ctx
                .ssa
                .emit_const(block, sc, u64::from(args.literal.unwrap_or(0)));
            let c = ctx.eval_src(block, s1, sc);
            (a, b, c)
        }
        VOP_MADAK_F32 | VOP_FMAAK_F32 | VOP_FMAAK_F16 => {
            let a = ctx.eval_src(block, args.src0, sc);
            let b = ctx.eval_src(block, s1, sc);
            let c = ctx
                .ssa
                .emit_const(block, sc, u64::from(args.literal.unwrap_or(0)));
            (a, b, c)
        }
        _ => {
            let s2 = args.src2.unwrap_or(SrcOperand::Null);
            let a = ctx.eval_src_mod(block, args.src0, sc, args.modifiers.src[0]);
            let b = ctx.eval_src_mod(block, s1, sc, args.modifiers.src[1]);
            let c = ctx.eval_src_mod(block, s2, sc, args.modifiers.src[2]);
            (a, b, c)
        }
    };
    let res = if args.op == VOP3_MAD_F32 {
        let prod = ctx.ssa.emit(
            block,
            IrType::Scalar(sc),
            IrOp::Binary {
                op: BinaryOp::Mul,
                lhs: a,
                rhs: b,
            },
        );
        ctx.ssa.emit(
            block,
            IrType::Scalar(sc),
            IrOp::Binary {
                op: BinaryOp::Add,
                lhs: prod,
                rhs: c,
            },
        )
    } else {
        ctx.ssa
            .emit(block, IrType::Scalar(sc), IrOp::Fma { a, b, c })
    };
    let out = ctx.apply_output_mods(block, res, sc, args.modifiers.omod, args.modifiers.clamp);
    ctx.write_vgpr(block, args.vdst, out);
    true
}

fn lift_vop_lane(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    pc: usize,
) -> Result<bool, ShaderError> {
    let dst = args.sdst.unwrap_or(ScalarDst::Sgpr(args.vdst));
    match args.op {
        VOP_READFIRSTLANE_B32 => {
            let v = ctx.eval_src(block, args.src0, ScalarType::U32);
            let op_args = match ctx.active_lane_predicate(block) {
                Some(pred) => vec![v, pred],
                None => vec![v],
            };
            let res = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::Subgroup {
                    op: SubgroupOp::BroadcastFirst,
                    args: op_args,
                },
            );
            ctx.write_sdst(block, dst, res);
            Ok(true)
        }
        VOP3_READLANE_B32 => {
            let lane_src = args.src1.unwrap_or(SrcOperand::InlineInt(0));
            validate_const_lane_index(lane_src, ctx.ssa.wave_size().lanes(), args.op, pc)?;
            let v = ctx.eval_src(block, args.src0, ScalarType::U32);
            let lane = ctx.eval_src(block, lane_src, ScalarType::U32);
            let res = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::Subgroup {
                    op: SubgroupOp::Broadcast,
                    args: vec![v, lane],
                },
            );
            ctx.write_sdst(block, dst, res);
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn lift_vop_bfe(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs, signed: bool) {
    let sc = if signed {
        ScalarType::I32
    } else {
        ScalarType::U32
    };
    let value = ctx.eval_src(block, args.src0, sc);
    let raw_offset = ctx.eval_src(
        block,
        args.src1.unwrap_or(SrcOperand::InlineInt(0)),
        ScalarType::U32,
    );
    let raw_count = ctx.eval_src(
        block,
        args.src2.unwrap_or(SrcOperand::InlineInt(0)),
        ScalarType::U32,
    );
    let offset = mask_u32_31(ctx, block, raw_offset);
    let count = mask_u32_31(ctx, block, raw_count);
    let res = ctx.ssa.emit(
        block,
        IrType::Scalar(sc),
        IrOp::BitFieldExtract {
            value,
            offset,
            count,
            signed,
        },
    );
    ctx.write_vgpr(block, args.vdst, res);
}

fn lift_vop_bitops(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> bool {
    match args.op {
        VOP3_BFE_U32 | VOP3_BFE_I32 => {
            lift_vop_bfe(ctx, block, args, args.op == VOP3_BFE_I32);
            true
        }
        VOP3_BFI_B32 => {
            let mask = ctx.eval_src(block, args.src0, ScalarType::U32);
            let a = ctx.eval_src(
                block,
                args.src1.unwrap_or(SrcOperand::Null),
                ScalarType::U32,
            );
            let b = ctx.eval_src(
                block,
                args.src2.unwrap_or(SrcOperand::Null),
                ScalarType::U32,
            );
            let ty = IrType::Scalar(ScalarType::U32);
            let hi = ctx.ssa.emit(
                block,
                ty,
                IrOp::Binary {
                    op: BinaryOp::BitAnd,
                    lhs: mask,
                    rhs: a,
                },
            );
            let inv = ctx.ssa.emit(
                block,
                ty,
                IrOp::Unary {
                    op: UnaryOp::Not,
                    value: mask,
                },
            );
            let lo = ctx.ssa.emit(
                block,
                ty,
                IrOp::Binary {
                    op: BinaryOp::BitAnd,
                    lhs: inv,
                    rhs: b,
                },
            );
            let res = ctx.ssa.emit(
                block,
                ty,
                IrOp::Binary {
                    op: BinaryOp::BitOr,
                    lhs: hi,
                    rhs: lo,
                },
            );
            ctx.write_vgpr(block, args.vdst, res);
            true
        }
        VOP_XNOR_B32 => {
            let a = ctx.eval_src(block, args.src0, ScalarType::U32);
            let b = ctx.eval_src(
                block,
                args.src1.unwrap_or(SrcOperand::Null),
                ScalarType::U32,
            );
            let ty = IrType::Scalar(ScalarType::U32);
            let x = ctx.ssa.emit(
                block,
                ty,
                IrOp::Binary {
                    op: BinaryOp::BitXor,
                    lhs: a,
                    rhs: b,
                },
            );
            let res = ctx.ssa.emit(
                block,
                ty,
                IrOp::Unary {
                    op: UnaryOp::Not,
                    value: x,
                },
            );
            ctx.write_vgpr(block, args.vdst, res);
            true
        }
        _ => false,
    }
}

fn lift_vop_ternary(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> bool {
    let (sc, op1, op2) = match args.op {
        VOP3_MIN3_F32 => (ScalarType::F32, BinaryOp::Min, BinaryOp::Min),
        VOP3_MIN3_I32 => (ScalarType::I32, BinaryOp::Min, BinaryOp::Min),
        VOP3_MIN3_U32 => (ScalarType::U32, BinaryOp::Min, BinaryOp::Min),
        VOP3_MAX3_F32 => (ScalarType::F32, BinaryOp::Max, BinaryOp::Max),
        VOP3_MAX3_I32 => (ScalarType::I32, BinaryOp::Max, BinaryOp::Max),
        VOP3_MAX3_U32 => (ScalarType::U32, BinaryOp::Max, BinaryOp::Max),
        VOP3_ADD3_U32 => (ScalarType::U32, BinaryOp::Add, BinaryOp::Add),
        VOP3_OR3_B32 => (ScalarType::U32, BinaryOp::BitOr, BinaryOp::BitOr),
        VOP3_LSHL_ADD_U32 => (ScalarType::U32, BinaryOp::Shl, BinaryOp::Add),
        VOP3_ADD_LSHL_U32 => (ScalarType::U32, BinaryOp::Add, BinaryOp::Shl),
        VOP3_LSHL_OR_B32 => (ScalarType::U32, BinaryOp::Shl, BinaryOp::BitOr),
        VOP3_AND_OR_B32 => (ScalarType::U32, BinaryOp::BitAnd, BinaryOp::BitOr),
        _ => return false,
    };
    let s1 = args.src1.unwrap_or(SrcOperand::Null);
    let s2 = args.src2.unwrap_or(SrcOperand::Null);
    let (a, mut b, mut c) = if sc == ScalarType::F32 {
        (
            ctx.eval_src_mod(block, args.src0, sc, args.modifiers.src[0]),
            ctx.eval_src_mod(block, s1, sc, args.modifiers.src[1]),
            ctx.eval_src_mod(block, s2, sc, args.modifiers.src[2]),
        )
    } else {
        (
            ctx.eval_src(block, args.src0, sc),
            ctx.eval_src(block, s1, sc),
            ctx.eval_src(block, s2, sc),
        )
    };
    if op1 == BinaryOp::Shl {
        b = mask_u32_31(ctx, block, b);
    }
    if op2 == BinaryOp::Shl {
        c = mask_u32_31(ctx, block, c);
    }
    let t = ctx.ssa.emit(
        block,
        IrType::Scalar(sc),
        IrOp::Binary {
            op: op1,
            lhs: a,
            rhs: b,
        },
    );
    let res = ctx.ssa.emit(
        block,
        IrType::Scalar(sc),
        IrOp::Binary {
            op: op2,
            lhs: t,
            rhs: c,
        },
    );
    let out = if sc == ScalarType::F32 {
        ctx.apply_output_mods(block, res, sc, args.modifiers.omod, args.modifiers.clamp)
    } else {
        res
    };
    ctx.write_vgpr(block, args.vdst, out);
    true
}

fn lift_vop_med3(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) -> bool {
    let sc = match args.op {
        VOP3_MED3_F32 => ScalarType::F32,
        VOP3_MED3_I32 => ScalarType::I32,
        VOP3_MED3_U32 => ScalarType::U32,
        _ => return false,
    };
    let s1 = args.src1.unwrap_or(SrcOperand::Null);
    let s2 = args.src2.unwrap_or(SrcOperand::Null);
    let (a, b, c) = if sc == ScalarType::F32 {
        (
            ctx.eval_src_mod(block, args.src0, sc, args.modifiers.src[0]),
            ctx.eval_src_mod(block, s1, sc, args.modifiers.src[1]),
            ctx.eval_src_mod(block, s2, sc, args.modifiers.src[2]),
        )
    } else {
        (
            ctx.eval_src(block, args.src0, sc),
            ctx.eval_src(block, s1, sc),
            ctx.eval_src(block, s2, sc),
        )
    };
    let ty = IrType::Scalar(sc);
    let min_ab = ctx.ssa.emit(
        block,
        ty,
        IrOp::Binary {
            op: BinaryOp::Min,
            lhs: a,
            rhs: b,
        },
    );
    let max_ab = ctx.ssa.emit(
        block,
        ty,
        IrOp::Binary {
            op: BinaryOp::Max,
            lhs: a,
            rhs: b,
        },
    );
    let min_max_c = ctx.ssa.emit(
        block,
        ty,
        IrOp::Binary {
            op: BinaryOp::Min,
            lhs: max_ab,
            rhs: c,
        },
    );
    let med = ctx.ssa.emit(
        block,
        ty,
        IrOp::Binary {
            op: BinaryOp::Max,
            lhs: min_ab,
            rhs: min_max_c,
        },
    );
    let out = if sc == ScalarType::F32 {
        ctx.apply_output_mods(block, med, sc, args.modifiers.omod, args.modifiers.clamp)
    } else {
        med
    };
    ctx.write_vgpr(block, args.vdst, out);
    true
}

pub fn lift_vop_special(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    if lift_vop_fma(ctx, block, args)
        || lift_vop_lane(ctx, block, args, pc)?
        || lift_vop_bitops(ctx, block, args)
        || lift_vop_ternary(ctx, block, args)
        || lift_vop_med3(ctx, block, args)
        || lift_vop_ext(ctx, block, args)
    {
        return Ok(());
    }
    match args.op {
        VOP_NOP => {}
        VOP_MOV_B32 => {
            let has_float_mods = args.modifiers.omod != OutputModifier::None
                || args.modifiers.clamp
                || args.modifiers.src[0].abs
                || args.modifiers.src[0].neg;
            let out = if has_float_mods {
                let v = ctx.eval_src_mod(block, args.src0, ScalarType::F32, args.modifiers.src[0]);
                ctx.apply_output_mods(
                    block,
                    v,
                    ScalarType::F32,
                    args.modifiers.omod,
                    args.modifiers.clamp,
                )
            } else {
                ctx.eval_src(block, args.src0, ScalarType::U32)
            };
            ctx.write_vgpr(block, args.vdst, out);
        }
        VOP_CNDMASK_B32 => {
            let s1 = args.src1.unwrap_or(SrcOperand::Null);
            let mask_scalar = ctx.ssa.lane_mask_scalar();
            let mask_val = match args.src2 {
                Some(mask_src) => ctx.eval_src(block, mask_src, mask_scalar),
                None => ctx.read_vcc_mask(block),
            };
            let cond = ctx.emit_lane_mask_bit(block, mask_val);
            let if_false = ctx.eval_src(block, args.src0, ScalarType::U32);
            let if_true = ctx.eval_src(block, s1, ScalarType::U32);
            let res = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::U32),
                IrOp::Select {
                    cond,
                    if_true,
                    if_false,
                },
            );
            ctx.write_vgpr(block, args.vdst, res);
        }
        VOP_CVT_F32_I32 | VOP_CVT_F32_U32 | VOP_CVT_U32_F32 | VOP_CVT_I32_F32 | VOP_CVT_F16_F32
        | VOP_CVT_F32_F16 | VOP_CVT_F32_F64 | VOP_CVT_F64_F32 => {
            let (src_sc, dst_sc) = match args.op {
                VOP_CVT_F32_I32 => (ScalarType::I32, ScalarType::F32),
                VOP_CVT_F32_U32 => (ScalarType::U32, ScalarType::F32),
                VOP_CVT_U32_F32 => (ScalarType::F32, ScalarType::U32),
                VOP_CVT_I32_F32 => (ScalarType::F32, ScalarType::I32),
                VOP_CVT_F16_F32 => (ScalarType::F32, ScalarType::F16),
                VOP_CVT_F32_F16 => (ScalarType::F16, ScalarType::F32),
                VOP_CVT_F32_F64 => (ScalarType::F64, ScalarType::F32),
                _ => (ScalarType::F32, ScalarType::F64),
            };
            let v = ctx.eval_src_mod(block, args.src0, src_sc, args.modifiers.src[0]);
            let res = ctx
                .ssa
                .emit(block, IrType::Scalar(dst_sc), IrOp::Convert { value: v });
            let out = ctx.apply_output_mods(
                block,
                res,
                dst_sc,
                args.modifiers.omod,
                args.modifiers.clamp,
            );
            ctx.write_vgpr(block, args.vdst, out);
        }
        VOP_CVT_F32_UBYTE0..=VOP_CVT_F32_UBYTE3 => lift_vop_cvt_ubyte(ctx, block, args),
        VOP_CVT_PKRTZ_F16_F32 => lift_vop_cvt_pkrtz(ctx, block, args),
        VOP3_PERM_B32 => lift_vop_perm(ctx, block, args, pc)?,
        VOP_SWAP_B32 => lift_vop_swap(ctx, block, args, pc)?,
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    }
    Ok(())
}
