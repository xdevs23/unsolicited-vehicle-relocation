// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, BlockId, IrOp, IrType, ScalarType, ShaderError, ValueId};

use crate::lift::LiftContext;
use crate::lift_vector::{VopArgs, classify_vop_binary, classify_vop_unary};
use crate::lift_vop_ext::emit_bin;
use crate::opcodes::{
    VOP_CVT_F32_F16, VOP_CVT_F32_F64, VOP_CVT_F64_F32, VOP_FMAC_F16, VOP_MOVRELD_B32,
    VOP_MOVRELS_B32, VOP_MOVRELSD_B32, VOP_NOP, VOP_READFIRSTLANE_B32, VOP_SWAP_B32, VOP2_BASE,
    VopcKind, decode_vopc_op,
};
use crate::operand::{
    OutputModifier, SdwaDstCtrl, SdwaDstUnused, SdwaSel, SrcModifiers, SrcOperand,
};
use crate::ssa::RegKey;

#[derive(Debug, Clone, Copy)]
pub struct ActiveSdwa {
    pub src0_raw_u32: ValueId,
    pub src1: Option<(SrcOperand, ValueId)>,
    pub dst: Option<SdwaDstCtrl>,
}

pub struct LoweredSdwa {
    pub active: ActiveSdwa,
    pub src0_mods: SrcModifiers,
    pub src1_mods: SrcModifiers,
    pub omod: OutputModifier,
    pub clamp: bool,
}

const fn sdwa_op_unsupported(op: u16) -> bool {
    if op < VOP2_BASE {
        return matches!(
            op.to_le_bytes()[0],
            0x20..=0x3F | 0xA0..=0xA8 | 0xB0..=0xB8 | 0xE0..=0xE7 | 0xF0..=0xF7
        );
    }
    matches!(
        op,
        VOP_NOP
            | VOP_READFIRSTLANE_B32
            | VOP_CVT_F32_F64
            | VOP_CVT_F64_F32
            | VOP_SWAP_B32
            | VOP_MOVRELS_B32
            | VOP_MOVRELSD_B32
            | VOP_MOVRELD_B32
    )
}

fn vop_src_is_half16(op: u16, is_src1: bool) -> bool {
    if op < VOP2_BASE {
        return match decode_vopc_op(op.to_le_bytes()[0]) {
            Some(
                VopcKind::Compare {
                    scalar: ScalarType::F16 | ScalarType::I16 | ScalarType::U16,
                    ..
                }
                | VopcKind::FloatOrdered {
                    scalar: ScalarType::F16,
                    ..
                },
            ) => true,
            Some(VopcKind::Class {
                scalar: ScalarType::F16,
                ..
            }) => !is_src1,
            _ => false,
        };
    }
    classify_vop_binary(op).is_some_and(|(sc, _, _)| sc == ScalarType::F16)
        || classify_vop_unary(op).is_some_and(|(sc, _, _)| sc == ScalarType::F16)
        || matches!(op, VOP_FMAC_F16 | VOP_CVT_F32_F16)
}

fn eval_sdwa_raw_u32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    src: SrcOperand,
    is_half16: bool,
) -> ValueId {
    if is_half16 && let SrcOperand::InlineFloat(kind) = src {
        return ctx
            .ssa
            .emit_const(ScalarType::U32, u64::from(kind.f16_bits()));
    }
    ctx.eval_src(block, src, ScalarType::U32)
}

fn extract_sdwa_u32(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    raw: ValueId,
    sel: SdwaSel,
    sext: bool,
) -> ValueId {
    let Some((offset, width, mask)) = sel.bit_range() else {
        return raw;
    };
    if sext {
        let raw_i32 = ctx.ensure_scalar(block, raw, ScalarType::I32);
        let off_c = ctx.ssa.emit_const(ScalarType::U32, u64::from(offset));
        let width_c = ctx.ssa.emit_const(ScalarType::U32, u64::from(width));
        let extracted = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::I32),
            IrOp::BitFieldExtract {
                value: raw_i32,
                offset: off_c,
                count: width_c,
                signed: true,
            },
        );
        return ctx.ensure_scalar(block, extracted, ScalarType::U32);
    }
    let shifted = if offset > 0 {
        let off_c = ctx.ssa.emit_const(ScalarType::U32, u64::from(offset));
        emit_bin(
            ctx,
            block,
            ScalarType::U32,
            BinaryOp::ShrLogical,
            raw,
            off_c,
        )
    } else {
        raw
    };
    let mask_c = ctx.ssa.emit_const(ScalarType::U32, u64::from(mask));
    emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        shifted,
        mask_c,
    )
}

fn place_low_bits(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    u32_val: ValueId,
    low_mask: u32,
    shift: u32,
) -> ValueId {
    let mask_c = ctx.ssa.emit_const(ScalarType::U32, u64::from(low_mask));
    let masked = emit_bin(
        ctx,
        block,
        ScalarType::U32,
        BinaryOp::BitAnd,
        u32_val,
        mask_c,
    );
    if shift > 0 {
        let sh_c = ctx.ssa.emit_const(ScalarType::U32, u64::from(shift));
        emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, masked, sh_c)
    } else {
        masked
    }
}

pub fn apply_sdwa_dst(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    vdst: u8,
    u32_val: ValueId,
    dst: SdwaDstCtrl,
) -> ValueId {
    let Some((shift, width, low_mask)) = dst.dst_sel.bit_range() else {
        return u32_val;
    };
    match dst.dst_unused {
        SdwaDstUnused::Sext => {
            let val_i32 = ctx.ensure_scalar(block, u32_val, ScalarType::I32);
            let zero = ctx.ssa.emit_const(ScalarType::U32, 0);
            let width_c = ctx.ssa.emit_const(ScalarType::U32, u64::from(width));
            let signed_ext = ctx.ssa.emit(
                block,
                IrType::Scalar(ScalarType::I32),
                IrOp::BitFieldExtract {
                    value: val_i32,
                    offset: zero,
                    count: width_c,
                    signed: true,
                },
            );
            let extended = ctx.ensure_scalar(block, signed_ext, ScalarType::U32);
            if shift > 0 {
                let sh_c = ctx.ssa.emit_const(ScalarType::U32, u64::from(shift));
                emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, extended, sh_c)
            } else {
                extended
            }
        }
        SdwaDstUnused::Preserve => {
            let old_raw = ctx.ssa.read_reg(RegKey::Vgpr(vdst), block);
            let old_u32 = ctx.ensure_scalar(block, old_raw, ScalarType::U32);
            let keep_mask = ctx
                .ssa
                .emit_const(ScalarType::U32, u64::from(!(low_mask << shift)));
            let preserved = emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::BitAnd,
                old_u32,
                keep_mask,
            );
            let placed = place_low_bits(ctx, block, u32_val, low_mask, shift);
            emit_bin(
                ctx,
                block,
                ScalarType::U32,
                BinaryOp::BitOr,
                preserved,
                placed,
            )
        }
        SdwaDstUnused::Pad => place_low_bits(ctx, block, u32_val, low_mask, shift),
    }
}

pub fn lower_sdwa_src(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    pc: usize,
) -> Result<Option<LoweredSdwa>, ShaderError> {
    let SrcOperand::Sdwa(ctrl) = args.src0 else {
        return Ok(None);
    };
    let unsupported = || ShaderError::UnsupportedInstruction {
        opcode: u32::from(args.op),
        offset: pc,
    };
    if sdwa_op_unsupported(args.op) {
        return Err(unsupported());
    }
    let is_vopc = args.op < VOP2_BASE;
    let src0_sel = ctrl.src0_ctrl.sel.ok_or_else(unsupported)?;
    let src1_sel = match args.src1 {
        Some(_) => Some(ctrl.src1_ctrl.sel.ok_or_else(unsupported)?),
        None => None,
    };
    let (dst, omod, clamp) = if is_vopc {
        (None, OutputModifier::None, false)
    } else {
        let dst_ctrl = ctrl.dst_ctrl.ok_or_else(unsupported)?;
        (Some(dst_ctrl), ctrl.omod, ctrl.clamp)
    };

    let raw0 = eval_sdwa_raw_u32(
        ctx,
        block,
        ctrl.src0.to_src_operand(),
        vop_src_is_half16(args.op, false),
    );
    let src0_raw_u32 = extract_sdwa_u32(ctx, block, raw0, src0_sel, ctrl.src0_ctrl.sext);
    let src1 = args.src1.zip(src1_sel).map(|(s1, sel)| {
        let raw1 = eval_sdwa_raw_u32(ctx, block, s1, vop_src_is_half16(args.op, true));
        (
            s1,
            extract_sdwa_u32(ctx, block, raw1, sel, ctrl.src1_ctrl.sext),
        )
    });

    Ok(Some(LoweredSdwa {
        active: ActiveSdwa {
            src0_raw_u32,
            src1,
            dst,
        },
        src0_mods: ctrl.src0_ctrl.mods,
        src1_mods: ctrl.src1_ctrl.mods,
        omod,
        clamp,
    }))
}
