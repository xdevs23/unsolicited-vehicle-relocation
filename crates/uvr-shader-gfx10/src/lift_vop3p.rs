// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BinaryOp, BlockId, ComparePredicate, IrOp, IrType, ScalarType, ShaderError, UnaryOp, ValueId,
};

use crate::lift::LiftContext;
use crate::lift_vector::VopArgs;
use crate::lift_vop_ext::{emit_bin, emit_cmp, emit_sel};
use crate::opcodes::{
    VOP_CVT_F32_UBYTE0, VOP3P_DOT2_I32_I16, VOP3P_DOT2_U32_U16, VOP3P_FMA_MIX_F32,
    VOP3P_FMA_MIXHI_F16, VOP3P_FMA_MIXLO_F16, VOP3P_PK_ADD_F16, VOP3P_PK_ADD_I16, VOP3P_PK_ADD_U16,
    VOP3P_PK_FMA_F16, VOP3P_PK_MAX_F16, VOP3P_PK_MAX_I16, VOP3P_PK_MAX_U16, VOP3P_PK_MIN_F16,
    VOP3P_PK_MIN_I16, VOP3P_PK_MIN_U16, VOP3P_PK_MUL_F16, VOP3P_PK_SUB_I16, VOP3P_PK_SUB_U16,
};
use crate::operand::{SrcModifiers, SrcOperand};
use crate::ssa::RegKey;

pub struct Vop3pArgs {
    pub op: u8,
    pub vdst: u8,
    pub src0: SrcOperand,
    pub src1: SrcOperand,
    pub src2: Option<SrcOperand>,
    pub clamp: bool,
    pub opsel: u8,
    pub opsel_hi: u8,
    pub neg: u8,
    pub neg_hi: u8,
}

fn eval_fma_mix_src(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    src: SrcOperand,
    idx: u8,
    args: &Vop3pArgs,
) -> ValueId {
    let is_f16 = ((args.opsel_hi >> idx) & 1) != 0;
    let hi_half = ((args.opsel >> idx) & 1) != 0;
    let mods = SrcModifiers {
        abs: ((args.neg_hi >> idx) & 1) != 0,
        neg: ((args.neg >> idx) & 1) != 0,
    };
    let val = if is_f16 {
        let raw = ctx.eval_src(block, src, ScalarType::U32);
        let pair = ctx.emit_bitcast(
            block,
            IrType::Vector {
                lanes: 2,
                scalar: ScalarType::F16,
            },
            raw,
        );
        let half = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::F16),
            IrOp::Extract {
                vector: pair,
                index: u32::from(hi_half),
            },
        );
        ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::F32),
            IrOp::Convert { value: half },
        )
    } else {
        ctx.eval_src(block, src, ScalarType::F32)
    };
    ctx.apply_src_mods(block, val, ScalarType::F32, mods)
}

fn require_vop3p_src2(args: &Vop3pArgs, pc: usize) -> Result<SrcOperand, ShaderError> {
    let Some(src2) = args.src2 else {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    };
    Ok(src2)
}

fn lift_fma_mix(ctx: &mut LiftContext<'_>, block: BlockId, args: &Vop3pArgs, src2: SrcOperand) {
    let a = eval_fma_mix_src(ctx, block, args.src0, 0, args);
    let b = eval_fma_mix_src(ctx, block, args.src1, 1, args);
    let c = eval_fma_mix_src(ctx, block, src2, 2, args);
    let mut res = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::F32),
        IrOp::Fma { a, b, c },
    );
    if args.clamp {
        res = ctx.ssa.emit(
            block,
            IrType::Scalar(ScalarType::F32),
            IrOp::Unary {
                op: UnaryOp::Saturate,
                value: res,
            },
        );
    }
    if args.op == VOP3P_FMA_MIX_F32 {
        ctx.write_vgpr(block, args.vdst, res);
        return;
    }
    let f16_val = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::F16),
        IrOp::Convert { value: res },
    );
    let old = ctx.ssa.read_reg(RegKey::Vgpr(args.vdst), block);
    let vec2_f16 = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::F16,
    };
    let old_vec = ctx.emit_bitcast(block, vec2_f16, old);
    let lane = u32::from(args.op == VOP3P_FMA_MIXHI_F16);
    let updated = ctx.ssa.emit(
        block,
        vec2_f16,
        IrOp::Insert {
            vector: old_vec,
            element: f16_val,
            index: lane,
        },
    );
    let packed = ctx.emit_bitcast(block, IrType::Scalar(ScalarType::U32), updated);
    ctx.write_vgpr(block, args.vdst, packed);
}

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

fn lift_dot2_int(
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
        let wide = if signed {
            ScalarType::I64
        } else {
            ScalarType::U64
        };
        let wide_ty = IrType::Scalar(wide);
        let p0_w = ctx.ssa.emit(block, wide_ty, IrOp::Convert { value: p0 });
        let p1_w = ctx.ssa.emit(block, wide_ty, IrOp::Convert { value: p1 });
        let acc_w = ctx.ssa.emit(block, wide_ty, IrOp::Convert { value: acc });
        let sum01 = emit_bin(ctx, block, wide, BinaryOp::Add, p0_w, p1_w);
        let total = emit_bin(ctx, block, wide, BinaryOp::Add, sum01, acc_w);
        let clamped = if signed {
            let min_bits = u64::from_ne_bytes(i64::from(i32::MIN).to_ne_bytes());
            let max_bits = u64::from_ne_bytes(i64::from(i32::MAX).to_ne_bytes());
            let lo = ctx.ssa.emit_const(wide, min_bits);
            let hi = ctx.ssa.emit_const(wide, max_bits);
            let above_lo = emit_bin(ctx, block, wide, BinaryOp::Max, total, lo);
            emit_bin(ctx, block, wide, BinaryOp::Min, above_lo, hi)
        } else {
            let hi = ctx.ssa.emit_const(wide, u64::from(u32::MAX));
            emit_bin(ctx, block, wide, BinaryOp::Min, total, hi)
        };
        ctx.ssa
            .emit(block, IrType::Scalar(sc), IrOp::Convert { value: clamped })
    } else {
        let sum01 = emit_bin(ctx, block, sc, BinaryOp::Add, p0, p1);
        emit_bin(ctx, block, sc, BinaryOp::Add, sum01, acc)
    };
    ctx.write_vgpr(block, args.vdst, out);
}

pub fn lift_vop3p(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &Vop3pArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    if matches!(
        args.op,
        VOP3P_FMA_MIX_F32 | VOP3P_FMA_MIXLO_F16 | VOP3P_FMA_MIXHI_F16
    ) {
        let src2 = require_vop3p_src2(args, pc)?;
        lift_fma_mix(ctx, block, args, src2);
        return Ok(());
    }
    if matches!(args.op, VOP3P_DOT2_I32_I16 | VOP3P_DOT2_U32_U16) {
        let src2 = require_vop3p_src2(args, pc)?;
        lift_dot2_int(ctx, block, args, src2, args.op == VOP3P_DOT2_I32_I16);
        return Ok(());
    }
    let raw0 = ctx.eval_src(block, args.src0, ScalarType::U32);
    let raw1 = ctx.eval_src(block, args.src1, ScalarType::U32);
    if args.op == VOP3P_PK_FMA_F16 {
        let src2 = require_vop3p_src2(args, pc)?;
        let raw2 = ctx.eval_src(block, src2, ScalarType::U32);
        let ty = IrType::Vector {
            lanes: 2,
            scalar: ScalarType::F16,
        };
        let a = ctx.emit_bitcast(block, ty, raw0);
        let b = ctx.emit_bitcast(block, ty, raw1);
        let c = ctx.emit_bitcast(block, ty, raw2);
        let mut res = ctx.ssa.emit(block, ty, IrOp::Fma { a, b, c });
        if args.clamp {
            res = ctx.ssa.emit(
                block,
                ty,
                IrOp::Unary {
                    op: UnaryOp::Saturate,
                    value: res,
                },
            );
        }
        ctx.write_vgpr(block, args.vdst, res);
        return Ok(());
    }
    let (scalar, op_kind) = match args.op {
        VOP3P_PK_ADD_F16 => (ScalarType::F16, BinaryOp::Add),
        VOP3P_PK_MUL_F16 => (ScalarType::F16, BinaryOp::Mul),
        VOP3P_PK_MIN_F16 => (ScalarType::F16, BinaryOp::Min),
        VOP3P_PK_MAX_F16 => (ScalarType::F16, BinaryOp::Max),
        VOP3P_PK_ADD_I16 => (ScalarType::I16, BinaryOp::Add),
        VOP3P_PK_SUB_I16 => (ScalarType::I16, BinaryOp::Sub),
        VOP3P_PK_MIN_I16 => (ScalarType::I16, BinaryOp::Min),
        VOP3P_PK_MAX_I16 => (ScalarType::I16, BinaryOp::Max),
        VOP3P_PK_ADD_U16 => (ScalarType::U16, BinaryOp::Add),
        VOP3P_PK_SUB_U16 => (ScalarType::U16, BinaryOp::Sub),
        VOP3P_PK_MIN_U16 => (ScalarType::U16, BinaryOp::Min),
        VOP3P_PK_MAX_U16 => (ScalarType::U16, BinaryOp::Max),
        _ => {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: u32::from(args.op),
                offset: pc,
            });
        }
    };
    let ty = IrType::Vector { lanes: 2, scalar };
    let a = ctx.emit_bitcast(block, ty, raw0);
    let b = ctx.emit_bitcast(block, ty, raw1);
    let mut res = ctx.ssa.emit(
        block,
        ty,
        IrOp::Binary {
            op: op_kind,
            lhs: a,
            rhs: b,
        },
    );
    if args.clamp {
        res = ctx.ssa.emit(
            block,
            ty,
            IrOp::Unary {
                op: UnaryOp::Saturate,
                value: res,
            },
        );
    }
    ctx.write_vgpr(block, args.vdst, res);
    Ok(())
}

pub fn lift_vop_cvt_pkrtz(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let s1 = args.src1.unwrap_or(SrcOperand::Null);
    let lo_f32 = ctx.eval_src_mod(block, args.src0, ScalarType::F32, args.modifiers.src[0]);
    let hi_f32 = ctx.eval_src_mod(block, s1, ScalarType::F32, args.modifiers.src[1]);
    let lo_f16 = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::F16),
        IrOp::Convert { value: lo_f32 },
    );
    let hi_f16 = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::F16),
        IrOp::Convert { value: hi_f32 },
    );
    let vec2 = ctx.ssa.emit(
        block,
        IrType::Vector {
            lanes: 2,
            scalar: ScalarType::F16,
        },
        IrOp::Construct {
            elements: vec![lo_f16, hi_f16],
        },
    );
    let packed = ctx.emit_bitcast(block, IrType::Scalar(ScalarType::U32), vec2);
    ctx.write_vgpr(block, args.vdst, packed);
}

pub fn lift_vop_cvt_ubyte(ctx: &mut LiftContext<'_>, block: BlockId, args: &VopArgs) {
    let byte_idx = u64::from(args.op - VOP_CVT_F32_UBYTE0);
    let raw = ctx.eval_src(block, args.src0, ScalarType::U32);
    let u32_ty = IrType::Scalar(ScalarType::U32);
    let shifted = if byte_idx == 0 {
        raw
    } else {
        let shift = ctx.ssa.emit_const(ScalarType::U32, byte_idx * 8);
        ctx.ssa.emit(
            block,
            u32_ty,
            IrOp::Binary {
                op: BinaryOp::ShrLogical,
                lhs: raw,
                rhs: shift,
            },
        )
    };
    let mask = ctx.ssa.emit_const(ScalarType::U32, 0xFF);
    let byte_val = ctx.ssa.emit(
        block,
        u32_ty,
        IrOp::Binary {
            op: BinaryOp::BitAnd,
            lhs: shifted,
            rhs: mask,
        },
    );
    let res = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::F32),
        IrOp::Convert { value: byte_val },
    );
    let out = ctx.apply_output_mods(
        block,
        res,
        ScalarType::F32,
        args.modifiers.omod,
        args.modifiers.clamp,
    );
    ctx.write_vgpr(block, args.vdst, out);
}

fn perm_sign_byte(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    word: ValueId,
    bit_mask: u64,
    c0: ValueId,
    c_ff: ValueId,
) -> ValueId {
    let mask = ctx.ssa.emit_const(ScalarType::U32, bit_mask);
    let masked = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, word, mask);
    let nz = emit_cmp(ctx, block, ComparePredicate::Ne, masked, c0);
    emit_sel(ctx, block, ScalarType::U32, nz, c_ff, c0)
}

pub fn lift_vop_perm(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &VopArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let (Some(src1_op), Some(src2_op)) = (args.src1, args.src2) else {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(args.op),
            offset: pc,
        });
    };
    let src0 = ctx.eval_src(block, args.src0, ScalarType::U32);
    let src1 = ctx.eval_src(block, src1_op, ScalarType::U32);
    let src2 = ctx.eval_src(block, src2_op, ScalarType::U32);
    let c0 = ctx.ssa.emit_const(ScalarType::U32, 0);
    let c3 = ctx.ssa.emit_const(ScalarType::U32, 3);
    let c4 = ctx.ssa.emit_const(ScalarType::U32, 4);
    let c8 = ctx.ssa.emit_const(ScalarType::U32, 8);
    let c10 = ctx.ssa.emit_const(ScalarType::U32, 10);
    let c12 = ctx.ssa.emit_const(ScalarType::U32, 12);
    let c_ff = ctx.ssa.emit_const(ScalarType::U32, 0xFF);
    let s8 = perm_sign_byte(ctx, block, src1, 0x0000_8000, c0, c_ff);
    let s9 = perm_sign_byte(ctx, block, src1, 0x8000_0000, c0, c_ff);
    let s10 = perm_sign_byte(ctx, block, src0, 0x0000_8000, c0, c_ff);
    let s11 = perm_sign_byte(ctx, block, src0, 0x8000_0000, c0, c_ff);

    let mut acc = c0;
    for byte_idx in 0..4u64 {
        let sel_shifted = if byte_idx == 0 {
            src2
        } else {
            let sh = ctx.ssa.emit_const(ScalarType::U32, byte_idx * 8);
            emit_bin(ctx, block, ScalarType::U32, BinaryOp::ShrLogical, src2, sh)
        };
        let sel = emit_bin(
            ctx,
            block,
            ScalarType::U32,
            BinaryOp::BitAnd,
            sel_shifted,
            c_ff,
        );
        let from_src1 = emit_cmp(ctx, block, ComparePredicate::Lt, sel, c4);
        let word = emit_sel(ctx, block, ScalarType::U32, from_src1, src1, src0);
        let lane = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, sel, c3);
        let byte_sh = emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, lane, c3);
        let shifted = emit_bin(
            ctx,
            block,
            ScalarType::U32,
            BinaryOp::ShrLogical,
            word,
            byte_sh,
        );
        let data_byte = emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitAnd, shifted, c_ff);

        let is_8 = emit_cmp(ctx, block, ComparePredicate::Eq, sel, c8);
        let sign_lo = emit_sel(ctx, block, ScalarType::U32, is_8, s8, s9);
        let is_10 = emit_cmp(ctx, block, ComparePredicate::Eq, sel, c10);
        let sign_hi = emit_sel(ctx, block, ScalarType::U32, is_10, s10, s11);
        let lt_10 = emit_cmp(ctx, block, ComparePredicate::Lt, sel, c10);
        let sign_byte = emit_sel(ctx, block, ScalarType::U32, lt_10, sign_lo, sign_hi);
        let is_12 = emit_cmp(ctx, block, ComparePredicate::Eq, sel, c12);
        let const_byte = emit_sel(ctx, block, ScalarType::U32, is_12, c0, c_ff);
        let lt_12 = emit_cmp(ctx, block, ComparePredicate::Lt, sel, c12);
        let hi_byte = emit_sel(ctx, block, ScalarType::U32, lt_12, sign_byte, const_byte);
        let lt_8 = emit_cmp(ctx, block, ComparePredicate::Lt, sel, c8);
        let picked = emit_sel(ctx, block, ScalarType::U32, lt_8, data_byte, hi_byte);

        let placed = if byte_idx == 0 {
            picked
        } else {
            let sh = ctx.ssa.emit_const(ScalarType::U32, byte_idx * 8);
            emit_bin(ctx, block, ScalarType::U32, BinaryOp::Shl, picked, sh)
        };
        acc = if byte_idx == 0 {
            placed
        } else {
            emit_bin(ctx, block, ScalarType::U32, BinaryOp::BitOr, acc, placed)
        };
    }
    ctx.write_vgpr(block, args.vdst, acc);
    Ok(())
}
