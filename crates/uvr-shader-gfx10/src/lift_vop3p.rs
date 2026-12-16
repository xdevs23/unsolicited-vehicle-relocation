// SPDX-License-Identifier: MIT

use uvr_shader_core::{BinaryOp, BlockId, IrOp, IrType, ScalarType, ShaderError, UnaryOp};

use crate::lift::LiftContext;
use crate::lift_vector::VopArgs;
use crate::opcodes::{
    VOP3P_PK_ADD_F16, VOP3P_PK_ADD_I16, VOP3P_PK_ADD_U16, VOP3P_PK_FMA_F16, VOP3P_PK_MAX_F16,
    VOP3P_PK_MAX_I16, VOP3P_PK_MAX_U16, VOP3P_PK_MIN_F16, VOP3P_PK_MIN_I16, VOP3P_PK_MIN_U16,
    VOP3P_PK_MUL_F16, VOP3P_PK_SUB_I16, VOP3P_PK_SUB_U16,
};
use crate::operand::SrcOperand;

pub struct Vop3pArgs {
    pub op: u8,
    pub vdst: u8,
    pub src0: SrcOperand,
    pub src1: SrcOperand,
    pub src2: SrcOperand,
    pub clamp: bool,
}

pub fn lift_vop3p(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    args: &Vop3pArgs,
    pc: usize,
) -> Result<(), ShaderError> {
    let raw0 = ctx.eval_src(block, args.src0, ScalarType::U32);
    let raw1 = ctx.eval_src(block, args.src1, ScalarType::U32);
    if args.op == VOP3P_PK_FMA_F16 {
        let raw2 = ctx.eval_src(block, args.src2, ScalarType::U32);
        let ty = IrType::Vector {
            lanes: 2,
            scalar: ScalarType::F16,
        };
        let a = ctx.ssa.emit(block, ty, IrOp::Bitcast { value: raw0 });
        let b = ctx.ssa.emit(block, ty, IrOp::Bitcast { value: raw1 });
        let c = ctx.ssa.emit(block, ty, IrOp::Bitcast { value: raw2 });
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
    let a = ctx.ssa.emit(block, ty, IrOp::Bitcast { value: raw0 });
    let b = ctx.ssa.emit(block, ty, IrOp::Bitcast { value: raw1 });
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
    let packed = ctx.ssa.emit(
        block,
        IrType::Scalar(ScalarType::U32),
        IrOp::Bitcast { value: vec2 },
    );
    ctx.write_vgpr(block, args.vdst, packed);
}
