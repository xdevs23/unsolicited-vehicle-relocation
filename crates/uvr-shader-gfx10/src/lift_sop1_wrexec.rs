// SPDX-License-Identifier: MIT

use uvr_shader_core::{BlockId, ScalarType};

use crate::descriptor_track::BitwiseOp;
use crate::lift::LiftContext;
use crate::lift_scalar::{combine_bitwise, emit_scc_nonzero};
use crate::opcodes::{
    SOP1_OP_ANDN1_WREXEC_B32, SOP1_OP_ANDN1_WREXEC_B64, SOP1_OP_ANDN2_WREXEC_B32,
    SOP1_OP_ANDN2_WREXEC_B64,
};
use crate::operand::{ScalarDst, SrcOperand};
use crate::ssa::RegKey;

pub fn lift_sop1_wrexec(
    ctx: &mut LiftContext<'_>,
    block: BlockId,
    op: u8,
    sdst: ScalarDst,
    src0: SrcOperand,
) -> bool {
    let (scalar, negate_src) = match op {
        SOP1_OP_ANDN1_WREXEC_B32 => (ScalarType::U32, true),
        SOP1_OP_ANDN2_WREXEC_B32 => (ScalarType::U32, false),
        SOP1_OP_ANDN1_WREXEC_B64 => (ScalarType::U64, true),
        SOP1_OP_ANDN2_WREXEC_B64 => (ScalarType::U64, false),
        _ => return false,
    };
    let wide = scalar == ScalarType::U64;
    let old_exec = if wide {
        ctx.read_pair_u64(block, RegKey::ExecLo, RegKey::ExecHi)
    } else {
        ctx.ssa.read_reg(RegKey::ExecLo, block)
    };
    let src = ctx.eval_src(block, src0, scalar);
    let (lhs, rhs) = if negate_src {
        (old_exec, src)
    } else {
        (src, old_exec)
    };
    let new_exec = combine_bitwise(ctx, block, scalar, lhs, rhs, BitwiseOp::Andn2);
    if wide {
        ctx.write_sdst_pair64(block, sdst, new_exec);
        let (lo, hi) = ctx.split_u64(block, new_exec);
        ctx.ssa.write_reg(RegKey::ExecLo, block, lo);
        ctx.ssa.write_reg(RegKey::ExecHi, block, hi);
    } else {
        ctx.write_sdst(block, sdst, new_exec);
        ctx.ssa.write_reg(RegKey::ExecLo, block, new_exec);
    }
    emit_scc_nonzero(ctx, block, new_exec, scalar);
    true
}
