// SPDX-License-Identifier: MIT

use uvr_shader_core::{ShaderError, WaveSize};

use crate::decoder::{DecodedProgram, Gfx10InstKind};
use crate::opcodes::{
    SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_ANDN1_WREXEC_B64, SOP1_OP_ANDN2_WREXEC_B64,
    SOP1_OP_BC0_I32_B64, SOP1_OP_BC1_I32_B64, SOP1_OP_BITSET0_B64, SOP1_OP_BITSET1_B64,
    SOP1_OP_CMOV_B64, SOP1_OP_FF1_I32_B64, SOP1_OP_FLBIT_I32_B64, SOP1_OP_MOV_B64, SOP1_OP_NOT_B64,
    SOP1_OP_WQM_B64, SOP1_OP_XNOR_SAVEEXEC_B64, SOP2_OP_AND_B32, SOP2_OP_ASHR_I64,
    SOP2_OP_CSELECT_B64, SOP2_OP_LSHL_B64, SOP2_OP_LSHR_B64, SOP2_OP_XNOR_B64, SOPC_OP_BITCMP0_B64,
    SOPC_OP_BITCMP1_B64, VOP3_MBCNT_HI_U32_B32, VOP3_READLANE_B32, VOP3_WRITELANE_B32,
};
use crate::operand::{ScalarDst, SrcOperand};
use crate::vop_arity::vop_src_count;

const WAVE32_LANES: u32 = WaveSize::Wave32.lanes();

const fn is_mask_pair_dst(dst: ScalarDst) -> bool {
    matches!(
        dst,
        ScalarDst::ExecLo | ScalarDst::ExecHi | ScalarDst::VccLo | ScalarDst::VccHi
    )
}

const fn is_mask_pair_src(src: SrcOperand) -> bool {
    matches!(
        src,
        SrcOperand::ExecLo | SrcOperand::ExecHi | SrcOperand::VccLo | SrcOperand::VccHi
    )
}

const fn is_exec_hi_src(src: SrcOperand) -> bool {
    matches!(src, SrcOperand::ExecHi)
}

const fn is_exec_hi_dst(dst: ScalarDst) -> bool {
    matches!(dst, ScalarDst::ExecHi)
}

const fn is_hi_mask_src(src: SrcOperand) -> bool {
    matches!(src, SrcOperand::ExecHi | SrcOperand::VccHi)
}

const fn is_hi_mask_dst(dst: ScalarDst) -> bool {
    matches!(dst, ScalarDst::ExecHi | ScalarDst::VccHi)
}

const fn is_const_lane_at_least_w32(src: Option<SrcOperand>) -> bool {
    match src {
        Some(SrcOperand::InlineInt(n)) => n >= 0 && n.unsigned_abs() >= WAVE32_LANES,
        Some(SrcOperand::Literal(n)) => n >= WAVE32_LANES,
        _ => false,
    }
}

const fn is_sop1_64bit_mask(op: u8, sdst: ScalarDst, src0: SrcOperand) -> bool {
    if (op >= SOP1_OP_AND_SAVEEXEC_B64 && op <= SOP1_OP_XNOR_SAVEEXEC_B64)
        || matches!(op, SOP1_OP_ANDN1_WREXEC_B64 | SOP1_OP_ANDN2_WREXEC_B64)
    {
        return true;
    }
    let is_64_op = matches!(
        op,
        SOP1_OP_MOV_B64
            | SOP1_OP_CMOV_B64
            | SOP1_OP_NOT_B64
            | SOP1_OP_WQM_B64
            | SOP1_OP_BC0_I32_B64
            | SOP1_OP_BC1_I32_B64
            | SOP1_OP_FF1_I32_B64
            | SOP1_OP_FLBIT_I32_B64
            | SOP1_OP_BITSET0_B64
            | SOP1_OP_BITSET1_B64
    );
    is_64_op && (is_mask_pair_dst(sdst) || is_mask_pair_src(src0))
}

const fn is_sop2_64bit_mask(op: u8, sdst: ScalarDst, src0: SrcOperand, src1: SrcOperand) -> bool {
    let is_64_op = ((op >= SOP2_OP_AND_B32 && op <= SOP2_OP_XNOR_B64) && (op & 1) == 1)
        || matches!(
            op,
            SOP2_OP_CSELECT_B64 | SOP2_OP_LSHL_B64 | SOP2_OP_LSHR_B64 | SOP2_OP_ASHR_I64
        );
    is_64_op && (is_mask_pair_dst(sdst) || is_mask_pair_src(src0) || is_mask_pair_src(src1))
}

const fn is_sopc_64bit_mask(op: u8, src0: SrcOperand, src1: SrcOperand) -> bool {
    matches!(op, SOPC_OP_BITCMP0_B64 | SOPC_OP_BITCMP1_B64)
        && (is_mask_pair_src(src0) || is_mask_pair_src(src1))
}

fn inst_requires_wave64(kind: &Gfx10InstKind) -> bool {
    match kind {
        Gfx10InstKind::Sop1 { op, sdst, src0 } => {
            is_sop1_64bit_mask(*op, *sdst, *src0) || is_hi_mask_dst(*sdst) || is_hi_mask_src(*src0)
        }
        Gfx10InstKind::Sop2 {
            op,
            sdst,
            src0,
            src1,
        } => {
            is_sop2_64bit_mask(*op, *sdst, *src0, *src1)
                || is_hi_mask_dst(*sdst)
                || is_hi_mask_src(*src0)
                || is_hi_mask_src(*src1)
        }
        Gfx10InstKind::Sopc { op, src0, src1 } => {
            is_sopc_64bit_mask(*op, *src0, *src1) || is_hi_mask_src(*src0) || is_hi_mask_src(*src1)
        }
        Gfx10InstKind::Sopk { sdst, .. } | Gfx10InstKind::Smem { sdata: sdst, .. } => {
            is_exec_hi_dst(*sdst)
        }
        Gfx10InstKind::Vop {
            op,
            sdst,
            src0,
            src1,
            src2,
            ..
        } => {
            *op == VOP3_MBCNT_HI_U32_B32
                || (matches!(*op, VOP3_READLANE_B32 | VOP3_WRITELANE_B32)
                    && is_const_lane_at_least_w32(*src1))
                || sdst.is_some_and(is_exec_hi_dst)
                || (vop_src_count(*op) >= 1 && is_exec_hi_src(*src0))
                || src1.is_some_and(is_exec_hi_src)
                || src2.is_some_and(is_exec_hi_src)
        }
        Gfx10InstKind::Vop3p {
            src0, src1, src2, ..
        } => is_exec_hi_src(*src0) || is_exec_hi_src(*src1) || src2.is_some_and(is_exec_hi_src),
        Gfx10InstKind::Mubuf { soffset, .. } | Gfx10InstKind::Mtbuf { soffset, .. } => {
            is_exec_hi_src(*soffset)
        }
        Gfx10InstKind::Sopp { .. }
        | Gfx10InstKind::Vintrp { .. }
        | Gfx10InstKind::VintrpF16(_)
        | Gfx10InstKind::Mimg { .. }
        | Gfx10InstKind::Ds { .. }
        | Gfx10InstKind::Flat { .. }
        | Gfx10InstKind::Exp { .. } => false,
    }
}

#[must_use]
pub fn detect_effective_wave_size(program: &DecodedProgram, declared: WaveSize) -> WaveSize {
    if declared == WaveSize::Wave64
        || program
            .instructions
            .iter()
            .any(|inst| inst_requires_wave64(&inst.kind))
    {
        WaveSize::Wave64
    } else {
        declared
    }
}

pub fn validate_const_lane_index(
    src: SrcOperand,
    lanes: u32,
    opcode: u16,
    pc: usize,
) -> Result<(), ShaderError> {
    let out_of_bounds = match src {
        SrcOperand::InlineInt(n) => n < 0 || i64::from(n) >= i64::from(lanes),
        SrcOperand::Literal(n) => n >= lanes,
        _ => false,
    };
    if out_of_bounds {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(opcode),
            offset: pc,
        });
    }
    Ok(())
}
