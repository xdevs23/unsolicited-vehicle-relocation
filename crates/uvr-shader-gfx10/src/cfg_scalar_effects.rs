// SPDX-License-Identifier: MIT

use uvr_shader_core::{ScalarType, WaveSize};

use crate::cfg_scalar_liveness::{BIT_M0, BIT_SCC, BIT_VCC_HI, BIT_VCC_LO, ScalarBits};
use crate::decoder_inst::Gfx10InstKind;
use crate::descriptor_track::{
    GFX10_SGPR_COUNT, mimg_srsrc_dwords, mimg_uses_sampler, smem_is_cache_op, smem_load_dwords,
    smem_uses_buffer_descriptor, sop1_is_64bit, sop1_src_width, sop2_src_widths,
    wave_size_lane_dwords,
};
use crate::opcodes::{
    SOP1_OP_ABS_I32, SOP1_OP_BC0_I32_B32, SOP1_OP_BC0_I32_B64, SOP1_OP_BC1_I32_B32,
    SOP1_OP_BC1_I32_B64, SOP1_OP_BITREPLICATE_B64_B32, SOP1_OP_BITSET0_B32, SOP1_OP_BITSET0_B64,
    SOP1_OP_BITSET1_B32, SOP1_OP_BITSET1_B64, SOP1_OP_BREV_B32, SOP1_OP_CMOV_B32, SOP1_OP_CMOV_B64,
    SOP1_OP_FF0_I32_B32, SOP1_OP_FF0_I32_B64, SOP1_OP_FF1_I32_B32, SOP1_OP_FF1_I32_B64,
    SOP1_OP_FLBIT_I32, SOP1_OP_FLBIT_I32_B32, SOP1_OP_FLBIT_I32_B64, SOP1_OP_FLBIT_I32_I64,
    SOP1_OP_GETPC_B64, SOP1_OP_MOV_B32, SOP1_OP_MOV_B64, SOP1_OP_NOT_B32, SOP1_OP_NOT_B64,
    SOP1_OP_SETPC_B64, SOP1_OP_SWAPPC_B64, SOP1_OP_WQM_B32, SOP1_OP_WQM_B64, SOP2_OP_ADD_U32,
    SOP2_OP_ADDC_U32, SOP2_OP_AND_B32, SOP2_OP_BFE_I32, SOP2_OP_BFE_I64, SOP2_OP_BFE_U64,
    SOP2_OP_BFM_B32, SOP2_OP_CSELECT_B32, SOP2_OP_CSELECT_B64, SOP2_OP_LSHL1_ADD_U32,
    SOP2_OP_LSHL4_ADD_U32, SOP2_OP_MUL_HI_I32, SOP2_OP_MUL_HI_U32, SOP2_OP_MUL_I32,
    SOP2_OP_SUBB_U32, SOPC_OP_BITCMP0_B32, SOPC_OP_BITCMP0_B64, SOPC_OP_BITCMP1_B32,
    SOPC_OP_BITCMP1_B64, SOPK_OP_ADDK_I32, SOPK_OP_CMOVK_I32, SOPK_OP_CMPK_EQ_I32,
    SOPK_OP_CMPK_LE_U32, SOPK_OP_GETREG_B32, SOPK_OP_MOVK_I32, SOPK_OP_MULK_I32,
    SOPK_OP_SETREG_B32, SOPK_OP_SETREG_IMM32_B32, SOPK_OP_WAITCNT_VSCNT, SOPP_OP_CBRANCH_SCC0,
    SOPP_OP_CBRANCH_SCC1, SOPP_OP_CBRANCH_VCCNZ, SOPP_OP_CBRANCH_VCCZ, SOPP_OP_SENDMSG,
    VOP_ADD_CO_CI_U32, VOP_CNDMASK_B32, VOP_CVT_F32_F64, VOP_MOVRELD_B32, VOP_MOVRELS_B32,
    VOP_MOVRELSD_B32, VOP_READFIRSTLANE_B32, VOP_SUB_CO_CI_U32, VOP_SUBREV_CO_CI_U32, VOP2_BASE,
    VOP3_ASHRREV_I64, VOP3_LSHLREV_B64, VOP3_LSHRREV_B64, VOP3_MAD_U64_U32, VOP3_READLANE_B32,
    VopcKind, decode_vopc_op, is_vop3b_opcode, sop1_writes_exec, vopc_writes_exec,
};
use crate::operand::{SMEM_SOFFSET_NULL, ScalarDst, SrcOperand};
use crate::vop_arity::vop_src_count;

const SOPC_OP_CMP_EQ_I32: u8 = 0x00;
const SOPC_OP_CMP_LE_U32: u8 = 0x0B;
const SOPC_OP_CMP_EQ_U64: u8 = 0x12;
const SOPC_OP_CMP_LG_U64: u8 = 0x13;

pub(crate) struct InstScalarEffects {
    pub(crate) reads: ScalarBits,
    pub(crate) must_writes: ScalarBits,
    pub(crate) may_writes: ScalarBits,
}

impl InstScalarEffects {
    const CONSERVATIVE: Self = Self {
        reads: ScalarBits::ALL,
        must_writes: ScalarBits::EMPTY,
        may_writes: ScalarBits::ALL,
    };
}

pub(crate) const fn is_known_sop1(op: u8) -> bool {
    sop1_writes_exec(op)
        || matches!(
            op,
            SOP1_OP_MOV_B32
                | SOP1_OP_MOV_B64
                | SOP1_OP_CMOV_B32
                | SOP1_OP_CMOV_B64
                | SOP1_OP_NOT_B32
                | SOP1_OP_NOT_B64
                | SOP1_OP_WQM_B32
                | SOP1_OP_WQM_B64
                | SOP1_OP_BREV_B32
                | SOP1_OP_BC0_I32_B32
                | SOP1_OP_BC0_I32_B64
                | SOP1_OP_BC1_I32_B32
                | SOP1_OP_BC1_I32_B64
                | SOP1_OP_FF0_I32_B32
                | SOP1_OP_FF0_I32_B64
                | SOP1_OP_FF1_I32_B32
                | SOP1_OP_FF1_I32_B64
                | SOP1_OP_FLBIT_I32_B32
                | SOP1_OP_FLBIT_I32_B64
                | SOP1_OP_FLBIT_I32
                | SOP1_OP_FLBIT_I32_I64
                | SOP1_OP_BITSET0_B32
                | SOP1_OP_BITSET0_B64
                | SOP1_OP_BITSET1_B32
                | SOP1_OP_BITSET1_B64
                | SOP1_OP_BITREPLICATE_B64_B32
                | SOP1_OP_GETPC_B64
                | SOP1_OP_ABS_I32
        )
}

pub(crate) const fn is_known_sop2(op: u8) -> bool {
    matches!(
        op,
        SOP2_OP_ADD_U32..=SOP2_OP_CSELECT_B64
            | SOP2_OP_AND_B32..=SOP2_OP_BFM_B32
            | SOP2_OP_MUL_I32..=SOP2_OP_BFE_I32
            | SOP2_OP_BFE_U64
            | SOP2_OP_BFE_I64
            | SOP2_OP_LSHL1_ADD_U32..=SOP2_OP_LSHL4_ADD_U32
            | SOP2_OP_MUL_HI_U32
            | SOP2_OP_MUL_HI_I32
    )
}

pub(crate) const fn is_known_sopc(op: u8) -> bool {
    matches!(
        op,
        SOPC_OP_CMP_EQ_I32
            ..=SOPC_OP_CMP_LE_U32
                | SOPC_OP_CMP_EQ_U64
                | SOPC_OP_CMP_LG_U64
                | SOPC_OP_BITCMP0_B32
                | SOPC_OP_BITCMP1_B32
                | SOPC_OP_BITCMP0_B64
                | SOPC_OP_BITCMP1_B64
    )
}

const fn vop_src_widths(op: u16, lane_width: u8) -> (u8, u8, u8) {
    if op < VOP2_BASE {
        return match decode_vopc_op(op.to_le_bytes()[0]) {
            Some(
                VopcKind::Compare {
                    scalar: ScalarType::F64 | ScalarType::I64 | ScalarType::U64,
                    ..
                }
                | VopcKind::FloatOrdered {
                    scalar: ScalarType::F64,
                    ..
                },
            ) => (2, 2, 1),
            Some(VopcKind::Class {
                scalar: ScalarType::F64,
                ..
            }) => (2, 1, 1),
            _ => (1, 1, 1),
        };
    }
    let w0 = if op == VOP_CVT_F32_F64 { 2 } else { 1 };
    let w1 = if matches!(op, VOP3_LSHLREV_B64 | VOP3_LSHRREV_B64 | VOP3_ASHRREV_I64) {
        2
    } else {
        1
    };
    let w2 = if op == VOP3_MAD_U64_U32 {
        2
    } else if matches!(
        op,
        VOP_CNDMASK_B32 | VOP_ADD_CO_CI_U32 | VOP_SUB_CO_CI_U32 | VOP_SUBREV_CO_CI_U32
    ) {
        lane_width
    } else {
        1
    };
    (w0, w1, w2)
}

fn sop1_effects(op: u8, sdst: ScalarDst, src0: SrcOperand) -> InstScalarEffects {
    if op == SOP1_OP_SETPC_B64 {
        let mut reads = ScalarBits::EMPTY;
        reads.add_src(src0, 2);
        return InstScalarEffects {
            reads,
            must_writes: ScalarBits::EMPTY,
            may_writes: ScalarBits::EMPTY,
        };
    }
    if op == SOP1_OP_SWAPPC_B64 {
        let mut reads = ScalarBits::EMPTY;
        let mut writes = ScalarBits::EMPTY;
        reads.add_src(src0, 2);
        writes.add_sdst(sdst, 2);
        return InstScalarEffects {
            reads,
            must_writes: writes,
            may_writes: writes,
        };
    }
    if !is_known_sop1(op) {
        return InstScalarEffects::CONSERVATIVE;
    }
    let mut reads = ScalarBits::EMPTY;
    let mut must_writes = ScalarBits::EMPTY;
    let mut may_writes = ScalarBits::EMPTY;
    let dst_w = if sop1_is_64bit(op) { 2 } else { 1 };
    let src_w = sop1_src_width(op);
    if op != SOP1_OP_GETPC_B64 {
        reads.add_src(src0, src_w);
    }
    if matches!(op, SOP1_OP_CMOV_B32 | SOP1_OP_CMOV_B64) {
        reads.set(BIT_SCC);
        reads.add_sdst(sdst, dst_w);
    } else if matches!(
        op,
        SOP1_OP_BITSET0_B32 | SOP1_OP_BITSET0_B64 | SOP1_OP_BITSET1_B32 | SOP1_OP_BITSET1_B64
    ) {
        reads.add_sdst(sdst, dst_w);
    }
    must_writes.add_sdst(sdst, dst_w);
    may_writes.add_sdst(sdst, dst_w);
    if sop1_writes_exec(op)
        || matches!(
            op,
            SOP1_OP_NOT_B32
                | SOP1_OP_NOT_B64
                | SOP1_OP_BC0_I32_B32
                | SOP1_OP_BC0_I32_B64
                | SOP1_OP_BC1_I32_B32
                | SOP1_OP_BC1_I32_B64
        )
    {
        must_writes.set(BIT_SCC);
        may_writes.set(BIT_SCC);
    } else if op == SOP1_OP_ABS_I32 {
        may_writes.set(BIT_SCC);
    }
    InstScalarEffects {
        reads,
        must_writes,
        may_writes,
    }
}

fn sop2_effects(op: u8, sdst: ScalarDst, src0: SrcOperand, src1: SrcOperand) -> InstScalarEffects {
    if !is_known_sop2(op) {
        return InstScalarEffects::CONSERVATIVE;
    }
    let mut reads = ScalarBits::EMPTY;
    let mut must_writes = ScalarBits::EMPTY;
    let mut may_writes = ScalarBits::EMPTY;
    let (w0, w1) = sop2_src_widths(op);
    reads.add_src(src0, w0);
    reads.add_src(src1, w1);
    if matches!(
        op,
        SOP2_OP_ADDC_U32 | SOP2_OP_SUBB_U32 | SOP2_OP_CSELECT_B32 | SOP2_OP_CSELECT_B64
    ) {
        reads.set(BIT_SCC);
    }
    must_writes.add_sdst(sdst, w0);
    may_writes.add_sdst(sdst, w0);
    if !matches!(
        op,
        SOP2_OP_CSELECT_B32
            | SOP2_OP_CSELECT_B64
            | SOP2_OP_MUL_I32
            | SOP2_OP_MUL_HI_U32
            | SOP2_OP_MUL_HI_I32
            | SOP2_OP_BFM_B32
    ) {
        must_writes.set(BIT_SCC);
        may_writes.set(BIT_SCC);
    }
    InstScalarEffects {
        reads,
        must_writes,
        may_writes,
    }
}

fn sopk_effects(op: u8, sdst: ScalarDst) -> InstScalarEffects {
    let mut reads = ScalarBits::EMPTY;
    let mut writes = ScalarBits::EMPTY;
    match op {
        SOPK_OP_MOVK_I32 | SOPK_OP_GETREG_B32 => writes.add_sdst(sdst, 1),
        SOPK_OP_CMOVK_I32 => {
            reads.set(BIT_SCC);
            reads.add_sdst(sdst, 1);
            writes.add_sdst(sdst, 1);
        }
        SOPK_OP_CMPK_EQ_I32..=SOPK_OP_CMPK_LE_U32 => {
            reads.add_sdst(sdst, 1);
            writes.set(BIT_SCC);
        }
        SOPK_OP_ADDK_I32 => {
            reads.add_sdst(sdst, 1);
            writes.add_sdst(sdst, 1);
            writes.set(BIT_SCC);
        }
        SOPK_OP_MULK_I32 => {
            reads.add_sdst(sdst, 1);
            writes.add_sdst(sdst, 1);
        }
        SOPK_OP_SETREG_B32 => reads.add_sdst(sdst, 1),
        SOPK_OP_SETREG_IMM32_B32 | SOPK_OP_WAITCNT_VSCNT => {}
        _ => return InstScalarEffects::CONSERVATIVE,
    }
    InstScalarEffects {
        reads,
        must_writes: writes,
        may_writes: writes,
    }
}

fn vop_effects(
    op: u16,
    vdst: u8,
    sdst: Option<ScalarDst>,
    src0: SrcOperand,
    src1: Option<SrcOperand>,
    src2: Option<SrcOperand>,
    lane_width: u8,
) -> InstScalarEffects {
    let mut reads = ScalarBits::EMPTY;
    let mut writes = ScalarBits::EMPTY;
    let (w0, w1, w2) = vop_src_widths(op, lane_width);
    if vop_src_count(op) >= 1 {
        reads.add_src(src0, w0);
    }
    if let Some(s1) = src1 {
        reads.add_src(s1, w1);
    }
    if let Some(s2) = src2 {
        reads.add_src(s2, w2);
    } else if matches!(
        op,
        VOP_CNDMASK_B32 | VOP_ADD_CO_CI_U32 | VOP_SUB_CO_CI_U32 | VOP_SUBREV_CO_CI_U32
    ) {
        reads.add_sdst(ScalarDst::VccLo, lane_width);
    }
    if matches!(op, VOP_MOVRELD_B32 | VOP_MOVRELS_B32 | VOP_MOVRELSD_B32) {
        reads.set(BIT_M0);
    }
    let write_dst = if op < VOP2_BASE {
        (!vopc_writes_exec(op.to_le_bytes()[0]))
            .then(|| (sdst.unwrap_or(ScalarDst::VccLo), lane_width))
    } else if matches!(op, VOP_READFIRSTLANE_B32 | VOP3_READLANE_B32) {
        Some((sdst.unwrap_or(ScalarDst::Sgpr(vdst)), 1))
    } else if sdst.is_some() || is_vop3b_opcode(op) {
        Some((sdst.unwrap_or(ScalarDst::VccLo), lane_width))
    } else {
        None
    };
    if let Some((dst, w)) = write_dst {
        writes.add_sdst(dst, w);
    }
    InstScalarEffects {
        reads,
        must_writes: writes,
        may_writes: writes,
    }
}

fn smem_effects(op: u8, sdata: ScalarDst, sbase: u8, soffset: u8) -> InstScalarEffects {
    let mut reads = ScalarBits::EMPTY;
    let mut must_writes = ScalarBits::EMPTY;
    let mut may_writes = ScalarBits::EMPTY;
    let base_w = if smem_uses_buffer_descriptor(op) {
        4
    } else {
        2
    };
    reads.set_range(0, sbase, base_w, GFX10_SGPR_COUNT);
    if soffset != SMEM_SOFFSET_NULL {
        reads.add_raw_scalar_code(soffset);
    }
    let dwords = smem_load_dwords(op);
    if dwords > 0 {
        must_writes.add_sdst(sdata, dwords);
        may_writes.add_sdst(sdata, dwords);
    } else if !smem_is_cache_op(op) {
        reads.add_sdst(sdata, 4);
        may_writes = ScalarBits::ALL;
    }
    InstScalarEffects {
        reads,
        must_writes,
        may_writes,
    }
}

pub(crate) fn inst_scalar_effects(kind: &Gfx10InstKind, wave_size: WaveSize) -> InstScalarEffects {
    let lane_width = wave_size_lane_dwords(wave_size);
    let mut reads = ScalarBits::EMPTY;
    let mut must_writes = ScalarBits::EMPTY;
    let mut may_writes = ScalarBits::EMPTY;

    match kind {
        Gfx10InstKind::Sopp { op, .. } => match *op {
            SOPP_OP_CBRANCH_SCC0 | SOPP_OP_CBRANCH_SCC1 => reads.set(BIT_SCC),
            SOPP_OP_CBRANCH_VCCZ | SOPP_OP_CBRANCH_VCCNZ => {
                reads.set(BIT_VCC_LO);
                reads.set(BIT_VCC_HI);
            }
            SOPP_OP_SENDMSG => reads.set(BIT_M0),
            _ => {}
        },
        Gfx10InstKind::Sopc { op, src0, src1 } => {
            let w0 = if matches!(
                *op,
                SOPC_OP_CMP_EQ_U64 | SOPC_OP_CMP_LG_U64 | SOPC_OP_BITCMP0_B64 | SOPC_OP_BITCMP1_B64
            ) {
                2
            } else {
                1
            };
            let w1 = if matches!(*op, SOPC_OP_CMP_EQ_U64 | SOPC_OP_CMP_LG_U64) {
                2
            } else {
                1
            };
            reads.add_src(*src0, w0);
            reads.add_src(*src1, w1);
            must_writes.set(BIT_SCC);
            may_writes.set(BIT_SCC);
        }
        Gfx10InstKind::Sop1 { op, sdst, src0 } => return sop1_effects(*op, *sdst, *src0),
        Gfx10InstKind::Sop2 {
            op,
            sdst,
            src0,
            src1,
        } => return sop2_effects(*op, *sdst, *src0, *src1),
        Gfx10InstKind::Sopk { op, sdst, .. } => return sopk_effects(*op, *sdst),
        Gfx10InstKind::Vop {
            op,
            vdst,
            sdst,
            src0,
            src1,
            src2,
            ..
        } => return vop_effects(*op, *vdst, *sdst, *src0, *src1, *src2, lane_width),
        Gfx10InstKind::Vop3p {
            src0, src1, src2, ..
        } => {
            reads.add_src(*src0, 1);
            reads.add_src(*src1, 1);
            if let Some(s2) = src2 {
                reads.add_src(*s2, 1);
            }
        }
        Gfx10InstKind::Smem {
            op,
            sdata,
            sbase,
            soffset,
            ..
        } => return smem_effects(*op, *sdata, *sbase, *soffset),
        Gfx10InstKind::Mubuf { srsrc, soffset, .. }
        | Gfx10InstKind::Mtbuf { srsrc, soffset, .. } => {
            reads.set_range(0, *srsrc, 4, GFX10_SGPR_COUNT);
            reads.add_src(*soffset, 1);
        }
        Gfx10InstKind::Mimg {
            op,
            srsrc,
            ssamp,
            r128,
            ..
        } => {
            reads.set_range(0, *srsrc, mimg_srsrc_dwords(*op, *r128), GFX10_SGPR_COUNT);
            if mimg_uses_sampler(*op) {
                reads.set_range(0, *ssamp, 4, GFX10_SGPR_COUNT);
            }
        }
        Gfx10InstKind::Ds { .. } => reads.set(BIT_M0),
        Gfx10InstKind::Flat { saddr, .. } => {
            if usize::from(*saddr) < GFX10_SGPR_COUNT {
                reads.set_range(0, *saddr, 2, GFX10_SGPR_COUNT);
            }
        }
        Gfx10InstKind::Vintrp { .. } | Gfx10InstKind::VintrpF16(_) | Gfx10InstKind::Exp { .. } => {}
    }

    InstScalarEffects {
        reads,
        must_writes,
        may_writes,
    }
}
