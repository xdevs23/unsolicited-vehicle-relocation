// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use uvr_shader_core::WaveSize;

use crate::decoder_inst::{DecodedProgram, FlatSegment, Gfx10InstKind};
use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, MUBUF_OP_GL0_INV,
    MUBUF_OP_GL1_INV, SOP1_OP_AND_SAVEEXEC_B32, SOP1_OP_AND_SAVEEXEC_B64, SOP1_OP_ANDN1_WREXEC_B64,
    SOP1_OP_ANDN2_WREXEC_B64, SOP1_OP_BC0_I32_B64, SOP1_OP_BC1_I32_B64,
    SOP1_OP_BITREPLICATE_B64_B32, SOP1_OP_BITSET0_B32, SOP1_OP_BITSET0_B64, SOP1_OP_BITSET1_B32,
    SOP1_OP_BITSET1_B64, SOP1_OP_CMOV_B32, SOP1_OP_CMOV_B64, SOP1_OP_FF0_I32_B64,
    SOP1_OP_FF1_I32_B64, SOP1_OP_FLBIT_I32_B64, SOP1_OP_FLBIT_I32_I64, SOP1_OP_GETPC_B64,
    SOP1_OP_MOV_B64, SOP1_OP_NOT_B64, SOP1_OP_SETPC_B64, SOP1_OP_SWAPPC_B64, SOP1_OP_WQM_B64,
    SOP1_OP_XNOR_SAVEEXEC_B32, SOP1_OP_XNOR_SAVEEXEC_B64, SOP2_OP_AND_B32, SOP2_OP_ASHR_I64,
    SOP2_OP_BFE_I64, SOP2_OP_BFE_U64, SOP2_OP_CSELECT_B64, SOP2_OP_LSHL_B64, SOP2_OP_LSHR_B64,
    SOP2_OP_XNOR_B64, SOPC_OP_BITCMP0_B64, SOPC_OP_BITCMP1_B64, SOPC_OP_CMP_EQ_U64,
    SOPC_OP_CMP_LG_U64, SOPK_OP_ADDK_I32, SOPK_OP_CMOVK_I32, SOPK_OP_GETREG_B32, SOPK_OP_MOVK_I32,
    SOPK_OP_MULK_I32, SOPK_OP_SETREG_IMM32_B32, SOPK_OP_WAITCNT_VSCNT, VOP_READFIRSTLANE_B32,
    VOP3_READLANE_B32,
};
use crate::operand::{SMEM_SOFFSET_NULL, ScalarDst, SrcOperand};
use crate::vgpr_effects::vop_src_widths;
use crate::vop_arity::vop_src_count;

pub const DESCRIPTOR_SLOT_STRIDE_BYTES: u32 = 32;
pub const SAMPLER_SLOT_STRIDE_BYTES: u32 = 16;
pub(crate) const GFX10_SGPR_COUNT: usize = 106;
pub(crate) const DS_OP_SWIZZLE_B32: u8 = 0x35;
pub(crate) const DS_OP_BPERMUTE_B32: u8 = 0xB3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BitwiseOp {
    And,
    Or,
    Xor,
    Andn2,
    Orn2,
    Nand,
    Nor,
    Xnor,
}

impl BitwiseOp {
    const fn from_index(idx: u8) -> Option<Self> {
        match idx {
            0 => Some(Self::And),
            1 => Some(Self::Or),
            2 => Some(Self::Xor),
            3 => Some(Self::Andn2),
            4 => Some(Self::Orn2),
            5 => Some(Self::Nand),
            6 => Some(Self::Nor),
            7 => Some(Self::Xnor),
            _ => None,
        }
    }

    pub(crate) const fn from_sop2(op: u8) -> Option<Self> {
        if op >= SOP2_OP_AND_B32 && op <= SOP2_OP_XNOR_B64 {
            Self::from_index((op - SOP2_OP_AND_B32) / 2)
        } else {
            None
        }
    }

    pub(crate) const fn from_saveexec(op: u8) -> Option<Self> {
        if op >= SOP1_OP_AND_SAVEEXEC_B64 && op <= SOP1_OP_XNOR_SAVEEXEC_B64 {
            Self::from_index(op - SOP1_OP_AND_SAVEEXEC_B64)
        } else if op >= SOP1_OP_AND_SAVEEXEC_B32 && op <= SOP1_OP_XNOR_SAVEEXEC_B32 {
            Self::from_index(op - SOP1_OP_AND_SAVEEXEC_B32)
        } else {
            None
        }
    }
}

pub(crate) const fn wave_size_lane_dwords(wave_size: WaveSize) -> u8 {
    match wave_size {
        WaveSize::Wave32 => 1,
        WaveSize::Wave64 => 2,
    }
}

pub(crate) const fn smem_uses_buffer_descriptor(op: u8) -> bool {
    matches!(op, 0x08..=0x0C)
}

pub(crate) const fn smem_is_cache_op(op: u8) -> bool {
    matches!(op, 0x1F | 0x20 | 0x22)
}

pub(crate) const fn mubuf_is_cache_op(op: u8) -> bool {
    matches!(op, MUBUF_OP_GL0_INV | MUBUF_OP_GL1_INV)
}

pub(crate) const fn mimg_uses_sampler(op: u8) -> bool {
    matches!(op, 0x20..=0x7F)
}

pub(crate) const fn mimg_is_bvh_intersect(op: u8) -> bool {
    matches!(
        op,
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY | MIMG_OP_IMAGE_BVH64_INTERSECT_RAY
    )
}

pub(crate) const fn mimg_srsrc_dwords(op: u8, r128: bool) -> u8 {
    if r128 || mimg_is_bvh_intersect(op) {
        4
    } else {
        8
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorFetchKind {
    Resource32,
    Sampler16,
}

impl DescriptorFetchKind {
    #[must_use]
    pub const fn stride_bytes(self) -> u32 {
        match self {
            Self::Resource32 => DESCRIPTOR_SLOT_STRIDE_BYTES,
            Self::Sampler16 => SAMPLER_SLOT_STRIDE_BYTES,
        }
    }
}

#[must_use]
pub const fn ranges_overlap(a_start: u8, a_end: u8, b_start: u8, b_end: u8) -> bool {
    a_start < a_end && b_start < b_end && a_start < b_end && b_start < a_end
}

pub fn record_descriptor_slots(
    slots: &mut HashMap<u8, (u32, u8)>,
    base: u8,
    dwords: u8,
    kind: DescriptorFetchKind,
    base_slot: u32,
) {
    let end = base.saturating_add(dwords);
    slots.retain(|&k, &mut (_, len)| !ranges_overlap(k, k.saturating_add(len), base, end));
    let (width, count) = match kind {
        DescriptorFetchKind::Resource32 => (dwords, 1),
        DescriptorFetchKind::Sampler16 => (4, dwords / 4),
    };
    for idx in 0..count {
        let reg = base.saturating_add(idx * width);
        let slot = base_slot.saturating_add(u32::from(idx));
        slots.extend([(reg, (slot, width))]);
    }
}

pub const fn smem_load_dwords(op: u8) -> u8 {
    match op {
        0x00 | 0x08 => 1,
        0x01 | 0x09 => 2,
        0x02 | 0x0A => 4,
        0x03 | 0x0B => 8,
        0x04 | 0x0C => 16,
        _ => 0,
    }
}

pub(crate) const fn sop1_is_64bit(op: u8) -> bool {
    matches!(
        op,
        SOP1_OP_MOV_B64
            | SOP1_OP_CMOV_B64
            | SOP1_OP_NOT_B64
            | SOP1_OP_WQM_B64
            | SOP1_OP_BITSET0_B64
            | SOP1_OP_BITSET1_B64
            | SOP1_OP_BITREPLICATE_B64_B32
            | SOP1_OP_GETPC_B64
            | SOP1_OP_SETPC_B64
            | SOP1_OP_SWAPPC_B64
            | SOP1_OP_ANDN1_WREXEC_B64
            | SOP1_OP_ANDN2_WREXEC_B64
            | SOP1_OP_AND_SAVEEXEC_B64..=SOP1_OP_XNOR_SAVEEXEC_B64
    )
}

pub(crate) const fn sop2_is_64bit(op: u8) -> bool {
    matches!(
        op,
        SOP2_OP_CSELECT_B64
            | SOP2_OP_LSHL_B64
            | SOP2_OP_LSHR_B64
            | SOP2_OP_ASHR_I64
            | SOP2_OP_BFE_U64
            | SOP2_OP_BFE_I64
    ) || (matches!(op, SOP2_OP_AND_B32..=SOP2_OP_XNOR_B64) && (op & 1) == 1)
}

pub(crate) const fn sop1_src_width(op: u8) -> u8 {
    if matches!(
        op,
        SOP1_OP_BITSET0_B64 | SOP1_OP_BITSET1_B64 | SOP1_OP_BITREPLICATE_B64_B32
    ) {
        1
    } else if matches!(
        op,
        SOP1_OP_BC0_I32_B64
            | SOP1_OP_BC1_I32_B64
            | SOP1_OP_FF0_I32_B64
            | SOP1_OP_FF1_I32_B64
            | SOP1_OP_FLBIT_I32_B64
            | SOP1_OP_FLBIT_I32_I64
    ) || sop1_is_64bit(op)
    {
        2
    } else {
        1
    }
}

pub(crate) const fn sop2_src_widths(op: u8) -> (u8, u8) {
    let wide = sop2_is_64bit(op);
    let w0 = if wide { 2 } else { 1 };
    let w1 = if wide
        && !matches!(
            op,
            SOP2_OP_LSHL_B64
                | SOP2_OP_LSHR_B64
                | SOP2_OP_ASHR_I64
                | SOP2_OP_BFE_U64
                | SOP2_OP_BFE_I64
        ) {
        2
    } else {
        1
    };
    (w0, w1)
}

const fn src_reads_range(src: SrcOperand, width: u8, start: u8, end: u8) -> bool {
    match src {
        SrcOperand::Sgpr(reg) => ranges_overlap(reg, reg.saturating_add(width), start, end),
        SrcOperand::Sdwa(ctrl) => src_reads_range(ctrl.src0.to_src_operand(), width, start, end),
        _ => false,
    }
}

const fn sdst_in_range(dst: ScalarDst, width: u8, start: u8, end: u8) -> bool {
    match dst {
        ScalarDst::Sgpr(reg) => ranges_overlap(reg, reg.saturating_add(width), start, end),
        _ => false,
    }
}

pub(crate) const fn inst_resource_descriptor_range(kind: &Gfx10InstKind) -> Option<(u8, u8)> {
    match kind {
        Gfx10InstKind::Smem { op, sbase, .. } if smem_uses_buffer_descriptor(*op) => {
            Some((*sbase, sbase.saturating_add(4)))
        }
        Gfx10InstKind::Mubuf { op, srsrc, .. } if !mubuf_is_cache_op(*op) => {
            Some((*srsrc, srsrc.saturating_add(4)))
        }
        Gfx10InstKind::Mtbuf { srsrc, .. } => Some((*srsrc, srsrc.saturating_add(4))),
        Gfx10InstKind::Mimg {
            op, srsrc, r128, ..
        } => {
            let dwords = mimg_srsrc_dwords(*op, *r128);
            Some((*srsrc, srsrc.saturating_add(dwords)))
        }
        _ => None,
    }
}

pub(crate) const fn inst_uses_resource_descriptor(
    kind: &Gfx10InstKind,
    start: u8,
    end: u8,
) -> bool {
    match inst_resource_descriptor_range(kind) {
        Some((r_start, r_end)) => ranges_overlap(r_start, r_end, start, end),
        None => false,
    }
}

const fn inst_matches_resource_descriptor_base(kind: &Gfx10InstKind, dst: u8) -> bool {
    match inst_resource_descriptor_range(kind) {
        Some((r_start, _)) => r_start == dst,
        None => false,
    }
}

const fn inst_uses_sampler_descriptor(kind: &Gfx10InstKind, dst: u8, dwords: u8) -> bool {
    matches!(
        kind,
        Gfx10InstKind::Mimg { op, ssamp, .. }
            if mimg_uses_sampler(*op)
                && *ssamp >= dst
                && *ssamp < dst.saturating_add(dwords)
                && (*ssamp - dst).is_multiple_of(4)
    )
}

pub(crate) fn inst_reads_scalar_range(
    kind: &Gfx10InstKind,
    wave_size: WaveSize,
    start: u8,
    end: u8,
) -> bool {
    match kind {
        Gfx10InstKind::Sopc { op, src0, src1 } => {
            let is_cmp64 = matches!(*op, SOPC_OP_CMP_EQ_U64 | SOPC_OP_CMP_LG_U64);
            let w0 = if is_cmp64 || matches!(*op, SOPC_OP_BITCMP0_B64 | SOPC_OP_BITCMP1_B64) {
                2
            } else {
                1
            };
            let w1 = if is_cmp64 { 2 } else { 1 };
            src_reads_range(*src0, w0, start, end) || src_reads_range(*src1, w1, start, end)
        }
        Gfx10InstKind::Sop1 { op, sdst, src0 } => {
            let dst_width = if sop1_is_64bit(*op) { 2 } else { 1 };
            let src_width = sop1_src_width(*op);
            let reads_src0 =
                *op != SOP1_OP_GETPC_B64 && src_reads_range(*src0, src_width, start, end);
            let reads_sdst = matches!(
                *op,
                SOP1_OP_CMOV_B32
                    | SOP1_OP_CMOV_B64
                    | SOP1_OP_BITSET0_B32
                    | SOP1_OP_BITSET0_B64
                    | SOP1_OP_BITSET1_B32
                    | SOP1_OP_BITSET1_B64
            ) && sdst_in_range(*sdst, dst_width, start, end);
            reads_src0 || reads_sdst
        }
        Gfx10InstKind::Sopk { op, sdst, .. } => {
            !matches!(
                *op,
                SOPK_OP_MOVK_I32
                    | SOPK_OP_GETREG_B32
                    | SOPK_OP_SETREG_IMM32_B32
                    | SOPK_OP_WAITCNT_VSCNT
            ) && sdst_in_range(*sdst, 1, start, end)
        }
        Gfx10InstKind::Sop2 { op, src0, src1, .. } => {
            let (w0, w1) = sop2_src_widths(*op);
            src_reads_range(*src0, w0, start, end) || src_reads_range(*src1, w1, start, end)
        }
        Gfx10InstKind::Vop {
            op,
            src0,
            src1,
            src2,
            ..
        } => {
            let (w0, w1, w2) = vop_src_widths(*op, wave_size_lane_dwords(wave_size));
            (vop_src_count(*op) >= 1 && src_reads_range(*src0, w0, start, end))
                || src1.is_some_and(|s| src_reads_range(s, w1, start, end))
                || src2.is_some_and(|s| src_reads_range(s, w2, start, end))
        }
        Gfx10InstKind::Vop3p {
            src0, src1, src2, ..
        } => {
            src_reads_range(*src0, 1, start, end)
                || src_reads_range(*src1, 1, start, end)
                || src2.is_some_and(|s| src_reads_range(s, 1, start, end))
        }
        Gfx10InstKind::Smem {
            op, sbase, soffset, ..
        } => {
            if smem_is_cache_op(*op) {
                return false;
            }
            let reads_soffset = *soffset != SMEM_SOFFSET_NULL
                && usize::from(*soffset) < GFX10_SGPR_COUNT
                && ranges_overlap(*soffset, soffset.saturating_add(1), start, end);
            let reads_sbase = (0x00..=0x04).contains(op)
                && ranges_overlap(*sbase, sbase.saturating_add(2), start, end);
            reads_soffset || reads_sbase
        }
        Gfx10InstKind::Mubuf { op, soffset, .. } => {
            !mubuf_is_cache_op(*op) && src_reads_range(*soffset, 1, start, end)
        }
        Gfx10InstKind::Mtbuf { soffset, .. } => src_reads_range(*soffset, 1, start, end),
        Gfx10InstKind::Flat { segment, saddr, .. } => {
            *segment != FlatSegment::Flat
                && usize::from(*saddr) < GFX10_SGPR_COUNT
                && ranges_overlap(*saddr, saddr.saturating_add(2), start, end)
        }
        _ => false,
    }
}

pub fn inst_written_sgpr_range(kind: &Gfx10InstKind, wave_size: WaveSize) -> Option<(u8, u8)> {
    let (dst, width) = match kind {
        Gfx10InstKind::Sop1 { op, sdst, .. } if *op != SOP1_OP_SETPC_B64 => {
            (*sdst, if sop1_is_64bit(*op) { 2 } else { 1 })
        }
        Gfx10InstKind::Sop2 { op, sdst, .. } => (*sdst, if sop2_is_64bit(*op) { 2 } else { 1 }),
        Gfx10InstKind::Sopk { op, sdst, .. }
            if matches!(
                *op,
                SOPK_OP_MOVK_I32
                    | SOPK_OP_CMOVK_I32
                    | SOPK_OP_ADDK_I32
                    | SOPK_OP_MULK_I32
                    | SOPK_OP_GETREG_B32
            ) =>
        {
            (*sdst, 1)
        }
        Gfx10InstKind::Smem { op, sdata, .. } => (*sdata, smem_load_dwords(*op)),
        Gfx10InstKind::Vop { op, sdst, .. } => {
            let dst = (*sdst)?;
            let width = if matches!(*op, VOP_READFIRSTLANE_B32 | VOP3_READLANE_B32) {
                1
            } else {
                wave_size_lane_dwords(wave_size)
            };
            (dst, width)
        }
        _ => return None,
    };
    match dst {
        ScalarDst::Sgpr(reg) if width > 0 => Some((reg, reg.saturating_add(width))),
        _ => None,
    }
}

fn inst_writes_sgpr_range(kind: &Gfx10InstKind, wave_size: WaveSize, start: u8, end: u8) -> bool {
    inst_written_sgpr_range(kind, wave_size)
        .is_some_and(|(w_start, w_end)| ranges_overlap(w_start, w_end, start, end))
}

#[must_use]
pub fn find_descriptor_fetch_pcs(program: &DecodedProgram) -> HashMap<usize, DescriptorFetchKind> {
    let mut fetch_pcs = HashMap::new();
    for (idx, inst) in program.instructions.iter().enumerate() {
        let Gfx10InstKind::Smem {
            op,
            sdata: ScalarDst::Sgpr(dst),
            soffset,
            offset,
            ..
        } = &inst.kind
        else {
            continue;
        };
        let dwords = match *op {
            0x02 => 4u8,
            0x03 => 8u8,
            0x04 => 16u8,
            _ => continue,
        };
        if *soffset != SMEM_SOFFSET_NULL {
            continue;
        }
        let Ok(byte_offset) = u32::try_from(*offset) else {
            continue;
        };
        let end = dst.saturating_add(dwords);
        let mut used_as_resource = false;
        let mut used_as_sampler = false;
        let mut used_as_scalar_data = false;
        for later in &program.instructions[idx + 1..] {
            if inst_matches_resource_descriptor_base(&later.kind, *dst) {
                used_as_resource = true;
            }
            if inst_uses_sampler_descriptor(&later.kind, *dst, dwords) {
                used_as_sampler = true;
            }
            if inst_reads_scalar_range(&later.kind, program.wave_size, *dst, end) {
                used_as_scalar_data = true;
                break;
            }
            if inst_writes_sgpr_range(&later.kind, program.wave_size, *dst, end) {
                break;
            }
        }
        if used_as_scalar_data {
            continue;
        }
        let fetch_kind = if used_as_sampler && !used_as_resource {
            byte_offset
                .is_multiple_of(SAMPLER_SLOT_STRIDE_BYTES)
                .then_some(DescriptorFetchKind::Sampler16)
        } else if used_as_resource {
            (dwords <= 8 && byte_offset.is_multiple_of(DESCRIPTOR_SLOT_STRIDE_BYTES))
                .then_some(DescriptorFetchKind::Resource32)
        } else {
            None
        };
        if let Some(kind) = fetch_kind {
            fetch_pcs.extend([(inst.pc, kind)]);
        }
    }
    fetch_pcs
}
