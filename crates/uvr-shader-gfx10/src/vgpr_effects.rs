// SPDX-License-Identifier: MIT

use uvr_shader_core::ScalarType;

use crate::decoder_inst::{FlatSegment, Gfx10InstKind};
use crate::decoder_six::expected_mimg_addr_count;
use crate::descriptor_track::{GFX10_SGPR_COUNT, ranges_overlap};
use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, VOP_CVT_F32_F64,
    VOP_CVT_F64_F32, VOP_FMAC_F16, VOP_FMAC_F32, VOP_FMAC_LEGACY_F32, VOP_MAC_F32, VOP_MOVRELD_B32,
    VOP_MOVRELS_B32, VOP_MOVRELSD_B32, VOP_NOP, VOP_READFIRSTLANE_B32, VOP_SWAP_B32, VOP2_BASE,
    VOP3_ASHRREV_I64, VOP3_LSHLREV_B64, VOP3_LSHRREV_B64, VOP3_MAD_U64_U32, VOP3_READLANE_B32,
    VopcKind, decode_vopc_op,
};
use crate::operand::SrcOperand;
use crate::vop_arity::vop_src_count;

const fn src_reads_vgpr(src: SrcOperand, width: u8, vreg: u8) -> bool {
    match src {
        SrcOperand::Vgpr(reg) => {
            ranges_overlap(reg, reg.saturating_add(width), vreg, vreg.saturating_add(1))
        }
        SrcOperand::Dpp16(ctrl) => ctrl.src0 == vreg,
        SrcOperand::Dpp8(ctrl) => ctrl.src0 == vreg,
        SrcOperand::Sdwa(ctrl) => src_reads_vgpr(ctrl.src0.to_src_operand(), width, vreg),
        _ => false,
    }
}

const fn mubuf_store_width(op: u8) -> u8 {
    match op {
        0x04 | 0x18..=0x1C | 0x30 | 0x32..=0x3D => 1,
        0x05 | 0x1D | 0x31 => 2,
        0x06 | 0x1F => 3,
        0x07 | 0x1E => 4,
        _ => 0,
    }
}

const fn mtbuf_store_width(op: u8) -> u8 {
    match op {
        4 | 12 => 1,
        5 | 13 => 2,
        6 | 14 => 3,
        7 | 15 => 4,
        _ => 0,
    }
}

const fn flat_store_width(op: u8) -> u8 {
    match op {
        0x18..=0x1C | 0x30 | 0x32..=0x40 => 1,
        0x1D | 0x31 => 2,
        0x1F => 3,
        0x1E => 4,
        _ => 0,
    }
}

const fn ds_data0_width(op: u8) -> u8 {
    match op {
        0x00..=0x13 | 0x1E | 0x1F | 0x20..=0x33 | 0xA0 | 0xA1 | 0xB3 => 1,
        0x4D => 2,
        0xDE => 3,
        0xDF => 4,
        _ => 0,
    }
}

fn vop_reads_vgpr(
    op: u16,
    vdst: u8,
    src0: SrcOperand,
    src1: Option<SrcOperand>,
    src2: Option<SrcOperand>,
    vreg: u8,
) -> bool {
    let (w0, w1, w2) = if op < VOP2_BASE {
        match decode_vopc_op(op.to_le_bytes()[0]) {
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
        }
    } else {
        (
            if op == VOP_CVT_F32_F64 { 2 } else { 1 },
            if matches!(op, VOP3_LSHLREV_B64 | VOP3_LSHRREV_B64 | VOP3_ASHRREV_I64) {
                2
            } else {
                1
            },
            if op == VOP3_MAD_U64_U32 { 2 } else { 1 },
        )
    };
    let reads_movrel = matches!(op, VOP_MOVRELS_B32 | VOP_MOVRELSD_B32)
        && matches!(src0, SrcOperand::Vgpr(base) if vreg >= base);
    let reads_acc = matches!(
        op,
        VOP_MAC_F32 | VOP_FMAC_F32 | VOP_FMAC_LEGACY_F32 | VOP_FMAC_F16 | VOP_SWAP_B32
    ) && vdst == vreg;
    reads_movrel
        || reads_acc
        || (vop_src_count(op) >= 1 && src_reads_vgpr(src0, w0, vreg))
        || src1.is_some_and(|s| src_reads_vgpr(s, w1, vreg))
        || src2.is_some_and(|s| src_reads_vgpr(s, w2, vreg))
}

fn mem_inst_reads_vgpr(kind: &Gfx10InstKind, vreg: u8) -> bool {
    let v_end = vreg.saturating_add(1);
    match kind {
        Gfx10InstKind::Mubuf {
            op,
            vdata,
            vaddr,
            offen,
            idxen,
            ..
        } => {
            if matches!(*op, 0x71 | 0x72) {
                return false;
            }
            let addr_w = u8::from(*offen) + u8::from(*idxen);
            let data_w = mubuf_store_width(*op);
            (addr_w > 0 && ranges_overlap(*vaddr, vaddr.saturating_add(addr_w), vreg, v_end))
                || (data_w > 0 && ranges_overlap(*vdata, vdata.saturating_add(data_w), vreg, v_end))
        }
        Gfx10InstKind::Mtbuf {
            op,
            vdata,
            vaddr,
            offen,
            idxen,
            ..
        } => {
            let addr_w = u8::from(*offen) + u8::from(*idxen);
            let data_w = mtbuf_store_width(*op);
            (addr_w > 0 && ranges_overlap(*vaddr, vaddr.saturating_add(addr_w), vreg, v_end))
                || (data_w > 0 && ranges_overlap(*vdata, vdata.saturating_add(data_w), vreg, v_end))
        }
        Gfx10InstKind::Mimg {
            op,
            dim,
            vdata,
            vaddrs,
            a16,
            ..
        } => {
            let reads_addr = if vaddrs.len() > 1 {
                vaddrs.contains(&vreg)
            } else {
                let count = expected_mimg_addr_count(*op, *dim, *a16)
                    .and_then(|n| u8::try_from(n).ok())
                    .unwrap_or(12);
                vaddrs.first().is_some_and(|&base| {
                    ranges_overlap(base, base.saturating_add(count), vreg, v_end)
                })
            };
            let data_w = match *op {
                0x08 | 0x09 => 4,
                0x10 => 2,
                0x0F | 0x11..=0x1C => 1,
                _ => 0,
            };
            reads_addr
                || (data_w > 0 && ranges_overlap(*vdata, vdata.saturating_add(data_w), vreg, v_end))
        }
        Gfx10InstKind::Ds {
            op,
            addr,
            data0,
            data1,
            ..
        } => {
            if *op == 0x14 {
                return false;
            }
            let d0_w = ds_data0_width(*op);
            let reads_d1 = matches!(*op, 0x0E | 0x0F | 0x10 | 0x30);
            *addr == vreg
                || (d0_w > 0 && ranges_overlap(*data0, data0.saturating_add(d0_w), vreg, v_end))
                || (reads_d1 && *data1 == vreg)
        }
        Gfx10InstKind::Flat {
            segment,
            op,
            addr,
            data,
            saddr,
            ..
        } => {
            let addr_w =
                if *segment == FlatSegment::Global && usize::from(*saddr) < GFX10_SGPR_COUNT {
                    1
                } else {
                    2
                };
            let data_w = flat_store_width(*op);
            ranges_overlap(*addr, addr.saturating_add(addr_w), vreg, v_end)
                || (data_w > 0 && ranges_overlap(*data, data.saturating_add(data_w), vreg, v_end))
        }
        _ => false,
    }
}

pub(crate) fn inst_reads_vgpr(kind: &Gfx10InstKind, vreg: u8) -> bool {
    match kind {
        Gfx10InstKind::Vop {
            op,
            vdst,
            src0,
            src1,
            src2,
            ..
        } => vop_reads_vgpr(*op, *vdst, *src0, *src1, *src2, vreg),
        Gfx10InstKind::Vop3p {
            src0, src1, src2, ..
        } => {
            src_reads_vgpr(*src0, 1, vreg)
                || src_reads_vgpr(*src1, 1, vreg)
                || src2.is_some_and(|s| src_reads_vgpr(s, 1, vreg))
        }
        Gfx10InstKind::Vintrp { vsrc, .. } => *vsrc == vreg,
        Gfx10InstKind::Exp { en, vsrc, .. } => {
            (0..4usize).any(|lane| ((*en >> lane) & 1) != 0 && vsrc[lane] == vreg)
        }
        _ => mem_inst_reads_vgpr(kind, vreg),
    }
}

pub(crate) enum VgprWriteRange {
    None,
    Range(u8, u8),
    FromBase(u8),
}

const fn mubuf_load_width(op: u8, glc: bool) -> u8 {
    match op {
        0x00 | 0x08..=0x0C | 0x20..=0x25 => 1,
        0x01 | 0x0D => 2,
        0x02 | 0x0F => 3,
        0x03 | 0x0E => 4,
        0x30..=0x3D if glc => 1,
        _ => 0,
    }
}

const fn mtbuf_load_width(op: u8) -> u8 {
    match op {
        0 | 8 => 1,
        1 | 9 => 2,
        2 | 10 => 3,
        3 | 11 => 4,
        _ => 0,
    }
}

const fn ds_write_dst_width(op: u8) -> u8 {
    match op {
        0x36 | 0x35 | 0x39..=0x3C | 0xA2..=0xA7 | 0xB3 | 0x20..=0x33 => 1,
        0x37 | 0x38 | 0x76 => 2,
        0xFE => 3,
        0xFF => 4,
        _ => 0,
    }
}

const fn flat_load_width(op: u8, glc: bool) -> u8 {
    match op {
        0x08..=0x0C | 0x20..=0x25 => 1,
        0x0D => 2,
        0x0F => 3,
        0x0E => 4,
        0x30..=0x40 if glc => 1,
        _ => 0,
    }
}

pub(crate) fn inst_written_vgpr_range(kind: &Gfx10InstKind) -> VgprWriteRange {
    match *kind {
        Gfx10InstKind::Vop { op, vdst, .. } => {
            if op < VOP2_BASE || matches!(op, VOP_NOP | VOP_READFIRSTLANE_B32 | VOP3_READLANE_B32) {
                return VgprWriteRange::None;
            }
            if matches!(op, VOP_MOVRELD_B32 | VOP_MOVRELSD_B32) {
                return VgprWriteRange::FromBase(vdst);
            }
            let width = if matches!(
                op,
                VOP_CVT_F64_F32
                    | VOP3_LSHLREV_B64
                    | VOP3_LSHRREV_B64
                    | VOP3_ASHRREV_I64
                    | VOP3_MAD_U64_U32
            ) {
                2
            } else {
                1
            };
            VgprWriteRange::Range(vdst, width)
        }
        Gfx10InstKind::Vop3p { vdst, .. } | Gfx10InstKind::Vintrp { vdst, .. } => {
            VgprWriteRange::Range(vdst, 1)
        }
        Gfx10InstKind::VintrpF16(args) => VgprWriteRange::Range(args.vdst, 1),
        Gfx10InstKind::Mubuf { op, vdata, glc, .. } => {
            VgprWriteRange::Range(vdata, mubuf_load_width(op, glc))
        }
        Gfx10InstKind::Mtbuf { op, vdata, .. } => {
            VgprWriteRange::Range(vdata, mtbuf_load_width(op))
        }
        Gfx10InstKind::Mimg {
            op,
            dmask,
            vdata,
            glc,
            ..
        } => {
            let width = match op {
                0x08 | 0x09 => 0,
                0x0F..=0x1C => u8::from(glc),
                MIMG_OP_IMAGE_BVH_INTERSECT_RAY
                | MIMG_OP_IMAGE_BVH64_INTERSECT_RAY
                | 0x40..=0x5F => 4,
                _ => u8::try_from(dmask.count_ones()).unwrap_or(4).max(1),
            };
            VgprWriteRange::Range(vdata, width)
        }
        Gfx10InstKind::Ds { op, vdst, .. } => VgprWriteRange::Range(vdst, ds_write_dst_width(op)),
        Gfx10InstKind::Flat { op, vdst, glc, .. } => {
            VgprWriteRange::Range(vdst, flat_load_width(op, glc))
        }
        _ => VgprWriteRange::None,
    }
}
