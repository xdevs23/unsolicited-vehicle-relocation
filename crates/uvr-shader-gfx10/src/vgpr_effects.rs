// SPDX-License-Identifier: MIT

use uvr_shader_core::ScalarType;

use crate::decoder_inst::{FlatSegment, Gfx10InstKind, VintrpF16Op};
use crate::decoder_six::expected_mimg_addr_count;
use crate::descriptor_track::{
    DS_OP_BPERMUTE_B32, DS_OP_SWIZZLE_B32, GFX10_SGPR_COUNT, mubuf_is_cache_op, ranges_overlap,
};
use crate::lift_ds_sub_dword::{
    FLAT_OP_LOAD_SHORT_D16_HI, FLAT_OP_LOAD_UBYTE, FLAT_OP_LOAD_UBYTE_D16,
};
use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, VOP_ADD_CO_CI_U32,
    VOP_CNDMASK_B32, VOP_CVT_F32_F64, VOP_CVT_F64_F32, VOP_FMAC_F16, VOP_FMAC_F32,
    VOP_FMAC_LEGACY_F32, VOP_MAC_F32, VOP_MOVRELD_B32, VOP_MOVRELS_B32, VOP_MOVRELSD_B32, VOP_NOP,
    VOP_READFIRSTLANE_B32, VOP_SUB_CO_CI_U32, VOP_SUBREV_CO_CI_U32, VOP_SWAP_B32, VOP2_BASE,
    VOP3_ASHRREV_I64, VOP3_LSHLREV_B64, VOP3_LSHRREV_B16, VOP3_LSHRREV_B64, VOP3_MAD_U64_U32,
    VOP3_MAX3_F16, VOP3_MAX3_I16, VOP3_MAX3_U16, VOP3_MED3_F16, VOP3_MED3_I16, VOP3_MED3_U16,
    VOP3_MIN3_F16, VOP3_MIN3_I16, VOP3_MIN3_U16, VOP3_READLANE_B32, VOP3_WRITELANE_B32,
    VOP3P_FMA_MIXHI_F16, VOP3P_FMA_MIXLO_F16, VopcKind, decode_vopc_op,
};
use crate::operand::{SdwaDstUnused, SdwaSel, SrcOperand};
use crate::vop_arity::vop_src_count;

pub(crate) const fn vop_src_widths(op: u16, lane_width: u8) -> (u8, u8, u8) {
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
        0x04 | 0x18..=0x1C | 0x30 | 0x32..=0x3D | 0x4D | 0x4E => 1,
        0x05 | 0x1D | 0x31 | 0x4C | 0x50 | 0x52..=0x5D | 0x6D | 0x6E => 2,
        0x06 | 0x1F => 3,
        0x07 | 0x1E | 0x51 | 0x6C => 4,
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
        0x18..=0x1C | 0x30 | 0x32..=0x3D | 0x3F | 0x40 => 1,
        0x1D | 0x31 | 0x3E | 0x50 | 0x52..=0x5D | 0x5F | 0x60 => 2,
        0x1F => 3,
        0x1E | 0x51 | 0x5E => 4,
        _ => 0,
    }
}

const fn ds_data0_width(op: u8) -> u8 {
    match op {
        0x00..=0x13 | 0x1E | 0x1F | 0x20..=0x33 | 0xA0 | 0xA1 | DS_OP_BPERMUTE_B32 => 1,
        0x40..=0x53 | 0x60..=0x73 => 2,
        0xDE => 3,
        0xDF => 4,
        _ => 0,
    }
}

const fn ds_data1_width(op: u8) -> u8 {
    match op {
        0x0E | 0x0F | 0x10 | 0x30 => 1,
        0x4E | 0x4F | 0x50 | 0x70 => 2,
        _ => 0,
    }
}

const fn vop_writes_partial_half16(op: u16) -> bool {
    matches!(
        op,
        VOP3_MIN3_F16
            | VOP3_MAX3_F16
            | VOP3_MED3_F16
            | VOP3_MIN3_I16
            | VOP3_MIN3_U16
            | VOP3_MAX3_I16
            | VOP3_MAX3_U16
            | VOP3_MED3_I16
            | VOP3_MED3_U16
            | VOP3_LSHRREV_B16
    )
}

pub(crate) const fn inst_is_partial_vgpr_write(kind: &Gfx10InstKind) -> bool {
    match *kind {
        Gfx10InstKind::Vop {
            op,
            src0,
            modifiers,
            ..
        } => {
            if op == VOP3_WRITELANE_B32 {
                return true;
            }
            let sdwa_preserve = matches!(
                src0,
                SrcOperand::Sdwa(ctrl)
                    if matches!(
                        ctrl.dst_ctrl,
                        Some(d)
                            if !matches!(d.dst_sel, SdwaSel::Dword)
                                && matches!(d.dst_unused, SdwaDstUnused::Preserve)
                    )
            );
            sdwa_preserve || (modifiers.opsel & 0x8) != 0 || vop_writes_partial_half16(op)
        }
        Gfx10InstKind::Vop3p { op, .. } => {
            matches!(op, VOP3P_FMA_MIXLO_F16 | VOP3P_FMA_MIXHI_F16)
        }
        Gfx10InstKind::VintrpF16(args) => matches!(args.op, VintrpF16Op::P2),
        Gfx10InstKind::Mubuf { op, .. } | Gfx10InstKind::Flat { op, .. } => {
            matches!(op, FLAT_OP_LOAD_UBYTE_D16..=FLAT_OP_LOAD_SHORT_D16_HI)
        }
        Gfx10InstKind::Ds { op, .. } => matches!(op, 0xA2..=0xA7),
        _ => false,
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
    let (w0, w1, w2) = vop_src_widths(op, 1);
    let reads_movrel = matches!(op, VOP_MOVRELS_B32 | VOP_MOVRELSD_B32)
        && matches!(src0, SrcOperand::Vgpr(base) if vreg >= base);
    let reads_acc = matches!(
        op,
        VOP_MAC_F32
            | VOP_FMAC_F32
            | VOP_FMAC_LEGACY_F32
            | VOP_FMAC_F16
            | VOP_SWAP_B32
            | VOP3_WRITELANE_B32
    ) && vdst == vreg;
    reads_movrel
        || reads_acc
        || (vop_src_count(op) >= 1 && src_reads_vgpr(src0, w0, vreg))
        || src1.is_some_and(|s| src_reads_vgpr(s, w1, vreg))
        || src2.is_some_and(|s| src_reads_vgpr(s, w2, vreg))
}

fn mimg_reads_vgpr(
    op: u8,
    dmask: u8,
    dim: u8,
    vdata: u8,
    vaddrs: &[u8],
    a16: bool,
    vreg: u8,
) -> bool {
    let v_end = vreg.saturating_add(1);
    let reads_addr = if vaddrs.len() > 1 {
        vaddrs.contains(&vreg)
    } else {
        let count = expected_mimg_addr_count(op, dim, a16)
            .and_then(|n| u8::try_from(n).ok())
            .unwrap_or(12);
        vaddrs
            .first()
            .is_some_and(|&base| ranges_overlap(base, base.saturating_add(count), vreg, v_end))
    };
    let data_w = match op {
        0x08 | 0x09 => 4,
        0x10 => {
            if dmask == 0xF {
                4
            } else {
                2
            }
        }
        0x0F | 0x11..=0x1C => {
            if dmask == 0x3 {
                2
            } else {
                1
            }
        }
        _ => 0,
    };
    reads_addr || (data_w > 0 && ranges_overlap(vdata, vdata.saturating_add(data_w), vreg, v_end))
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
            if mubuf_is_cache_op(*op) {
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
            dmask,
            dim,
            vdata,
            vaddrs,
            a16,
            ..
        } => mimg_reads_vgpr(*op, *dmask, *dim, *vdata, vaddrs, *a16, vreg),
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
            let d1_w = ds_data1_width(*op);
            *addr == vreg
                || (d0_w > 0 && ranges_overlap(*data0, data0.saturating_add(d0_w), vreg, v_end))
                || (d1_w > 0 && ranges_overlap(*data1, data1.saturating_add(d1_w), vreg, v_end))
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
    if inst_is_partial_vgpr_write(kind) {
        let v_end = vreg.saturating_add(1);
        match inst_written_vgpr_range(kind) {
            VgprWriteRange::Range(start, count)
                if ranges_overlap(start, start.saturating_add(count), vreg, v_end) =>
            {
                return true;
            }
            VgprWriteRange::FromBase(base) if vreg >= base => return true,
            _ => {}
        }
    }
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
        Gfx10InstKind::Exp {
            en,
            target,
            compr,
            vsrc,
            ..
        } => {
            if *target == 20 && vsrc[0] == vreg {
                true
            } else if *compr {
                (0..2usize).any(|pair| (((*en >> (pair * 2)) & 0x3) != 0) && vsrc[pair] == vreg)
            } else {
                (0..4usize).any(|lane| ((*en >> lane) & 1) != 0 && vsrc[lane] == vreg)
            }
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
        0x00 | FLAT_OP_LOAD_UBYTE..=0x0C | FLAT_OP_LOAD_UBYTE_D16..=FLAT_OP_LOAD_SHORT_D16_HI => 1,
        0x01 | 0x0D => 2,
        0x02 | 0x0F => 3,
        0x03 | 0x0E => 4,
        0x30..=0x3D | 0x4C..=0x4E if glc => 1,
        0x50..=0x5D | 0x6C..=0x6E if glc => 2,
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
        0x36 | DS_OP_SWIZZLE_B32 | 0x39..=0x3C | 0xA2..=0xA7 | DS_OP_BPERMUTE_B32 | 0x20..=0x33 => {
            1
        }
        0x37 | 0x38 | 0x60..=0x73 | 0x76 => 2,
        0xFE => 3,
        0xFF => 4,
        _ => 0,
    }
}

const fn flat_load_width(op: u8, glc: bool) -> u8 {
    match op {
        FLAT_OP_LOAD_UBYTE..=0x0C | FLAT_OP_LOAD_UBYTE_D16..=FLAT_OP_LOAD_SHORT_D16_HI => 1,
        0x0D => 2,
        0x0F => 3,
        0x0E => 4,
        0x30..=0x40 if glc => 1,
        0x50..=0x60 if glc => 2,
        _ => 0,
    }
}

fn mimg_written_vgpr_width(op: u8, dmask: u8, glc: bool, d16: bool) -> u8 {
    match op {
        0x08 | 0x09 => 0,
        0x0F..=0x1C => {
            if !glc {
                0
            } else if (op == 0x10 && dmask == 0xF) || (op != 0x10 && dmask == 0x3) {
                2
            } else {
                1
            }
        }
        MIMG_OP_IMAGE_BVH_INTERSECT_RAY | MIMG_OP_IMAGE_BVH64_INTERSECT_RAY => 4,
        0x40..=0x5F => 4 / (1 + u8::from(d16)),
        _ => {
            let channels = u8::try_from(dmask.count_ones()).unwrap_or(4);
            channels / (1 + u8::from(d16))
        }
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
        Gfx10InstKind::VintrpF16(args) if args.op == VintrpF16Op::P2 => {
            VgprWriteRange::Range(args.vdst, 1)
        }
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
            d16,
            ..
        } => VgprWriteRange::Range(vdata, mimg_written_vgpr_width(op, dmask, glc, d16)),
        Gfx10InstKind::Ds { op, vdst, .. } => VgprWriteRange::Range(vdst, ds_write_dst_width(op)),
        Gfx10InstKind::Flat { op, vdst, glc, .. } => {
            VgprWriteRange::Range(vdst, flat_load_width(op, glc))
        }
        _ => VgprWriteRange::None,
    }
}
