// SPDX-License-Identifier: MIT

use uvr_shader_core::ShaderError;

use crate::decoder::{FlatSegment, Gfx10InstKind, VintrpF16Args, VintrpF16Op, WordCursor};
use crate::opcodes::{
    MIMG_OP_IMAGE_BVH_INTERSECT_RAY, MIMG_OP_IMAGE_BVH64_INTERSECT_RAY, VOP_READFIRSTLANE_B32,
    VOP_SWAP_B32, VOP2_BASE, VOP3_INTERP_P1LL_F16, VOP3_INTERP_P1LV_F16, VOP3_INTERP_P2_F16,
    VOP3_READLANE_B32, is_vop3b_opcode, vopc_writes_exec,
};
use crate::operand::{
    OutputModifier, SRC_LITERAL, ScalarDst, SrcModifiers, SrcOperand, Vop3Modifiers, decode_sdst,
    decode_src9, field_u8, field_u16,
};
use crate::vop_arity::{vop_src_count, vop3p_src_count};

fn signed_21(raw: u32) -> i32 {
    let masked = raw & 0x001F_FFFF;
    let shifted = (masked << 11).to_le_bytes();
    i32::from_le_bytes(shifted) >> 11
}

fn signed_12(raw: u32) -> i16 {
    let masked = (raw & 0x0FFF).to_le_bytes();
    let val = u16::from_le_bytes([masked[0], masked[1]]);
    i16::from_le_bytes((val << 4).to_le_bytes()) >> 4
}

pub(crate) const fn expected_mimg_addr_count(op: u8, dim: u8, a16: bool) -> Option<usize> {
    if op == 0x0E {
        return Some(1);
    }
    if op == MIMG_OP_IMAGE_BVH_INTERSECT_RAY {
        return Some(if a16 { 8 } else { 11 });
    }
    if op == MIMG_OP_IMAGE_BVH64_INTERSECT_RAY {
        return Some(if a16 { 9 } else { 12 });
    }
    let base: usize = match dim {
        0 => 1,
        1 | 4 => 2,
        2 | 3 | 5 | 6 => 3,
        7 => 4,
        _ => return None,
    };
    let grad_dims: usize = match dim {
        0 | 4 => 1,
        2 => 3,
        _ => 2,
    };
    if op == 0x60 {
        let lod_dims: usize = match dim {
            0 | 4 => 1,
            2 | 3 => 3,
            _ => 2,
        };
        return Some(if a16 { lod_dims.div_ceil(2) } else { lod_dims });
    }
    let extra: usize = match op {
        0x00 | 0x08 | 0x0F..=0x1C | 0x80 => 0,
        0x01 | 0x09 => 1,
        0x20..=0x5F => {
            let is_gather = op >= 0x40;
            let sub = op & 0x07;
            if is_gather && matches!(sub, 2 | 3) {
                return None;
            }
            let has_o = if (op & 0x10) != 0 { 1 } else { 0 };
            let has_c = if (op & 0x08) != 0 { 1 } else { 0 };
            let sub_extra = match sub {
                0 | 7 => 0,
                1 | 4 | 5 => 1,
                6 => 2,
                2 => 2 * grad_dims,
                3 => 2 * grad_dims + 1,
                _ => return None,
            };
            has_o + has_c + sub_extra
        }
        _ => return None,
    };
    let total = base + extra;
    Some(if a16 { total.div_ceil(2) } else { total })
}

fn decode_vop3_vintrp_f16(
    op: u16,
    w0: u32,
    w1: u32,
    pc: usize,
) -> Result<Option<Gfx10InstKind>, ShaderError> {
    let Some(interp_op) = (match op {
        VOP3_INTERP_P1LL_F16 => Some(VintrpF16Op::P1ll),
        VOP3_INTERP_P1LV_F16 => Some(VintrpF16Op::P1lv),
        VOP3_INTERP_P2_F16 => Some(VintrpF16Op::P2),
        _ => None,
    }) else {
        return Ok(None);
    };
    let abs_bits = field_u8(w0, 8, 0x7);
    let neg_bits = field_u8(w1, 29, 0x7);
    if abs_bits != 0 || neg_bits != 0 {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: u32::from(op),
            offset: pc,
        });
    }
    let s1 = field_u16(w1, 9, 0x1FF);
    let vsrc = s1.checked_sub(256).and_then(|v| u8::try_from(v).ok());
    Ok(Some(Gfx10InstKind::VintrpF16(VintrpF16Args {
        op: interp_op,
        vdst: field_u8(w0, 0, 0xFF),
        vsrc,
        attr: field_u8(w1, 0, 0x3F),
        attr_chan: field_u8(w1, 6, 0x3),
        high: ((w1 >> 8) & 1) != 0,
        dst_hi: ((w0 >> 14) & 1) != 0,
        clamp: ((w0 >> 15) & 1) != 0,
        omod: OutputModifier::from_bits(field_u8(w1, 27, 0x3)),
    })))
}

fn decode_vop3(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    let op = field_u16(w0, 16, 0x3FF);
    if op == VOP_SWAP_B32 {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: w0,
            offset: pc,
        });
    }
    let w1 = cursor.read_word()?;
    if let Some(inst) = decode_vop3_vintrp_f16(op, w0, w1, pc)? {
        return Ok(inst);
    }
    let arity = vop_src_count(op);
    let s0 = field_u16(w1, 0, 0x1FF);
    let s1 = field_u16(w1, 9, 0x1FF);
    let s2 = field_u16(w1, 18, 0x1FF);
    let needs_lit = s0 == SRC_LITERAL || s1 == SRC_LITERAL || s2 == SRC_LITERAL;
    let lit = if needs_lit {
        Some(cursor.read_word()?)
    } else {
        None
    };

    let vop3b = is_vop3b_opcode(op);
    let vdst = field_u8(w0, 0, 0xFF);
    let sdst = if op < VOP2_BASE {
        let op_u8 = u8::try_from(op).unwrap_or(0);
        if vopc_writes_exec(op_u8) {
            None
        } else {
            Some(decode_sdst(field_u8(w0, 0, 0x7F), w0, pc)?)
        }
    } else if op == VOP3_READLANE_B32 || op == VOP_READFIRSTLANE_B32 {
        Some(decode_sdst(field_u8(w0, 0, 0x7F), w0, pc)?)
    } else if vop3b {
        Some(decode_sdst(field_u8(w0, 8, 0x7F), w0, pc)?)
    } else {
        None
    };

    let abs_bits = if vop3b { 0 } else { field_u8(w0, 8, 0x7) };
    let neg_bits = field_u8(w1, 29, 0x7);
    let modifiers = Vop3Modifiers {
        src: [
            SrcModifiers {
                abs: (abs_bits & 1) != 0,
                neg: (neg_bits & 1) != 0,
            },
            SrcModifiers {
                abs: (abs_bits & 2) != 0,
                neg: (neg_bits & 2) != 0,
            },
            SrcModifiers {
                abs: (abs_bits & 4) != 0,
                neg: (neg_bits & 4) != 0,
            },
        ],
        clamp: ((w0 >> 15) & 1) != 0,
        omod: OutputModifier::from_bits(field_u8(w1, 27, 0x3)),
        opsel: if vop3b { 0 } else { field_u8(w0, 11, 0xF) },
    };

    let src0 = if arity >= 1 {
        decode_src9(s0, lit, false, w0, pc)?
    } else {
        SrcOperand::Null
    };
    let src1 = (arity >= 2)
        .then(|| decode_src9(s1, lit, false, w0, pc))
        .transpose()?;
    let src2 = (arity >= 3)
        .then(|| decode_src9(s2, lit, false, w0, pc))
        .transpose()?;

    Ok(Gfx10InstKind::Vop {
        op,
        vdst,
        sdst,
        src0,
        src1,
        src2,
        literal: lit,
        modifiers,
    })
}

fn decode_vop3p(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    if field_u8(w0, 23, 0x7) != 0 {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: w0,
            offset: pc,
        });
    }
    let op = field_u8(w0, 16, 0x7F);
    let arity = vop3p_src_count(op);
    let w1 = cursor.read_word()?;
    let s0 = field_u16(w1, 0, 0x1FF);
    let s1 = field_u16(w1, 9, 0x1FF);
    let s2 = field_u16(w1, 18, 0x1FF);
    let needs_lit = s0 == SRC_LITERAL || s1 == SRC_LITERAL || s2 == SRC_LITERAL;
    let lit = if needs_lit {
        Some(cursor.read_word()?)
    } else {
        None
    };
    let opsel_hi = field_u8(w1, 27, 0x3) | (field_u8(w0, 14, 0x1) << 2);
    let src2 = (arity >= 3)
        .then(|| decode_src9(s2, lit, false, w0, pc))
        .transpose()?;
    Ok(Gfx10InstKind::Vop3p {
        op,
        vdst: field_u8(w0, 0, 0xFF),
        src0: decode_src9(s0, lit, false, w0, pc)?,
        src1: decode_src9(s1, lit, false, w0, pc)?,
        src2,
        clamp: ((w0 >> 15) & 1) != 0,
        opsel: field_u8(w0, 11, 0x7),
        opsel_hi,
        neg: field_u8(w1, 29, 0x7),
        neg_hi: field_u8(w0, 8, 0x7),
    })
}

fn decode_mimg(cursor: &mut WordCursor<'_>, w0: u32) -> Result<Gfx10InstKind, ShaderError> {
    let w1 = cursor.read_word()?;
    let op = field_u8(w0, 18, 0x7F) | (field_u8(w0, 0, 0x1) << 7);
    let dim = field_u8(w0, 3, 0x7);
    let a16 = ((w1 >> 30) & 1) != 0;
    let d16 = ((w1 >> 31) & 1) != 0;
    let nsa_dwords = usize::from(field_u8(w0, 1, 0x3));
    let mut vaddrs = vec![field_u8(w1, 0, 0xFF)];
    for _ in 0..nsa_dwords {
        let extra = cursor.read_word()?;
        vaddrs.extend_from_slice(&extra.to_le_bytes());
    }
    if nsa_dwords > 0
        && let Some(exact_len) = expected_mimg_addr_count(op, dim, a16)
    {
        vaddrs.truncate(exact_len);
    }
    Ok(Gfx10InstKind::Mimg {
        op,
        dmask: field_u8(w0, 8, 0xF),
        dim,
        vdata: field_u8(w1, 8, 0xFF),
        vaddrs,
        srsrc: field_u8(w1, 16, 0x1F) * 4,
        ssamp: field_u8(w1, 21, 0x1F) * 4,
        r128: ((w0 >> 15) & 1) != 0,
        unorm: ((w0 >> 12) & 1) != 0,
        glc: ((w0 >> 13) & 1) != 0,
        a16,
        d16,
    })
}

fn decode_smem(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    let w1 = cursor.read_word()?;
    let sdata: ScalarDst = decode_sdst(field_u8(w0, 6, 0x7F), w0, pc)?;
    Ok(Gfx10InstKind::Smem {
        op: field_u8(w0, 18, 0xFF),
        sdata,
        sbase: field_u8(w0, 0, 0x3F) * 2,
        soffset: field_u8(w1, 25, 0x7F),
        offset: signed_21(w1),
        glc: ((w0 >> 16) & 1) != 0,
        dlc: ((w0 >> 14) & 1) != 0,
    })
}

pub fn decode_six_bit_encoding(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Option<Gfx10InstKind>, ShaderError> {
    let prefix6 = field_u8(w0, 26, 0x3F);
    let inst = match prefix6 {
        0x32 => Gfx10InstKind::Vintrp {
            op: field_u8(w0, 16, 0x3),
            vdst: field_u8(w0, 18, 0xFF),
            attr: field_u8(w0, 10, 0x3F),
            attr_chan: field_u8(w0, 8, 0x3),
            vsrc: field_u8(w0, 0, 0xFF),
        },
        0x33 => decode_vop3p(cursor, w0, pc)?,
        0x35 => decode_vop3(cursor, w0, pc)?,
        0x36 => {
            let w1 = cursor.read_word()?;
            Gfx10InstKind::Ds {
                op: field_u8(w0, 18, 0xFF),
                vdst: field_u8(w1, 24, 0xFF),
                addr: field_u8(w1, 0, 0xFF),
                data0: field_u8(w1, 8, 0xFF),
                data1: field_u8(w1, 16, 0xFF),
                offset0: field_u8(w0, 0, 0xFF),
                offset1: field_u8(w0, 8, 0xFF),
                gds: ((w0 >> 17) & 1) != 0,
            }
        }
        0x37 => {
            let w1 = cursor.read_word()?;
            let segment = match field_u8(w0, 14, 0x3) {
                0 => FlatSegment::Flat,
                1 => FlatSegment::Scratch,
                2 => FlatSegment::Global,
                _ => {
                    return Err(ShaderError::UnsupportedInstruction {
                        opcode: w0,
                        offset: pc,
                    });
                }
            };
            let offset = match segment {
                FlatSegment::Flat => i32::from(field_u16(w0, 0, 0x0FFF)),
                FlatSegment::Scratch | FlatSegment::Global => i32::from(signed_12(w0)),
            };
            Gfx10InstKind::Flat {
                segment,
                op: field_u8(w0, 18, 0x7F),
                vdst: field_u8(w1, 24, 0xFF),
                addr: field_u8(w1, 0, 0xFF),
                data: field_u8(w1, 8, 0xFF),
                saddr: field_u8(w1, 16, 0x7F),
                offset,
                glc: ((w0 >> 16) & 1) != 0,
            }
        }
        0x38 => {
            let w1 = cursor.read_word()?;
            let soff_code = u16::from(field_u8(w1, 24, 0xFF));
            Gfx10InstKind::Mubuf {
                op: field_u8(w0, 18, 0x7F),
                vdata: field_u8(w1, 8, 0xFF),
                vaddr: field_u8(w1, 0, 0xFF),
                srsrc: field_u8(w1, 16, 0x1F) * 4,
                soffset: decode_src9(soff_code, None, false, w0, pc)?,
                offset: field_u16(w0, 0, 0xFFF),
                offen: ((w0 >> 12) & 1) != 0,
                idxen: ((w0 >> 13) & 1) != 0,
                glc: ((w0 >> 14) & 1) != 0,
            }
        }
        0x3A => {
            let w1 = cursor.read_word()?;
            let soff_code = u16::from(field_u8(w1, 24, 0xFF));
            let op = field_u8(w0, 16, 0x7) | (field_u8(w1, 21, 0x1) << 3);
            Gfx10InstKind::Mtbuf {
                op,
                format: field_u8(w0, 19, 0x7F),
                vdata: field_u8(w1, 8, 0xFF),
                vaddr: field_u8(w1, 0, 0xFF),
                srsrc: field_u8(w1, 16, 0x1F) * 4,
                soffset: decode_src9(soff_code, None, false, w0, pc)?,
                offset: field_u16(w0, 0, 0xFFF),
                offen: ((w0 >> 12) & 1) != 0,
                idxen: ((w0 >> 13) & 1) != 0,
            }
        }
        0x3C => decode_mimg(cursor, w0)?,
        0x3D => decode_smem(cursor, w0, pc)?,
        0x3E => {
            let w1 = cursor.read_word()?;
            Gfx10InstKind::Exp {
                en: field_u8(w0, 0, 0xF),
                target: field_u8(w0, 4, 0x3F),
                compr: ((w0 >> 10) & 1) != 0,
                done: ((w0 >> 11) & 1) != 0,
                vm: ((w0 >> 12) & 1) != 0,
                vsrc: w1.to_le_bytes(),
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(inst))
}
