// SPDX-License-Identifier: MIT

use uvr_shader_core::{DecodeErrorKind, ShaderError, WaveSize};

use crate::decoder_six::decode_six_bit_encoding;
use crate::opcodes::{
    SOP1_OP_SETPC_B64, SOP1_OP_SWAPPC_B64, SOPK_OP_SETREG_IMM32_B32, SOPP_OP_BRANCH,
    SOPP_OP_CBRANCH_EXECNZ, SOPP_OP_CBRANCH_SCC0, SOPP_OP_CODE_END, VOP_ADD_CO_CI_U32,
    VOP_READFIRSTLANE_B32, VOP_SUB_CO_CI_U32, VOP_SUBREV_CO_CI_U32, VOP1_BASE, VOP2_BASE,
    is_sopp_endpgm, vop2_requires_trailing_literal, vopc_writes_exec,
};
use crate::operand::{
    SRC_LITERAL, ScalarDst, SrcOperand, TrailingWordKind, Vop3Modifiers, decode_sdst, decode_src9,
    field_u8, field_u16, trailing_word_kind,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlatSegment {
    Flat,
    Scratch,
    Global,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gfx10InstKind {
    Sopp {
        op: u8,
        simm16: i16,
    },
    Sopc {
        op: u8,
        src0: SrcOperand,
        src1: SrcOperand,
    },
    Sop1 {
        op: u8,
        sdst: ScalarDst,
        src0: SrcOperand,
    },
    Sopk {
        op: u8,
        sdst: ScalarDst,
        simm16: i16,
        imm32: Option<u32>,
    },
    Sop2 {
        op: u8,
        sdst: ScalarDst,
        src0: SrcOperand,
        src1: SrcOperand,
    },
    Vop {
        op: u16,
        vdst: u8,
        sdst: Option<ScalarDst>,
        src0: SrcOperand,
        src1: Option<SrcOperand>,
        src2: Option<SrcOperand>,
        literal: Option<u32>,
        modifiers: Vop3Modifiers,
    },
    Vop3p {
        op: u8,
        vdst: u8,
        src0: SrcOperand,
        src1: SrcOperand,
        src2: SrcOperand,
        clamp: bool,
        opsel: u8,
        opsel_hi: u8,
        neg: u8,
        neg_hi: u8,
    },
    Vintrp {
        op: u8,
        vdst: u8,
        attr: u8,
        attr_chan: u8,
        vsrc: u8,
    },
    Smem {
        op: u8,
        sdata: ScalarDst,
        sbase: u8,
        soffset: u8,
        offset: i32,
        glc: bool,
        dlc: bool,
    },
    Mubuf {
        op: u8,
        vdata: u8,
        vaddr: u8,
        srsrc: u8,
        soffset: SrcOperand,
        offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
    },
    Mtbuf {
        op: u8,
        format: u8,
        vdata: u8,
        vaddr: u8,
        srsrc: u8,
        soffset: SrcOperand,
        offset: u16,
        offen: bool,
        idxen: bool,
    },
    Mimg {
        op: u8,
        dmask: u8,
        dim: u8,
        vdata: u8,
        vaddrs: Vec<u8>,
        srsrc: u8,
        ssamp: u8,
        unorm: bool,
        glc: bool,
        a16: bool,
        d16: bool,
    },
    Ds {
        op: u8,
        vdst: u8,
        addr: u8,
        data0: u8,
        data1: u8,
        offset0: u8,
        offset1: u8,
        gds: bool,
    },
    Flat {
        segment: FlatSegment,
        op: u8,
        vdst: u8,
        addr: u8,
        data: u8,
        saddr: u8,
        offset: i32,
        glc: bool,
    },
    Exp {
        en: u8,
        target: u8,
        compr: bool,
        done: bool,
        vm: bool,
        vsrc: [u8; 4],
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedInst {
    pub pc: usize,
    pub byte_len: usize,
    pub kind: Gfx10InstKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedProgram {
    pub wave_size: WaveSize,
    pub instructions: Vec<DecodedInst>,
}

pub struct WordCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> WordCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    pub fn read_word(&mut self) -> Result<u32, ShaderError> {
        let end = self
            .offset
            .checked_add(4)
            .ok_or(ShaderError::DecodeFailed {
                offset: self.offset,
                reason: DecodeErrorKind::TruncatedInstruction,
            })?;
        let slice = self
            .bytes
            .get(self.offset..end)
            .ok_or(ShaderError::DecodeFailed {
                offset: self.offset,
                reason: DecodeErrorKind::TruncatedInstruction,
            })?;
        self.offset = end;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    const fn has_remaining(&self) -> bool {
        self.offset < self.bytes.len()
    }
}

fn signed_16(word: u32) -> i16 {
    let bytes = (word & 0xFFFF).to_le_bytes();
    i16::from_le_bytes([bytes[0], bytes[1]])
}

fn read_trailing_for_src(
    cursor: &mut WordCursor<'_>,
    code: u16,
) -> Result<Option<u32>, ShaderError> {
    if trailing_word_kind(code) == TrailingWordKind::None {
        Ok(None)
    } else {
        Ok(Some(cursor.read_word()?))
    }
}

fn read_literal_if(
    cursor: &mut WordCursor<'_>,
    has_literal: bool,
) -> Result<Option<u32>, ShaderError> {
    if has_literal {
        Ok(Some(cursor.read_word()?))
    } else {
        Ok(None)
    }
}

fn decode_sopp(w0: u32) -> Gfx10InstKind {
    Gfx10InstKind::Sopp {
        op: field_u8(w0, 16, 0x7F),
        simm16: signed_16(w0),
    }
}

fn decode_sopc(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    let s0 = u16::from(field_u8(w0, 0, 0xFF));
    let s1 = u16::from(field_u8(w0, 8, 0xFF));
    let lit = read_literal_if(cursor, s0 == SRC_LITERAL || s1 == SRC_LITERAL)?;
    Ok(Gfx10InstKind::Sopc {
        op: field_u8(w0, 16, 0x7F),
        src0: decode_src9(s0, lit, false, w0, pc)?,
        src1: decode_src9(s1, lit, false, w0, pc)?,
    })
}

fn decode_sop1(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    let s0 = u16::from(field_u8(w0, 0, 0xFF));
    let lit = read_literal_if(cursor, s0 == SRC_LITERAL)?;
    Ok(Gfx10InstKind::Sop1 {
        op: field_u8(w0, 8, 0xFF),
        sdst: decode_sdst(field_u8(w0, 16, 0x7F), w0, pc)?,
        src0: decode_src9(s0, lit, false, w0, pc)?,
    })
}

fn decode_sopk(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    let op = field_u8(w0, 23, 0x1F);
    if op >= 29 {
        return Err(ShaderError::UnsupportedInstruction {
            opcode: w0,
            offset: pc,
        });
    }
    let imm32 = read_literal_if(cursor, op == SOPK_OP_SETREG_IMM32_B32)?;
    Ok(Gfx10InstKind::Sopk {
        op,
        sdst: decode_sdst(field_u8(w0, 16, 0x7F), w0, pc)?,
        simm16: signed_16(w0),
        imm32,
    })
}

fn decode_sop2(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    let s0 = u16::from(field_u8(w0, 0, 0xFF));
    let s1 = u16::from(field_u8(w0, 8, 0xFF));
    let lit = read_literal_if(cursor, s0 == SRC_LITERAL || s1 == SRC_LITERAL)?;
    Ok(Gfx10InstKind::Sop2 {
        op: field_u8(w0, 23, 0x7F),
        sdst: decode_sdst(field_u8(w0, 16, 0x7F), w0, pc)?,
        src0: decode_src9(s0, lit, false, w0, pc)?,
        src1: decode_src9(s1, lit, false, w0, pc)?,
    })
}

fn decode_vop1(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    let s0 = field_u16(w0, 0, 0x1FF);
    let ext = read_trailing_for_src(cursor, s0)?;
    let op = VOP1_BASE + u16::from(field_u8(w0, 9, 0xFF));
    let raw_dst = field_u8(w0, 17, 0xFF);
    let sdst = if op == VOP_READFIRSTLANE_B32 {
        Some(decode_sdst(raw_dst & 0x7F, w0, pc)?)
    } else {
        None
    };
    Ok(Gfx10InstKind::Vop {
        op,
        vdst: raw_dst,
        sdst,
        src0: decode_src9(s0, ext, true, w0, pc)?,
        src1: None,
        src2: None,
        literal: None,
        modifiers: Vop3Modifiers::default(),
    })
}

fn decode_vopc(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    let s0 = field_u16(w0, 0, 0x1FF);
    let ext = read_trailing_for_src(cursor, s0)?;
    let op_u8 = field_u8(w0, 17, 0xFF);
    let sdst = if vopc_writes_exec(op_u8) {
        None
    } else {
        Some(ScalarDst::VccLo)
    };
    Ok(Gfx10InstKind::Vop {
        op: u16::from(op_u8),
        vdst: 0,
        sdst,
        src0: decode_src9(s0, ext, true, w0, pc)?,
        src1: Some(SrcOperand::Vgpr(field_u8(w0, 9, 0xFF))),
        src2: None,
        literal: None,
        modifiers: Vop3Modifiers::default(),
    })
}

fn decode_vop2(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    let op = field_u8(w0, 25, 0x3F);
    let s0 = field_u16(w0, 0, 0x1FF);
    let needs_mandatory_lit = vop2_requires_trailing_literal(op);
    let s0_trailing_kind = trailing_word_kind(s0);
    let (ext, mandatory_lit, allow_ext) = if needs_mandatory_lit {
        if matches!(
            s0_trailing_kind,
            TrailingWordKind::Sdwa | TrailingWordKind::Dpp16 | TrailingWordKind::Dpp8 { .. }
        ) {
            return Err(ShaderError::UnsupportedInstruction {
                opcode: w0,
                offset: pc,
            });
        }
        let word = cursor.read_word()?;
        if s0_trailing_kind == TrailingWordKind::Literal {
            (Some(word), Some(word), false)
        } else {
            (None, Some(word), false)
        }
    } else {
        (read_trailing_for_src(cursor, s0)?, None, true)
    };
    let unified_op = VOP2_BASE + u16::from(op);
    let sdst = if matches!(
        unified_op,
        VOP_ADD_CO_CI_U32 | VOP_SUB_CO_CI_U32 | VOP_SUBREV_CO_CI_U32
    ) {
        Some(ScalarDst::VccLo)
    } else {
        None
    };
    Ok(Gfx10InstKind::Vop {
        op: unified_op,
        vdst: field_u8(w0, 17, 0xFF),
        sdst,
        src0: decode_src9(s0, ext, allow_ext, w0, pc)?,
        src1: Some(SrcOperand::Vgpr(field_u8(w0, 9, 0xFF))),
        src2: None,
        literal: mandatory_lit,
        modifiers: Vop3Modifiers::default(),
    })
}

fn decode_one(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    match w0 >> 23 {
        0x17F => return Ok(decode_sopp(w0)),
        0x17E => return decode_sopc(cursor, w0, pc),
        0x17D => return decode_sop1(cursor, w0, pc),
        _ => {}
    }

    match w0 >> 25 {
        0x3F => return decode_vop1(cursor, w0, pc),
        0x3E => return decode_vopc(cursor, w0, pc),
        _ => {}
    }

    if let Some(inst) = decode_six_bit_encoding(cursor, w0, pc)? {
        return Ok(inst);
    }

    if (w0 >> 28) == 0xB {
        return decode_sopk(cursor, w0, pc);
    }

    if (w0 >> 30) == 0b10 {
        return decode_sop2(cursor, w0, pc);
    }

    if (w0 >> 31) == 0 {
        return decode_vop2(cursor, w0, pc);
    }

    Err(ShaderError::UnsupportedInstruction {
        opcode: w0,
        offset: pc,
    })
}

pub fn decode_program(bytes: &[u8], wave_size: WaveSize) -> Result<DecodedProgram, ShaderError> {
    if bytes.is_empty() {
        return Err(ShaderError::DecodeFailed {
            offset: 0,
            reason: DecodeErrorKind::EmptyProgram,
        });
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(ShaderError::DecodeFailed {
            offset: bytes.len(),
            reason: DecodeErrorKind::TruncatedInstruction,
        });
    }

    let mut cursor = WordCursor::new(bytes);
    let mut instructions = Vec::new();
    let mut max_branch_target_pc = 0usize;
    let mut prev_was_endpgm = false;
    let mut has_indirect_jump = false;

    while cursor.has_remaining() {
        let pc = cursor.offset;
        let w0 = cursor.read_word()?;
        let past_final_endpgm = prev_was_endpgm && pc > max_branch_target_pc;
        if past_final_endpgm && (w0 == u32::MAX || !has_indirect_jump) {
            break;
        }
        let kind = decode_one(&mut cursor, w0, pc)?;
        if let Gfx10InstKind::Sopp { op, simm16 } = kind {
            if op == SOPP_OP_CODE_END {
                break;
            }
            if op == SOPP_OP_BRANCH || (SOPP_OP_CBRANCH_SCC0..=SOPP_OP_CBRANCH_EXECNZ).contains(&op)
            {
                let target = i64::try_from(pc).unwrap_or(0) + 4 + i64::from(simm16) * 4;
                if let Ok(target_pc) = usize::try_from(target) {
                    max_branch_target_pc = max_branch_target_pc.max(target_pc);
                }
            }
        }
        prev_was_endpgm = matches!(kind, Gfx10InstKind::Sopp { op, .. } if is_sopp_endpgm(op));
        has_indirect_jump |= matches!(
            kind,
            Gfx10InstKind::Sop1 { op, .. } if matches!(op, SOP1_OP_SETPC_B64 | SOP1_OP_SWAPPC_B64)
        );
        let byte_len = cursor.offset - pc;
        instructions.push(DecodedInst { pc, byte_len, kind });
    }

    Ok(DecodedProgram {
        wave_size,
        instructions,
    })
}
