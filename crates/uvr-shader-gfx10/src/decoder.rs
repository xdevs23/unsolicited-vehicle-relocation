// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use uvr_shader_core::{DecodeErrorKind, ShaderError, WaveSize};

use crate::cfg_long_jump::{ConstScalarState, StepResult};
use crate::decoder_inst::classify_sopp_branch;
use crate::decoder_six::decode_six_bit_encoding;
use crate::opcodes::{
    SOPK_OP_SETREG_IMM32_B32, SOPP_OP_CODE_END, VOP_ADD_CO_CI_U32, VOP_READFIRSTLANE_B32,
    VOP_SUB_CO_CI_U32, VOP_SUBREV_CO_CI_U32, VOP1_BASE, VOP2_BASE, is_sopp_endpgm,
    vop2_requires_trailing_literal, vopc_writes_exec,
};
use crate::operand::{
    SRC_LITERAL, ScalarDst, SdwaBaseOperand, SrcOperand, TrailingWordKind, Vop3Modifiers,
    decode_sdst, decode_src9, field_u8, field_u16, trailing_word_kind,
};
use crate::vop_arity::vop_src_count;

pub use crate::decoder_inst::{
    DecodedInst, DecodedProgram, FlatSegment, Gfx10InstKind, VintrpF16Args, VintrpF16Op,
};

pub struct WordCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> WordCursor<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn next_word_end(&self) -> Result<usize, ShaderError> {
        self.offset
            .checked_add(4)
            .filter(|&end| end <= self.bytes.len())
            .ok_or(ShaderError::DecodeFailed {
                offset: self.offset,
                reason: DecodeErrorKind::TruncatedInstruction,
            })
    }

    pub fn read_word(&mut self) -> Result<u32, ShaderError> {
        let end = self.next_word_end()?;
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn skip_word(&mut self) -> Result<(), ShaderError> {
        self.offset = self.next_word_end()?;
        Ok(())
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
    read_literal_if(cursor, trailing_word_kind(code) != TrailingWordKind::None)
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
    let op = VOP1_BASE + u16::from(field_u8(w0, 9, 0xFF));
    let s0 = field_u16(w0, 0, 0x1FF);
    let src0 = if vop_src_count(op) >= 1 {
        let ext = read_trailing_for_src(cursor, s0)?;
        decode_src9(s0, ext, true, w0, pc)?
    } else {
        if trailing_word_kind(s0).is_ext() {
            cursor.skip_word()?;
        }
        SrcOperand::Null
    };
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
        src0,
        src1: None,
        src2: None,
        literal: None,
        modifiers: Vop3Modifiers::default(),
    })
}

fn decode_vop_src1(
    src0: SrcOperand,
    raw_src1: u8,
    w0: u32,
    pc: usize,
) -> Result<SrcOperand, ShaderError> {
    if let SrcOperand::Sdwa(ctrl) = src0
        && ctrl.src1_ctrl.is_sgpr
    {
        SdwaBaseOperand::from_scalar_code(raw_src1)
            .map(SdwaBaseOperand::to_src_operand)
            .ok_or(ShaderError::UnsupportedInstruction {
                opcode: w0,
                offset: pc,
            })
    } else {
        Ok(SrcOperand::Vgpr(raw_src1))
    }
}

fn decode_vopc(
    cursor: &mut WordCursor<'_>,
    w0: u32,
    pc: usize,
) -> Result<Gfx10InstKind, ShaderError> {
    let s0 = field_u16(w0, 0, 0x1FF);
    let ext = read_trailing_for_src(cursor, s0)?;
    let op_u8 = field_u8(w0, 17, 0xFF);
    let src0 = decode_src9(s0, ext, true, w0, pc)?;
    let sdst = if vopc_writes_exec(op_u8) {
        None
    } else if let SrcOperand::Sdwa(_) = src0
        && let Some(sdwa_word) = ext
        && ((sdwa_word >> 15) & 1) != 0
    {
        Some(decode_sdst(field_u8(sdwa_word, 8, 0x7F), w0, pc)?)
    } else {
        Some(ScalarDst::VccLo)
    };
    let src1 = decode_vop_src1(src0, field_u8(w0, 9, 0xFF), w0, pc)?;
    Ok(Gfx10InstKind::Vop {
        op: u16::from(op_u8),
        vdst: 0,
        sdst,
        src0,
        src1: Some(src1),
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
        if s0_trailing_kind.is_ext() {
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
    let src0 = decode_src9(s0, ext, allow_ext, w0, pc)?;
    let src1 = decode_vop_src1(src0, field_u8(w0, 9, 0xFF), w0, pc)?;
    Ok(Gfx10InstKind::Vop {
        op: unified_op,
        vdst: field_u8(w0, 17, 0xFF),
        sdst,
        src0,
        src1: Some(src1),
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
    let mut scalar_state = ConstScalarState::new();
    let mut pending_joins = BinaryHeap::new();

    while cursor.has_remaining() {
        let pc = cursor.offset;
        let w0 = cursor.read_word()?;
        if prev_was_endpgm && pc > max_branch_target_pc {
            break;
        }
        let mut reached_join = false;
        while pending_joins.peek().is_some_and(|&Reverse(t)| t <= pc) {
            reached_join |= pending_joins.pop() == Some(Reverse(pc));
        }
        if reached_join {
            scalar_state.reset();
        }
        let kind = decode_one(&mut cursor, w0, pc)?;
        if let Gfx10InstKind::Sopp { op, simm16 } = kind {
            if op == SOPP_OP_CODE_END {
                break;
            }
            if classify_sopp_branch(op).is_some()
                && let Some(target_pc) = i64::try_from(pc)
                    .ok()
                    .and_then(|p| usize::try_from(p + 4 + i64::from(simm16) * 4).ok())
            {
                max_branch_target_pc = max_branch_target_pc.max(target_pc);
                if target_pc > pc {
                    pending_joins.push(Reverse(target_pc));
                }
            }
        }
        prev_was_endpgm = matches!(kind, Gfx10InstKind::Sopp { op, .. } if is_sopp_endpgm(op));
        let byte_len = cursor.offset - pc;
        let inst = DecodedInst { pc, byte_len, kind };
        if let StepResult::Setpc(Some(raw_target)) = scalar_state.step_or_setpc(&inst, wave_size)
            && let Ok(target_pc) = usize::try_from(raw_target)
            && target_pc < bytes.len()
        {
            max_branch_target_pc = max_branch_target_pc.max(target_pc);
            if target_pc > pc {
                pending_joins.push(Reverse(target_pc));
            }
        }
        instructions.push(inst);
    }

    Ok(DecodedProgram {
        wave_size,
        instructions,
    })
}
