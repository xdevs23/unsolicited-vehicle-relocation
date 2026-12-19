// SPDX-License-Identifier: MIT

use uvr_shader_core::ShaderError;

pub const SRC_SDWA: u16 = 249;
pub const SRC_DPP16: u16 = 250;
pub const SRC_LITERAL: u16 = 255;
pub const SRC_DPP8_FI0: u16 = 233;
pub const SRC_DPP8_FI1: u16 = 234;
pub const SMEM_SOFFSET_NULL: u8 = 0x7D;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InlineFloatKind {
    PosHalf,
    NegHalf,
    PosOne,
    NegOne,
    PosTwo,
    NegTwo,
    PosFour,
    NegFour,
    Inv2Pi,
}

impl InlineFloatKind {
    #[must_use]
    pub const fn f32_bits(self) -> u32 {
        match self {
            Self::PosHalf => 0x3F00_0000,
            Self::NegHalf => 0xBF00_0000,
            Self::PosOne => 0x3F80_0000,
            Self::NegOne => 0xBF80_0000,
            Self::PosTwo => 0x4000_0000,
            Self::NegTwo => 0xC000_0000,
            Self::PosFour => 0x4080_0000,
            Self::NegFour => 0xC080_0000,
            Self::Inv2Pi => 0x3E22_F983,
        }
    }

    #[must_use]
    pub const fn f16_bits(self) -> u16 {
        match self {
            Self::PosHalf => 0x3800,
            Self::NegHalf => 0xB800,
            Self::PosOne => 0x3C00,
            Self::NegOne => 0xBC00,
            Self::PosTwo => 0x4000,
            Self::NegTwo => 0xC000,
            Self::PosFour => 0x4400,
            Self::NegFour => 0xC400,
            Self::Inv2Pi => 0x3118,
        }
    }

    #[must_use]
    pub const fn f64_bits(self) -> u64 {
        match self {
            Self::PosHalf => 0x3FE0_0000_0000_0000,
            Self::NegHalf => 0xBFE0_0000_0000_0000,
            Self::PosOne => 0x3FF0_0000_0000_0000,
            Self::NegOne => 0xBFF0_0000_0000_0000,
            Self::PosTwo => 0x4000_0000_0000_0000,
            Self::NegTwo => 0xC000_0000_0000_0000,
            Self::PosFour => 0x4010_0000_0000_0000,
            Self::NegFour => 0xC010_0000_0000_0000,
            Self::Inv2Pi => 0x3FC4_5F30_6DC9_C882,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SdwaSrcCtrl {
    pub sel: u8,
    pub sext: bool,
    pub mods: SrcModifiers,
    pub is_sgpr: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SdwaCtrl {
    pub src0: u8,
    pub dst_sel: u8,
    pub dst_unused: u8,
    pub clamp: bool,
    pub omod: OutputModifier,
    pub src0_ctrl: SdwaSrcCtrl,
    pub src1_ctrl: SdwaSrcCtrl,
}

#[must_use]
pub const fn field_u8(word: u32, shift: u32, mask: u32) -> u8 {
    ((word >> shift) & mask).to_le_bytes()[0]
}

#[must_use]
pub const fn field_u16(word: u32, shift: u32, mask: u32) -> u16 {
    let bytes = ((word >> shift) & mask).to_le_bytes();
    u16::from_le_bytes([bytes[0], bytes[1]])
}

impl SdwaCtrl {
    #[must_use]
    pub const fn from_word(word: u32) -> Self {
        Self {
            src0: field_u8(word, 0, 0xFF),
            dst_sel: field_u8(word, 8, 0x7),
            dst_unused: field_u8(word, 11, 0x3),
            clamp: ((word >> 13) & 1) != 0,
            omod: OutputModifier::from_bits(field_u8(word, 14, 0x3)),
            src0_ctrl: SdwaSrcCtrl {
                sel: field_u8(word, 16, 0x7),
                sext: ((word >> 19) & 1) != 0,
                mods: SrcModifiers {
                    neg: ((word >> 20) & 1) != 0,
                    abs: ((word >> 21) & 1) != 0,
                },
                is_sgpr: ((word >> 23) & 1) != 0,
            },
            src1_ctrl: SdwaSrcCtrl {
                sel: field_u8(word, 24, 0x7),
                sext: ((word >> 27) & 1) != 0,
                mods: SrcModifiers {
                    neg: ((word >> 28) & 1) != 0,
                    abs: ((word >> 29) & 1) != 0,
                },
                is_sgpr: ((word >> 31) & 1) != 0,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dpp16Ctrl {
    pub src0: u8,
    pub dpp_ctrl: u16,
    pub fi: bool,
    pub bound_ctrl: bool,
    pub src0_mods: SrcModifiers,
    pub src1_mods: SrcModifiers,
    pub bank_mask: u8,
    pub row_mask: u8,
}

impl Dpp16Ctrl {
    #[must_use]
    pub const fn from_word(word: u32) -> Self {
        Self {
            src0: field_u8(word, 0, 0xFF),
            dpp_ctrl: field_u16(word, 8, 0x1FF),
            fi: ((word >> 18) & 1) != 0,
            bound_ctrl: ((word >> 19) & 1) != 0,
            src0_mods: SrcModifiers {
                neg: ((word >> 20) & 1) != 0,
                abs: ((word >> 21) & 1) != 0,
            },
            src1_mods: SrcModifiers {
                neg: ((word >> 22) & 1) != 0,
                abs: ((word >> 23) & 1) != 0,
            },
            bank_mask: field_u8(word, 24, 0xF),
            row_mask: field_u8(word, 28, 0xF),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dpp8Ctrl {
    pub src0: u8,
    pub lane_sel: [u8; 8],
    pub fi: bool,
}

impl Dpp8Ctrl {
    #[must_use]
    pub const fn from_word(word: u32, fi: bool) -> Self {
        Self {
            src0: field_u8(word, 0, 0xFF),
            lane_sel: [
                field_u8(word, 8, 0x7),
                field_u8(word, 11, 0x7),
                field_u8(word, 14, 0x7),
                field_u8(word, 17, 0x7),
                field_u8(word, 20, 0x7),
                field_u8(word, 23, 0x7),
                field_u8(word, 26, 0x7),
                field_u8(word, 29, 0x7),
            ],
            fi,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SrcOperand {
    Sgpr(u8),
    VccLo,
    VccHi,
    Ttmp(u8),
    M0,
    Null,
    ExecLo,
    ExecHi,
    InlineInt(i32),
    InlineFloat(InlineFloatKind),
    Vccz,
    Execz,
    Scc,
    LdsDirect,
    Literal(u32),
    Vgpr(u8),
    Sdwa(SdwaCtrl),
    Dpp16(Dpp16Ctrl),
    Dpp8(Dpp8Ctrl),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarDst {
    Sgpr(u8),
    VccLo,
    VccHi,
    Ttmp(u8),
    M0,
    Null,
    ExecLo,
    ExecHi,
}

impl ScalarDst {
    #[must_use]
    pub const fn is_exec(self) -> bool {
        matches!(self, Self::ExecLo | Self::ExecHi)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputModifier {
    None,
    Mul2,
    Mul4,
    Div2,
}

impl OutputModifier {
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        match bits & 0x3 {
            1 => Self::Mul2,
            2 => Self::Mul4,
            3 => Self::Div2,
            _ => Self::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SrcModifiers {
    pub abs: bool,
    pub neg: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Vop3Modifiers {
    pub src: [SrcModifiers; 3],
    pub clamp: bool,
    pub omod: OutputModifier,
    pub opsel: u8,
}

impl Default for Vop3Modifiers {
    fn default() -> Self {
        Self {
            src: [SrcModifiers::default(); 3],
            clamp: false,
            omod: OutputModifier::None,
            opsel: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrailingWordKind {
    None,
    Literal,
    Sdwa,
    Dpp16,
    Dpp8 { fi: bool },
}

impl TrailingWordKind {
    #[must_use]
    pub const fn is_ext(self) -> bool {
        matches!(self, Self::Sdwa | Self::Dpp16 | Self::Dpp8 { .. })
    }
}

#[must_use]
pub const fn trailing_word_kind(code: u16) -> TrailingWordKind {
    match code {
        SRC_LITERAL => TrailingWordKind::Literal,
        SRC_SDWA => TrailingWordKind::Sdwa,
        SRC_DPP16 => TrailingWordKind::Dpp16,
        SRC_DPP8_FI0 => TrailingWordKind::Dpp8 { fi: false },
        SRC_DPP8_FI1 => TrailingWordKind::Dpp8 { fi: true },
        _ => TrailingWordKind::None,
    }
}

pub fn decode_sdst(code: u8, raw_word: u32, offset: usize) -> Result<ScalarDst, ShaderError> {
    match code {
        0..=105 => Ok(ScalarDst::Sgpr(code)),
        106 => Ok(ScalarDst::VccLo),
        107 => Ok(ScalarDst::VccHi),
        108..=123 => Ok(ScalarDst::Ttmp(code - 108)),
        124 => Ok(ScalarDst::M0),
        125 => Ok(ScalarDst::Null),
        126 => Ok(ScalarDst::ExecLo),
        127 => Ok(ScalarDst::ExecHi),
        _ => Err(ShaderError::UnsupportedInstruction {
            opcode: raw_word,
            offset,
        }),
    }
}

pub fn decode_src9(
    code: u16,
    trailing: Option<u32>,
    allow_ext: bool,
    raw_word: u32,
    offset: usize,
) -> Result<SrcOperand, ShaderError> {
    match code {
        0..=105 => Ok(SrcOperand::Sgpr(u8::try_from(code).unwrap_or(0))),
        106 => Ok(SrcOperand::VccLo),
        107 => Ok(SrcOperand::VccHi),
        108..=123 => Ok(SrcOperand::Ttmp(u8::try_from(code - 108).unwrap_or(0))),
        124 => Ok(SrcOperand::M0),
        125 => Ok(SrcOperand::Null),
        126 => Ok(SrcOperand::ExecLo),
        127 => Ok(SrcOperand::ExecHi),
        128..=192 => Ok(SrcOperand::InlineInt(i32::from(code) - 128)),
        193..=208 => Ok(SrcOperand::InlineInt(192 - i32::from(code))),
        233 | 234 if allow_ext => {
            let word = trailing.ok_or(ShaderError::UnsupportedInstruction {
                opcode: raw_word,
                offset,
            })?;
            Ok(SrcOperand::Dpp8(Dpp8Ctrl::from_word(word, code == 234)))
        }
        240 => Ok(SrcOperand::InlineFloat(InlineFloatKind::PosHalf)),
        241 => Ok(SrcOperand::InlineFloat(InlineFloatKind::NegHalf)),
        242 => Ok(SrcOperand::InlineFloat(InlineFloatKind::PosOne)),
        243 => Ok(SrcOperand::InlineFloat(InlineFloatKind::NegOne)),
        244 => Ok(SrcOperand::InlineFloat(InlineFloatKind::PosTwo)),
        245 => Ok(SrcOperand::InlineFloat(InlineFloatKind::NegTwo)),
        246 => Ok(SrcOperand::InlineFloat(InlineFloatKind::PosFour)),
        247 => Ok(SrcOperand::InlineFloat(InlineFloatKind::NegFour)),
        248 => Ok(SrcOperand::InlineFloat(InlineFloatKind::Inv2Pi)),
        249 if allow_ext => {
            let word = trailing.ok_or(ShaderError::UnsupportedInstruction {
                opcode: raw_word,
                offset,
            })?;
            Ok(SrcOperand::Sdwa(SdwaCtrl::from_word(word)))
        }
        250 if allow_ext => {
            let word = trailing.ok_or(ShaderError::UnsupportedInstruction {
                opcode: raw_word,
                offset,
            })?;
            Ok(SrcOperand::Dpp16(Dpp16Ctrl::from_word(word)))
        }
        251 => Ok(SrcOperand::Vccz),
        252 => Ok(SrcOperand::Execz),
        253 => Ok(SrcOperand::Scc),
        254 => Ok(SrcOperand::LdsDirect),
        255 => {
            let word = trailing.ok_or(ShaderError::UnsupportedInstruction {
                opcode: raw_word,
                offset,
            })?;
            Ok(SrcOperand::Literal(word))
        }
        256..=511 => Ok(SrcOperand::Vgpr(u8::try_from(code - 256).unwrap_or(0))),
        _ => Err(ShaderError::UnsupportedInstruction {
            opcode: raw_word,
            offset,
        }),
    }
}
