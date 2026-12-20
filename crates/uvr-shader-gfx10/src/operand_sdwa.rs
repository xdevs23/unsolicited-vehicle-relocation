// SPDX-License-Identifier: MIT

use crate::operand::{InlineFloatKind, OutputModifier, SrcModifiers, SrcOperand, field_u8};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SdwaSel {
    Byte0,
    Byte1,
    Byte2,
    Byte3,
    Word0,
    Word1,
    Dword,
}

impl SdwaSel {
    #[must_use]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits & 0x7 {
            0 => Some(Self::Byte0),
            1 => Some(Self::Byte1),
            2 => Some(Self::Byte2),
            3 => Some(Self::Byte3),
            4 => Some(Self::Word0),
            5 => Some(Self::Word1),
            6 => Some(Self::Dword),
            _ => None,
        }
    }

    #[must_use]
    pub const fn bit_range(self) -> Option<(u32, u32, u32)> {
        match self {
            Self::Byte0 => Some((0, 8, 0xFF)),
            Self::Byte1 => Some((8, 8, 0xFF)),
            Self::Byte2 => Some((16, 8, 0xFF)),
            Self::Byte3 => Some((24, 8, 0xFF)),
            Self::Word0 => Some((0, 16, 0xFFFF)),
            Self::Word1 => Some((16, 16, 0xFFFF)),
            Self::Dword => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SdwaDstUnused {
    Pad,
    Sext,
    Preserve,
}

impl SdwaDstUnused {
    #[must_use]
    pub const fn from_bits(bits: u8) -> Option<Self> {
        match bits & 0x3 {
            0 => Some(Self::Pad),
            1 => Some(Self::Sext),
            2 => Some(Self::Preserve),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SdwaDstCtrl {
    pub dst_sel: SdwaSel,
    pub dst_unused: SdwaDstUnused,
}

impl SdwaDstCtrl {
    #[must_use]
    pub const fn from_word(word: u32) -> Option<Self> {
        match (
            SdwaSel::from_bits(field_u8(word, 8, 0x7)),
            SdwaDstUnused::from_bits(field_u8(word, 11, 0x3)),
        ) {
            (Some(dst_sel), Some(dst_unused)) => Some(Self {
                dst_sel,
                dst_unused,
            }),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SdwaBaseOperand {
    Vgpr(u8),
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
}

impl SdwaBaseOperand {
    #[must_use]
    pub fn from_scalar_code(code: u8) -> Option<Self> {
        match code {
            0..=105 => Some(Self::Sgpr(code)),
            106 => Some(Self::VccLo),
            107 => Some(Self::VccHi),
            108..=123 => Some(Self::Ttmp(code - 108)),
            124 => Some(Self::M0),
            125 => Some(Self::Null),
            126 => Some(Self::ExecLo),
            127 => Some(Self::ExecHi),
            128..=192 => Some(Self::InlineInt(i32::from(code) - 128)),
            193..=208 => Some(Self::InlineInt(192 - i32::from(code))),
            240 => Some(Self::InlineFloat(InlineFloatKind::PosHalf)),
            241 => Some(Self::InlineFloat(InlineFloatKind::NegHalf)),
            242 => Some(Self::InlineFloat(InlineFloatKind::PosOne)),
            243 => Some(Self::InlineFloat(InlineFloatKind::NegOne)),
            244 => Some(Self::InlineFloat(InlineFloatKind::PosTwo)),
            245 => Some(Self::InlineFloat(InlineFloatKind::NegTwo)),
            246 => Some(Self::InlineFloat(InlineFloatKind::PosFour)),
            247 => Some(Self::InlineFloat(InlineFloatKind::NegFour)),
            248 => Some(Self::InlineFloat(InlineFloatKind::Inv2Pi)),
            251 => Some(Self::Vccz),
            252 => Some(Self::Execz),
            253 => Some(Self::Scc),
            _ => None,
        }
    }

    #[must_use]
    pub const fn to_src_operand(self) -> SrcOperand {
        match self {
            Self::Vgpr(r) => SrcOperand::Vgpr(r),
            Self::Sgpr(r) => SrcOperand::Sgpr(r),
            Self::VccLo => SrcOperand::VccLo,
            Self::VccHi => SrcOperand::VccHi,
            Self::Ttmp(r) => SrcOperand::Ttmp(r),
            Self::M0 => SrcOperand::M0,
            Self::Null => SrcOperand::Null,
            Self::ExecLo => SrcOperand::ExecLo,
            Self::ExecHi => SrcOperand::ExecHi,
            Self::InlineInt(v) => SrcOperand::InlineInt(v),
            Self::InlineFloat(k) => SrcOperand::InlineFloat(k),
            Self::Vccz => SrcOperand::Vccz,
            Self::Execz => SrcOperand::Execz,
            Self::Scc => SrcOperand::Scc,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SdwaSrcCtrl {
    pub sel: Option<SdwaSel>,
    pub sext: bool,
    pub mods: SrcModifiers,
    pub is_sgpr: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SdwaCtrl {
    pub src0: SdwaBaseOperand,
    pub dst_ctrl: Option<SdwaDstCtrl>,
    pub clamp: bool,
    pub omod: OutputModifier,
    pub src0_ctrl: SdwaSrcCtrl,
    pub src1_ctrl: SdwaSrcCtrl,
}

impl SdwaCtrl {
    #[must_use]
    pub fn from_word(word: u32) -> Option<Self> {
        let raw_src0 = field_u8(word, 0, 0xFF);
        let src0_is_sgpr = ((word >> 23) & 1) != 0;
        let src0 = if src0_is_sgpr {
            SdwaBaseOperand::from_scalar_code(raw_src0)?
        } else {
            SdwaBaseOperand::Vgpr(raw_src0)
        };
        Some(Self {
            src0,
            dst_ctrl: SdwaDstCtrl::from_word(word),
            clamp: ((word >> 13) & 1) != 0,
            omod: OutputModifier::from_bits(field_u8(word, 14, 0x3)),
            src0_ctrl: SdwaSrcCtrl {
                sel: SdwaSel::from_bits(field_u8(word, 16, 0x7)),
                sext: ((word >> 19) & 1) != 0,
                mods: SrcModifiers {
                    neg: ((word >> 20) & 1) != 0,
                    abs: ((word >> 21) & 1) != 0,
                },
                is_sgpr: src0_is_sgpr,
            },
            src1_ctrl: SdwaSrcCtrl {
                sel: SdwaSel::from_bits(field_u8(word, 24, 0x7)),
                sext: ((word >> 27) & 1) != 0,
                mods: SrcModifiers {
                    neg: ((word >> 28) & 1) != 0,
                    abs: ((word >> 29) & 1) != 0,
                },
                is_sgpr: ((word >> 31) & 1) != 0,
            },
        })
    }
}
