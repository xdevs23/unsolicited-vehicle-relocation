// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fmt;

pub use crate::pixel_format::PixelFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum FillMode {
    Wireframe,
    #[default]
    Solid,
}

impl FillMode {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Wireframe => 0,
            Self::Solid => 1,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Wireframe),
            1 => Some(Self::Solid),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum CullMode {
    #[default]
    None,
    Front,
    Back,
}

impl CullMode {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Front => 1,
            Self::Back => 2,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::None),
            1 => Some(Self::Front),
            2 => Some(Self::Back),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum CompareOp {
    Never,
    #[default]
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}

impl CompareOp {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Never => 0,
            Self::Less => 1,
            Self::Equal => 2,
            Self::LessOrEqual => 3,
            Self::Greater => 4,
            Self::NotEqual => 5,
            Self::GreaterOrEqual => 6,
            Self::Always => 7,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Never),
            1 => Some(Self::Less),
            2 => Some(Self::Equal),
            3 => Some(Self::LessOrEqual),
            4 => Some(Self::Greater),
            5 => Some(Self::NotEqual),
            6 => Some(Self::GreaterOrEqual),
            7 => Some(Self::Always),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum BlendFactor {
    Zero,
    #[default]
    One,
    SrcColor,
    InvSrcColor,
    SrcAlpha,
    InvSrcAlpha,
    DstAlpha,
    InvDstAlpha,
    DstColor,
    InvDstColor,
    SrcAlphaSat,
    BlendFactor,
    InvBlendFactor,
    Src1Color,
    InvSrc1Color,
    Src1Alpha,
    InvSrc1Alpha,
    AlphaFactor,
    InvAlphaFactor,
}

impl BlendFactor {
    #[must_use]
    pub const fn is_dual_src(self) -> bool {
        matches!(
            self,
            Self::Src1Color | Self::InvSrc1Color | Self::Src1Alpha | Self::InvSrc1Alpha
        )
    }

    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Zero => 0,
            Self::One => 1,
            Self::SrcColor => 2,
            Self::InvSrcColor => 3,
            Self::SrcAlpha => 4,
            Self::InvSrcAlpha => 5,
            Self::DstAlpha => 6,
            Self::InvDstAlpha => 7,
            Self::DstColor => 8,
            Self::InvDstColor => 9,
            Self::SrcAlphaSat => 10,
            Self::BlendFactor => 11,
            Self::InvBlendFactor => 12,
            Self::Src1Color => 13,
            Self::InvSrc1Color => 14,
            Self::Src1Alpha => 15,
            Self::InvSrc1Alpha => 16,
            Self::AlphaFactor => 17,
            Self::InvAlphaFactor => 18,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Zero),
            1 => Some(Self::One),
            2 => Some(Self::SrcColor),
            3 => Some(Self::InvSrcColor),
            4 => Some(Self::SrcAlpha),
            5 => Some(Self::InvSrcAlpha),
            6 => Some(Self::DstAlpha),
            7 => Some(Self::InvDstAlpha),
            8 => Some(Self::DstColor),
            9 => Some(Self::InvDstColor),
            10 => Some(Self::SrcAlphaSat),
            11 => Some(Self::BlendFactor),
            12 => Some(Self::InvBlendFactor),
            13 => Some(Self::Src1Color),
            14 => Some(Self::InvSrc1Color),
            15 => Some(Self::Src1Alpha),
            16 => Some(Self::InvSrc1Alpha),
            17 => Some(Self::AlphaFactor),
            18 => Some(Self::InvAlphaFactor),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum BlendOp {
    #[default]
    Add,
    Subtract,
    RevSubtract,
    Min,
    Max,
}

impl BlendOp {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Add => 0,
            Self::Subtract => 1,
            Self::RevSubtract => 2,
            Self::Min => 3,
            Self::Max => 4,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Add),
            1 => Some(Self::Subtract),
            2 => Some(Self::RevSubtract),
            3 => Some(Self::Min),
            4 => Some(Self::Max),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum LogicOp {
    Clear,
    Set,
    Copy,
    CopyInverted,
    #[default]
    Noop,
    Invert,
    And,
    Nand,
    Or,
    Nor,
    Xor,
    Equiv,
    AndReverse,
    AndInverted,
    OrReverse,
    OrInverted,
}

impl LogicOp {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Clear => 0,
            Self::Set => 1,
            Self::Copy => 2,
            Self::CopyInverted => 3,
            Self::Noop => 4,
            Self::Invert => 5,
            Self::And => 6,
            Self::Nand => 7,
            Self::Or => 8,
            Self::Nor => 9,
            Self::Xor => 10,
            Self::Equiv => 11,
            Self::AndReverse => 12,
            Self::AndInverted => 13,
            Self::OrReverse => 14,
            Self::OrInverted => 15,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Clear),
            1 => Some(Self::Set),
            2 => Some(Self::Copy),
            3 => Some(Self::CopyInverted),
            4 => Some(Self::Noop),
            5 => Some(Self::Invert),
            6 => Some(Self::And),
            7 => Some(Self::Nand),
            8 => Some(Self::Or),
            9 => Some(Self::Nor),
            10 => Some(Self::Xor),
            11 => Some(Self::Equiv),
            12 => Some(Self::AndReverse),
            13 => Some(Self::AndInverted),
            14 => Some(Self::OrReverse),
            15 => Some(Self::OrInverted),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum StencilOp {
    #[default]
    Keep,
    Zero,
    Replace,
    IncrSat,
    DecrSat,
    Invert,
    IncrWrap,
    DecrWrap,
}

impl StencilOp {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Keep => 0,
            Self::Zero => 1,
            Self::Replace => 2,
            Self::IncrSat => 3,
            Self::DecrSat => 4,
            Self::Invert => 5,
            Self::IncrWrap => 6,
            Self::DecrWrap => 7,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Keep),
            1 => Some(Self::Zero),
            2 => Some(Self::Replace),
            3 => Some(Self::IncrSat),
            4 => Some(Self::DecrSat),
            5 => Some(Self::Invert),
            6 => Some(Self::IncrWrap),
            7 => Some(Self::DecrWrap),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum PrimitiveTopology {
    #[default]
    Undefined,
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
    LineListAdj,
    LineStripAdj,
    TriangleListAdj,
    TriangleStripAdj,
    PatchList(u8),
    RectList,
}

impl PrimitiveTopology {
    #[must_use]
    pub const fn tag(self) -> (u8, u8) {
        match self {
            Self::Undefined => (0, 0),
            Self::PointList => (1, 0),
            Self::LineList => (2, 0),
            Self::LineStrip => (3, 0),
            Self::TriangleList => (4, 0),
            Self::TriangleStrip => (5, 0),
            Self::LineListAdj => (6, 0),
            Self::LineStripAdj => (7, 0),
            Self::TriangleListAdj => (8, 0),
            Self::TriangleStripAdj => (9, 0),
            Self::PatchList(count) => (10, count),
            Self::RectList => (11, 0),
        }
    }

    #[must_use]
    pub const fn from_tag(kind: u8, count: u8) -> Option<Self> {
        match (kind, count) {
            (0, 0) => Some(Self::Undefined),
            (1, 0) => Some(Self::PointList),
            (2, 0) => Some(Self::LineList),
            (3, 0) => Some(Self::LineStrip),
            (4, 0) => Some(Self::TriangleList),
            (5, 0) => Some(Self::TriangleStrip),
            (6, 0) => Some(Self::LineListAdj),
            (7, 0) => Some(Self::LineStripAdj),
            (8, 0) => Some(Self::TriangleListAdj),
            (9, 0) => Some(Self::TriangleStripAdj),
            (10, c) => Some(Self::PatchList(c)),
            (11, 0) => Some(Self::RectList),
            _ => None,
        }
    }
}

impl fmt::Display for PrimitiveTopology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
