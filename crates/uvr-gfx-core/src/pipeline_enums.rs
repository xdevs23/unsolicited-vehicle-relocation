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
}

impl fmt::Display for PrimitiveTopology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
