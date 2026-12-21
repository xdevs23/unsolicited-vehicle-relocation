// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fmt;

pub use crate::pixel_format::PixelFormat;

macro_rules! tagged_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident : $tag_ty:ty {
            $(
                $(#[$var_meta:meta])*
                $variant:ident = $tag:literal,
            )+
        }
    ) => {
        $(#[$meta])*
        pub enum $name {
            $(
                $(#[$var_meta])*
                $variant,
            )+
        }

        impl $name {
            #[must_use]
            pub const fn tag(self) -> $tag_ty {
                match self {
                    $(Self::$variant => $tag,)+
                }
            }

            #[must_use]
            pub const fn from_tag(tag: $tag_ty) -> Option<Self> {
                match tag {
                    $($tag => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

tagged_enum! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub enum FillMode : u8 {
        Wireframe = 0,
        #[default]
        Solid = 1,
    }
}

tagged_enum! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub enum CullMode : u8 {
        #[default]
        None = 0,
        Front = 1,
        Back = 2,
    }
}

tagged_enum! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub enum CompareOp : u8 {
        Never = 0,
        #[default]
        Less = 1,
        Equal = 2,
        LessOrEqual = 3,
        Greater = 4,
        NotEqual = 5,
        GreaterOrEqual = 6,
        Always = 7,
    }
}

tagged_enum! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub enum BlendFactor : u8 {
        Zero = 0,
        #[default]
        One = 1,
        SrcColor = 2,
        InvSrcColor = 3,
        SrcAlpha = 4,
        InvSrcAlpha = 5,
        DstAlpha = 6,
        InvDstAlpha = 7,
        DstColor = 8,
        InvDstColor = 9,
        SrcAlphaSat = 10,
        BlendFactor = 11,
        InvBlendFactor = 12,
        Src1Color = 13,
        InvSrc1Color = 14,
        Src1Alpha = 15,
        InvSrc1Alpha = 16,
        AlphaFactor = 17,
        InvAlphaFactor = 18,
    }
}

impl BlendFactor {
    #[must_use]
    pub const fn is_dual_src(self) -> bool {
        matches!(
            self,
            Self::Src1Color | Self::InvSrc1Color | Self::Src1Alpha | Self::InvSrc1Alpha
        )
    }
}

tagged_enum! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub enum BlendOp : u8 {
        #[default]
        Add = 0,
        Subtract = 1,
        RevSubtract = 2,
        Min = 3,
        Max = 4,
    }
}

tagged_enum! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub enum LogicOp : u8 {
        Clear = 0,
        Set = 1,
        Copy = 2,
        CopyInverted = 3,
        #[default]
        Noop = 4,
        Invert = 5,
        And = 6,
        Nand = 7,
        Or = 8,
        Nor = 9,
        Xor = 10,
        Equiv = 11,
        AndReverse = 12,
        AndInverted = 13,
        OrReverse = 14,
        OrInverted = 15,
    }
}

tagged_enum! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub enum StencilOp : u8 {
        #[default]
        Keep = 0,
        Zero = 1,
        Replace = 2,
        IncrSat = 3,
        DecrSat = 4,
        Invert = 5,
        IncrWrap = 6,
        DecrWrap = 7,
    }
}

macro_rules! topology_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            unit: {
                $(
                    $(#[$unit_meta:meta])*
                    $unit_variant:ident = $unit_tag:literal,
                )+
            },
            payload: {
                $(
                    $(#[$pay_meta:meta])*
                    $pay_variant:ident($pay_ty:ty) = $pay_tag:literal,
                )+
            },
        }
    ) => {
        $(#[$meta])*
        pub enum $name {
            $(
                $(#[$unit_meta])*
                $unit_variant,
            )+
            $(
                $(#[$pay_meta])*
                $pay_variant($pay_ty),
            )+
        }

        impl $name {
            #[must_use]
            pub const fn tag(self) -> (u8, u8) {
                match self {
                    $(Self::$unit_variant => ($unit_tag, 0),)+
                    $(Self::$pay_variant(count) => ($pay_tag, count),)+
                }
            }

            #[must_use]
            pub const fn from_tag(kind: u8, count: u8) -> Option<Self> {
                match (kind, count) {
                    $(($unit_tag, 0) => Some(Self::$unit_variant),)+
                    $(($pay_tag, c) => Some(Self::$pay_variant(c)),)+
                    _ => None,
                }
            }
        }
    };
}

topology_enum! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub enum PrimitiveTopology {
        unit: {
            #[default]
            Undefined = 0,
            PointList = 1,
            LineList = 2,
            LineStrip = 3,
            TriangleList = 4,
            TriangleStrip = 5,
            LineListAdj = 6,
            LineStripAdj = 7,
            TriangleListAdj = 8,
            TriangleStripAdj = 9,
            RectList = 11,
        },
        payload: {
            PatchList(u8) = 10,
        },
    }
}

impl fmt::Display for PrimitiveTopology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
