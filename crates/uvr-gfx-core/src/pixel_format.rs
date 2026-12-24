// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fmt;

macro_rules! pixel_format_enum {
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

pixel_format_enum! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
    pub enum PixelFormat : u16 {
        #[default]
        Unknown = 0,
        Rgba32Float = 1,
        Rgba32Uint = 2,
        Rgba32Sint = 3,
        Rgb32Float = 4,
        Rgb32Uint = 5,
        Rgb32Sint = 6,
        Rgba16Float = 7,
        Rgba16Unorm = 8,
        Rgba16Uint = 9,
        Rgba16Snorm = 10,
        Rgba16Sint = 11,
        Rg32Float = 12,
        Rg32Uint = 13,
        Rg32Sint = 14,
        D32FloatS8X24Uint = 15,
        Rgb10A2Unorm = 16,
        Rgb10A2Uint = 17,
        R11G11B10Float = 18,
        Rgba8Unorm = 19,
        Rgba8UnormSrgb = 20,
        Rgba8Uint = 21,
        Rgba8Snorm = 22,
        Rgba8Sint = 23,
        Rg16Float = 24,
        Rg16Unorm = 25,
        Rg16Uint = 26,
        Rg16Snorm = 27,
        Rg16Sint = 28,
        D32Float = 29,
        R32Float = 30,
        R32Uint = 31,
        R32Sint = 32,
        D24UnormS8Uint = 33,
        Rg8Unorm = 34,
        Rg8Uint = 35,
        Rg8Snorm = 36,
        Rg8Sint = 37,
        R16Float = 38,
        D16Unorm = 39,
        R16Unorm = 40,
        R16Uint = 41,
        R16Snorm = 42,
        R16Sint = 43,
        R8Unorm = 44,
        R8Uint = 45,
        R8Snorm = 46,
        R8Sint = 47,
        Bgra8Unorm = 48,
        Bgra8UnormSrgb = 49,
        A8Unorm = 50,
        B5G6R5Unorm = 51,
        B5G5R5A1Unorm = 52,
        B4G4R4A4Unorm = 53,
        D16UnormS8Uint = 54,
        Bc1Unorm = 55,
        Bc1UnormSrgb = 56,
        Bc2Unorm = 57,
        Bc2UnormSrgb = 58,
        Bc3Unorm = 59,
        Bc3UnormSrgb = 60,
        Bc4Unorm = 61,
        Bc4Snorm = 62,
        Bc5Unorm = 63,
        Bc5Snorm = 64,
        Bc6hUf16 = 65,
        Bc6hSf16 = 66,
        Bc7Unorm = 67,
        Bc7UnormSrgb = 68,
        Rgb9E5Ufloat = 69,
        R32FloatX8X24Typeless = 70,
        X32TypelessG8X24Uint = 71,
        R24UnormX8Typeless = 72,
        X24TypelessG8Uint = 73,
        R16UnormX8Typeless = 74,
        X16TypelessG8Uint = 75,
    }
}

impl PixelFormat {
    #[must_use]
    pub const fn byte_size(self) -> Option<u32> {
        match self {
            Self::Unknown
            | Self::Bc1Unorm
            | Self::Bc1UnormSrgb
            | Self::Bc2Unorm
            | Self::Bc2UnormSrgb
            | Self::Bc3Unorm
            | Self::Bc3UnormSrgb
            | Self::Bc4Unorm
            | Self::Bc4Snorm
            | Self::Bc5Unorm
            | Self::Bc5Snorm
            | Self::Bc6hUf16
            | Self::Bc6hSf16
            | Self::Bc7Unorm
            | Self::Bc7UnormSrgb
            | Self::R32FloatX8X24Typeless
            | Self::X32TypelessG8X24Uint
            | Self::R24UnormX8Typeless
            | Self::X24TypelessG8Uint
            | Self::R16UnormX8Typeless
            | Self::X16TypelessG8Uint => None,
            Self::Rgba32Float | Self::Rgba32Uint | Self::Rgba32Sint => Some(16),
            Self::Rgb32Float | Self::Rgb32Uint | Self::Rgb32Sint => Some(12),
            Self::Rgba16Float
            | Self::Rgba16Unorm
            | Self::Rgba16Uint
            | Self::Rgba16Snorm
            | Self::Rgba16Sint
            | Self::Rg32Float
            | Self::Rg32Uint
            | Self::Rg32Sint
            | Self::D32FloatS8X24Uint => Some(8),
            Self::Rgb10A2Unorm
            | Self::Rgb10A2Uint
            | Self::R11G11B10Float
            | Self::Rgb9E5Ufloat
            | Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Rgba8Uint
            | Self::Rgba8Snorm
            | Self::Rgba8Sint
            | Self::Rg16Float
            | Self::Rg16Unorm
            | Self::Rg16Uint
            | Self::Rg16Snorm
            | Self::Rg16Sint
            | Self::D32Float
            | Self::R32Float
            | Self::R32Uint
            | Self::R32Sint
            | Self::D24UnormS8Uint
            | Self::D16UnormS8Uint
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb => Some(4),
            Self::Rg8Unorm
            | Self::Rg8Uint
            | Self::Rg8Snorm
            | Self::Rg8Sint
            | Self::R16Float
            | Self::D16Unorm
            | Self::R16Unorm
            | Self::R16Uint
            | Self::R16Snorm
            | Self::R16Sint
            | Self::B5G6R5Unorm
            | Self::B5G5R5A1Unorm
            | Self::B4G4R4A4Unorm => Some(2),
            Self::R8Unorm | Self::R8Uint | Self::R8Snorm | Self::R8Sint | Self::A8Unorm => Some(1),
        }
    }

    #[must_use]
    pub const fn has_stencil(self) -> bool {
        matches!(
            self,
            Self::D32FloatS8X24Uint | Self::D24UnormS8Uint | Self::D16UnormS8Uint
        )
    }

    #[must_use]
    pub const fn is_uint(self) -> bool {
        matches!(
            self,
            Self::Rgba32Uint
                | Self::Rgb32Uint
                | Self::Rgba16Uint
                | Self::Rg32Uint
                | Self::Rgb10A2Uint
                | Self::Rgba8Uint
                | Self::Rg16Uint
                | Self::R32Uint
                | Self::Rg8Uint
                | Self::R16Uint
                | Self::R8Uint
        )
    }

    #[must_use]
    pub const fn is_sint(self) -> bool {
        matches!(
            self,
            Self::Rgba32Sint
                | Self::Rgb32Sint
                | Self::Rgba16Sint
                | Self::Rg32Sint
                | Self::Rgba8Sint
                | Self::Rg16Sint
                | Self::R32Sint
                | Self::Rg8Sint
                | Self::R16Sint
                | Self::R8Sint
        )
    }

    #[must_use]
    pub const fn is_depth_stencil(self) -> bool {
        matches!(
            self,
            Self::D16Unorm
                | Self::D16UnormS8Uint
                | Self::D24UnormS8Uint
                | Self::D32Float
                | Self::D32FloatS8X24Uint
        )
    }

    #[must_use]
    pub const fn is_stencil_plane_view(self) -> bool {
        matches!(
            self,
            Self::X32TypelessG8X24Uint | Self::X24TypelessG8Uint | Self::X16TypelessG8Uint
        )
    }

    #[must_use]
    pub const fn srgb_unorm_sibling(self) -> Option<Self> {
        match self {
            Self::Rgba8Unorm => Some(Self::Rgba8UnormSrgb),
            Self::Rgba8UnormSrgb => Some(Self::Rgba8Unorm),
            Self::Bgra8Unorm => Some(Self::Bgra8UnormSrgb),
            Self::Bgra8UnormSrgb => Some(Self::Bgra8Unorm),
            Self::Bc1Unorm => Some(Self::Bc1UnormSrgb),
            Self::Bc1UnormSrgb => Some(Self::Bc1Unorm),
            Self::Bc2Unorm => Some(Self::Bc2UnormSrgb),
            Self::Bc2UnormSrgb => Some(Self::Bc2Unorm),
            Self::Bc3Unorm => Some(Self::Bc3UnormSrgb),
            Self::Bc3UnormSrgb => Some(Self::Bc3Unorm),
            Self::Bc7Unorm => Some(Self::Bc7UnormSrgb),
            Self::Bc7UnormSrgb => Some(Self::Bc7Unorm),
            _ => None,
        }
    }
}

impl fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

#[cfg(test)]
mod tests {
    use crate::PixelFormat;

    #[test]
    fn pixel_format_sizes_tags_and_depth_stencil_classification_hold() {
        assert_eq!(PixelFormat::A8Unorm.byte_size(), Some(1));
        assert_eq!(PixelFormat::B5G6R5Unorm.byte_size(), Some(2));
        assert_eq!(PixelFormat::B5G5R5A1Unorm.byte_size(), Some(2));
        assert_eq!(PixelFormat::B4G4R4A4Unorm.byte_size(), Some(2));
        assert_eq!(PixelFormat::D16UnormS8Uint.byte_size(), Some(4));
        assert_eq!(PixelFormat::Rgb9E5Ufloat.byte_size(), Some(4));
        assert_eq!(PixelFormat::Rgb9E5Ufloat.tag(), 69);
        assert!(!PixelFormat::Rgb9E5Ufloat.has_stencil());
        assert!(!PixelFormat::Rgb9E5Ufloat.is_depth_stencil());
        assert_eq!(PixelFormat::Rgb9E5Ufloat.srgb_unorm_sibling(), None);
        for (idx, srv_fmt) in [
            PixelFormat::R32FloatX8X24Typeless,
            PixelFormat::X32TypelessG8X24Uint,
            PixelFormat::R24UnormX8Typeless,
            PixelFormat::X24TypelessG8Uint,
            PixelFormat::R16UnormX8Typeless,
            PixelFormat::X16TypelessG8Uint,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(srv_fmt.byte_size(), None);
            assert_eq!(usize::from(srv_fmt.tag()), 70 + idx);
            assert!(!srv_fmt.has_stencil());
            assert!(!srv_fmt.is_depth_stencil());
            assert_eq!(srv_fmt.srgb_unorm_sibling(), None);
        }

        assert!(PixelFormat::D16UnormS8Uint.has_stencil());
        assert!(PixelFormat::D16UnormS8Uint.is_depth_stencil());
        assert!(PixelFormat::D16Unorm.is_depth_stencil());
        assert!(!PixelFormat::D16Unorm.has_stencil());
        assert!(!PixelFormat::Rgba8Unorm.is_depth_stencil());

        let new_formats = [
            PixelFormat::A8Unorm,
            PixelFormat::B5G6R5Unorm,
            PixelFormat::B5G5R5A1Unorm,
            PixelFormat::B4G4R4A4Unorm,
            PixelFormat::D16UnormS8Uint,
            PixelFormat::Bc1Unorm,
            PixelFormat::Bc1UnormSrgb,
            PixelFormat::Bc2Unorm,
            PixelFormat::Bc2UnormSrgb,
            PixelFormat::Bc3Unorm,
            PixelFormat::Bc3UnormSrgb,
            PixelFormat::Bc4Unorm,
            PixelFormat::Bc4Snorm,
            PixelFormat::Bc5Unorm,
            PixelFormat::Bc5Snorm,
            PixelFormat::Bc6hUf16,
            PixelFormat::Bc6hSf16,
            PixelFormat::Bc7Unorm,
            PixelFormat::Bc7UnormSrgb,
        ];
        for (offset, fmt) in new_formats.into_iter().enumerate() {
            assert_eq!(usize::from(fmt.tag()), 50 + offset);
            assert_eq!(PixelFormat::from_tag(fmt.tag()), Some(fmt));
        }
        for bc in &new_formats[5..] {
            assert_eq!(bc.byte_size(), None);
            assert!(!bc.has_stencil());
            assert!(!bc.is_depth_stencil());
        }
        assert_eq!(PixelFormat::from_tag(u16::MAX), None);
    }

    #[test]
    fn maps_srgb_and_unorm_sibling_formats() {
        let pairs = [
            (PixelFormat::Rgba8Unorm, PixelFormat::Rgba8UnormSrgb),
            (PixelFormat::Bgra8Unorm, PixelFormat::Bgra8UnormSrgb),
            (PixelFormat::Bc1Unorm, PixelFormat::Bc1UnormSrgb),
            (PixelFormat::Bc2Unorm, PixelFormat::Bc2UnormSrgb),
            (PixelFormat::Bc3Unorm, PixelFormat::Bc3UnormSrgb),
            (PixelFormat::Bc7Unorm, PixelFormat::Bc7UnormSrgb),
        ];
        for (unorm, srgb) in pairs {
            assert_eq!(unorm.srgb_unorm_sibling(), Some(srgb));
            assert_eq!(srgb.srgb_unorm_sibling(), Some(unorm));
        }
        assert_eq!(PixelFormat::R8Unorm.srgb_unorm_sibling(), None);
        assert_eq!(PixelFormat::D32Float.srgb_unorm_sibling(), None);
        assert_eq!(PixelFormat::Bc4Unorm.srgb_unorm_sibling(), None);
    }
}
