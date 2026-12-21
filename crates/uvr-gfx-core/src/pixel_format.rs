// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum PixelFormat {
    #[default]
    Unknown,
    Rgba32Float,
    Rgba32Uint,
    Rgba32Sint,
    Rgb32Float,
    Rgb32Uint,
    Rgb32Sint,
    Rgba16Float,
    Rgba16Unorm,
    Rgba16Uint,
    Rgba16Snorm,
    Rgba16Sint,
    Rg32Float,
    Rg32Uint,
    Rg32Sint,
    D32FloatS8X24Uint,
    Rgb10A2Unorm,
    Rgb10A2Uint,
    R11G11B10Float,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Rgba8Uint,
    Rgba8Snorm,
    Rgba8Sint,
    Rg16Float,
    Rg16Unorm,
    Rg16Uint,
    Rg16Snorm,
    Rg16Sint,
    D32Float,
    R32Float,
    R32Uint,
    R32Sint,
    D24UnormS8Uint,
    Rg8Unorm,
    Rg8Uint,
    Rg8Snorm,
    Rg8Sint,
    R16Float,
    D16Unorm,
    R16Unorm,
    R16Uint,
    R16Snorm,
    R16Sint,
    R8Unorm,
    R8Uint,
    R8Snorm,
    R8Sint,
    Bgra8Unorm,
    Bgra8UnormSrgb,
    A8Unorm,
    B5G6R5Unorm,
    B5G5R5A1Unorm,
    B4G4R4A4Unorm,
    D16UnormS8Uint,
    Bc1Unorm,
    Bc1UnormSrgb,
    Bc2Unorm,
    Bc2UnormSrgb,
    Bc3Unorm,
    Bc3UnormSrgb,
    Bc4Unorm,
    Bc4Snorm,
    Bc5Unorm,
    Bc5Snorm,
    Bc6hUf16,
    Bc6hSf16,
    Bc7Unorm,
    Bc7UnormSrgb,
    Rgb9E5Ufloat,
    R32FloatX8X24Typeless,
    X32TypelessG8X24Uint,
    R24UnormX8Typeless,
    X24TypelessG8Uint,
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
            | Self::X24TypelessG8Uint => None,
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

    #[must_use]
    pub const fn tag(self) -> u16 {
        match self {
            Self::Unknown => 0,
            Self::Rgba32Float => 1,
            Self::Rgba32Uint => 2,
            Self::Rgba32Sint => 3,
            Self::Rgb32Float => 4,
            Self::Rgb32Uint => 5,
            Self::Rgb32Sint => 6,
            Self::Rgba16Float => 7,
            Self::Rgba16Unorm => 8,
            Self::Rgba16Uint => 9,
            Self::Rgba16Snorm => 10,
            Self::Rgba16Sint => 11,
            Self::Rg32Float => 12,
            Self::Rg32Uint => 13,
            Self::Rg32Sint => 14,
            Self::D32FloatS8X24Uint => 15,
            Self::Rgb10A2Unorm => 16,
            Self::Rgb10A2Uint => 17,
            Self::R11G11B10Float => 18,
            Self::Rgba8Unorm => 19,
            Self::Rgba8UnormSrgb => 20,
            Self::Rgba8Uint => 21,
            Self::Rgba8Snorm => 22,
            Self::Rgba8Sint => 23,
            Self::Rg16Float => 24,
            Self::Rg16Unorm => 25,
            Self::Rg16Uint => 26,
            Self::Rg16Snorm => 27,
            Self::Rg16Sint => 28,
            Self::D32Float => 29,
            Self::R32Float => 30,
            Self::R32Uint => 31,
            Self::R32Sint => 32,
            Self::D24UnormS8Uint => 33,
            Self::Rg8Unorm => 34,
            Self::Rg8Uint => 35,
            Self::Rg8Snorm => 36,
            Self::Rg8Sint => 37,
            Self::R16Float => 38,
            Self::D16Unorm => 39,
            Self::R16Unorm => 40,
            Self::R16Uint => 41,
            Self::R16Snorm => 42,
            Self::R16Sint => 43,
            Self::R8Unorm => 44,
            Self::R8Uint => 45,
            Self::R8Snorm => 46,
            Self::R8Sint => 47,
            Self::Bgra8Unorm => 48,
            Self::Bgra8UnormSrgb => 49,
            Self::A8Unorm => 50,
            Self::B5G6R5Unorm => 51,
            Self::B5G5R5A1Unorm => 52,
            Self::B4G4R4A4Unorm => 53,
            Self::D16UnormS8Uint => 54,
            Self::Bc1Unorm => 55,
            Self::Bc1UnormSrgb => 56,
            Self::Bc2Unorm => 57,
            Self::Bc2UnormSrgb => 58,
            Self::Bc3Unorm => 59,
            Self::Bc3UnormSrgb => 60,
            Self::Bc4Unorm => 61,
            Self::Bc4Snorm => 62,
            Self::Bc5Unorm => 63,
            Self::Bc5Snorm => 64,
            Self::Bc6hUf16 => 65,
            Self::Bc6hSf16 => 66,
            Self::Bc7Unorm => 67,
            Self::Bc7UnormSrgb => 68,
            Self::Rgb9E5Ufloat => 69,
            Self::R32FloatX8X24Typeless => 70,
            Self::X32TypelessG8X24Uint => 71,
            Self::R24UnormX8Typeless => 72,
            Self::X24TypelessG8Uint => 73,
        }
    }

    #[must_use]
    pub fn from_tag(tag: u16) -> Option<Self> {
        const BY_TAG: [PixelFormat; 74] = [
            PixelFormat::Unknown,
            PixelFormat::Rgba32Float,
            PixelFormat::Rgba32Uint,
            PixelFormat::Rgba32Sint,
            PixelFormat::Rgb32Float,
            PixelFormat::Rgb32Uint,
            PixelFormat::Rgb32Sint,
            PixelFormat::Rgba16Float,
            PixelFormat::Rgba16Unorm,
            PixelFormat::Rgba16Uint,
            PixelFormat::Rgba16Snorm,
            PixelFormat::Rgba16Sint,
            PixelFormat::Rg32Float,
            PixelFormat::Rg32Uint,
            PixelFormat::Rg32Sint,
            PixelFormat::D32FloatS8X24Uint,
            PixelFormat::Rgb10A2Unorm,
            PixelFormat::Rgb10A2Uint,
            PixelFormat::R11G11B10Float,
            PixelFormat::Rgba8Unorm,
            PixelFormat::Rgba8UnormSrgb,
            PixelFormat::Rgba8Uint,
            PixelFormat::Rgba8Snorm,
            PixelFormat::Rgba8Sint,
            PixelFormat::Rg16Float,
            PixelFormat::Rg16Unorm,
            PixelFormat::Rg16Uint,
            PixelFormat::Rg16Snorm,
            PixelFormat::Rg16Sint,
            PixelFormat::D32Float,
            PixelFormat::R32Float,
            PixelFormat::R32Uint,
            PixelFormat::R32Sint,
            PixelFormat::D24UnormS8Uint,
            PixelFormat::Rg8Unorm,
            PixelFormat::Rg8Uint,
            PixelFormat::Rg8Snorm,
            PixelFormat::Rg8Sint,
            PixelFormat::R16Float,
            PixelFormat::D16Unorm,
            PixelFormat::R16Unorm,
            PixelFormat::R16Uint,
            PixelFormat::R16Snorm,
            PixelFormat::R16Sint,
            PixelFormat::R8Unorm,
            PixelFormat::R8Uint,
            PixelFormat::R8Snorm,
            PixelFormat::R8Sint,
            PixelFormat::Bgra8Unorm,
            PixelFormat::Bgra8UnormSrgb,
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
            PixelFormat::Rgb9E5Ufloat,
            PixelFormat::R32FloatX8X24Typeless,
            PixelFormat::X32TypelessG8X24Uint,
            PixelFormat::R24UnormX8Typeless,
            PixelFormat::X24TypelessG8Uint,
        ];
        BY_TAG.get(usize::from(tag)).copied()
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
        }
        for bc in &new_formats[5..] {
            assert_eq!(bc.byte_size(), None);
            assert!(!bc.has_stencil());
            assert!(!bc.is_depth_stencil());
        }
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
