// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use crate::error::XgError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneFormat {
    pub bytes_per_element: u32,
    pub block_width: u32,
    pub block_height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecondaryPlane {
    None,
    Stencil,
    Chroma(PlaneFormat),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormatInfo {
    pub bytes_per_element: u32,
    pub block_width: u32,
    pub block_height: u32,
    pub is_depth: bool,
    pub secondary_plane: SecondaryPlane,
}

impl FormatInfo {
    #[must_use]
    pub const fn uncompressed(bytes_per_element: u32) -> Self {
        Self {
            bytes_per_element,
            block_width: 1,
            block_height: 1,
            is_depth: false,
            secondary_plane: SecondaryPlane::None,
        }
    }

    #[must_use]
    pub const fn block_2x1(bytes_per_element: u32) -> Self {
        Self {
            bytes_per_element,
            block_width: 2,
            block_height: 1,
            is_depth: false,
            secondary_plane: SecondaryPlane::None,
        }
    }

    #[must_use]
    pub const fn block_4x4(bytes_per_block: u32) -> Self {
        Self {
            bytes_per_element: bytes_per_block,
            block_width: 4,
            block_height: 4,
            is_depth: false,
            secondary_plane: SecondaryPlane::None,
        }
    }

    #[must_use]
    pub const fn depth(bytes_per_element: u32, has_stencil_plane: bool) -> Self {
        Self {
            bytes_per_element,
            block_width: 1,
            block_height: 1,
            is_depth: true,
            secondary_plane: if has_stencil_plane {
                SecondaryPlane::Stencil
            } else {
                SecondaryPlane::None
            },
        }
    }

    #[must_use]
    pub const fn planar_yuv(
        luma_bpe: u32,
        chroma_bpe: u32,
        chroma_block_width: u32,
        chroma_block_height: u32,
    ) -> Self {
        Self {
            bytes_per_element: luma_bpe,
            block_width: 1,
            block_height: 1,
            is_depth: false,
            secondary_plane: SecondaryPlane::Chroma(PlaneFormat {
                bytes_per_element: chroma_bpe,
                block_width: chroma_block_width,
                block_height: chroma_block_height,
            }),
        }
    }

    #[must_use]
    pub const fn is_block_compressed(self) -> bool {
        self.block_width > 1 || self.block_height > 1
    }

    #[must_use]
    pub const fn is_planar_yuv(self) -> bool {
        matches!(self.secondary_plane, SecondaryPlane::Chroma(_))
    }

    #[must_use]
    pub const fn chroma_plane(self) -> Option<PlaneFormat> {
        match self.secondary_plane {
            SecondaryPlane::Chroma(chroma) => Some(chroma),
            SecondaryPlane::None | SecondaryPlane::Stencil => None,
        }
    }

    #[must_use]
    pub const fn plane_count(self) -> u32 {
        match self.secondary_plane {
            SecondaryPlane::None => 1,
            SecondaryPlane::Stencil | SecondaryPlane::Chroma(_) => 2,
        }
    }

    pub const fn plane_format(self, plane: u32) -> Result<PlaneFormat, XgError> {
        match (plane, self.secondary_plane) {
            (0, _) => Ok(PlaneFormat {
                bytes_per_element: self.bytes_per_element,
                block_width: self.block_width,
                block_height: self.block_height,
            }),
            (1, SecondaryPlane::Stencil) => Ok(PlaneFormat {
                bytes_per_element: 1,
                block_width: 1,
                block_height: 1,
            }),
            (1, SecondaryPlane::Chroma(chroma)) => Ok(chroma),
            _ => Err(XgError::OutOfBounds),
        }
    }

    pub const fn from_dxgi(dxgi_format: u32) -> Result<Self, XgError> {
        match dxgi_format {
            1..=4 => Ok(Self::uncompressed(16)),
            9..=18 | 102 => Ok(Self::uncompressed(8)),
            19 | 20 | 44 | 45 => Ok(Self::depth(4, true)),
            21 | 23..=39 | 41..=43 | 46 | 67 | 87..=93 | 100 | 101 | 116 | 117 | 189 => {
                Ok(Self::uncompressed(4))
            }
            22 | 47 | 60..=65 | 111..=113 | 120 | 190 => Ok(Self::uncompressed(1)),
            40 => Ok(Self::depth(4, false)),
            48..=54 | 56..=59 | 85 | 86 | 114 | 115 | 119 | 191 => Ok(Self::uncompressed(2)),
            55 => Ok(Self::depth(2, false)),
            68 | 69 | 107 => Ok(Self::block_2x1(4)),
            108 | 109 => Ok(Self::block_2x1(8)),
            70..=72 | 79..=81 => Ok(Self::block_4x4(8)),
            73..=78 | 82..=84 | 94..=99 => Ok(Self::block_4x4(16)),
            103 => Ok(Self::planar_yuv(1, 2, 2, 2)),
            104 | 105 => Ok(Self::planar_yuv(2, 4, 2, 2)),
            110 => Ok(Self::planar_yuv(1, 2, 4, 1)),
            118 => Ok(Self::depth(2, true)),
            130 => Ok(Self::planar_yuv(1, 2, 2, 1)),
            _ => Err(XgError::UnsupportedFormat { dxgi_format }),
        }
    }
}
