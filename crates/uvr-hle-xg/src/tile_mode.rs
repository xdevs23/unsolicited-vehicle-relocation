// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_runtime_core::SwizzleMode;

use crate::error::XgError;

pub const TILE_256B_BYTES: u64 = 256;
pub const TILE_4K_BYTES: u64 = 4_096;
pub const TILE_64K_BYTES: u64 = 65_536;

pub const XG_SWIZZLE_LINEAR: u32 = SwizzleMode::Linear.to_wire();
pub const XG_SWIZZLE_256B_S: u32 = SwizzleMode::Standard256B.to_wire();
pub const XG_SWIZZLE_256B_D: u32 = SwizzleMode::Display256B.to_wire();
pub const XG_SWIZZLE_256B_R: u32 = SwizzleMode::Rotated256B.to_wire();
pub const XG_SWIZZLE_4KB_Z: u32 = SwizzleMode::ZOrder4K.to_wire();
pub const XG_SWIZZLE_4KB_S: u32 = SwizzleMode::Standard4K.to_wire();
pub const XG_SWIZZLE_4KB_D: u32 = SwizzleMode::Display4K.to_wire();
pub const XG_SWIZZLE_4KB_R: u32 = SwizzleMode::Rotated4K.to_wire();
pub const XG_SWIZZLE_64KB_Z: u32 = SwizzleMode::ZOrder64K.to_wire();
pub const XG_SWIZZLE_64KB_S: u32 = SwizzleMode::Standard64K.to_wire();
pub const XG_SWIZZLE_64KB_D: u32 = SwizzleMode::Display64K.to_wire();
pub const XG_SWIZZLE_64KB_R: u32 = SwizzleMode::Rotated64K.to_wire();
pub const XG_SWIZZLE_64KB_Z_T: u32 = SwizzleMode::ZOrder64KThin.to_wire();
pub const XG_SWIZZLE_64KB_S_T: u32 = SwizzleMode::Standard64KThin.to_wire();
pub const XG_SWIZZLE_64KB_D_T: u32 = SwizzleMode::Display64KThin.to_wire();
pub const XG_SWIZZLE_64KB_R_T: u32 = SwizzleMode::Rotated64KThin.to_wire();
pub const XG_SWIZZLE_4KB_Z_X: u32 = SwizzleMode::ZOrder4KXor.to_wire();
pub const XG_SWIZZLE_4KB_S_X: u32 = SwizzleMode::Standard4KXor.to_wire();
pub const XG_SWIZZLE_4KB_D_X: u32 = SwizzleMode::Display4KXor.to_wire();
pub const XG_SWIZZLE_4KB_R_X: u32 = SwizzleMode::Rotated4KXor.to_wire();
pub const XG_SWIZZLE_64KB_Z_X: u32 = SwizzleMode::ZOrder64KXor.to_wire();
pub const XG_SWIZZLE_64KB_S_X: u32 = SwizzleMode::Standard64KXor.to_wire();
pub const XG_SWIZZLE_64KB_D_X: u32 = SwizzleMode::Display64KXor.to_wire();
pub const XG_SWIZZLE_64KB_R_X: u32 = SwizzleMode::Rotated64KXor.to_wire();
pub const XG_SWIZZLE_VAR_Z_X: u32 = SwizzleMode::ZOrderVarXor.to_wire();
pub const XG_SWIZZLE_VAR_S_X: u32 = SwizzleMode::StandardVarXor.to_wire();
pub const XG_SWIZZLE_VAR_D_X: u32 = SwizzleMode::DisplayVarXor.to_wire();
pub const XG_SWIZZLE_VAR_R_X: u32 = SwizzleMode::RotatedVarXor.to_wire();

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TileBlockSize {
    Bytes256,
    Bytes4K,
    Bytes64K,
}

impl TileBlockSize {
    #[must_use]
    pub const fn byte_size(self) -> u64 {
        match self {
            Self::Bytes256 => TILE_256B_BYTES,
            Self::Bytes4K => TILE_4K_BYTES,
            Self::Bytes64K => TILE_64K_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TileSwizzlePattern {
    ZOrder,
    Standard,
    Display,
    Rotated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TileMode {
    Linear,
    Sw256BS,
    Sw256BD,
    Sw256BR,
    Sw4KbZ,
    Sw4KbS,
    Sw4KbD,
    Sw4KbR,
    Sw64KbZ,
    Sw64KbS,
    Sw64KbD,
    Sw64KbR,
    Sw64KbZT,
    Sw64KbST,
    Sw64KbDT,
    Sw64KbRT,
    Sw4KbZX,
    Sw4KbSX,
    Sw4KbDX,
    Sw4KbRX,
    Sw64KbZX,
    Sw64KbSX,
    Sw64KbDX,
    Sw64KbRX,
    SwVarZX,
    SwVarSX,
    SwVarDX,
    SwVarRX,
}

impl TileMode {
    pub const fn from_wire(raw: u32) -> Result<Self, XgError> {
        match SwizzleMode::from_wire(raw) {
            Some(mode) => Ok(Self::from_swizzle_mode(mode)),
            None => Err(XgError::UnsupportedTileMode { mode: raw }),
        }
    }

    #[must_use]
    pub const fn to_wire(self) -> u32 {
        self.to_swizzle_mode().to_wire()
    }

    #[must_use]
    pub const fn to_swizzle_mode(self) -> SwizzleMode {
        match self {
            Self::Linear => SwizzleMode::Linear,
            Self::Sw256BS => SwizzleMode::Standard256B,
            Self::Sw256BD => SwizzleMode::Display256B,
            Self::Sw256BR => SwizzleMode::Rotated256B,
            Self::Sw4KbZ => SwizzleMode::ZOrder4K,
            Self::Sw4KbS => SwizzleMode::Standard4K,
            Self::Sw4KbD => SwizzleMode::Display4K,
            Self::Sw4KbR => SwizzleMode::Rotated4K,
            Self::Sw64KbZ => SwizzleMode::ZOrder64K,
            Self::Sw64KbS => SwizzleMode::Standard64K,
            Self::Sw64KbD => SwizzleMode::Display64K,
            Self::Sw64KbR => SwizzleMode::Rotated64K,
            Self::Sw64KbZT => SwizzleMode::ZOrder64KThin,
            Self::Sw64KbST => SwizzleMode::Standard64KThin,
            Self::Sw64KbDT => SwizzleMode::Display64KThin,
            Self::Sw64KbRT => SwizzleMode::Rotated64KThin,
            Self::Sw4KbZX => SwizzleMode::ZOrder4KXor,
            Self::Sw4KbSX => SwizzleMode::Standard4KXor,
            Self::Sw4KbDX => SwizzleMode::Display4KXor,
            Self::Sw4KbRX => SwizzleMode::Rotated4KXor,
            Self::Sw64KbZX => SwizzleMode::ZOrder64KXor,
            Self::Sw64KbSX => SwizzleMode::Standard64KXor,
            Self::Sw64KbDX => SwizzleMode::Display64KXor,
            Self::Sw64KbRX => SwizzleMode::Rotated64KXor,
            Self::SwVarZX => SwizzleMode::ZOrderVarXor,
            Self::SwVarSX => SwizzleMode::StandardVarXor,
            Self::SwVarDX => SwizzleMode::DisplayVarXor,
            Self::SwVarRX => SwizzleMode::RotatedVarXor,
        }
    }

    #[must_use]
    pub const fn from_swizzle_mode(mode: SwizzleMode) -> Self {
        match mode {
            SwizzleMode::Linear => Self::Linear,
            SwizzleMode::Standard256B => Self::Sw256BS,
            SwizzleMode::Display256B => Self::Sw256BD,
            SwizzleMode::Rotated256B => Self::Sw256BR,
            SwizzleMode::ZOrder4K => Self::Sw4KbZ,
            SwizzleMode::Standard4K => Self::Sw4KbS,
            SwizzleMode::Display4K => Self::Sw4KbD,
            SwizzleMode::Rotated4K => Self::Sw4KbR,
            SwizzleMode::ZOrder64K => Self::Sw64KbZ,
            SwizzleMode::Standard64K => Self::Sw64KbS,
            SwizzleMode::Display64K => Self::Sw64KbD,
            SwizzleMode::Rotated64K => Self::Sw64KbR,
            SwizzleMode::ZOrder64KThin => Self::Sw64KbZT,
            SwizzleMode::Standard64KThin => Self::Sw64KbST,
            SwizzleMode::Display64KThin => Self::Sw64KbDT,
            SwizzleMode::Rotated64KThin => Self::Sw64KbRT,
            SwizzleMode::ZOrder4KXor => Self::Sw4KbZX,
            SwizzleMode::Standard4KXor => Self::Sw4KbSX,
            SwizzleMode::Display4KXor => Self::Sw4KbDX,
            SwizzleMode::Rotated4KXor => Self::Sw4KbRX,
            SwizzleMode::ZOrder64KXor => Self::Sw64KbZX,
            SwizzleMode::Standard64KXor => Self::Sw64KbSX,
            SwizzleMode::Display64KXor => Self::Sw64KbDX,
            SwizzleMode::Rotated64KXor => Self::Sw64KbRX,
            SwizzleMode::ZOrderVarXor => Self::SwVarZX,
            SwizzleMode::StandardVarXor => Self::SwVarSX,
            SwizzleMode::DisplayVarXor => Self::SwVarDX,
            SwizzleMode::RotatedVarXor => Self::SwVarRX,
        }
    }

    #[must_use]
    pub const fn block_size(self) -> Option<TileBlockSize> {
        match self {
            Self::Linear => None,
            Self::Sw256BS | Self::Sw256BD | Self::Sw256BR => Some(TileBlockSize::Bytes256),
            Self::Sw4KbZ
            | Self::Sw4KbS
            | Self::Sw4KbD
            | Self::Sw4KbR
            | Self::Sw4KbZX
            | Self::Sw4KbSX
            | Self::Sw4KbDX
            | Self::Sw4KbRX => Some(TileBlockSize::Bytes4K),
            Self::Sw64KbZ
            | Self::Sw64KbS
            | Self::Sw64KbD
            | Self::Sw64KbR
            | Self::Sw64KbZT
            | Self::Sw64KbST
            | Self::Sw64KbDT
            | Self::Sw64KbRT
            | Self::Sw64KbZX
            | Self::Sw64KbSX
            | Self::Sw64KbDX
            | Self::Sw64KbRX
            | Self::SwVarZX
            | Self::SwVarSX
            | Self::SwVarDX
            | Self::SwVarRX => Some(TileBlockSize::Bytes64K),
        }
    }

    #[must_use]
    pub const fn pattern(self) -> Option<TileSwizzlePattern> {
        match self {
            Self::Linear => None,
            Self::Sw4KbZ
            | Self::Sw64KbZ
            | Self::Sw64KbZT
            | Self::Sw4KbZX
            | Self::Sw64KbZX
            | Self::SwVarZX => Some(TileSwizzlePattern::ZOrder),
            Self::Sw256BS
            | Self::Sw4KbS
            | Self::Sw64KbS
            | Self::Sw64KbST
            | Self::Sw4KbSX
            | Self::Sw64KbSX
            | Self::SwVarSX => Some(TileSwizzlePattern::Standard),
            Self::Sw256BD
            | Self::Sw4KbD
            | Self::Sw64KbD
            | Self::Sw64KbDT
            | Self::Sw4KbDX
            | Self::Sw64KbDX
            | Self::SwVarDX => Some(TileSwizzlePattern::Display),
            Self::Sw256BR
            | Self::Sw4KbR
            | Self::Sw64KbR
            | Self::Sw64KbRT
            | Self::Sw4KbRX
            | Self::Sw64KbRX
            | Self::SwVarRX => Some(TileSwizzlePattern::Rotated),
        }
    }

    #[must_use]
    pub const fn uses_xor(self) -> bool {
        matches!(
            self,
            Self::Sw4KbZX
                | Self::Sw4KbSX
                | Self::Sw4KbDX
                | Self::Sw4KbRX
                | Self::Sw64KbZX
                | Self::Sw64KbSX
                | Self::Sw64KbDX
                | Self::Sw64KbRX
                | Self::SwVarZX
                | Self::SwVarSX
                | Self::SwVarDX
                | Self::SwVarRX
        )
    }

    #[must_use]
    pub const fn is_thick_3d(self, is_3d: bool) -> bool {
        is_3d
            && (matches!(
                self.pattern(),
                Some(TileSwizzlePattern::Standard | TileSwizzlePattern::ZOrder)
            ) || matches!(self, Self::Sw64KbDX | Self::SwVarDX))
    }
}

impl From<SwizzleMode> for TileMode {
    fn from(mode: SwizzleMode) -> Self {
        Self::from_swizzle_mode(mode)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileExtent {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl TileExtent {
    pub const fn for_mode_samples(
        mode: TileMode,
        bytes_per_element: u32,
        is_3d: bool,
        sample_count: u32,
    ) -> Result<Self, XgError> {
        let Some(block) = mode.block_size() else {
            return Err(XgError::UnsupportedTileMode {
                mode: mode.to_wire(),
            });
        };
        if is_3d && matches!(block, TileBlockSize::Bytes256) {
            return Err(XgError::UnsupportedTileMode {
                mode: mode.to_wire(),
            });
        }
        let use_thick = mode.is_thick_3d(is_3d);
        if !matches!(sample_count, 1 | 2 | 4 | 8) || (sample_count > 1 && use_thick) {
            return Err(XgError::InvalidDimensions {
                width: bytes_per_element,
                height: sample_count,
                depth: 0,
            });
        }
        if !matches!(bytes_per_element, 1 | 2 | 4 | 8 | 16) {
            return Err(XgError::InvalidDimensions {
                width: bytes_per_element,
                height: 0,
                depth: 0,
            });
        }
        if use_thick {
            let dims = match block {
                TileBlockSize::Bytes256 => {
                    return Err(XgError::UnsupportedTileMode {
                        mode: mode.to_wire(),
                    });
                }
                TileBlockSize::Bytes4K => match bytes_per_element {
                    1 => Some((16, 16, 16)),
                    2 => Some((8, 16, 16)),
                    4 => Some((8, 16, 8)),
                    8 => Some((8, 8, 8)),
                    16 => Some((4, 8, 8)),
                    _ => None,
                },
                TileBlockSize::Bytes64K => match bytes_per_element {
                    1 => Some((64, 32, 32)),
                    2 => Some((32, 32, 32)),
                    4 => Some((32, 32, 16)),
                    8 => Some((32, 16, 16)),
                    16 => Some((16, 16, 16)),
                    _ => None,
                },
            };
            return match dims {
                Some((width, height, depth)) => Ok(Self {
                    width,
                    height,
                    depth,
                }),
                None => Err(XgError::InvalidDimensions {
                    width: bytes_per_element,
                    height: 0,
                    depth: 0,
                }),
            };
        }
        let log2_blk = match block {
            TileBlockSize::Bytes256 => 8u32,
            TileBlockSize::Bytes4K => 12u32,
            TileBlockSize::Bytes64K => 16u32,
        };
        let log2_bpe = bytes_per_element.trailing_zeros();
        let log2_samples = sample_count.trailing_zeros();
        let used = log2_bpe + log2_samples;
        if log2_blk < used {
            return Err(XgError::InvalidDimensions {
                width: bytes_per_element,
                height: sample_count,
                depth: 0,
            });
        }
        let log2_elems = log2_blk - used;
        Ok(Self {
            width: 1u32 << log2_elems.div_ceil(2),
            height: 1u32 << (log2_elems / 2),
            depth: 1,
        })
    }

    pub const fn tile_bytes(self, bytes_per_element: u32) -> Result<u64, XgError> {
        let Some(xy) = (self.width as u64).checked_mul(self.height as u64) else {
            return Err(XgError::Overflow);
        };
        let Some(xyz) = xy.checked_mul(self.depth as u64) else {
            return Err(XgError::Overflow);
        };
        match xyz.checked_mul(bytes_per_element as u64) {
            Some(total) => Ok(total),
            None => Err(XgError::Overflow),
        }
    }
}
