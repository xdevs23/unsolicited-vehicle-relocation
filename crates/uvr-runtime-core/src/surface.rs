// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;

use uvr_registry_core::Capability;

use crate::error::RuntimeError;

pub const TEXTURE_LAYOUT_SWIZZLE_BASE: u32 = 0x100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwizzleMode {
    Linear,
    Standard256B,
    Display256B,
    Rotated256B,
    ZOrder4K,
    Standard4K,
    Display4K,
    Rotated4K,
    ZOrder64K,
    Standard64K,
    Display64K,
    Rotated64K,
    ZOrder64KThin,
    Standard64KThin,
    Display64KThin,
    Rotated64KThin,
    ZOrder4KXor,
    Standard4KXor,
    Display4KXor,
    Rotated4KXor,
    ZOrder64KXor,
    Standard64KXor,
    Display64KXor,
    Rotated64KXor,
    ZOrderVarXor,
    StandardVarXor,
    DisplayVarXor,
    RotatedVarXor,
}

impl SwizzleMode {
    #[must_use]
    pub const fn from_wire(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Linear),
            1 => Some(Self::Standard256B),
            2 => Some(Self::Display256B),
            3 => Some(Self::Rotated256B),
            4 => Some(Self::ZOrder4K),
            5 => Some(Self::Standard4K),
            6 => Some(Self::Display4K),
            7 => Some(Self::Rotated4K),
            8 => Some(Self::ZOrder64K),
            9 => Some(Self::Standard64K),
            10 => Some(Self::Display64K),
            11 => Some(Self::Rotated64K),
            16 => Some(Self::ZOrder64KThin),
            17 => Some(Self::Standard64KThin),
            18 => Some(Self::Display64KThin),
            19 => Some(Self::Rotated64KThin),
            20 => Some(Self::ZOrder4KXor),
            21 => Some(Self::Standard4KXor),
            22 => Some(Self::Display4KXor),
            23 => Some(Self::Rotated4KXor),
            24 => Some(Self::ZOrder64KXor),
            25 => Some(Self::Standard64KXor),
            26 => Some(Self::Display64KXor),
            27 => Some(Self::Rotated64KXor),
            28 => Some(Self::ZOrderVarXor),
            29 => Some(Self::StandardVarXor),
            30 => Some(Self::DisplayVarXor),
            31 => Some(Self::RotatedVarXor),
            _ => None,
        }
    }

    #[must_use]
    pub const fn to_wire(self) -> u32 {
        match self {
            Self::Linear => 0,
            Self::Standard256B => 1,
            Self::Display256B => 2,
            Self::Rotated256B => 3,
            Self::ZOrder4K => 4,
            Self::Standard4K => 5,
            Self::Display4K => 6,
            Self::Rotated4K => 7,
            Self::ZOrder64K => 8,
            Self::Standard64K => 9,
            Self::Display64K => 10,
            Self::Rotated64K => 11,
            Self::ZOrder64KThin => 16,
            Self::Standard64KThin => 17,
            Self::Display64KThin => 18,
            Self::Rotated64KThin => 19,
            Self::ZOrder4KXor => 20,
            Self::Standard4KXor => 21,
            Self::Display4KXor => 22,
            Self::Rotated4KXor => 23,
            Self::ZOrder64KXor => 24,
            Self::Standard64KXor => 25,
            Self::Display64KXor => 26,
            Self::Rotated64KXor => 27,
            Self::ZOrderVarXor => 28,
            Self::StandardVarXor => 29,
            Self::DisplayVarXor => 30,
            Self::RotatedVarXor => 31,
        }
    }

    #[must_use]
    pub const fn xor_block_bytes(self) -> Option<u64> {
        match self {
            Self::ZOrder4KXor | Self::Standard4KXor | Self::Display4KXor | Self::Rotated4KXor => {
                Some(4_096)
            }
            Self::ZOrder64KXor
            | Self::Standard64KXor
            | Self::Display64KXor
            | Self::Rotated64KXor
            | Self::ZOrderVarXor
            | Self::StandardVarXor
            | Self::DisplayVarXor
            | Self::RotatedVarXor => Some(65_536),
            Self::Linear
            | Self::Standard256B
            | Self::Display256B
            | Self::Rotated256B
            | Self::ZOrder4K
            | Self::Standard4K
            | Self::Display4K
            | Self::Rotated4K
            | Self::ZOrder64K
            | Self::Standard64K
            | Self::Display64K
            | Self::Rotated64K
            | Self::ZOrder64KThin
            | Self::Standard64KThin
            | Self::Display64KThin
            | Self::Rotated64KThin => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceDesc {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub is_3d: bool,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub sample_count: u32,
    pub bytes_per_element: u32,
    pub block_width: u32,
    pub block_height: u32,
    pub has_stencil_plane: bool,
    pub swizzle: SwizzleMode,
    pub pipe_bank_xor: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceLayout {
    pub total_bytes: u64,
    pub alignment: u64,
    pub row_pitch: u64,
    pub slice_pitch: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearSubresourcePitch {
    pub row_pitch: u64,
    pub slice_pitch: u64,
}

pub trait SurfaceLayoutCalculator: Send + Sync {
    fn compute_layout(&self, desc: &SurfaceDesc) -> Result<SurfaceLayout, RuntimeError>;

    fn detile_subresource(
        &self,
        desc: &SurfaceDesc,
        subresource: u32,
        tiled_src: &[u8],
        linear_dst: &mut [u8],
        linear_row_pitch: u64,
        linear_slice_pitch: u64,
    ) -> Result<(), RuntimeError>;

    fn detile_subresource_with_workers(
        &self,
        desc: &SurfaceDesc,
        subresource: u32,
        tiled_src: &[u8],
        linear_dst: &mut [u8],
        linear_pitch: LinearSubresourcePitch,
        _max_workers: NonZeroUsize,
    ) -> Result<(), RuntimeError> {
        self.detile_subresource(
            desc,
            subresource,
            tiled_src,
            linear_dst,
            linear_pitch.row_pitch,
            linear_pitch.slice_pitch,
        )
    }
}

pub struct SurfaceLayoutCalculatorSlot;

impl Capability for SurfaceLayoutCalculatorSlot {
    type Object = Arc<dyn SurfaceLayoutCalculator>;
}

pub trait SurfaceLayoutCalculatorConsumer: Send + Sync {
    fn attach_surface_layout_calculator(&self, calc: Arc<dyn SurfaceLayoutCalculator>);
}

pub struct SurfaceLayoutCalculatorConsumerSlot;

impl Capability for SurfaceLayoutCalculatorConsumerSlot {
    type Object = Box<dyn SurfaceLayoutCalculatorConsumer>;
}

#[cfg(test)]
mod tests {
    use super::SwizzleMode;

    #[test]
    fn swizzle_mode_xor_block_bytes_matches_block_granularity() {
        for mode in [
            SwizzleMode::ZOrder4KXor,
            SwizzleMode::Standard4KXor,
            SwizzleMode::Display4KXor,
            SwizzleMode::Rotated4KXor,
        ] {
            assert_eq!(mode.xor_block_bytes(), Some(4_096));
        }
        for mode in [
            SwizzleMode::ZOrder64KXor,
            SwizzleMode::Standard64KXor,
            SwizzleMode::Display64KXor,
            SwizzleMode::Rotated64KXor,
            SwizzleMode::ZOrderVarXor,
            SwizzleMode::StandardVarXor,
            SwizzleMode::DisplayVarXor,
            SwizzleMode::RotatedVarXor,
        ] {
            assert_eq!(mode.xor_block_bytes(), Some(65_536));
        }
        for mode in [
            SwizzleMode::Linear,
            SwizzleMode::Standard256B,
            SwizzleMode::Standard4K,
            SwizzleMode::Standard64K,
            SwizzleMode::Standard64KThin,
        ] {
            assert_eq!(mode.xor_block_bytes(), None);
        }
    }
}
