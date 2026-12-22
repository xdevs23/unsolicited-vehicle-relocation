// SPDX-License-Identifier: MIT

use crate::ir::ValueId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImageDim {
    D1,
    D2,
    D3,
    Cube,
    D1Array,
    D2Array,
    D2Msaa,
    D2MsaaArray,
}

impl ImageDim {
    #[must_use]
    pub const fn coord_lanes(self) -> u8 {
        match self {
            Self::D1 => 1,
            Self::D2 | Self::D1Array | Self::D2Msaa => 2,
            Self::D3 | Self::Cube | Self::D2Array | Self::D2MsaaArray => 3,
        }
    }

    #[must_use]
    pub const fn grad_lanes(self) -> u8 {
        match self {
            Self::D1 | Self::D1Array => 1,
            Self::D2 | Self::D2Array | Self::D2Msaa | Self::D2MsaaArray => 2,
            Self::D3 | Self::Cube => 3,
        }
    }

    #[must_use]
    pub const fn is_1d(self) -> bool {
        matches!(self, Self::D1 | Self::D1Array)
    }

    #[must_use]
    pub const fn is_msaa(self) -> bool {
        matches!(self, Self::D2Msaa | Self::D2MsaaArray)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageConstOffset {
    D1(i32),
    D2([i32; 2]),
    D3([i32; 3]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageOffset {
    None,
    Const([i32; 2]),
    Dynamic(ValueId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageSampleLod {
    Implicit,
    Explicit(ValueId),
    Bias(ValueId),
    Grad { dx: ValueId, dy: ValueId },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexUniformity {
    DrawUniform,
    NonUniform,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerRef {
    Binding(u32),
    Heap {
        index: ValueId,
        uniformity: IndexUniformity,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceRef {
    Binding(u32),
    Heap {
        index: ValueId,
        uniformity: IndexUniformity,
    },
}
