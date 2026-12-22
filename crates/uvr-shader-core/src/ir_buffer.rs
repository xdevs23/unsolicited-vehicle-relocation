// SPDX-License-Identifier: MIT

use crate::ir::{IrType, ScalarType};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FormatRegisterWidth {
    Dword,
    Half,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BufferFormatAccess {
    pub components: u8,
    pub width: FormatRegisterWidth,
}

impl BufferFormatAccess {
    pub const MAX_COMPONENTS: u8 = 4;

    #[must_use]
    pub const fn dwords(components: u8) -> Self {
        Self {
            components,
            width: FormatRegisterWidth::Dword,
        }
    }

    #[must_use]
    pub const fn halves(components: u8) -> Self {
        Self {
            components,
            width: FormatRegisterWidth::Half,
        }
    }

    #[must_use]
    pub const fn register_dwords(self) -> u8 {
        match self.width {
            FormatRegisterWidth::Dword => self.components,
            FormatRegisterWidth::Half => self.components.div_ceil(2),
        }
    }

    #[must_use]
    pub const fn leaves_half_register(self) -> bool {
        matches!(self.width, FormatRegisterWidth::Half) && !self.components.is_multiple_of(2)
    }

    #[must_use]
    pub const fn value_type(self) -> IrType {
        match self.register_dwords() {
            1 => IrType::Scalar(ScalarType::U32),
            lanes => IrType::Vector {
                lanes,
                scalar: ScalarType::U32,
            },
        }
    }
}
