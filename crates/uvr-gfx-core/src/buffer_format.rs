// SPDX-License-Identifier: MIT

pub const BUFFER_FORMAT_NUMERIC_BITS: u32 = 3;
pub const BUFFER_ELEMENT_STRIDE_BITS: u32 = 20;
pub const BUFFER_ELEMENT_FORMAT_BITS: u32 = 8;

const NUMERIC_MASK: u32 = (1 << BUFFER_FORMAT_NUMERIC_BITS) - 1;
const ELEMENT_STRIDE_MASK: u32 = (1 << BUFFER_ELEMENT_STRIDE_BITS) - 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum BufferNumericFormat {
    Uint = 0,
    Sint = 1,
    Unorm = 2,
    Snorm = 3,
    Uscaled = 4,
    Sscaled = 5,
    Float = 6,
    Srgb = 7,
}

impl BufferNumericFormat {
    pub const ALL: [Self; 8] = [
        Self::Uint,
        Self::Sint,
        Self::Unorm,
        Self::Snorm,
        Self::Uscaled,
        Self::Sscaled,
        Self::Float,
        Self::Srgb,
    ];

    #[must_use]
    pub const fn code(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn is_integer(self) -> bool {
        matches!(self, Self::Uint | Self::Sint)
    }

    #[must_use]
    pub const fn is_signed_field(self) -> bool {
        matches!(self, Self::Sint | Self::Snorm | Self::Sscaled)
    }

    #[must_use]
    pub const fn is_normalized(self) -> bool {
        matches!(self, Self::Unorm | Self::Snorm | Self::Srgb)
    }

    #[must_use]
    pub const fn one_bits(self) -> u32 {
        if self.is_integer() {
            1
        } else {
            1.0_f32.to_bits()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum BufferFormatLayout {
    R8 = 1,
    Rg8 = 2,
    Rgba8 = 3,
    Bgra8 = 4,
    R16 = 5,
    Rg16 = 6,
    Rgba16 = 7,
    R32 = 8,
    Rg32 = 9,
    Rgb32 = 10,
    Rgba32 = 11,
    R11G11B10 = 12,
    R10G11B11 = 13,
    R2G10B10A10 = 14,
    Rgb10A2 = 15,
    A8 = 16,
    Bgrx8 = 17,
    Bgr10A2 = 18,
    B5G6R5 = 19,
    B5G5R5A1 = 20,
    B4G4R4A4 = 21,
    Rgb9E5 = 22,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferComponentField {
    pub word: u32,
    pub bit_offset: u32,
    pub bits: u32,
}

const fn field(word: u32, bit_offset: u32, bits: u32) -> BufferComponentField {
    BufferComponentField {
        word,
        bit_offset,
        bits,
    }
}

impl BufferComponentField {
    #[must_use]
    pub const fn max_unsigned(self) -> u32 {
        u32::MAX >> (u32::BITS - self.bits)
    }

    #[must_use]
    pub const fn max_signed(self) -> u32 {
        self.max_unsigned() >> 1
    }

    #[must_use]
    pub const fn half_float_shift(self) -> u32 {
        match self.bits {
            11 => 4,
            10 => 5,
            _ => 0,
        }
    }

    #[must_use]
    pub fn normalized_max(self, numeric: BufferNumericFormat) -> Option<f32> {
        let max = if numeric.is_signed_field() {
            self.max_signed()
        } else {
            self.max_unsigned()
        };
        u16::try_from(max).ok().map(f32::from)
    }
}

impl BufferFormatLayout {
    pub const ALL: [Self; 22] = [
        Self::R8,
        Self::Rg8,
        Self::Rgba8,
        Self::Bgra8,
        Self::R16,
        Self::Rg16,
        Self::Rgba16,
        Self::R32,
        Self::Rg32,
        Self::Rgb32,
        Self::Rgba32,
        Self::R11G11B10,
        Self::R10G11B11,
        Self::R2G10B10A10,
        Self::Rgb10A2,
        Self::A8,
        Self::Bgrx8,
        Self::Bgr10A2,
        Self::B5G6R5,
        Self::B5G5R5A1,
        Self::B4G4R4A4,
        Self::Rgb9E5,
    ];

    #[must_use]
    pub const fn code(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn fields(self) -> [Option<BufferComponentField>; 4] {
        match self {
            Self::R8 => [Some(field(0, 0, 8)), None, None, None],
            Self::A8 => [None, None, None, Some(field(0, 0, 8))],
            Self::Rg8 => [Some(field(0, 0, 8)), Some(field(0, 8, 8)), None, None],
            Self::Rgba8 => [
                Some(field(0, 0, 8)),
                Some(field(0, 8, 8)),
                Some(field(0, 16, 8)),
                Some(field(0, 24, 8)),
            ],
            Self::Bgra8 => [
                Some(field(0, 16, 8)),
                Some(field(0, 8, 8)),
                Some(field(0, 0, 8)),
                Some(field(0, 24, 8)),
            ],
            Self::Bgrx8 => [
                Some(field(0, 16, 8)),
                Some(field(0, 8, 8)),
                Some(field(0, 0, 8)),
                None,
            ],
            Self::R16 => [Some(field(0, 0, 16)), None, None, None],
            Self::Rg16 => [Some(field(0, 0, 16)), Some(field(0, 16, 16)), None, None],
            Self::Rgba16 => [
                Some(field(0, 0, 16)),
                Some(field(0, 16, 16)),
                Some(field(1, 0, 16)),
                Some(field(1, 16, 16)),
            ],
            Self::R32 => [Some(field(0, 0, 32)), None, None, None],
            Self::Rg32 => [Some(field(0, 0, 32)), Some(field(1, 0, 32)), None, None],
            Self::Rgb32 => [
                Some(field(0, 0, 32)),
                Some(field(1, 0, 32)),
                Some(field(2, 0, 32)),
                None,
            ],
            Self::Rgba32 => [
                Some(field(0, 0, 32)),
                Some(field(1, 0, 32)),
                Some(field(2, 0, 32)),
                Some(field(3, 0, 32)),
            ],
            Self::R11G11B10 => [
                Some(field(0, 0, 11)),
                Some(field(0, 11, 11)),
                Some(field(0, 22, 10)),
                None,
            ],
            Self::R10G11B11 => [
                Some(field(0, 0, 10)),
                Some(field(0, 10, 11)),
                Some(field(0, 21, 11)),
                None,
            ],
            Self::R2G10B10A10 => [
                Some(field(0, 0, 2)),
                Some(field(0, 2, 10)),
                Some(field(0, 12, 10)),
                Some(field(0, 22, 10)),
            ],
            Self::Rgb10A2 => [
                Some(field(0, 0, 10)),
                Some(field(0, 10, 10)),
                Some(field(0, 20, 10)),
                Some(field(0, 30, 2)),
            ],
            Self::Bgr10A2 => [
                Some(field(0, 20, 10)),
                Some(field(0, 10, 10)),
                Some(field(0, 0, 10)),
                Some(field(0, 30, 2)),
            ],
            Self::B5G6R5 => [
                Some(field(0, 11, 5)),
                Some(field(0, 5, 6)),
                Some(field(0, 0, 5)),
                None,
            ],
            Self::B5G5R5A1 => [
                Some(field(0, 10, 5)),
                Some(field(0, 5, 5)),
                Some(field(0, 0, 5)),
                Some(field(0, 15, 1)),
            ],
            Self::B4G4R4A4 => [
                Some(field(0, 8, 4)),
                Some(field(0, 4, 4)),
                Some(field(0, 0, 4)),
                Some(field(0, 12, 4)),
            ],
            Self::Rgb9E5 => [
                Some(field(0, 0, 9)),
                Some(field(0, 9, 9)),
                Some(field(0, 18, 9)),
                None,
            ],
        }
    }

    #[must_use]
    pub const fn component_field(self, component: u8) -> Option<BufferComponentField> {
        let fields = self.fields();
        match component {
            0 => fields[0],
            1 => fields[1],
            2 => fields[2],
            3 => fields[3],
            _ => None,
        }
    }

    #[must_use]
    pub const fn word_write_mask(self, components: u8, word: u32) -> u32 {
        let mut mask = 0u32;
        let mut component = 0u8;
        while component < components && component < 4 {
            if let Some(field) = self.component_field(component)
                && field.word == word
            {
                mask |= field.max_unsigned() << field.bit_offset;
            }
            component += 1;
        }
        mask
    }

    #[must_use]
    pub const fn element_bytes(self) -> u32 {
        match self {
            Self::R8 | Self::A8 => 1,
            Self::Rg8 | Self::R16 | Self::B5G6R5 | Self::B5G5R5A1 | Self::B4G4R4A4 => 2,
            Self::Rgba8
            | Self::Bgra8
            | Self::Bgrx8
            | Self::Rg16
            | Self::R32
            | Self::R11G11B10
            | Self::R10G11B11
            | Self::R2G10B10A10
            | Self::Rgb10A2
            | Self::Bgr10A2
            | Self::Rgb9E5 => 4,
            Self::Rgba16 | Self::Rg32 => 8,
            Self::Rgb32 => 12,
            Self::Rgba32 => 16,
        }
    }

    #[must_use]
    pub const fn sub_dword_byte_mask(self) -> u32 {
        4_u32.saturating_sub(self.element_bytes())
    }

    #[must_use]
    pub const fn supports(self, numeric: BufferNumericFormat) -> bool {
        match self {
            Self::Rgba8 | Self::Bgra8 | Self::Bgrx8 => {
                !matches!(numeric, BufferNumericFormat::Float)
            }
            Self::R8 | Self::A8 | Self::Rg8 | Self::R2G10B10A10 | Self::Rgb10A2 | Self::Bgr10A2 => {
                !matches!(
                    numeric,
                    BufferNumericFormat::Float | BufferNumericFormat::Srgb
                )
            }
            Self::B5G6R5 | Self::B5G5R5A1 | Self::B4G4R4A4 => {
                matches!(numeric, BufferNumericFormat::Unorm)
            }
            Self::Rgb9E5 => matches!(numeric, BufferNumericFormat::Float),
            Self::R32 | Self::Rg32 | Self::Rgb32 | Self::Rgba32 => {
                numeric.is_integer() || matches!(numeric, BufferNumericFormat::Float)
            }
            Self::R16 | Self::Rg16 | Self::Rgba16 | Self::R11G11B10 | Self::R10G11B11 => {
                !matches!(numeric, BufferNumericFormat::Srgb)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BufferFormat(Option<(BufferFormatLayout, BufferNumericFormat)>);

impl BufferFormat {
    pub const RAW: Self = Self(None);

    #[must_use]
    pub const fn typed(layout: BufferFormatLayout, numeric: BufferNumericFormat) -> Option<Self> {
        if layout.supports(numeric) {
            Some(Self(Some((layout, numeric))))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn parts(self) -> Option<(BufferFormatLayout, BufferNumericFormat)> {
        self.0
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self.0 {
            None => 0,
            Some((layout, numeric)) => {
                (layout.code() << BUFFER_FORMAT_NUMERIC_BITS) | numeric.code()
            }
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        if code == 0 {
            return Some(Self::RAW);
        }
        let layout = BufferFormatLayout::ALL
            .into_iter()
            .find(|layout| layout.code() == code >> BUFFER_FORMAT_NUMERIC_BITS)?;
        let numeric = BufferNumericFormat::ALL
            .into_iter()
            .find(|numeric| numeric.code() == code & NUMERIC_MASK)?;
        Self::typed(layout, numeric)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct BufferElement {
    stride_bytes: u32,
    format: BufferFormat,
}

impl BufferElement {
    pub const UNSPECIFIED: Self = Self {
        stride_bytes: 0,
        format: BufferFormat::RAW,
    };

    #[must_use]
    pub const fn new(stride_bytes: u32, format: BufferFormat) -> Option<Self> {
        if stride_bytes > ELEMENT_STRIDE_MASK {
            return None;
        }
        Some(Self {
            stride_bytes,
            format,
        })
    }

    #[must_use]
    pub const fn pack(self) -> u32 {
        self.stride_bytes | (self.format.code() << BUFFER_ELEMENT_STRIDE_BITS)
    }

    #[must_use]
    pub fn unpack(word: u32) -> Option<Self> {
        let format = BufferFormat::from_code(word >> BUFFER_ELEMENT_STRIDE_BITS)?;
        Self::new(word & ELEMENT_STRIDE_MASK, format)
    }
}

const _: () = {
    assert!(
        BufferFormatLayout::Rgb9E5.code()
            < 1 << (BUFFER_ELEMENT_FORMAT_BITS - BUFFER_FORMAT_NUMERIC_BITS)
    );
    assert!(BufferNumericFormat::Srgb.code() <= NUMERIC_MASK);
    assert!(BUFFER_ELEMENT_STRIDE_BITS + BUFFER_ELEMENT_FORMAT_BITS < u32::BITS);
};

#[cfg(test)]
#[path = "tests_buffer_format.rs"]
mod tests;
