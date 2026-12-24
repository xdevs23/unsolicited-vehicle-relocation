// SPDX-License-Identifier: MIT

use uvr_shader_core::ImageDim;

const RESOURCE_DESCRIPTOR_SLOT_DWORDS: u8 = 8;
const BUFFER_DESCRIPTOR_DWORDS: u8 = 4;

pub(crate) const BUFFER_ADDRESS_HIGH_MASK: u32 = 0xFFFF;
pub(crate) const BUFFER_STRIDE_SHIFT: u32 = 16;
pub(crate) const BUFFER_STRIDE_BITS_MASK: u32 = 0x3FFF;
pub(crate) const BUFFER_STRIDE_MASK: u32 = BUFFER_STRIDE_BITS_MASK << BUFFER_STRIDE_SHIFT;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DescriptorFetchShape {
    BufferOnly,
    Resource8,
}

pub(crate) const fn descriptor_fetch_shape(
    slot_dwords: u8,
    dwords: u8,
) -> Option<DescriptorFetchShape> {
    if slot_dwords != RESOURCE_DESCRIPTOR_SLOT_DWORDS {
        return None;
    }
    if dwords >= RESOURCE_DESCRIPTOR_SLOT_DWORDS {
        Some(DescriptorFetchShape::Resource8)
    } else if dwords >= BUFFER_DESCRIPTOR_DWORDS {
        Some(DescriptorFetchShape::BufferOnly)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DescriptorWord {
    Zero,
    One,
    Two,
    Three,
    Four,
    Five,
}

impl DescriptorWord {
    const ALL: [Self; 6] = [
        Self::Zero,
        Self::One,
        Self::Two,
        Self::Three,
        Self::Four,
        Self::Five,
    ];
    const BUFFER_WORDS: [Self; 3] = [Self::Zero, Self::One, Self::Two];

    pub(crate) const fn fetched_by(shape: DescriptorFetchShape) -> &'static [Self] {
        match shape {
            DescriptorFetchShape::Resource8 => &Self::ALL,
            DescriptorFetchShape::BufferOnly => &Self::BUFFER_WORDS,
        }
    }

    pub(crate) const fn sgpr_offset(self) -> u8 {
        match self {
            Self::Zero => 0,
            Self::One => 1,
            Self::Two => 2,
            Self::Three => 3,
            Self::Four => 4,
            Self::Five => 5,
        }
    }

    const fn fields(self) -> &'static [DescriptorField] {
        match self {
            Self::Zero => &[],
            Self::One => &[DescriptorField::WidthLow],
            Self::Two => &[DescriptorField::WidthHigh, DescriptorField::Height],
            Self::Three => &[DescriptorField::LastLevel, DescriptorField::ResourceType],
            Self::Four => &[DescriptorField::LastSlice],
            Self::Five => &[DescriptorField::MaxMip],
        }
    }

    pub(crate) fn fields_within(self, bits: u32) -> impl Iterator<Item = DescriptorField> {
        self.fields()
            .iter()
            .copied()
            .filter(move |field| field.mask() & bits != 0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DescriptorField {
    WidthLow,
    WidthHigh,
    Height,
    LastLevel,
    ResourceType,
    LastSlice,
    MaxMip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FieldSource {
    Fixed(u32),
    LastIndex { query_lane: u32 },
    SampleCountLog2 { query_lane: u32 },
}

const BASE_SLICE_MASK: u32 = 0x1FFF_0000;
const WIDTH_LANE: u32 = 0;
const LEVELS_OR_SAMPLES_LANE: u32 = 3;
const LAST_CUBE_FACE: u32 = 5;

pub(crate) const fn dim_of_slice_reads(slice_word_bits: u32) -> ImageDim {
    if slice_word_bits & BASE_SLICE_MASK != 0 {
        ImageDim::D2Array
    } else if slice_word_bits & DescriptorField::LastSlice.mask() != 0 {
        ImageDim::D3
    } else {
        ImageDim::D2
    }
}

impl DescriptorField {
    pub(crate) const fn shift(self) -> u32 {
        match self {
            Self::WidthLow => 30,
            Self::WidthHigh | Self::LastSlice => 0,
            Self::Height => 14,
            Self::LastLevel => 16,
            Self::ResourceType => 28,
            Self::MaxMip => 4,
        }
    }

    const fn width(self) -> u32 {
        match self {
            Self::WidthLow => 2,
            Self::WidthHigh => 12,
            Self::Height => 14,
            Self::LastLevel | Self::ResourceType | Self::MaxMip => 4,
            Self::LastSlice => 13,
        }
    }

    const fn mask(self) -> u32 {
        ((1 << self.width()) - 1) << self.shift()
    }

    pub(crate) const fn dropped_low_bits(self) -> u32 {
        match self {
            Self::WidthHigh => Self::WidthLow.width(),
            _ => 0,
        }
    }

    pub(crate) const fn source(self, dim: ImageDim, is_cube: bool) -> FieldSource {
        match self {
            Self::WidthLow | Self::WidthHigh => FieldSource::LastIndex {
                query_lane: WIDTH_LANE,
            },
            Self::Height => match dim {
                ImageDim::D1 | ImageDim::D1Array => FieldSource::Fixed(0),
                _ => FieldSource::LastIndex { query_lane: 1 },
            },
            Self::LastSlice => match dim {
                ImageDim::D1 | ImageDim::D2 | ImageDim::D2Msaa => FieldSource::Fixed(0),
                ImageDim::Cube => FieldSource::Fixed(LAST_CUBE_FACE),
                ImageDim::D1Array => FieldSource::LastIndex { query_lane: 1 },
                ImageDim::D3 | ImageDim::D2Array | ImageDim::D2MsaaArray => {
                    FieldSource::LastIndex { query_lane: 2 }
                }
            },
            Self::LastLevel | Self::MaxMip if dim.is_msaa() => FieldSource::SampleCountLog2 {
                query_lane: LEVELS_OR_SAMPLES_LANE,
            },
            Self::LastLevel | Self::MaxMip => FieldSource::LastIndex {
                query_lane: LEVELS_OR_SAMPLES_LANE,
            },
            Self::ResourceType => FieldSource::Fixed(if is_cube {
                11
            } else {
                match dim {
                    ImageDim::D1 => 8,
                    ImageDim::D2 => 9,
                    ImageDim::D3 => 10,
                    ImageDim::Cube => 11,
                    ImageDim::D1Array => 12,
                    ImageDim::D2Array => 13,
                    ImageDim::D2Msaa => 14,
                    ImageDim::D2MsaaArray => 15,
                }
            }),
        }
    }
}
