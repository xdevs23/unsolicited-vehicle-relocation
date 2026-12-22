// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BufferFormat, BufferFormatLayout, BufferNumericFormat};

const NARROW_NUMERICS: [BufferNumericFormat; 6] = [
    BufferNumericFormat::Unorm,
    BufferNumericFormat::Snorm,
    BufferNumericFormat::Uscaled,
    BufferNumericFormat::Sscaled,
    BufferNumericFormat::Uint,
    BufferNumericFormat::Sint,
];
const FLOAT_CAPABLE_NUMERICS: [BufferNumericFormat; 7] = [
    BufferNumericFormat::Unorm,
    BufferNumericFormat::Snorm,
    BufferNumericFormat::Uscaled,
    BufferNumericFormat::Sscaled,
    BufferNumericFormat::Uint,
    BufferNumericFormat::Sint,
    BufferNumericFormat::Float,
];
const DWORD_NUMERICS: [BufferNumericFormat; 3] = [
    BufferNumericFormat::Uint,
    BufferNumericFormat::Sint,
    BufferNumericFormat::Float,
];

const GFX10_BUFFER_FORMAT_GROUPS: [(u8, BufferFormatLayout, &[BufferNumericFormat]); 14] = [
    (1, BufferFormatLayout::R8, &NARROW_NUMERICS),
    (7, BufferFormatLayout::R16, &FLOAT_CAPABLE_NUMERICS),
    (14, BufferFormatLayout::Rg8, &NARROW_NUMERICS),
    (20, BufferFormatLayout::R32, &DWORD_NUMERICS),
    (23, BufferFormatLayout::Rg16, &FLOAT_CAPABLE_NUMERICS),
    (30, BufferFormatLayout::R11G11B10, &FLOAT_CAPABLE_NUMERICS),
    (37, BufferFormatLayout::R10G11B11, &FLOAT_CAPABLE_NUMERICS),
    (44, BufferFormatLayout::R2G10B10A10, &NARROW_NUMERICS),
    (50, BufferFormatLayout::Rgb10A2, &NARROW_NUMERICS),
    (56, BufferFormatLayout::Rgba8, &NARROW_NUMERICS),
    (62, BufferFormatLayout::Rg32, &DWORD_NUMERICS),
    (65, BufferFormatLayout::Rgba16, &FLOAT_CAPABLE_NUMERICS),
    (72, BufferFormatLayout::Rgb32, &DWORD_NUMERICS),
    (75, BufferFormatLayout::Rgba32, &DWORD_NUMERICS),
];

const GFX10_BUF_FORMAT_SHIFT: u32 = 12;
const GFX10_BUF_FORMAT_MASK: u32 = 0x7F;
const GFX10_BUF_DST_SEL_MASK: u32 = 0xFFF;
const GFX10_BUF_DST_SEL_A8: u32 = 4 << 9;
const GFX10_BUF_DST_SEL_BGRA: u32 = 6 | (5 << 3) | (4 << 6) | (7 << 9);
const GFX10_BUF_DST_SEL_BGRX: u32 = 6 | (5 << 3) | (4 << 6) | (1 << 9);

#[must_use]
pub fn decode_gfx10_buffer_format(format: u8) -> Option<BufferFormat> {
    if format == 0 {
        return Some(BufferFormat::RAW);
    }
    GFX10_BUFFER_FORMAT_GROUPS
        .iter()
        .find_map(|&(first, layout, numerics)| {
            let index = usize::from(format.checked_sub(first)?);
            BufferFormat::typed(layout, *numerics.get(index)?)
        })
}

#[must_use]
pub fn decode_gfx10_buffer_descriptor_format(word3: u32) -> Option<BufferFormat> {
    let [format, ..] = ((word3 >> GFX10_BUF_FORMAT_SHIFT) & GFX10_BUF_FORMAT_MASK).to_le_bytes();
    let decoded = decode_gfx10_buffer_format(format)?;
    let dst_sel = word3 & GFX10_BUF_DST_SEL_MASK;
    match decoded.parts() {
        Some((BufferFormatLayout::R8, numeric)) if dst_sel == GFX10_BUF_DST_SEL_A8 => {
            BufferFormat::typed(BufferFormatLayout::A8, numeric)
        }
        Some((BufferFormatLayout::Rgba8, numeric)) if dst_sel == GFX10_BUF_DST_SEL_BGRA => {
            BufferFormat::typed(BufferFormatLayout::Bgra8, numeric)
        }
        Some((BufferFormatLayout::Rgba8, numeric)) if dst_sel == GFX10_BUF_DST_SEL_BGRX => {
            BufferFormat::typed(BufferFormatLayout::Bgrx8, numeric)
        }
        Some((BufferFormatLayout::Rgb10A2, numeric)) if dst_sel == GFX10_BUF_DST_SEL_BGRA => {
            BufferFormat::typed(BufferFormatLayout::Bgr10A2, numeric)
        }
        _ => Some(decoded),
    }
}

#[cfg(test)]
mod tests {
    use uvr_gfx_core::{BufferFormat, BufferFormatLayout, BufferNumericFormat};

    use super::{decode_gfx10_buffer_descriptor_format, decode_gfx10_buffer_format};

    fn typed(layout: BufferFormatLayout, numeric: BufferNumericFormat) -> Option<BufferFormat> {
        let format = BufferFormat::typed(layout, numeric);
        assert!(format.is_some(), "{layout:?} {numeric:?}");
        format
    }

    #[test]
    fn unified_format_numbers_map_to_canonical_formats() {
        use BufferFormatLayout::{
            R2G10B10A10, R8, R10G11B11, R11G11B10, R16, R32, Rg8, Rg16, Rg32, Rgb10A2, Rgb32,
            Rgba8, Rgba16, Rgba32,
        };
        use BufferNumericFormat::{Float, Sint, Snorm, Sscaled, Uint, Unorm, Uscaled};
        for (code, layout, numeric) in [
            (1, R8, Unorm),
            (5, R8, Uint),
            (6, R8, Sint),
            (7, R16, Unorm),
            (13, R16, Float),
            (14, Rg8, Unorm),
            (19, Rg8, Sint),
            (20, R32, Uint),
            (22, R32, Float),
            (23, Rg16, Unorm),
            (24, Rg16, Snorm),
            (25, Rg16, Uscaled),
            (26, Rg16, Sscaled),
            (27, Rg16, Uint),
            (28, Rg16, Sint),
            (29, Rg16, Float),
            (36, R11G11B10, Float),
            (43, R10G11B11, Float),
            (44, R2G10B10A10, Unorm),
            (50, Rgb10A2, Unorm),
            (54, Rgb10A2, Uint),
            (56, Rgba8, Unorm),
            (57, Rgba8, Snorm),
            (60, Rgba8, Uint),
            (61, Rgba8, Sint),
            (62, Rg32, Uint),
            (64, Rg32, Float),
            (65, Rgba16, Unorm),
            (66, Rgba16, Snorm),
            (69, Rgba16, Uint),
            (70, Rgba16, Sint),
            (71, Rgba16, Float),
            (74, Rgb32, Float),
            (77, Rgba32, Float),
        ] {
            assert_eq!(
                decode_gfx10_buffer_format(code),
                typed(layout, numeric),
                "format {code}"
            );
        }
        assert_eq!(decode_gfx10_buffer_format(0), Some(BufferFormat::RAW));
        for reserved in 78..=127 {
            assert_eq!(decode_gfx10_buffer_format(reserved), None);
        }
        assert!((1..=77).all(|code| decode_gfx10_buffer_format(code).is_some()));
    }

    #[test]
    fn descriptor_word_selects_format_and_reversed_channel_order() {
        let identity = 4 | (5 << 3) | (6 << 6) | (7 << 9);
        let reversed = 6 | (5 << 3) | (4 << 6) | (7 << 9);
        let bgrx = 6 | (5 << 3) | (4 << 6) | (1 << 9);
        let alpha_only = 4 << 9;
        assert_eq!(
            decode_gfx10_buffer_descriptor_format(identity | (27 << 12)),
            typed(BufferFormatLayout::Rg16, BufferNumericFormat::Uint)
        );
        assert_eq!(
            decode_gfx10_buffer_descriptor_format(identity | (56 << 12) | (3 << 28)),
            typed(BufferFormatLayout::Rgba8, BufferNumericFormat::Unorm)
        );
        assert_eq!(
            decode_gfx10_buffer_descriptor_format(reversed | (56 << 12)),
            typed(BufferFormatLayout::Bgra8, BufferNumericFormat::Unorm)
        );
        assert_eq!(
            decode_gfx10_buffer_descriptor_format(bgrx | (56 << 12)),
            typed(BufferFormatLayout::Bgrx8, BufferNumericFormat::Unorm)
        );
        assert_eq!(
            decode_gfx10_buffer_descriptor_format(alpha_only | (1 << 12)),
            typed(BufferFormatLayout::A8, BufferNumericFormat::Unorm)
        );
        assert_eq!(
            decode_gfx10_buffer_descriptor_format(reversed | (50 << 12)),
            typed(BufferFormatLayout::Bgr10A2, BufferNumericFormat::Unorm)
        );
    }
}
