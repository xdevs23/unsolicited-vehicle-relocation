// SPDX-License-Identifier: MIT

use uvr_gfx_core::PixelFormat;

const GFX10_IMG_FORMAT_SHIFT: u32 = 20;
const GFX10_IMG_FORMAT_MASK: u32 = 0x1FF;

#[must_use]
pub const fn decode_gfx10_image_format(w1: u32) -> PixelFormat {
    let format = (w1 >> GFX10_IMG_FORMAT_SHIFT) & GFX10_IMG_FORMAT_MASK;
    match format {
        1 => PixelFormat::R8Unorm,
        2 => PixelFormat::R8Snorm,
        5 => PixelFormat::R8Uint,
        6 => PixelFormat::R8Sint,
        7 => PixelFormat::R16Unorm,
        8 => PixelFormat::R16Snorm,
        11 => PixelFormat::R16Uint,
        12 => PixelFormat::R16Sint,
        13 => PixelFormat::R16Float,
        14 => PixelFormat::Rg8Unorm,
        15 => PixelFormat::Rg8Snorm,
        18 => PixelFormat::Rg8Uint,
        19 => PixelFormat::Rg8Sint,
        20 => PixelFormat::R32Uint,
        21 => PixelFormat::R32Sint,
        22 => PixelFormat::R32Float,
        23 => PixelFormat::Rg16Unorm,
        24 => PixelFormat::Rg16Snorm,
        27 => PixelFormat::Rg16Uint,
        28 => PixelFormat::Rg16Sint,
        29 => PixelFormat::Rg16Float,
        36 => PixelFormat::R11G11B10Float,
        50 => PixelFormat::Rgb10A2Unorm,
        54 => PixelFormat::Rgb10A2Uint,
        56 => PixelFormat::Rgba8Unorm,
        57 => PixelFormat::Rgba8Snorm,
        60 => PixelFormat::Rgba8Uint,
        61 => PixelFormat::Rgba8Sint,
        62 => PixelFormat::Rg32Uint,
        63 => PixelFormat::Rg32Sint,
        64 => PixelFormat::Rg32Float,
        65 => PixelFormat::Rgba16Unorm,
        66 => PixelFormat::Rgba16Snorm,
        69 => PixelFormat::Rgba16Uint,
        70 => PixelFormat::Rgba16Sint,
        71 => PixelFormat::Rgba16Float,
        72 => PixelFormat::Rgb32Uint,
        73 => PixelFormat::Rgb32Sint,
        74 => PixelFormat::Rgb32Float,
        75 => PixelFormat::Rgba32Uint,
        76 => PixelFormat::Rgba32Sint,
        77 => PixelFormat::Rgba32Float,
        130 => PixelFormat::Rgba8UnormSrgb,
        132 => PixelFormat::Rgb9E5Ufloat,
        133 => PixelFormat::B5G6R5Unorm,
        134 => PixelFormat::B5G5R5A1Unorm,
        136 => PixelFormat::B4G4R4A4Unorm,
        141 => PixelFormat::R24UnormX8Typeless,
        142 => PixelFormat::X24TypelessG8Uint,
        145 => PixelFormat::X32TypelessG8X24Uint,
        146 => PixelFormat::R32FloatX8X24Typeless,
        169 => PixelFormat::Bc1Unorm,
        170 => PixelFormat::Bc1UnormSrgb,
        171 => PixelFormat::Bc2Unorm,
        172 => PixelFormat::Bc2UnormSrgb,
        173 => PixelFormat::Bc3Unorm,
        174 => PixelFormat::Bc3UnormSrgb,
        175 => PixelFormat::Bc4Unorm,
        176 => PixelFormat::Bc4Snorm,
        177 => PixelFormat::Bc5Unorm,
        178 => PixelFormat::Bc5Snorm,
        179 => PixelFormat::Bc6hUf16,
        180 => PixelFormat::Bc6hSf16,
        181 => PixelFormat::Bc7Unorm,
        182 => PixelFormat::Bc7UnormSrgb,
        _ => PixelFormat::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use uvr_gfx_core::PixelFormat;

    use crate::decode_gfx10_image_format;

    const fn pack_w1(fmt: u32) -> u32 {
        (fmt & 0x1FF) << 20
    }

    #[test]
    fn decodes_all_mapped_gfx10_image_formats() {
        let table = [
            (77, PixelFormat::Rgba32Float),
            (75, PixelFormat::Rgba32Uint),
            (76, PixelFormat::Rgba32Sint),
            (74, PixelFormat::Rgb32Float),
            (72, PixelFormat::Rgb32Uint),
            (73, PixelFormat::Rgb32Sint),
            (71, PixelFormat::Rgba16Float),
            (65, PixelFormat::Rgba16Unorm),
            (69, PixelFormat::Rgba16Uint),
            (66, PixelFormat::Rgba16Snorm),
            (70, PixelFormat::Rgba16Sint),
            (64, PixelFormat::Rg32Float),
            (62, PixelFormat::Rg32Uint),
            (63, PixelFormat::Rg32Sint),
            (50, PixelFormat::Rgb10A2Unorm),
            (54, PixelFormat::Rgb10A2Uint),
            (36, PixelFormat::R11G11B10Float),
            (56, PixelFormat::Rgba8Unorm),
            (130, PixelFormat::Rgba8UnormSrgb),
            (60, PixelFormat::Rgba8Uint),
            (57, PixelFormat::Rgba8Snorm),
            (61, PixelFormat::Rgba8Sint),
            (29, PixelFormat::Rg16Float),
            (23, PixelFormat::Rg16Unorm),
            (27, PixelFormat::Rg16Uint),
            (24, PixelFormat::Rg16Snorm),
            (28, PixelFormat::Rg16Sint),
            (22, PixelFormat::R32Float),
            (20, PixelFormat::R32Uint),
            (21, PixelFormat::R32Sint),
            (14, PixelFormat::Rg8Unorm),
            (18, PixelFormat::Rg8Uint),
            (15, PixelFormat::Rg8Snorm),
            (19, PixelFormat::Rg8Sint),
            (13, PixelFormat::R16Float),
            (7, PixelFormat::R16Unorm),
            (11, PixelFormat::R16Uint),
            (8, PixelFormat::R16Snorm),
            (12, PixelFormat::R16Sint),
            (1, PixelFormat::R8Unorm),
            (5, PixelFormat::R8Uint),
            (2, PixelFormat::R8Snorm),
            (6, PixelFormat::R8Sint),
            (133, PixelFormat::B5G6R5Unorm),
            (134, PixelFormat::B5G5R5A1Unorm),
            (136, PixelFormat::B4G4R4A4Unorm),
            (132, PixelFormat::Rgb9E5Ufloat),
            (141, PixelFormat::R24UnormX8Typeless),
            (142, PixelFormat::X24TypelessG8Uint),
            (145, PixelFormat::X32TypelessG8X24Uint),
            (146, PixelFormat::R32FloatX8X24Typeless),
            (169, PixelFormat::Bc1Unorm),
            (170, PixelFormat::Bc1UnormSrgb),
            (171, PixelFormat::Bc2Unorm),
            (172, PixelFormat::Bc2UnormSrgb),
            (173, PixelFormat::Bc3Unorm),
            (174, PixelFormat::Bc3UnormSrgb),
            (175, PixelFormat::Bc4Unorm),
            (176, PixelFormat::Bc4Snorm),
            (177, PixelFormat::Bc5Unorm),
            (178, PixelFormat::Bc5Snorm),
            (179, PixelFormat::Bc6hUf16),
            (180, PixelFormat::Bc6hSf16),
            (181, PixelFormat::Bc7Unorm),
            (182, PixelFormat::Bc7UnormSrgb),
        ];

        for (fmt, expected) in table {
            let w1 = pack_w1(fmt) | 0xE00F_FFFF;
            assert_eq!(decode_gfx10_image_format(w1), expected);
        }

        for unknown in [0u32, 3, 4, 9, 10, 55, 131, 140, 143, 144, 168, 183, 511] {
            assert_eq!(
                decode_gfx10_image_format(pack_w1(unknown)),
                PixelFormat::Unknown
            );
        }
    }
}
