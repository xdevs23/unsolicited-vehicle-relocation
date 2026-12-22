// SPDX-License-Identifier: MIT

use uvr_gfx_core::{BufferFormat, BufferFormatLayout, BufferNumericFormat};

const fn dxgi_buffer_format_parts(raw: u32) -> Option<(BufferFormatLayout, BufferNumericFormat)> {
    use BufferFormatLayout::{
        A8, B4G4R4A4, B5G5R5A1, B5G6R5, Bgra8, Bgrx8, R8, R11G11B10, R16, R32, Rg8, Rg16, Rg32,
        Rgb9E5, Rgb10A2, Rgb32, Rgba8, Rgba16, Rgba32,
    };
    use BufferNumericFormat::{Float, Sint, Snorm, Srgb, Uint, Unorm};
    Some(match raw {
        2 => (Rgba32, Float),
        3 => (Rgba32, Uint),
        4 => (Rgba32, Sint),
        6 => (Rgb32, Float),
        7 => (Rgb32, Uint),
        8 => (Rgb32, Sint),
        10 => (Rgba16, Float),
        11 => (Rgba16, Unorm),
        12 => (Rgba16, Uint),
        13 => (Rgba16, Snorm),
        14 => (Rgba16, Sint),
        16 => (Rg32, Float),
        17 => (Rg32, Uint),
        18 => (Rg32, Sint),
        24 => (Rgb10A2, Unorm),
        25 => (Rgb10A2, Uint),
        26 => (R11G11B10, Float),
        28 => (Rgba8, Unorm),
        29 => (Rgba8, Srgb),
        30 => (Rgba8, Uint),
        31 => (Rgba8, Snorm),
        32 => (Rgba8, Sint),
        34 => (Rg16, Float),
        35 => (Rg16, Unorm),
        36 => (Rg16, Uint),
        37 => (Rg16, Snorm),
        38 => (Rg16, Sint),
        41 => (R32, Float),
        42 => (R32, Uint),
        43 => (R32, Sint),
        49 => (Rg8, Unorm),
        50 => (Rg8, Uint),
        51 => (Rg8, Snorm),
        52 => (Rg8, Sint),
        54 => (R16, Float),
        56 => (R16, Unorm),
        57 => (R16, Uint),
        58 => (R16, Snorm),
        59 => (R16, Sint),
        61 => (R8, Unorm),
        62 => (R8, Uint),
        63 => (R8, Snorm),
        64 => (R8, Sint),
        65 => (A8, Unorm),
        67 => (Rgb9E5, Float),
        85 => (B5G6R5, Unorm),
        86 => (B5G5R5A1, Unorm),
        87 => (Bgra8, Unorm),
        88 => (Bgrx8, Unorm),
        91 => (Bgra8, Srgb),
        93 => (Bgrx8, Srgb),
        115 => (B4G4R4A4, Unorm),
        _ => return None,
    })
}

#[must_use]
pub(crate) const fn decode_dxgi_buffer_format(raw: u32) -> BufferFormat {
    let Some((layout, numeric)) = dxgi_buffer_format_parts(raw) else {
        return BufferFormat::RAW;
    };
    match BufferFormat::typed(layout, numeric) {
        Some(format) => format,
        None => BufferFormat::RAW,
    }
}
