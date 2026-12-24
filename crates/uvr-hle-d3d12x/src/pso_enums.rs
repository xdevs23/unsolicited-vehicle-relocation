// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    BlendFactor, BlendOp, CompareOp, CullMode, FillMode, LogicOp, PixelFormat, PrimitiveTopology,
    StencilOp,
};

use crate::error::D3D12XError;

#[must_use]
pub const fn decode_dxgi_format(raw: u32) -> PixelFormat {
    match raw {
        1 | 2 => PixelFormat::Rgba32Float,
        3 => PixelFormat::Rgba32Uint,
        4 => PixelFormat::Rgba32Sint,
        5 | 6 => PixelFormat::Rgb32Float,
        7 => PixelFormat::Rgb32Uint,
        8 => PixelFormat::Rgb32Sint,
        9 | 10 => PixelFormat::Rgba16Float,
        11 => PixelFormat::Rgba16Unorm,
        12 => PixelFormat::Rgba16Uint,
        13 => PixelFormat::Rgba16Snorm,
        14 => PixelFormat::Rgba16Sint,
        15 | 16 => PixelFormat::Rg32Float,
        17 => PixelFormat::Rg32Uint,
        18 => PixelFormat::Rg32Sint,
        19 | 20 => PixelFormat::D32FloatS8X24Uint,
        21 => PixelFormat::R32FloatX8X24Typeless,
        22 => PixelFormat::X32TypelessG8X24Uint,
        23 | 24 => PixelFormat::Rgb10A2Unorm,
        25 => PixelFormat::Rgb10A2Uint,
        26 => PixelFormat::R11G11B10Float,
        27 | 28 => PixelFormat::Rgba8Unorm,
        29 => PixelFormat::Rgba8UnormSrgb,
        30 => PixelFormat::Rgba8Uint,
        31 => PixelFormat::Rgba8Snorm,
        32 => PixelFormat::Rgba8Sint,
        33 | 34 => PixelFormat::Rg16Float,
        35 => PixelFormat::Rg16Unorm,
        36 => PixelFormat::Rg16Uint,
        37 => PixelFormat::Rg16Snorm,
        38 => PixelFormat::Rg16Sint,
        39 | 41 => PixelFormat::R32Float,
        40 => PixelFormat::D32Float,
        42 => PixelFormat::R32Uint,
        43 => PixelFormat::R32Sint,
        44 | 45 => PixelFormat::D24UnormS8Uint,
        46 => PixelFormat::R24UnormX8Typeless,
        47 => PixelFormat::X24TypelessG8Uint,
        48 | 49 => PixelFormat::Rg8Unorm,
        50 => PixelFormat::Rg8Uint,
        51 => PixelFormat::Rg8Snorm,
        52 => PixelFormat::Rg8Sint,
        53 | 56 => PixelFormat::R16Unorm,
        54 => PixelFormat::R16Float,
        55 => PixelFormat::D16Unorm,
        57 => PixelFormat::R16Uint,
        58 => PixelFormat::R16Snorm,
        59 => PixelFormat::R16Sint,
        60 | 61 => PixelFormat::R8Unorm,
        62 => PixelFormat::R8Uint,
        63 => PixelFormat::R8Snorm,
        64 => PixelFormat::R8Sint,
        65 => PixelFormat::A8Unorm,
        67 => PixelFormat::Rgb9E5Ufloat,
        70 | 71 => PixelFormat::Bc1Unorm,
        72 => PixelFormat::Bc1UnormSrgb,
        73 | 74 => PixelFormat::Bc2Unorm,
        75 => PixelFormat::Bc2UnormSrgb,
        76 | 77 => PixelFormat::Bc3Unorm,
        78 => PixelFormat::Bc3UnormSrgb,
        79 | 80 => PixelFormat::Bc4Unorm,
        81 => PixelFormat::Bc4Snorm,
        82 | 83 => PixelFormat::Bc5Unorm,
        84 => PixelFormat::Bc5Snorm,
        85 => PixelFormat::B5G6R5Unorm,
        86 => PixelFormat::B5G5R5A1Unorm,
        87 | 88 | 90 | 92 => PixelFormat::Bgra8Unorm,
        91 | 93 => PixelFormat::Bgra8UnormSrgb,
        94 | 95 => PixelFormat::Bc6hUf16,
        96 => PixelFormat::Bc6hSf16,
        97 | 98 => PixelFormat::Bc7Unorm,
        99 => PixelFormat::Bc7UnormSrgb,
        115 => PixelFormat::B4G4R4A4Unorm,
        118 => PixelFormat::D16UnormS8Uint,
        119 => PixelFormat::R16UnormX8Typeless,
        120 => PixelFormat::X16TypelessG8Uint,
        _ => PixelFormat::Unknown,
    }
}

#[must_use]
pub const fn encode_dxgi_format(format: PixelFormat) -> u32 {
    match format {
        PixelFormat::Unknown => 0,
        PixelFormat::Rgba32Float => 2,
        PixelFormat::Rgba32Uint => 3,
        PixelFormat::Rgba32Sint => 4,
        PixelFormat::Rgb32Float => 6,
        PixelFormat::Rgb32Uint => 7,
        PixelFormat::Rgb32Sint => 8,
        PixelFormat::Rgba16Float => 10,
        PixelFormat::Rgba16Unorm => 11,
        PixelFormat::Rgba16Uint => 12,
        PixelFormat::Rgba16Snorm => 13,
        PixelFormat::Rgba16Sint => 14,
        PixelFormat::Rg32Float => 16,
        PixelFormat::Rg32Uint => 17,
        PixelFormat::Rg32Sint => 18,
        PixelFormat::D32FloatS8X24Uint => 20,
        PixelFormat::R32FloatX8X24Typeless => 21,
        PixelFormat::X32TypelessG8X24Uint => 22,
        PixelFormat::Rgb10A2Unorm => 24,
        PixelFormat::Rgb10A2Uint => 25,
        PixelFormat::R11G11B10Float => 26,
        PixelFormat::Rgba8Unorm => 28,
        PixelFormat::Rgba8UnormSrgb => 29,
        PixelFormat::Rgba8Uint => 30,
        PixelFormat::Rgba8Snorm => 31,
        PixelFormat::Rgba8Sint => 32,
        PixelFormat::Rg16Float => 34,
        PixelFormat::Rg16Unorm => 35,
        PixelFormat::Rg16Uint => 36,
        PixelFormat::Rg16Snorm => 37,
        PixelFormat::Rg16Sint => 38,
        PixelFormat::D32Float => 40,
        PixelFormat::R32Float => 41,
        PixelFormat::R32Uint => 42,
        PixelFormat::R32Sint => 43,
        PixelFormat::D24UnormS8Uint => 45,
        PixelFormat::R24UnormX8Typeless => 46,
        PixelFormat::X24TypelessG8Uint => 47,
        PixelFormat::Rg8Unorm => 49,
        PixelFormat::Rg8Uint => 50,
        PixelFormat::Rg8Snorm => 51,
        PixelFormat::Rg8Sint => 52,
        PixelFormat::R16Float => 54,
        PixelFormat::D16Unorm => 55,
        PixelFormat::R16Unorm => 56,
        PixelFormat::R16Uint => 57,
        PixelFormat::R16Snorm => 58,
        PixelFormat::R16Sint => 59,
        PixelFormat::R8Unorm => 61,
        PixelFormat::R8Uint => 62,
        PixelFormat::R8Snorm => 63,
        PixelFormat::R8Sint => 64,
        PixelFormat::A8Unorm => 65,
        PixelFormat::Rgb9E5Ufloat => 67,
        PixelFormat::Bc1Unorm => 71,
        PixelFormat::Bc1UnormSrgb => 72,
        PixelFormat::Bc2Unorm => 74,
        PixelFormat::Bc2UnormSrgb => 75,
        PixelFormat::Bc3Unorm => 77,
        PixelFormat::Bc3UnormSrgb => 78,
        PixelFormat::Bc4Unorm => 80,
        PixelFormat::Bc4Snorm => 81,
        PixelFormat::Bc5Unorm => 83,
        PixelFormat::Bc5Snorm => 84,
        PixelFormat::B5G6R5Unorm => 85,
        PixelFormat::B5G5R5A1Unorm => 86,
        PixelFormat::Bgra8Unorm => 87,
        PixelFormat::Bgra8UnormSrgb => 91,
        PixelFormat::Bc6hUf16 => 95,
        PixelFormat::Bc6hSf16 => 96,
        PixelFormat::Bc7Unorm => 98,
        PixelFormat::Bc7UnormSrgb => 99,
        PixelFormat::B4G4R4A4Unorm => 115,
        PixelFormat::D16UnormS8Uint => 118,
        PixelFormat::R16UnormX8Typeless => 119,
        PixelFormat::X16TypelessG8Uint => 120,
    }
}

#[must_use]
pub fn decode_primitive_topology(raw: u32) -> PrimitiveTopology {
    match raw {
        1 => PrimitiveTopology::PointList,
        2 => PrimitiveTopology::LineList,
        3 => PrimitiveTopology::LineStrip,
        4 => PrimitiveTopology::TriangleList,
        5 => PrimitiveTopology::TriangleStrip,
        10 => PrimitiveTopology::LineListAdj,
        11 => PrimitiveTopology::LineStripAdj,
        12 => PrimitiveTopology::TriangleListAdj,
        13 => PrimitiveTopology::TriangleStripAdj,
        17 => PrimitiveTopology::RectList,
        33..=64 => u8::try_from(raw - 32).map_or(PrimitiveTopology::Undefined, |n| {
            PrimitiveTopology::PatchList(n)
        }),
        _ => PrimitiveTopology::Undefined,
    }
}

#[must_use]
pub fn encode_primitive_topology(topology: PrimitiveTopology) -> u32 {
    match topology {
        PrimitiveTopology::Undefined => 0,
        PrimitiveTopology::PointList => 1,
        PrimitiveTopology::LineList => 2,
        PrimitiveTopology::LineStrip => 3,
        PrimitiveTopology::TriangleList => 4,
        PrimitiveTopology::TriangleStrip => 5,
        PrimitiveTopology::LineListAdj => 10,
        PrimitiveTopology::LineStripAdj => 11,
        PrimitiveTopology::TriangleListAdj => 12,
        PrimitiveTopology::TriangleStripAdj => 13,
        PrimitiveTopology::RectList => 17,
        PrimitiveTopology::PatchList(count) => 32 + u32::from(count),
    }
}

pub fn decode_fill_mode(raw: u32) -> Result<FillMode, D3D12XError> {
    match raw {
        0 | 3 => Ok(FillMode::Solid),
        2 => Ok(FillMode::Wireframe),
        _ => Err(D3D12XError::InvalidArgument),
    }
}

pub fn decode_cull_mode(raw: u32) -> Result<CullMode, D3D12XError> {
    match raw {
        0 | 1 => Ok(CullMode::None),
        2 => Ok(CullMode::Front),
        3 => Ok(CullMode::Back),
        _ => Err(D3D12XError::InvalidArgument),
    }
}

pub fn decode_compare_op(raw: u32) -> Result<CompareOp, D3D12XError> {
    match raw {
        0 | 2 => Ok(CompareOp::Less),
        1 => Ok(CompareOp::Never),
        3 => Ok(CompareOp::Equal),
        4 => Ok(CompareOp::LessOrEqual),
        5 => Ok(CompareOp::Greater),
        6 => Ok(CompareOp::NotEqual),
        7 => Ok(CompareOp::GreaterOrEqual),
        8 => Ok(CompareOp::Always),
        _ => Err(D3D12XError::InvalidArgument),
    }
}

pub fn decode_stencil_op(raw: u32) -> Result<StencilOp, D3D12XError> {
    match raw {
        0 | 1 => Ok(StencilOp::Keep),
        2 => Ok(StencilOp::Zero),
        3 => Ok(StencilOp::Replace),
        4 => Ok(StencilOp::IncrSat),
        5 => Ok(StencilOp::DecrSat),
        6 => Ok(StencilOp::Invert),
        7 => Ok(StencilOp::IncrWrap),
        8 => Ok(StencilOp::DecrWrap),
        _ => Err(D3D12XError::InvalidArgument),
    }
}

pub fn decode_blend_factor(raw: u32) -> Result<BlendFactor, D3D12XError> {
    match raw {
        0 | 1 => Ok(BlendFactor::Zero),
        2 => Ok(BlendFactor::One),
        3 => Ok(BlendFactor::SrcColor),
        4 => Ok(BlendFactor::InvSrcColor),
        5 => Ok(BlendFactor::SrcAlpha),
        6 => Ok(BlendFactor::InvSrcAlpha),
        7 => Ok(BlendFactor::DstAlpha),
        8 => Ok(BlendFactor::InvDstAlpha),
        9 => Ok(BlendFactor::DstColor),
        10 => Ok(BlendFactor::InvDstColor),
        11 => Ok(BlendFactor::SrcAlphaSat),
        14 => Ok(BlendFactor::BlendFactor),
        15 => Ok(BlendFactor::InvBlendFactor),
        16 => Ok(BlendFactor::Src1Color),
        17 => Ok(BlendFactor::InvSrc1Color),
        18 => Ok(BlendFactor::Src1Alpha),
        19 => Ok(BlendFactor::InvSrc1Alpha),
        20 => Ok(BlendFactor::AlphaFactor),
        21 => Ok(BlendFactor::InvAlphaFactor),
        _ => Err(D3D12XError::InvalidArgument),
    }
}

pub fn decode_blend_op(raw: u32) -> Result<BlendOp, D3D12XError> {
    match raw {
        0 | 1 => Ok(BlendOp::Add),
        2 => Ok(BlendOp::Subtract),
        3 => Ok(BlendOp::RevSubtract),
        4 => Ok(BlendOp::Min),
        5 => Ok(BlendOp::Max),
        _ => Err(D3D12XError::InvalidArgument),
    }
}

pub fn decode_logic_op(raw: u32) -> Result<LogicOp, D3D12XError> {
    match raw {
        0 => Ok(LogicOp::Clear),
        1 => Ok(LogicOp::Set),
        2 => Ok(LogicOp::Copy),
        3 => Ok(LogicOp::CopyInverted),
        4 => Ok(LogicOp::Noop),
        5 => Ok(LogicOp::Invert),
        6 => Ok(LogicOp::And),
        7 => Ok(LogicOp::Nand),
        8 => Ok(LogicOp::Or),
        9 => Ok(LogicOp::Nor),
        10 => Ok(LogicOp::Xor),
        11 => Ok(LogicOp::Equiv),
        12 => Ok(LogicOp::AndReverse),
        13 => Ok(LogicOp::AndInverted),
        14 => Ok(LogicOp::OrReverse),
        15 => Ok(LogicOp::OrInverted),
        _ => Err(D3D12XError::InvalidArgument),
    }
}

#[cfg(test)]
mod tests {
    use uvr_gfx_core::{PixelFormat, PrimitiveTopology};

    use crate::pso_enums::{
        decode_dxgi_format, decode_primitive_topology, encode_dxgi_format,
        encode_primitive_topology,
    };

    #[test]
    fn round_trips_rectlist_primitive_topology() {
        assert_eq!(decode_primitive_topology(17), PrimitiveTopology::RectList);
        assert_eq!(encode_primitive_topology(PrimitiveTopology::RectList), 17);
    }

    #[test]
    fn round_trips_concrete_dxgi_formats_and_decodes_typeless_variants() {
        let concrete = [
            (21, PixelFormat::R32FloatX8X24Typeless),
            (22, PixelFormat::X32TypelessG8X24Uint),
            (46, PixelFormat::R24UnormX8Typeless),
            (47, PixelFormat::X24TypelessG8Uint),
            (119, PixelFormat::R16UnormX8Typeless),
            (120, PixelFormat::X16TypelessG8Uint),
            (65, PixelFormat::A8Unorm),
            (67, PixelFormat::Rgb9E5Ufloat),
            (71, PixelFormat::Bc1Unorm),
            (72, PixelFormat::Bc1UnormSrgb),
            (74, PixelFormat::Bc2Unorm),
            (75, PixelFormat::Bc2UnormSrgb),
            (77, PixelFormat::Bc3Unorm),
            (78, PixelFormat::Bc3UnormSrgb),
            (80, PixelFormat::Bc4Unorm),
            (81, PixelFormat::Bc4Snorm),
            (83, PixelFormat::Bc5Unorm),
            (84, PixelFormat::Bc5Snorm),
            (85, PixelFormat::B5G6R5Unorm),
            (86, PixelFormat::B5G5R5A1Unorm),
            (95, PixelFormat::Bc6hUf16),
            (96, PixelFormat::Bc6hSf16),
            (98, PixelFormat::Bc7Unorm),
            (99, PixelFormat::Bc7UnormSrgb),
            (115, PixelFormat::B4G4R4A4Unorm),
            (118, PixelFormat::D16UnormS8Uint),
        ];
        for (dxgi, fmt) in concrete {
            assert_eq!(decode_dxgi_format(dxgi), fmt);
            assert_eq!(encode_dxgi_format(fmt), dxgi);
        }

        let typeless = [
            (1, PixelFormat::Rgba32Float),
            (5, PixelFormat::Rgb32Float),
            (9, PixelFormat::Rgba16Float),
            (15, PixelFormat::Rg32Float),
            (19, PixelFormat::D32FloatS8X24Uint),
            (23, PixelFormat::Rgb10A2Unorm),
            (27, PixelFormat::Rgba8Unorm),
            (33, PixelFormat::Rg16Float),
            (39, PixelFormat::R32Float),
            (44, PixelFormat::D24UnormS8Uint),
            (48, PixelFormat::Rg8Unorm),
            (53, PixelFormat::R16Unorm),
            (60, PixelFormat::R8Unorm),
            (70, PixelFormat::Bc1Unorm),
            (73, PixelFormat::Bc2Unorm),
            (76, PixelFormat::Bc3Unorm),
            (79, PixelFormat::Bc4Unorm),
            (82, PixelFormat::Bc5Unorm),
            (90, PixelFormat::Bgra8Unorm),
            (92, PixelFormat::Bgra8Unorm),
            (94, PixelFormat::Bc6hUf16),
            (97, PixelFormat::Bc7Unorm),
        ];
        for (dxgi, expected) in typeless {
            assert_eq!(decode_dxgi_format(dxgi), expected);
        }
    }
}
