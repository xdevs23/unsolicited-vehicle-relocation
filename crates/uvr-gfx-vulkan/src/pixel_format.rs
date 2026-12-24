// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxError, PipelineErrorKind, PixelFormat};

use crate::error::VulkanError;
use crate::probe_queries::FormatSupport;

fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

#[must_use]
pub const fn map_pixel_format(format: PixelFormat) -> vk::Format {
    match format {
        PixelFormat::Unknown
        | PixelFormat::R32FloatX8X24Typeless
        | PixelFormat::X32TypelessG8X24Uint
        | PixelFormat::R24UnormX8Typeless
        | PixelFormat::X24TypelessG8Uint
        | PixelFormat::R16UnormX8Typeless
        | PixelFormat::X16TypelessG8Uint => vk::Format::UNDEFINED,
        PixelFormat::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
        PixelFormat::Rgba32Uint => vk::Format::R32G32B32A32_UINT,
        PixelFormat::Rgba32Sint => vk::Format::R32G32B32A32_SINT,
        PixelFormat::Rgb32Float => vk::Format::R32G32B32_SFLOAT,
        PixelFormat::Rgb32Uint => vk::Format::R32G32B32_UINT,
        PixelFormat::Rgb32Sint => vk::Format::R32G32B32_SINT,
        PixelFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        PixelFormat::Rgba16Unorm => vk::Format::R16G16B16A16_UNORM,
        PixelFormat::Rgba16Uint => vk::Format::R16G16B16A16_UINT,
        PixelFormat::Rgba16Snorm => vk::Format::R16G16B16A16_SNORM,
        PixelFormat::Rgba16Sint => vk::Format::R16G16B16A16_SINT,
        PixelFormat::Rg32Float => vk::Format::R32G32_SFLOAT,
        PixelFormat::Rg32Uint => vk::Format::R32G32_UINT,
        PixelFormat::Rg32Sint => vk::Format::R32G32_SINT,
        PixelFormat::D32FloatS8X24Uint => vk::Format::D32_SFLOAT_S8_UINT,
        PixelFormat::Rgb10A2Unorm => vk::Format::A2B10G10R10_UNORM_PACK32,
        PixelFormat::Rgb10A2Uint => vk::Format::A2B10G10R10_UINT_PACK32,
        PixelFormat::R11G11B10Float => vk::Format::B10G11R11_UFLOAT_PACK32,
        PixelFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        PixelFormat::Rgba8UnormSrgb => vk::Format::R8G8B8A8_SRGB,
        PixelFormat::Rgba8Uint => vk::Format::R8G8B8A8_UINT,
        PixelFormat::Rgba8Snorm => vk::Format::R8G8B8A8_SNORM,
        PixelFormat::Rgba8Sint => vk::Format::R8G8B8A8_SINT,
        PixelFormat::Rg16Float => vk::Format::R16G16_SFLOAT,
        PixelFormat::Rg16Unorm => vk::Format::R16G16_UNORM,
        PixelFormat::Rg16Uint => vk::Format::R16G16_UINT,
        PixelFormat::Rg16Snorm => vk::Format::R16G16_SNORM,
        PixelFormat::Rg16Sint => vk::Format::R16G16_SINT,
        PixelFormat::D32Float => vk::Format::D32_SFLOAT,
        PixelFormat::R32Float => vk::Format::R32_SFLOAT,
        PixelFormat::R32Uint => vk::Format::R32_UINT,
        PixelFormat::R32Sint => vk::Format::R32_SINT,
        PixelFormat::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        PixelFormat::Rg8Unorm => vk::Format::R8G8_UNORM,
        PixelFormat::Rg8Uint => vk::Format::R8G8_UINT,
        PixelFormat::Rg8Snorm => vk::Format::R8G8_SNORM,
        PixelFormat::Rg8Sint => vk::Format::R8G8_SINT,
        PixelFormat::R16Float => vk::Format::R16_SFLOAT,
        PixelFormat::D16Unorm => vk::Format::D16_UNORM,
        PixelFormat::R16Unorm => vk::Format::R16_UNORM,
        PixelFormat::R16Uint => vk::Format::R16_UINT,
        PixelFormat::R16Snorm => vk::Format::R16_SNORM,
        PixelFormat::R16Sint => vk::Format::R16_SINT,
        PixelFormat::R8Unorm | PixelFormat::A8Unorm => vk::Format::R8_UNORM,
        PixelFormat::R8Uint => vk::Format::R8_UINT,
        PixelFormat::R8Snorm => vk::Format::R8_SNORM,
        PixelFormat::R8Sint => vk::Format::R8_SINT,
        PixelFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        PixelFormat::Bgra8UnormSrgb => vk::Format::B8G8R8A8_SRGB,
        PixelFormat::B5G6R5Unorm => vk::Format::R5G6B5_UNORM_PACK16,
        PixelFormat::B5G5R5A1Unorm => vk::Format::A1R5G5B5_UNORM_PACK16,
        PixelFormat::B4G4R4A4Unorm => vk::Format::A4R4G4B4_UNORM_PACK16,
        PixelFormat::D16UnormS8Uint => vk::Format::D16_UNORM_S8_UINT,
        PixelFormat::Bc1Unorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
        PixelFormat::Bc1UnormSrgb => vk::Format::BC1_RGBA_SRGB_BLOCK,
        PixelFormat::Bc2Unorm => vk::Format::BC2_UNORM_BLOCK,
        PixelFormat::Bc2UnormSrgb => vk::Format::BC2_SRGB_BLOCK,
        PixelFormat::Bc3Unorm => vk::Format::BC3_UNORM_BLOCK,
        PixelFormat::Bc3UnormSrgb => vk::Format::BC3_SRGB_BLOCK,
        PixelFormat::Bc4Unorm => vk::Format::BC4_UNORM_BLOCK,
        PixelFormat::Bc4Snorm => vk::Format::BC4_SNORM_BLOCK,
        PixelFormat::Bc5Unorm => vk::Format::BC5_UNORM_BLOCK,
        PixelFormat::Bc5Snorm => vk::Format::BC5_SNORM_BLOCK,
        PixelFormat::Bc6hUf16 => vk::Format::BC6H_UFLOAT_BLOCK,
        PixelFormat::Bc6hSf16 => vk::Format::BC6H_SFLOAT_BLOCK,
        PixelFormat::Bc7Unorm => vk::Format::BC7_UNORM_BLOCK,
        PixelFormat::Bc7UnormSrgb => vk::Format::BC7_SRGB_BLOCK,
        PixelFormat::Rgb9E5Ufloat => vk::Format::E5B9G9R9_UFLOAT_PACK32,
    }
}

pub fn resolve_depth_stencil_formats(
    depth_format: PixelFormat,
    support: FormatSupport,
) -> Result<(vk::Format, vk::Format), VulkanError> {
    let depth_vk = match depth_format {
        PixelFormat::Unknown => vk::Format::UNDEFINED,
        PixelFormat::D16UnormS8Uint => {
            if support.contains(FormatSupport::D16_UNORM_S8_UINT) {
                vk::Format::D16_UNORM_S8_UINT
            } else if support.contains(FormatSupport::D32_SFLOAT_S8_UINT) {
                vk::Format::D32_SFLOAT_S8_UINT
            } else {
                return Err(pipe_err(PipelineErrorKind::UnsupportedFormat {
                    format: depth_format,
                }));
            }
        }
        PixelFormat::D24UnormS8Uint => {
            if support.contains(FormatSupport::D24_UNORM_S8_UINT) {
                vk::Format::D24_UNORM_S8_UINT
            } else if support.contains(FormatSupport::D32_SFLOAT_S8_UINT) {
                vk::Format::D32_SFLOAT_S8_UINT
            } else {
                return Err(pipe_err(PipelineErrorKind::UnsupportedFormat {
                    format: depth_format,
                }));
            }
        }
        PixelFormat::D32FloatS8X24Uint => {
            if support.contains(FormatSupport::D32_SFLOAT_S8_UINT) {
                vk::Format::D32_SFLOAT_S8_UINT
            } else {
                return Err(pipe_err(PipelineErrorKind::UnsupportedFormat {
                    format: depth_format,
                }));
            }
        }
        other => {
            let vk_fmt = map_pixel_format(other);
            if vk_fmt == vk::Format::UNDEFINED {
                return Err(pipe_err(PipelineErrorKind::UnsupportedFormat {
                    format: depth_format,
                }));
            }
            vk_fmt
        }
    };
    let stencil_vk = if depth_format.has_stencil() {
        depth_vk
    } else {
        vk::Format::UNDEFINED
    };
    Ok((depth_vk, stencil_vk))
}

#[must_use]
pub fn resolve_color_formats(
    color_formats: &[PixelFormat],
    a8_unorm_supported: bool,
) -> Vec<vk::Format> {
    color_formats
        .iter()
        .copied()
        .map(|format| {
            if format == PixelFormat::A8Unorm && a8_unorm_supported {
                vk::Format::A8_UNORM_KHR
            } else {
                map_pixel_format(format)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use uvr_gfx_core::{GfxError, PipelineErrorKind, PixelFormat};

    use crate::pixel_format::{
        map_pixel_format, resolve_color_formats, resolve_depth_stencil_formats,
    };
    use crate::probe_queries::FormatSupport;

    #[test]
    fn maps_neutral_and_compressed_pixel_formats() {
        assert_eq!(
            map_pixel_format(PixelFormat::Rgba8Unorm),
            vk::Format::R8G8B8A8_UNORM
        );
        assert_eq!(
            map_pixel_format(PixelFormat::D32Float),
            vk::Format::D32_SFLOAT
        );
        assert_eq!(map_pixel_format(PixelFormat::A8Unorm), vk::Format::R8_UNORM);
        assert_eq!(
            map_pixel_format(PixelFormat::B5G6R5Unorm),
            vk::Format::R5G6B5_UNORM_PACK16
        );
        assert_eq!(
            map_pixel_format(PixelFormat::B5G5R5A1Unorm),
            vk::Format::A1R5G5B5_UNORM_PACK16
        );
        assert_eq!(
            map_pixel_format(PixelFormat::B4G4R4A4Unorm),
            vk::Format::A4R4G4B4_UNORM_PACK16
        );
        assert_eq!(
            map_pixel_format(PixelFormat::D16UnormS8Uint),
            vk::Format::D16_UNORM_S8_UINT
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc1Unorm),
            vk::Format::BC1_RGBA_UNORM_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc1UnormSrgb),
            vk::Format::BC1_RGBA_SRGB_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc2Unorm),
            vk::Format::BC2_UNORM_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc2UnormSrgb),
            vk::Format::BC2_SRGB_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc3Unorm),
            vk::Format::BC3_UNORM_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc3UnormSrgb),
            vk::Format::BC3_SRGB_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc4Unorm),
            vk::Format::BC4_UNORM_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc4Snorm),
            vk::Format::BC4_SNORM_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc5Unorm),
            vk::Format::BC5_UNORM_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc5Snorm),
            vk::Format::BC5_SNORM_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc6hUf16),
            vk::Format::BC6H_UFLOAT_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc6hSf16),
            vk::Format::BC6H_SFLOAT_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc7Unorm),
            vk::Format::BC7_UNORM_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Bc7UnormSrgb),
            vk::Format::BC7_SRGB_BLOCK
        );
        assert_eq!(
            map_pixel_format(PixelFormat::Rgb9E5Ufloat),
            vk::Format::E5B9G9R9_UFLOAT_PACK32
        );
        for srv_only in [
            PixelFormat::R32FloatX8X24Typeless,
            PixelFormat::X32TypelessG8X24Uint,
            PixelFormat::R24UnormX8Typeless,
            PixelFormat::X24TypelessG8Uint,
            PixelFormat::R16UnormX8Typeless,
            PixelFormat::X16TypelessG8Uint,
        ] {
            assert_eq!(map_pixel_format(srv_only), vk::Format::UNDEFINED);
        }
    }

    #[test]
    fn resolves_depth_stencil_support_and_fallbacks() {
        let full = FormatSupport::D16_UNORM_S8_UINT
            | FormatSupport::D24_UNORM_S8_UINT
            | FormatSupport::D32_SFLOAT_S8_UINT;
        let d32_only = FormatSupport::D32_SFLOAT_S8_UINT;
        let none = FormatSupport::empty();

        assert_eq!(
            resolve_depth_stencil_formats(PixelFormat::D24UnormS8Uint, full).ok(),
            Some((vk::Format::D24_UNORM_S8_UINT, vk::Format::D24_UNORM_S8_UINT))
        );
        assert_eq!(
            resolve_depth_stencil_formats(PixelFormat::D24UnormS8Uint, d32_only).ok(),
            Some((
                vk::Format::D32_SFLOAT_S8_UINT,
                vk::Format::D32_SFLOAT_S8_UINT
            ))
        );
        assert_eq!(
            resolve_depth_stencil_formats(PixelFormat::D24UnormS8Uint, none)
                .map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedFormat {
                    format: PixelFormat::D24UnormS8Uint,
                },
            })
        );

        assert_eq!(
            resolve_depth_stencil_formats(PixelFormat::D16UnormS8Uint, full).ok(),
            Some((vk::Format::D16_UNORM_S8_UINT, vk::Format::D16_UNORM_S8_UINT))
        );
        assert_eq!(
            resolve_depth_stencil_formats(PixelFormat::D16UnormS8Uint, d32_only).ok(),
            Some((
                vk::Format::D32_SFLOAT_S8_UINT,
                vk::Format::D32_SFLOAT_S8_UINT
            ))
        );
        assert_eq!(
            resolve_depth_stencil_formats(PixelFormat::D16UnormS8Uint, none)
                .map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedFormat {
                    format: PixelFormat::D16UnormS8Uint,
                },
            })
        );
    }

    #[test]
    fn resolves_a8_unorm_color_format_according_to_device_support() {
        let formats = [
            PixelFormat::Rgba8Unorm,
            PixelFormat::A8Unorm,
            PixelFormat::R8Unorm,
        ];
        assert_eq!(
            resolve_color_formats(&formats, true),
            vec![
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::A8_UNORM_KHR,
                vk::Format::R8_UNORM,
            ]
        );
        assert_eq!(
            resolve_color_formats(&formats, false),
            vec![
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::R8_UNORM,
                vk::Format::R8_UNORM,
            ]
        );
    }
}
