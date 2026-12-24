// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    ComponentSwizzle, ImageComponentType, ImageSubresourceRange, ImageViewKind, PixelFormat,
};

const fn canonical_channel(channel: usize) -> vk::ComponentSwizzle {
    match channel {
        0 => vk::ComponentSwizzle::R,
        1 => vk::ComponentSwizzle::G,
        2 => vk::ComponentSwizzle::B,
        _ => vk::ComponentSwizzle::A,
    }
}

const fn base_channel_swizzle(base: vk::ComponentMapping, channel: usize) -> vk::ComponentSwizzle {
    let raw = match channel {
        0 => base.r,
        1 => base.g,
        2 => base.b,
        _ => base.a,
    };
    if raw.as_raw() == vk::ComponentSwizzle::IDENTITY.as_raw() {
        canonical_channel(channel)
    } else {
        raw
    }
}

const fn map_single_swizzle(
    swizzle: ComponentSwizzle,
    channel: usize,
    base: Option<vk::ComponentMapping>,
) -> vk::ComponentSwizzle {
    match base {
        Some(base_map) => match swizzle {
            ComponentSwizzle::Identity => base_channel_swizzle(base_map, channel),
            ComponentSwizzle::Zero => vk::ComponentSwizzle::ZERO,
            ComponentSwizzle::One => vk::ComponentSwizzle::ONE,
            ComponentSwizzle::R => base_channel_swizzle(base_map, 0),
            ComponentSwizzle::G => base_channel_swizzle(base_map, 1),
            ComponentSwizzle::B => base_channel_swizzle(base_map, 2),
            ComponentSwizzle::A => base_channel_swizzle(base_map, 3),
        },
        None => match swizzle {
            ComponentSwizzle::Identity => vk::ComponentSwizzle::IDENTITY,
            ComponentSwizzle::Zero => vk::ComponentSwizzle::ZERO,
            ComponentSwizzle::One => vk::ComponentSwizzle::ONE,
            ComponentSwizzle::R => vk::ComponentSwizzle::R,
            ComponentSwizzle::G => vk::ComponentSwizzle::G,
            ComponentSwizzle::B => vk::ComponentSwizzle::B,
            ComponentSwizzle::A => vk::ComponentSwizzle::A,
        },
    }
}

pub(crate) fn compose_swizzle(
    requested: [ComponentSwizzle; 4],
    base: Option<vk::ComponentMapping>,
) -> vk::ComponentMapping {
    vk::ComponentMapping {
        r: map_single_swizzle(requested[0], 0, base),
        g: map_single_swizzle(requested[1], 1, base),
        b: map_single_swizzle(requested[2], 2, base),
        a: map_single_swizzle(requested[3], 3, base),
    }
}

pub(crate) fn is_effective_identity(
    mapping: vk::ComponentMapping,
    base: Option<vk::ComponentMapping>,
) -> bool {
    let default_map = base.unwrap_or_default();
    let matches_lane = |actual: vk::ComponentSwizzle, expected: vk::ComponentSwizzle, ch: usize| {
        let canon = canonical_channel(ch);
        actual == expected
            || (actual == canon && expected == vk::ComponentSwizzle::IDENTITY)
            || (actual == vk::ComponentSwizzle::IDENTITY && expected == canon)
    };
    matches_lane(mapping.r, default_map.r, 0)
        && matches_lane(mapping.g, default_map.g, 1)
        && matches_lane(mapping.b, default_map.b, 2)
        && matches_lane(mapping.a, default_map.a, 3)
}

const STENCIL_G_SWIZZLE: vk::ComponentMapping = vk::ComponentMapping {
    r: vk::ComponentSwizzle::ZERO,
    g: vk::ComponentSwizzle::R,
    b: vk::ComponentSwizzle::ZERO,
    a: vk::ComponentSwizzle::ONE,
};

pub(crate) fn resolve_depth_stencil_sampled_view(
    aspect: vk::ImageAspectFlags,
    pixel_format: PixelFormat,
    sampling_swizzle: Option<vk::ComponentMapping>,
    requested: PixelFormat,
) -> Option<(vk::ImageAspectFlags, Option<vk::ComponentMapping>)> {
    if !aspect.contains(vk::ImageAspectFlags::DEPTH) {
        return None;
    }
    let has_stencil = aspect.contains(vk::ImageAspectFlags::STENCIL);
    match (pixel_format, requested) {
        (PixelFormat::D16Unorm | PixelFormat::D16UnormS8Uint, PixelFormat::R16Unorm)
        | (PixelFormat::D16UnormS8Uint, PixelFormat::R16UnormX8Typeless)
        | (PixelFormat::D32Float, PixelFormat::R32Float)
        | (
            PixelFormat::D32FloatS8X24Uint,
            PixelFormat::R32Float | PixelFormat::R32FloatX8X24Typeless,
        )
        | (PixelFormat::D24UnormS8Uint, PixelFormat::R32Float | PixelFormat::R24UnormX8Typeless) => {
            Some((vk::ImageAspectFlags::DEPTH, sampling_swizzle))
        }
        (
            PixelFormat::D24UnormS8Uint
            | PixelFormat::D32FloatS8X24Uint
            | PixelFormat::D16UnormS8Uint,
            PixelFormat::R8Uint,
        ) if has_stencil => Some((vk::ImageAspectFlags::STENCIL, sampling_swizzle)),
        (PixelFormat::D24UnormS8Uint, PixelFormat::X24TypelessG8Uint)
        | (PixelFormat::D32FloatS8X24Uint, PixelFormat::X32TypelessG8X24Uint)
        | (PixelFormat::D16UnormS8Uint, PixelFormat::X16TypelessG8Uint)
            if has_stencil =>
        {
            Some((vk::ImageAspectFlags::STENCIL, Some(STENCIL_G_SWIZZLE)))
        }
        _ => None,
    }
}

#[must_use]
pub(crate) fn vk_format_component_type(
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> Option<ImageComponentType> {
    if aspect == vk::ImageAspectFlags::STENCIL {
        return Some(ImageComponentType::Uint);
    }
    if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        return Some(ImageComponentType::Float);
    }
    match format {
        vk::Format::R8_UINT
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::B8G8R8A8_UINT
        | vk::Format::R16_UINT
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R32_UINT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32B32_UINT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::A2R10G10B10_UINT_PACK32 => Some(ImageComponentType::Uint),
        vk::Format::R8_SINT
        | vk::Format::R8G8_SINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::B8G8R8A8_SINT
        | vk::Format::R16_SINT
        | vk::Format::R16G16_SINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32_SINT
        | vk::Format::R32G32_SINT
        | vk::Format::R32G32B32_SINT
        | vk::Format::R32G32B32A32_SINT
        | vk::Format::A2B10G10R10_SINT_PACK32
        | vk::Format::A2R10G10B10_SINT_PACK32 => Some(ImageComponentType::Sint),
        vk::Format::R8_UNORM
        | vk::Format::R8_SNORM
        | vk::Format::R8_SRGB
        | vk::Format::A8_UNORM_KHR
        | vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_SRGB
        | vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::R16_UNORM
        | vk::Format::R16_SNORM
        | vk::Format::R16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R32_SFLOAT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32B32_SFLOAT
        | vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::E5B9G9R9_UFLOAT_PACK32
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::A4R4G4B4_UNORM_PACK16
        | vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC2_UNORM_BLOCK
        | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK
        | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK
        | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::BC7_SRGB_BLOCK => Some(ImageComponentType::Float),
        _ => None,
    }
}

#[must_use]
pub(crate) fn matches_expected_component(
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    expected: Option<ImageComponentType>,
) -> bool {
    match expected {
        None => true,
        Some(ImageComponentType::DepthCompare) => {
            aspect.contains(vk::ImageAspectFlags::DEPTH)
                && matches!(
                    format,
                    vk::Format::D16_UNORM
                        | vk::Format::D32_SFLOAT
                        | vk::Format::D16_UNORM_S8_UINT
                        | vk::Format::D24_UNORM_S8_UINT
                        | vk::Format::D32_SFLOAT_S8_UINT
                )
        }
        Some(ImageComponentType::AtomicUint) => {
            aspect == vk::ImageAspectFlags::COLOR && format == vk::Format::R32_UINT
        }
        Some(ImageComponentType::AtomicUint64) => {
            aspect == vk::ImageAspectFlags::COLOR && format == vk::Format::R64_UINT
        }
        Some(req) => vk_format_component_type(format, aspect) == Some(req),
    }
}

#[must_use]
pub(crate) fn resolve_expected_view_type(
    image_type: vk::ImageType,
    default_view_type: vk::ImageViewType,
    create_flags: vk::ImageCreateFlags,
    samples: vk::SampleCountFlags,
    range: ImageSubresourceRange,
    expected: Option<ImageViewKind>,
) -> Option<(vk::ImageViewType, ImageSubresourceRange)> {
    let Some(expected) = expected else {
        return Some((default_view_type, range));
    };
    let is_single_sampled = samples == vk::SampleCountFlags::TYPE_1;
    let is_multisampled = samples.as_raw() > vk::SampleCountFlags::TYPE_1.as_raw();
    let is_cube_compat = create_flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE);
    match (image_type, expected) {
        (vk::ImageType::TYPE_1D, ImageViewKind::Dim1D) if is_single_sampled => Some((
            vk::ImageViewType::TYPE_1D,
            ImageSubresourceRange {
                layer_count: 1,
                ..range
            },
        )),
        (vk::ImageType::TYPE_1D, ImageViewKind::Dim1DArray) if is_single_sampled => {
            Some((vk::ImageViewType::TYPE_1D_ARRAY, range))
        }
        (vk::ImageType::TYPE_2D, ImageViewKind::Dim2D) if is_single_sampled => Some((
            vk::ImageViewType::TYPE_2D,
            ImageSubresourceRange {
                layer_count: 1,
                ..range
            },
        )),
        (vk::ImageType::TYPE_2D, ImageViewKind::Dim2DArray) if is_single_sampled => {
            Some((vk::ImageViewType::TYPE_2D_ARRAY, range))
        }
        (vk::ImageType::TYPE_2D, ImageViewKind::Dim2DMs) if is_multisampled => Some((
            vk::ImageViewType::TYPE_2D,
            ImageSubresourceRange {
                layer_count: 1,
                ..range
            },
        )),
        (vk::ImageType::TYPE_2D, ImageViewKind::Dim2DArrayMs) if is_multisampled => {
            Some((vk::ImageViewType::TYPE_2D_ARRAY, range))
        }
        (vk::ImageType::TYPE_2D, ImageViewKind::Cube)
            if is_single_sampled && is_cube_compat && range.layer_count >= 6 =>
        {
            Some((
                vk::ImageViewType::CUBE,
                ImageSubresourceRange {
                    layer_count: 6,
                    ..range
                },
            ))
        }
        (vk::ImageType::TYPE_3D, ImageViewKind::Dim3D)
            if is_single_sampled && range.base_layer == 0 && range.layer_count == 1 =>
        {
            Some((vk::ImageViewType::TYPE_3D, range))
        }
        _ => None,
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "image_view_compat_tests.rs"]
mod tests;
