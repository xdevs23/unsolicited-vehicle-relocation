// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    GfxError, ImageComponentType, ImageDesc, ImageDimension, ImageUsageFlags, PixelFormat,
};

use crate::allocator::AllocatorContext;
use crate::error::VulkanError;
use crate::pixel_format::map_pixel_format;
use crate::probe_queries::supports_a8_unorm_features;

pub(crate) fn resolve_srgb_sibling_format(
    ctx: &AllocatorContext<'_>,
    requested: PixelFormat,
    primary: vk::Format,
    usage: vk::ImageUsageFlags,
    required_usage: vk::ImageUsageFlags,
    required_feature: vk::FormatFeatureFlags,
) -> Option<vk::Format> {
    if !usage.contains(required_usage) {
        return None;
    }
    let sibling = requested.srgb_unorm_sibling()?;
    let sibling_vk = map_pixel_format(sibling);
    if sibling_vk == vk::Format::UNDEFINED || sibling_vk == primary {
        return None;
    }
    query_optimal_features(ctx, sibling_vk)
        .contains(required_feature)
        .then_some(sibling_vk)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MutableViewPolicy {
    None,
    SrgbSibling(vk::Format),
    BitCompatible32Bit([vk::Format; 3]),
}

impl MutableViewPolicy {
    #[must_use]
    pub(crate) fn allows_format(self, format: vk::Format) -> bool {
        match self {
            Self::None => false,
            Self::SrgbSibling(alt) => format == alt,
            Self::BitCompatible32Bit(family) => family.contains(&format),
        }
    }

    #[must_use]
    pub(crate) const fn reinterpret_32bit(
        self,
        expected: ImageComponentType,
    ) -> Option<vk::Format> {
        match self {
            Self::BitCompatible32Bit([f32_fmt, u32_fmt, i32_fmt]) => Some(match expected {
                ImageComponentType::Float => f32_fmt,
                ImageComponentType::Uint => u32_fmt,
                ImageComponentType::Sint => i32_fmt,
            }),
            Self::None | Self::SrgbSibling(_) => None,
        }
    }
}

#[must_use]
pub(crate) const fn format_family_32bit(format: vk::Format) -> Option<[vk::Format; 3]> {
    match format {
        vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT => Some([
            vk::Format::R32_SFLOAT,
            vk::Format::R32_UINT,
            vk::Format::R32_SINT,
        ]),
        vk::Format::R32G32_SFLOAT | vk::Format::R32G32_UINT | vk::Format::R32G32_SINT => Some([
            vk::Format::R32G32_SFLOAT,
            vk::Format::R32G32_UINT,
            vk::Format::R32G32_SINT,
        ]),
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => Some([
            vk::Format::R32G32B32A32_SFLOAT,
            vk::Format::R32G32B32A32_UINT,
            vk::Format::R32G32B32A32_SINT,
        ]),
        _ => None,
    }
}

pub(crate) fn select_32bit_mutable_family(
    primary: vk::Format,
    usage: vk::ImageUsageFlags,
    mut query_features: impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> Option<[vk::Format; 3]> {
    let mut required_features = vk::FormatFeatureFlags::empty();
    if usage.contains(vk::ImageUsageFlags::SAMPLED) {
        required_features |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
    }
    if usage.contains(vk::ImageUsageFlags::STORAGE) {
        required_features |= vk::FormatFeatureFlags::STORAGE_IMAGE;
    }
    if required_features.is_empty() {
        return None;
    }
    let family = format_family_32bit(primary)?;
    let supported = family
        .into_iter()
        .all(|fmt| fmt == primary || query_features(fmt).contains(required_features));
    supported.then_some(family)
}

pub(crate) fn resolve_32bit_mutable_family(
    ctx: &AllocatorContext<'_>,
    primary: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Option<[vk::Format; 3]> {
    select_32bit_mutable_family(primary, usage, |fmt| query_optimal_features(ctx, fmt))
}

#[must_use]
pub fn format_aspect_mask(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D32_SFLOAT_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D16_UNORM_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        vk::Format::D32_SFLOAT | vk::Format::D16_UNORM => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

#[must_use]
pub(crate) const fn vk_format_copy_block_layout(
    vk_format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> Option<(u64, u64, u64)> {
    if aspect.as_raw() == vk::ImageAspectFlags::STENCIL.as_raw() {
        return match vk_format {
            vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT => Some((1, 1, 1)),
            _ => None,
        };
    }
    if aspect.as_raw() == vk::ImageAspectFlags::DEPTH.as_raw() {
        return match vk_format {
            vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => Some((2, 1, 1)),
            vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT
            | vk::Format::D32_SFLOAT_S8_UINT => Some((4, 1, 1)),
            _ => None,
        };
    }
    if aspect.as_raw() != vk::ImageAspectFlags::COLOR.as_raw() {
        return None;
    }
    match vk_format {
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => Some((16, 1, 1)),
        vk::Format::R32G32B32_SFLOAT | vk::Format::R32G32B32_UINT | vk::Format::R32G32B32_SINT => {
            Some((12, 1, 1))
        }
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT => Some((8, 1, 1)),
        vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::E5B9G9R9_UFLOAT_PACK32
        | vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_SINT
        | vk::Format::R32_SFLOAT
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT => Some((4, 1, 1)),
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_SINT
        | vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SNORM
        | vk::Format::R16_SINT
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::A4R4G4B4_UNORM_PACK16 => Some((2, 1, 1)),
        vk::Format::R8_UNORM
        | vk::Format::R8_UINT
        | vk::Format::R8_SNORM
        | vk::Format::R8_SINT
        | vk::Format::A8_UNORM_KHR => Some((1, 1, 1)),
        vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK => Some((8, 4, 4)),
        vk::Format::BC2_UNORM_BLOCK
        | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK
        | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK
        | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::BC7_SRGB_BLOCK => Some((16, 4, 4)),
        _ => None,
    }
}

#[must_use]
pub fn format_sampling_swizzle(
    requested: PixelFormat,
    vk_format: vk::Format,
) -> Option<vk::ComponentMapping> {
    if requested == PixelFormat::A8Unorm && vk_format == vk::Format::R8_UNORM {
        Some(vk::ComponentMapping {
            r: vk::ComponentSwizzle::ZERO,
            g: vk::ComponentSwizzle::ZERO,
            b: vk::ComponentSwizzle::ZERO,
            a: vk::ComponentSwizzle::R,
        })
    } else {
        None
    }
}

#[must_use]
pub fn filter_image_usage(
    usage: ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    features: vk::FormatFeatureFlags,
) -> vk::ImageUsageFlags {
    let is_depth = aspect.contains(vk::ImageAspectFlags::DEPTH);
    let mut out = vk::ImageUsageFlags::empty();

    if features.contains(vk::FormatFeatureFlags::TRANSFER_SRC) {
        out |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    if features.contains(vk::FormatFeatureFlags::TRANSFER_DST) {
        out |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    let mapped = [
        (
            ImageUsageFlags::SAMPLED,
            true,
            vk::FormatFeatureFlags::SAMPLED_IMAGE,
            vk::ImageUsageFlags::SAMPLED,
        ),
        (
            ImageUsageFlags::STORAGE,
            true,
            vk::FormatFeatureFlags::STORAGE_IMAGE,
            vk::ImageUsageFlags::STORAGE,
        ),
        (
            ImageUsageFlags::COLOR_ATTACHMENT,
            !is_depth,
            vk::FormatFeatureFlags::COLOR_ATTACHMENT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ),
        (
            ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            is_depth,
            vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        ),
    ];
    for (req, allowed, feat, vk_flag) in mapped {
        if allowed && usage.contains(req) && features.contains(feat) {
            out |= vk_flag;
        }
    }

    let view_usages = vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    if !out.intersects(view_usages) {
        if is_depth && features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
            out |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else if features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
            out |= vk::ImageUsageFlags::SAMPLED;
        } else if !is_depth && features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
            out |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
    }

    out
}

fn query_optimal_features(
    ctx: &AllocatorContext<'_>,
    format: vk::Format,
) -> vk::FormatFeatureFlags {
    // SAFETY: `ctx.physical_device` belongs to `ctx.instance`.
    let props = unsafe {
        ctx.instance
            .raw()
            .get_physical_device_format_properties(ctx.physical_device, format)
    };
    props.optimal_tiling_features
}

pub(crate) fn select_image_format_and_features(
    format: PixelFormat,
    maintenance5_enabled: bool,
    mut query_features: impl FnMut(vk::Format) -> vk::FormatFeatureFlags,
) -> Result<(vk::Format, vk::FormatFeatureFlags), VulkanError> {
    if format == PixelFormat::A8Unorm && maintenance5_enabled {
        let a8_features = query_features(vk::Format::A8_UNORM_KHR);
        if supports_a8_unorm_features(a8_features) {
            return Ok((vk::Format::A8_UNORM_KHR, a8_features));
        }
    }
    let primary = map_pixel_format(format);
    if primary == vk::Format::UNDEFINED {
        return Err(VulkanError::from(GfxError::UnsupportedImageFormat {
            format,
        }));
    }
    let features = query_features(primary);
    let fallback = match format {
        PixelFormat::D24UnormS8Uint | PixelFormat::D16UnormS8Uint
            if !features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) =>
        {
            Some(vk::Format::D32_SFLOAT_S8_UINT)
        }
        PixelFormat::B4G4R4A4Unorm | PixelFormat::B5G5R5A1Unorm | PixelFormat::B5G6R5Unorm
            if features.is_empty() =>
        {
            Some(vk::Format::R8G8B8A8_UNORM)
        }
        _ => None,
    };
    if let Some(fb) = fallback {
        let fb_features = query_features(fb);
        if !fb_features.is_empty() {
            return Ok((fb, fb_features));
        }
    }
    if features.is_empty() {
        return Err(VulkanError::from(GfxError::UnsupportedImageFormat {
            format,
        }));
    }
    Ok((primary, features))
}

pub(crate) fn resolve_image_format_and_features(
    ctx: &AllocatorContext<'_>,
    format: PixelFormat,
) -> Result<(vk::Format, vk::FormatFeatureFlags), VulkanError> {
    select_image_format_and_features(format, ctx.has_maintenance5, |vk_fmt| {
        query_optimal_features(ctx, vk_fmt)
    })
}

pub(crate) fn map_image_geometry(
    desc: &ImageDesc,
) -> (vk::ImageType, vk::ImageViewType, vk::Extent3D, u32) {
    let (w, h, d) = (
        desc.width.get(),
        desc.height.get(),
        desc.depth_or_layers.get(),
    );
    match desc.dimension {
        ImageDimension::Tex1D => (
            vk::ImageType::TYPE_1D,
            if d > 1 {
                vk::ImageViewType::TYPE_1D_ARRAY
            } else {
                vk::ImageViewType::TYPE_1D
            },
            vk::Extent3D {
                width: w,
                height: 1,
                depth: 1,
            },
            d,
        ),
        ImageDimension::Tex2D => (
            vk::ImageType::TYPE_2D,
            if d > 1 {
                vk::ImageViewType::TYPE_2D_ARRAY
            } else {
                vk::ImageViewType::TYPE_2D
            },
            vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            },
            d,
        ),
        ImageDimension::Tex3D => (
            vk::ImageType::TYPE_3D,
            vk::ImageViewType::TYPE_3D,
            vk::Extent3D {
                width: w,
                height: h,
                depth: d,
            },
            1,
        ),
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "image_format_tests.rs"]
mod tests;
