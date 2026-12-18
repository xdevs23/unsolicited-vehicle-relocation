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

#[must_use]
pub(crate) const fn storage_32bit_format_family(format: vk::Format) -> Option<[vk::Format; 3]> {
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

#[must_use]
pub(crate) const fn reinterpret_storage_32bit_format(
    format: vk::Format,
    expected: ImageComponentType,
) -> Option<vk::Format> {
    let Some([f32_fmt, u32_fmt, i32_fmt]) = storage_32bit_format_family(format) else {
        return None;
    };
    Some(match expected {
        ImageComponentType::Float => f32_fmt,
        ImageComponentType::Uint => u32_fmt,
        ImageComponentType::Sint => i32_fmt,
    })
}

pub(crate) fn resolve_storage_32bit_mutable(
    ctx: &AllocatorContext<'_>,
    primary: vk::Format,
    usage: vk::ImageUsageFlags,
) -> bool {
    if !usage.contains(vk::ImageUsageFlags::STORAGE) {
        return false;
    }
    let Some(family) = storage_32bit_format_family(primary) else {
        return false;
    };
    family.into_iter().all(|fmt| {
        fmt == primary
            || query_optimal_features(ctx, fmt).contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
    })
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
pub(crate) fn copy_aspect_block_layout(
    format: PixelFormat,
    aspect: vk::ImageAspectFlags,
) -> Option<(u64, u64, u64)> {
    if aspect == vk::ImageAspectFlags::STENCIL {
        return Some((1, 1, 1));
    }
    if aspect == vk::ImageAspectFlags::DEPTH {
        let bpe = match format {
            PixelFormat::D16Unorm | PixelFormat::D16UnormS8Uint => 2,
            PixelFormat::D24UnormS8Uint
            | PixelFormat::D32Float
            | PixelFormat::D32FloatS8X24Uint => 4,
            _ => return None,
        };
        return Some((bpe, 1, 1));
    }
    if aspect != vk::ImageAspectFlags::COLOR || format.is_depth_stencil() {
        return None;
    }
    if let Some(bytes) = format.byte_size() {
        return Some((u64::from(bytes), 1, 1));
    }
    match format {
        PixelFormat::Bc1Unorm
        | PixelFormat::Bc1UnormSrgb
        | PixelFormat::Bc4Unorm
        | PixelFormat::Bc4Snorm => Some((8, 4, 4)),
        PixelFormat::Bc2Unorm
        | PixelFormat::Bc2UnormSrgb
        | PixelFormat::Bc3Unorm
        | PixelFormat::Bc3UnormSrgb
        | PixelFormat::Bc5Unorm
        | PixelFormat::Bc5Snorm
        | PixelFormat::Bc6hUf16
        | PixelFormat::Bc6hSf16
        | PixelFormat::Bc7Unorm
        | PixelFormat::Bc7UnormSrgb => Some((16, 4, 4)),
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
mod tests {
    use ash::vk;
    use uvr_gfx_core::{GfxError, ImageUsageFlags, PixelFormat};

    use crate::image_format::{
        filter_image_usage, format_aspect_mask, format_sampling_swizzle,
        select_image_format_and_features,
    };

    #[test]
    fn derives_aspect_masks_and_filters_usage_flags_by_format_features() {
        assert_eq!(
            format_aspect_mask(vk::Format::R8G8B8A8_UNORM),
            vk::ImageAspectFlags::COLOR
        );
        assert_eq!(
            format_aspect_mask(vk::Format::D32_SFLOAT),
            vk::ImageAspectFlags::DEPTH
        );
        assert_eq!(
            format_aspect_mask(vk::Format::D24_UNORM_S8_UINT),
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );
        assert_eq!(
            format_aspect_mask(vk::Format::D16_UNORM_S8_UINT),
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );

        let color_usage = filter_image_usage(
            ImageUsageFlags::COLOR_ATTACHMENT | ImageUsageFlags::STORAGE,
            vk::ImageAspectFlags::COLOR,
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::TRANSFER_SRC
                | vk::FormatFeatureFlags::TRANSFER_DST,
        );
        assert!(color_usage.contains(vk::ImageUsageFlags::TRANSFER_SRC));
        assert!(color_usage.contains(vk::ImageUsageFlags::TRANSFER_DST));
        assert!(color_usage.contains(vk::ImageUsageFlags::SAMPLED));
        assert!(!color_usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(!color_usage.contains(vk::ImageUsageFlags::STORAGE));

        let depth_usage = filter_image_usage(
            ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | ImageUsageFlags::COLOR_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_DST,
        );
        assert!(depth_usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT));
        assert!(!depth_usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        assert!(depth_usage.contains(vk::ImageUsageFlags::TRANSFER_DST));
    }

    #[test]
    fn falls_back_depth_stencil_and_packed_16bit_image_formats() {
        let d32_feats = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::FormatFeatureFlags::SAMPLED_IMAGE;
        let rgba8_feats =
            vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE;

        let d16_res = select_image_format_and_features(PixelFormat::D16UnormS8Uint, false, |fmt| {
            if fmt == vk::Format::D32_SFLOAT_S8_UINT {
                d32_feats
            } else {
                vk::FormatFeatureFlags::empty()
            }
        });
        assert_eq!(
            d16_res.ok(),
            Some((vk::Format::D32_SFLOAT_S8_UINT, d32_feats))
        );

        for packed in [
            PixelFormat::B4G4R4A4Unorm,
            PixelFormat::B5G5R5A1Unorm,
            PixelFormat::B5G6R5Unorm,
        ] {
            let res = select_image_format_and_features(packed, false, |fmt| {
                if fmt == vk::Format::R8G8B8A8_UNORM {
                    rgba8_feats
                } else {
                    vk::FormatFeatureFlags::empty()
                }
            });
            assert_eq!(res.ok(), Some((vk::Format::R8G8B8A8_UNORM, rgba8_feats)));
        }

        let unsupported =
            select_image_format_and_features(PixelFormat::Unknown, false, |_| rgba8_feats);
        assert_eq!(
            unsupported.map_err(GfxError::from),
            Err(GfxError::UnsupportedImageFormat {
                format: PixelFormat::Unknown,
            })
        );
    }

    #[test]
    fn selects_a8_unorm_khr_when_supported_and_falls_back_to_r8_unorm() {
        let full_feats =
            vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT;
        let r8_feats = full_feats | vk::FormatFeatureFlags::TRANSFER_DST;

        let native =
            select_image_format_and_features(PixelFormat::A8Unorm, true, |fmt| match fmt {
                vk::Format::A8_UNORM_KHR => full_feats,
                vk::Format::R8_UNORM => r8_feats,
                _ => vk::FormatFeatureFlags::empty(),
            });
        assert_eq!(native.ok(), Some((vk::Format::A8_UNORM_KHR, full_feats)));

        let sampled_only =
            select_image_format_and_features(PixelFormat::A8Unorm, true, |fmt| match fmt {
                vk::Format::A8_UNORM_KHR => vk::FormatFeatureFlags::SAMPLED_IMAGE,
                vk::Format::R8_UNORM => r8_feats,
                _ => vk::FormatFeatureFlags::empty(),
            });
        assert_eq!(sampled_only.ok(), Some((vk::Format::R8_UNORM, r8_feats)));

        let empty_a8 =
            select_image_format_and_features(PixelFormat::A8Unorm, true, |fmt| match fmt {
                vk::Format::R8_UNORM => r8_feats,
                _ => vk::FormatFeatureFlags::empty(),
            });
        assert_eq!(empty_a8.ok(), Some((vk::Format::R8_UNORM, r8_feats)));

        let no_m5 =
            select_image_format_and_features(PixelFormat::A8Unorm, false, |fmt| match fmt {
                vk::Format::A8_UNORM_KHR => full_feats,
                vk::Format::R8_UNORM => r8_feats,
                _ => vk::FormatFeatureFlags::empty(),
            });
        assert_eq!(no_m5.ok(), Some((vk::Format::R8_UNORM, r8_feats)));
    }

    #[test]
    fn swizzles_a8_unorm_backed_by_r8_unorm_to_alpha_channel() {
        let Some(swizzle) = format_sampling_swizzle(PixelFormat::A8Unorm, vk::Format::R8_UNORM)
        else {
            panic!("expected sampling swizzle for A8Unorm backed by R8_UNORM");
        };
        assert_eq!(swizzle.r, vk::ComponentSwizzle::ZERO);
        assert_eq!(swizzle.g, vk::ComponentSwizzle::ZERO);
        assert_eq!(swizzle.b, vk::ComponentSwizzle::ZERO);
        assert_eq!(swizzle.a, vk::ComponentSwizzle::R);
        assert!(format_sampling_swizzle(PixelFormat::A8Unorm, vk::Format::A8_UNORM_KHR).is_none());
        assert!(format_sampling_swizzle(PixelFormat::R8Unorm, vk::Format::R8_UNORM).is_none());
        assert!(
            format_sampling_swizzle(PixelFormat::A8Unorm, vk::Format::R8G8B8A8_UNORM).is_none()
        );
    }
}
