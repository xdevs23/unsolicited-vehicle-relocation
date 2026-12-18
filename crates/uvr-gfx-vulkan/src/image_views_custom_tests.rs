// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    ComponentSwizzle, GfxError, ImageHandle, ImageSubresourceRange, ImageViewSpec, PixelFormat,
};

use crate::image_format::format_sampling_swizzle;
use crate::image_views_custom::{
    CustomViewSource, ResolvedImageViewKey, get_or_insert_custom_view, plan_custom_attachment_view,
    plan_custom_sampled_view, plan_custom_storage_view,
};

fn sample_source(
    pixel_format: PixelFormat,
    vk_format: vk::Format,
    mutable_view_format: Option<vk::Format>,
    sampling_swizzle: Option<vk::ComponentMapping>,
) -> CustomViewSource {
    CustomViewSource {
        handle: ImageHandle::new(NonZeroU64::MIN),
        image: vk::Image::from_raw(1),
        view_type: vk::ImageViewType::TYPE_2D_ARRAY,
        pixel_format,
        vk_format,
        alt_color_format: mutable_view_format,
        mutable_view_format,
        aspect: vk::ImageAspectFlags::COLOR,
        sampling_swizzle,
        mip_levels: 5,
        array_layers: 4,
        usage: vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_DST,
    }
}

#[test]
fn custom_view_plan_rejects_incompatible_format_and_out_of_range_subresources() {
    let a8_src = sample_source(
        PixelFormat::A8Unorm,
        vk::Format::R8_UNORM,
        None,
        format_sampling_swizzle(PixelFormat::A8Unorm, vk::Format::R8_UNORM),
    );
    let bad_format = ImageViewSpec {
        format: PixelFormat::Rgba8UnormSrgb,
        swizzle: [ComponentSwizzle::A; 4],
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };
    assert_eq!(
        plan_custom_sampled_view(&a8_src, bad_format),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::Rgba8UnormSrgb,
        })
    );

    let oob_mip = ImageViewSpec {
        format: PixelFormat::Unknown,
        swizzle: [ComponentSwizzle::A; 4],
        base_mip: 10,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };
    assert_eq!(
        plan_custom_sampled_view(&a8_src, oob_mip),
        Err(GfxError::InvalidImageSubresource {
            handle: a8_src.handle,
            base_mip: 10,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
    );

    let oob_mip_count = ImageViewSpec {
        base_mip: 3,
        mip_count: 4,
        ..default_view_spec()
    };
    assert_eq!(
        plan_custom_sampled_view(&a8_src, oob_mip_count),
        Err(GfxError::InvalidImageSubresource {
            handle: a8_src.handle,
            base_mip: 3,
            mip_count: 4,
            base_layer: 0,
            layer_count: 0,
        })
    );

    let oob_layer = ImageViewSpec {
        base_layer: 2,
        layer_count: 3,
        ..default_view_spec()
    };
    assert_eq!(
        plan_custom_sampled_view(&a8_src, oob_layer),
        Err(GfxError::InvalidImageSubresource {
            handle: a8_src.handle,
            base_mip: 0,
            mip_count: 0,
            base_layer: 2,
            layer_count: 3,
        })
    );

    let valid_a8 = ImageViewSpec {
        format: PixelFormat::A8Unorm,
        swizzle: [ComponentSwizzle::A; 4],
        base_mip: 4,
        mip_count: 1,
        base_layer: 2,
        layer_count: 2,
    };
    assert_eq!(
        plan_custom_sampled_view(&a8_src, valid_a8),
        Ok(Some(ResolvedImageViewKey {
            format: vk::Format::R8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle_r: vk::ComponentSwizzle::R,
            swizzle_g: vk::ComponentSwizzle::R,
            swizzle_b: vk::ComponentSwizzle::R,
            swizzle_a: vk::ComponentSwizzle::R,
            base_mip: 4,
            mip_count: 1,
            base_layer: 2,
            layer_count: 2,
            usage_override: vk::ImageUsageFlags::SAMPLED,
        }))
    );
    assert_eq!(
        plan_custom_sampled_view(&a8_src, default_view_spec()),
        Ok(None)
    );
}

fn default_view_spec() -> ImageViewSpec {
    ImageViewSpec {
        format: PixelFormat::Unknown,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip: 0,
        mip_count: 0,
        base_layer: 0,
        layer_count: 0,
    }
}

#[test]
fn custom_storage_and_attachment_plans_honor_subresources_and_cache() {
    let src = sample_source(
        PixelFormat::Rgba8Unorm,
        vk::Format::R8G8B8A8_UNORM,
        Some(vk::Format::R8G8B8A8_SRGB),
        None,
    );
    let uav_spec = ImageViewSpec {
        format: PixelFormat::Rgba8UnormSrgb,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip: 2,
        mip_count: 1,
        base_layer: 1,
        layer_count: 2,
    };
    assert_eq!(
        plan_custom_storage_view(&src, uav_spec),
        Ok(Some(ResolvedImageViewKey {
            format: vk::Format::R8G8B8A8_SRGB,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle_r: vk::ComponentSwizzle::IDENTITY,
            swizzle_g: vk::ComponentSwizzle::IDENTITY,
            swizzle_b: vk::ComponentSwizzle::IDENTITY,
            swizzle_a: vk::ComponentSwizzle::IDENTITY,
            base_mip: 2,
            mip_count: 1,
            base_layer: 1,
            layer_count: 2,
            usage_override: vk::ImageUsageFlags::STORAGE,
        }))
    );
    let swizzled_uav = ImageViewSpec {
        swizzle: [ComponentSwizzle::One; 4],
        ..uav_spec
    };
    assert_eq!(
        plan_custom_storage_view(&src, swizzled_uav),
        Err(GfxError::InvalidImageUsage { handle: src.handle })
    );

    let sliced_rtv = ImageSubresourceRange {
        base_mip: 2,
        mip_count: 1,
        base_layer: 1,
        layer_count: 2,
    };
    assert_eq!(
        plan_custom_attachment_view(&src, PixelFormat::Rgba8UnormSrgb, true, sliced_rtv),
        Ok((
            Some(ResolvedImageViewKey {
                format: vk::Format::R8G8B8A8_SRGB,
                aspect: vk::ImageAspectFlags::COLOR,
                swizzle_r: vk::ComponentSwizzle::IDENTITY,
                swizzle_g: vk::ComponentSwizzle::IDENTITY,
                swizzle_b: vk::ComponentSwizzle::IDENTITY,
                swizzle_a: vk::ComponentSwizzle::IDENTITY,
                base_mip: 2,
                mip_count: 1,
                base_layer: 1,
                layer_count: 2,
                usage_override: vk::ImageUsageFlags::COLOR_ATTACHMENT,
            }),
            true,
            2,
        ))
    );
    assert_eq!(
        plan_custom_attachment_view(
            &src,
            PixelFormat::Rgba8Unorm,
            true,
            ImageSubresourceRange {
                base_mip: 0,
                mip_count: 2,
                base_layer: 0,
                layer_count: 1,
            },
        ),
        Err(GfxError::InvalidImageSubresource {
            handle: src.handle,
            base_mip: 0,
            mip_count: 2,
            base_layer: 0,
            layer_count: 1,
        })
    );
}

#[test]
fn custom_view_cache_deduplicates_equivalent_keys() {
    let src = sample_source(
        PixelFormat::Rgba8Unorm,
        vk::Format::R8G8B8A8_UNORM,
        Some(vk::Format::R8G8B8A8_SRGB),
        None,
    );
    let default_view = vk::ImageView::from_raw(100);
    let mut cache: HashMap<ResolvedImageViewKey, vk::ImageView> = HashMap::new();
    let mut creations = 0u64;
    let key_a = plan_custom_sampled_view(
        &src,
        ImageViewSpec {
            format: PixelFormat::Rgba8UnormSrgb,
            mip_count: 0,
            ..default_view_spec()
        },
    )
    .ok()
    .flatten();
    let key_b = plan_custom_sampled_view(
        &src,
        ImageViewSpec {
            format: PixelFormat::Rgba8UnormSrgb,
            mip_count: u32::MAX,
            ..default_view_spec()
        },
    )
    .ok()
    .flatten();
    let v1: Result<vk::ImageView, ()> =
        get_or_insert_custom_view(&mut cache, default_view, key_a, |_| {
            creations += 1;
            Ok(vk::ImageView::from_raw(creations))
        });
    let v2: Result<vk::ImageView, ()> =
        get_or_insert_custom_view(&mut cache, default_view, key_b, |_| {
            creations += 1;
            Ok(vk::ImageView::from_raw(creations))
        });
    assert_eq!(creations, 1);
    assert_eq!(v1, v2);
    assert_ne!(v1, Ok(default_view));
}

fn depth_source(
    pixel_format: PixelFormat,
    vk_format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> CustomViewSource {
    CustomViewSource {
        handle: ImageHandle::new(NonZeroU64::MIN),
        image: vk::Image::from_raw(2),
        view_type: vk::ImageViewType::TYPE_2D,
        pixel_format,
        vk_format,
        alt_color_format: None,
        mutable_view_format: None,
        aspect,
        sampling_swizzle: None,
        mip_levels: 3,
        array_layers: 1,
        usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    }
}

#[test]
fn depth_sampled_views_resolve_compatible_srv_formats() {
    let d16 = depth_source(
        PixelFormat::D16Unorm,
        vk::Format::D16_UNORM,
        vk::ImageAspectFlags::DEPTH,
    );
    assert_eq!(
        plan_custom_sampled_view(
            &d16,
            ImageViewSpec {
                format: PixelFormat::R16Unorm,
                ..default_view_spec()
            },
        ),
        Ok(None)
    );
    assert_eq!(
        plan_custom_sampled_view(
            &d16,
            ImageViewSpec {
                format: PixelFormat::R16Unorm,
                base_mip: 1,
                mip_count: 1,
                ..default_view_spec()
            },
        ),
        Ok(Some(ResolvedImageViewKey {
            format: vk::Format::D16_UNORM,
            aspect: vk::ImageAspectFlags::DEPTH,
            swizzle_r: vk::ComponentSwizzle::IDENTITY,
            swizzle_g: vk::ComponentSwizzle::IDENTITY,
            swizzle_b: vk::ComponentSwizzle::IDENTITY,
            swizzle_a: vk::ComponentSwizzle::IDENTITY,
            base_mip: 1,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            usage_override: vk::ImageUsageFlags::SAMPLED,
        }))
    );

    let d32 = depth_source(
        PixelFormat::D32Float,
        vk::Format::D32_SFLOAT,
        vk::ImageAspectFlags::DEPTH,
    );
    assert_eq!(
        plan_custom_sampled_view(
            &d32,
            ImageViewSpec {
                format: PixelFormat::R32Float,
                base_mip: 2,
                mip_count: 1,
                ..default_view_spec()
            },
        ),
        Ok(Some(ResolvedImageViewKey {
            format: vk::Format::D32_SFLOAT,
            aspect: vk::ImageAspectFlags::DEPTH,
            swizzle_r: vk::ComponentSwizzle::IDENTITY,
            swizzle_g: vk::ComponentSwizzle::IDENTITY,
            swizzle_b: vk::ComponentSwizzle::IDENTITY,
            swizzle_a: vk::ComponentSwizzle::IDENTITY,
            base_mip: 2,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
            usage_override: vk::ImageUsageFlags::SAMPLED,
        }))
    );
}

#[test]
fn stencil_and_incompatible_depth_srv_views_behave_strictly() {
    let ds_aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    let d32_s8 = depth_source(
        PixelFormat::D32FloatS8X24Uint,
        vk::Format::D32_SFLOAT_S8_UINT,
        ds_aspect,
    );
    let d24_s8_fallback = depth_source(
        PixelFormat::D24UnormS8Uint,
        vk::Format::D32_SFLOAT_S8_UINT,
        ds_aspect,
    );
    let d16_s8 = depth_source(
        PixelFormat::D16UnormS8Uint,
        vk::Format::D16_UNORM_S8_UINT,
        ds_aspect,
    );
    for (src, depth_fmt) in [
        (&d32_s8, PixelFormat::R32Float),
        (&d24_s8_fallback, PixelFormat::R32Float),
        (&d16_s8, PixelFormat::R16Unorm),
    ] {
        assert_eq!(
            plan_custom_sampled_view(
                src,
                ImageViewSpec {
                    format: depth_fmt,
                    ..default_view_spec()
                },
            ),
            Ok(None)
        );
        assert_eq!(
            plan_custom_sampled_view(
                src,
                ImageViewSpec {
                    format: PixelFormat::R8Uint,
                    ..default_view_spec()
                },
            ),
            Ok(Some(ResolvedImageViewKey {
                format: src.vk_format,
                aspect: vk::ImageAspectFlags::STENCIL,
                swizzle_r: vk::ComponentSwizzle::IDENTITY,
                swizzle_g: vk::ComponentSwizzle::IDENTITY,
                swizzle_b: vk::ComponentSwizzle::IDENTITY,
                swizzle_a: vk::ComponentSwizzle::IDENTITY,
                base_mip: 0,
                mip_count: 3,
                base_layer: 0,
                layer_count: 1,
                usage_override: vk::ImageUsageFlags::SAMPLED,
            }))
        );
    }

    let d16 = depth_source(
        PixelFormat::D16Unorm,
        vk::Format::D16_UNORM,
        vk::ImageAspectFlags::DEPTH,
    );
    let d32 = depth_source(
        PixelFormat::D32Float,
        vk::Format::D32_SFLOAT,
        vk::ImageAspectFlags::DEPTH,
    );
    for (src, bad_fmt) in [
        (&d16, PixelFormat::Rgba8Unorm),
        (&d32, PixelFormat::R8Uint),
        (&d16, PixelFormat::R32Float),
    ] {
        assert_eq!(
            plan_custom_sampled_view(
                src,
                ImageViewSpec {
                    format: bad_fmt,
                    ..default_view_spec()
                },
            ),
            Err(GfxError::UnsupportedImageFormat { format: bad_fmt })
        );
    }
    assert_eq!(
        plan_custom_storage_view(
            &d16,
            ImageViewSpec {
                format: PixelFormat::R16Unorm,
                ..default_view_spec()
            },
        ),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::R16Unorm,
        })
    );
}
