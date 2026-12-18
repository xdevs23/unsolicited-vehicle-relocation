// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    ComponentSwizzle, GfxError, ImageComponentType, ImageHandle, ImageSubresourceRange,
    ImageViewSpec, PixelFormat,
};

use crate::image_format::{MutableViewPolicy, format_family_32bit, format_sampling_swizzle};
use crate::image_views_custom::{
    CustomViewSource, ResolvedImageViewKey, get_or_insert_custom_view, plan_custom_attachment_view,
    plan_custom_sampled_view, plan_custom_storage_view,
};

fn sample_source(
    pixel_format: PixelFormat,
    vk_format: vk::Format,
    mutable_view_policy: MutableViewPolicy,
    sampling_swizzle: Option<vk::ComponentMapping>,
) -> CustomViewSource {
    let alt_color_format = match mutable_view_policy {
        MutableViewPolicy::SrgbSibling(alt) => Some(alt),
        MutableViewPolicy::None | MutableViewPolicy::BitCompatible32Bit(_) => None,
    };
    CustomViewSource {
        handle: ImageHandle::new(NonZeroU64::MIN),
        image: vk::Image::from_raw(1),
        view_type: vk::ImageViewType::TYPE_2D_ARRAY,
        pixel_format,
        vk_format,
        alt_color_format,
        mutable_view_policy,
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

fn bit32_policy(vk_format: vk::Format) -> MutableViewPolicy {
    let Some(family) = format_family_32bit(vk_format) else {
        panic!("expected 32-bit format family for {vk_format:?}");
    };
    MutableViewPolicy::BitCompatible32Bit(family)
}

#[test]
fn custom_view_plan_rejects_incompatible_format_and_out_of_range_subresources() {
    let a8_src = sample_source(
        PixelFormat::A8Unorm,
        vk::Format::R8_UNORM,
        MutableViewPolicy::None,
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
        plan_custom_sampled_view(&a8_src, Some(bad_format), None),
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
        plan_custom_sampled_view(&a8_src, Some(oob_mip), None),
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
        plan_custom_sampled_view(&a8_src, Some(oob_mip_count), None),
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
        plan_custom_sampled_view(&a8_src, Some(oob_layer), None),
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
        plan_custom_sampled_view(&a8_src, Some(valid_a8), None),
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
        plan_custom_sampled_view(&a8_src, Some(default_view_spec()), None),
        Ok(None)
    );
    assert_eq!(plan_custom_sampled_view(&a8_src, None, None), Ok(None));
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
        MutableViewPolicy::SrgbSibling(vk::Format::R8G8B8A8_SRGB),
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
        plan_custom_storage_view(&src, Some(uav_spec), Some(ImageComponentType::Float)),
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
        plan_custom_storage_view(&src, Some(swizzled_uav), Some(ImageComponentType::Float)),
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
        MutableViewPolicy::SrgbSibling(vk::Format::R8G8B8A8_SRGB),
        None,
    );
    let default_view = vk::ImageView::from_raw(100);
    let mut cache: HashMap<ResolvedImageViewKey, vk::ImageView> = HashMap::new();
    let mut creations = 0u64;
    let key_a = plan_custom_sampled_view(
        &src,
        Some(ImageViewSpec {
            format: PixelFormat::Rgba8UnormSrgb,
            mip_count: 0,
            ..default_view_spec()
        }),
        None,
    )
    .ok()
    .flatten();
    let key_b = plan_custom_sampled_view(
        &src,
        Some(ImageViewSpec {
            format: PixelFormat::Rgba8UnormSrgb,
            mip_count: u32::MAX,
            ..default_view_spec()
        }),
        None,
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

#[test]
fn storage_views_reinterpret_32bit_component_types_without_aliasing_narrow_formats() {
    let rgba32_uint = sample_source(
        PixelFormat::Rgba32Uint,
        vk::Format::R32G32B32A32_UINT,
        bit32_policy(vk::Format::R32G32B32A32_UINT),
        None,
    );

    assert_eq!(
        plan_custom_storage_view(&rgba32_uint, None, Some(ImageComponentType::Float)),
        Ok(Some(ResolvedImageViewKey {
            format: vk::Format::R32G32B32A32_SFLOAT,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle_r: vk::ComponentSwizzle::IDENTITY,
            swizzle_g: vk::ComponentSwizzle::IDENTITY,
            swizzle_b: vk::ComponentSwizzle::IDENTITY,
            swizzle_a: vk::ComponentSwizzle::IDENTITY,
            base_mip: 0,
            mip_count: 5,
            base_layer: 0,
            layer_count: 4,
            usage_override: vk::ImageUsageFlags::STORAGE,
        }))
    );
    assert_eq!(
        plan_custom_storage_view(&rgba32_uint, None, Some(ImageComponentType::Uint)),
        Ok(None)
    );
    assert_eq!(plan_custom_storage_view(&rgba32_uint, None, None), Ok(None));
    assert_eq!(
        plan_custom_storage_view(&rgba32_uint, None, Some(ImageComponentType::Sint))
            .map(|opt| opt.map(|k| k.format)),
        Ok(Some(vk::Format::R32G32B32A32_SINT))
    );

    let r32_float = sample_source(
        PixelFormat::R32Float,
        vk::Format::R32_SFLOAT,
        bit32_policy(vk::Format::R32_SFLOAT),
        None,
    );
    assert_eq!(
        plan_custom_storage_view(&r32_float, None, Some(ImageComponentType::Uint))
            .map(|opt| opt.map(|k| k.format)),
        Ok(Some(vk::Format::R32_UINT))
    );

    let rg32_sint = sample_source(
        PixelFormat::Rg32Sint,
        vk::Format::R32G32_SINT,
        bit32_policy(vk::Format::R32G32_SINT),
        None,
    );
    assert_eq!(
        plan_custom_storage_view(&rg32_sint, None, Some(ImageComponentType::Float))
            .map(|opt| opt.map(|k| k.format)),
        Ok(Some(vk::Format::R32G32_SFLOAT))
    );

    let rgba16_uint = sample_source(
        PixelFormat::Rgba16Uint,
        vk::Format::R16G16B16A16_UINT,
        MutableViewPolicy::None,
        None,
    );
    assert_eq!(
        plan_custom_storage_view(&rgba16_uint, None, Some(ImageComponentType::Float)),
        Ok(None)
    );

    let rgba8_unorm = sample_source(
        PixelFormat::Rgba8Unorm,
        vk::Format::R8G8B8A8_UNORM,
        MutableViewPolicy::None,
        None,
    );
    assert_eq!(
        plan_custom_storage_view(&rgba8_unorm, None, Some(ImageComponentType::Uint)),
        Ok(None)
    );
}

#[test]
fn sampled_views_reinterpret_32bit_component_types_and_preserve_subresources_and_swizzle() {
    let rgba32_uint = sample_source(
        PixelFormat::Rgba32Uint,
        vk::Format::R32G32B32A32_UINT,
        bit32_policy(vk::Format::R32G32B32A32_UINT),
        None,
    );
    assert_eq!(
        plan_custom_sampled_view(&rgba32_uint, None, Some(ImageComponentType::Float)),
        Ok(Some(ResolvedImageViewKey {
            format: vk::Format::R32G32B32A32_SFLOAT,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle_r: vk::ComponentSwizzle::IDENTITY,
            swizzle_g: vk::ComponentSwizzle::IDENTITY,
            swizzle_b: vk::ComponentSwizzle::IDENTITY,
            swizzle_a: vk::ComponentSwizzle::IDENTITY,
            base_mip: 0,
            mip_count: 5,
            base_layer: 0,
            layer_count: 4,
            usage_override: vk::ImageUsageFlags::SAMPLED,
        }))
    );
    assert_eq!(
        plan_custom_sampled_view(&rgba32_uint, None, Some(ImageComponentType::Uint)),
        Ok(None)
    );
    assert_eq!(plan_custom_sampled_view(&rgba32_uint, None, None), Ok(None));

    let r32_float = sample_source(
        PixelFormat::R32Float,
        vk::Format::R32_SFLOAT,
        bit32_policy(vk::Format::R32_SFLOAT),
        None,
    );
    assert_eq!(
        plan_custom_sampled_view(&r32_float, None, Some(ImageComponentType::Uint))
            .map(|opt| opt.map(|k| (k.format, k.usage_override))),
        Ok(Some((vk::Format::R32_UINT, vk::ImageUsageFlags::SAMPLED)))
    );
    assert_eq!(
        plan_custom_sampled_view(
            &r32_float,
            Some(ImageViewSpec {
                base_mip: 2,
                mip_count: 1,
                swizzle: [ComponentSwizzle::R; 4],
                ..default_view_spec()
            }),
            Some(ImageComponentType::Uint),
        ),
        Ok(Some(ResolvedImageViewKey {
            format: vk::Format::R32_UINT,
            aspect: vk::ImageAspectFlags::COLOR,
            swizzle_r: vk::ComponentSwizzle::R,
            swizzle_g: vk::ComponentSwizzle::R,
            swizzle_b: vk::ComponentSwizzle::R,
            swizzle_a: vk::ComponentSwizzle::R,
            base_mip: 2,
            mip_count: 1,
            base_layer: 0,
            layer_count: 4,
            usage_override: vk::ImageUsageFlags::SAMPLED,
        }))
    );

    let rgba16_uint = sample_source(
        PixelFormat::Rgba16Uint,
        vk::Format::R16G16B16A16_UINT,
        MutableViewPolicy::None,
        None,
    );
    assert_eq!(
        plan_custom_sampled_view(&rgba16_uint, None, Some(ImageComponentType::Float)),
        Ok(None)
    );
}

#[path = "image_views_depth_tests.rs"]
mod depth_tests;
