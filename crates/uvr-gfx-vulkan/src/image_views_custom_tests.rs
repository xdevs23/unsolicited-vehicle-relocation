// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    ComponentSwizzle, GfxError, ImageComponentType, ImageHandle, ImageSubresourceRange,
    ImageViewKind, ImageViewSpec, PixelFormat,
};

use crate::image_format::format_sampling_swizzle;
use crate::image_mutable_format::{MutableViewPolicy, bit_compatible_format_family};
use crate::image_views_custom::{
    CustomViewSource, ImageViewIncompatibility, ImageViewPlan, ResolvedImageViewKey,
    get_or_insert_custom_view, plan_custom_attachment_view, plan_custom_sampled_view,
    plan_custom_storage_view,
};

fn sample_source(
    pixel_format: PixelFormat,
    vk_format: vk::Format,
    mutable_view_policy: MutableViewPolicy,
    sampling_swizzle: Option<vk::ComponentMapping>,
) -> CustomViewSource {
    let alt_color_format = match mutable_view_policy {
        MutableViewPolicy::SrgbSibling(alt)
        | MutableViewPolicy::BitCompatibleWithSrgb([_, alt, _, _]) => Some(alt),
        MutableViewPolicy::None | MutableViewPolicy::BitCompatibleFamily(_) => None,
    };
    CustomViewSource {
        handle: ImageHandle::new(NonZeroU64::MIN),
        image: vk::Image::from_raw(1),
        image_type: vk::ImageType::TYPE_2D,
        view_type: vk::ImageViewType::TYPE_2D_ARRAY,
        create_flags: vk::ImageCreateFlags::empty(),
        samples: vk::SampleCountFlags::TYPE_1,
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

fn family_policy(vk_format: vk::Format) -> MutableViewPolicy {
    let Some(family) = bit_compatible_format_family(vk_format) else {
        panic!("expected bit-compatible format family for {vk_format:?}");
    };
    MutableViewPolicy::BitCompatibleFamily(family)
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
        plan_custom_sampled_view(&a8_src, Some(bad_format), None, None),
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
        plan_custom_sampled_view(&a8_src, Some(oob_mip), None, None),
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
        plan_custom_sampled_view(&a8_src, Some(oob_mip_count), None, None),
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
        plan_custom_sampled_view(&a8_src, Some(oob_layer), None, None),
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
    let a8_plan = plan_custom_sampled_view(&a8_src, Some(valid_a8), None, None);
    let Ok(ImageViewPlan::Custom(a8_key)) = a8_plan else {
        panic!("expected custom A8 view, got {a8_plan:?}");
    };
    assert_eq!(a8_key.view_type, vk::ImageViewType::TYPE_2D_ARRAY);
    assert_eq!(a8_key.format, vk::Format::R8_UNORM);
    assert_eq!(a8_key.swizzle_r, vk::ComponentSwizzle::R);
    assert_eq!(a8_key.base_mip, 4);
    assert_eq!(a8_key.layer_count, 2);
    assert_eq!(
        plan_custom_sampled_view(&a8_src, Some(default_view_spec()), None, None),
        Ok(ImageViewPlan::Default)
    );
    assert_eq!(
        plan_custom_sampled_view(&a8_src, None, None, None),
        Ok(ImageViewPlan::Default)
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
    let sliced_rtv = ImageSubresourceRange {
        base_mip: 2,
        mip_count: 1,
        base_layer: 1,
        layer_count: 2,
    };
    assert_eq!(
        plan_custom_storage_view(&src, Some(uav_spec), Some(ImageComponentType::Float), None),
        Ok(ImageViewPlan::Custom(ResolvedImageViewKey::new(
            vk::ImageViewType::TYPE_2D_ARRAY,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageAspectFlags::COLOR,
            vk::ComponentMapping::default(),
            sliced_rtv,
            vk::ImageUsageFlags::STORAGE,
        )))
    );
    let swizzled_uav = ImageViewSpec {
        swizzle: [ComponentSwizzle::One; 4],
        ..uav_spec
    };
    assert_eq!(
        plan_custom_storage_view(
            &src,
            Some(swizzled_uav),
            Some(ImageComponentType::Float),
            None,
        ),
        Err(GfxError::InvalidImageUsage { handle: src.handle })
    );

    assert_eq!(
        plan_custom_attachment_view(&src, PixelFormat::Rgba8UnormSrgb, true, sliced_rtv),
        Ok((
            Some(ResolvedImageViewKey::new(
                vk::ImageViewType::TYPE_2D_ARRAY,
                vk::Format::R8G8B8A8_SRGB,
                vk::ImageAspectFlags::COLOR,
                vk::ComponentMapping::default(),
                sliced_rtv,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
            )),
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
    let key_a = match plan_custom_sampled_view(
        &src,
        Some(ImageViewSpec {
            format: PixelFormat::Rgba8UnormSrgb,
            mip_count: 0,
            ..default_view_spec()
        }),
        None,
        None,
    ) {
        Ok(ImageViewPlan::Custom(key)) => Some(key),
        other => panic!("expected custom key_a, got {other:?}"),
    };
    let key_b = match plan_custom_sampled_view(
        &src,
        Some(ImageViewSpec {
            format: PixelFormat::Rgba8UnormSrgb,
            mip_count: u32::MAX,
            ..default_view_spec()
        }),
        None,
        None,
    ) {
        Ok(ImageViewPlan::Custom(key)) => Some(key),
        other => panic!("expected custom key_b, got {other:?}"),
    };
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
fn storage_views_reinterpret_families_and_flag_incompatible_formats_or_dimensions() {
    let rgba32_uint = sample_source(
        PixelFormat::Rgba32Uint,
        vk::Format::R32G32B32A32_UINT,
        family_policy(vk::Format::R32G32B32A32_UINT),
        None,
    );
    assert_eq!(
        plan_custom_storage_view(
            &rgba32_uint,
            None,
            Some(ImageComponentType::Float),
            Some(ImageViewKind::Dim2DArray),
        ),
        Ok(ImageViewPlan::Custom(ResolvedImageViewKey::new(
            vk::ImageViewType::TYPE_2D_ARRAY,
            vk::Format::R32G32B32A32_SFLOAT,
            vk::ImageAspectFlags::COLOR,
            vk::ComponentMapping::default(),
            ImageSubresourceRange {
                base_mip: 0,
                mip_count: 5,
                base_layer: 0,
                layer_count: 4,
            },
            vk::ImageUsageFlags::STORAGE,
        )))
    );
    assert_eq!(
        plan_custom_storage_view(
            &rgba32_uint,
            None,
            Some(ImageComponentType::Uint),
            Some(ImageViewKind::Dim2DArray),
        ),
        Ok(ImageViewPlan::Default)
    );
    assert_eq!(
        plan_custom_storage_view(&rgba32_uint, None, None, None),
        Ok(ImageViewPlan::Default)
    );

    let r8_uint = sample_source(
        PixelFormat::R8Uint,
        vk::Format::R8_UINT,
        family_policy(vk::Format::R8_UINT),
        None,
    );
    let r8_plan = plan_custom_storage_view(
        &r8_uint,
        None,
        Some(ImageComponentType::Float),
        Some(ImageViewKind::Dim2D),
    );
    assert_eq!(
        r8_plan,
        Ok(ImageViewPlan::Custom(ResolvedImageViewKey::new(
            vk::ImageViewType::TYPE_2D,
            vk::Format::R8_UNORM,
            vk::ImageAspectFlags::COLOR,
            vk::ComponentMapping::default(),
            ImageSubresourceRange {
                base_mip: 0,
                mip_count: 5,
                base_layer: 0,
                layer_count: 1,
            },
            vk::ImageUsageFlags::STORAGE,
        )))
    );

    let rgba16_uint_immutable = sample_source(
        PixelFormat::Rgba16Uint,
        vk::Format::R16G16B16A16_UINT,
        MutableViewPolicy::None,
        None,
    );
    assert_eq!(
        plan_custom_storage_view(
            &rgba16_uint_immutable,
            None,
            Some(ImageComponentType::Float),
            None,
        ),
        Ok(ImageViewPlan::Incompatible(
            ImageViewIncompatibility::ComponentTypeMismatch,
        ))
    );
}

#[test]
fn storage_views_reject_incompatible_dimensions() {
    let r8_uint = sample_source(
        PixelFormat::R8Uint,
        vk::Format::R8_UINT,
        family_policy(vk::Format::R8_UINT),
        None,
    );
    let vol_3d = CustomViewSource {
        image_type: vk::ImageType::TYPE_3D,
        view_type: vk::ImageViewType::TYPE_3D,
        create_flags: vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE,
        array_layers: 1,
        ..r8_uint
    };
    for bad_kind in [ImageViewKind::Dim2D, ImageViewKind::Dim2DArray] {
        assert_eq!(
            plan_custom_storage_view(
                &vol_3d,
                None,
                Some(ImageComponentType::Uint),
                Some(bad_kind),
            ),
            Ok(ImageViewPlan::Incompatible(
                ImageViewIncompatibility::ViewTypeMismatch,
            ))
        );
    }
    assert_eq!(
        plan_custom_storage_view(
            &vol_3d,
            None,
            Some(ImageComponentType::Uint),
            Some(ImageViewKind::Dim3D),
        ),
        Ok(ImageViewPlan::Default)
    );
}

#[test]
fn sampled_views_reinterpret_component_types_and_view_kinds_safely() {
    let r32_float = sample_source(
        PixelFormat::R32Float,
        vk::Format::R32_SFLOAT,
        family_policy(vk::Format::R32_SFLOAT),
        None,
    );
    let r32_plan = plan_custom_sampled_view(
        &r32_float,
        Some(ImageViewSpec {
            base_mip: 2,
            mip_count: 1,
            swizzle: [ComponentSwizzle::R; 4],
            ..default_view_spec()
        }),
        Some(ImageComponentType::Uint),
        Some(ImageViewKind::Dim2D),
    );
    let Ok(ImageViewPlan::Custom(r32_key)) = r32_plan else {
        panic!("expected custom sampled view, got {r32_plan:?}");
    };
    assert_eq!(r32_key.view_type, vk::ImageViewType::TYPE_2D);
    assert_eq!(r32_key.format, vk::Format::R32_UINT);
    assert_eq!(r32_key.base_mip, 2);
    assert_eq!(r32_key.mip_count, 1);
    assert_eq!(r32_key.layer_count, 1);
    assert_eq!(r32_key.swizzle_a, vk::ComponentSwizzle::R);

    let single_2d = CustomViewSource {
        view_type: vk::ImageViewType::TYPE_2D,
        array_layers: 1,
        ..r32_float
    };
    let arr_plan = plan_custom_sampled_view(
        &single_2d,
        None,
        Some(ImageComponentType::Float),
        Some(ImageViewKind::Dim2DArray),
    );
    let Ok(ImageViewPlan::Custom(arr_key)) = arr_plan else {
        panic!("expected 2D array custom view, got {arr_plan:?}");
    };
    assert_eq!(arr_key.view_type, vk::ImageViewType::TYPE_2D_ARRAY);
    assert_eq!(arr_key.layer_count, 1);

    let rgba16_uint = sample_source(
        PixelFormat::Rgba16Uint,
        vk::Format::R16G16B16A16_UINT,
        MutableViewPolicy::None,
        None,
    );
    assert_eq!(
        plan_custom_sampled_view(&rgba16_uint, None, Some(ImageComponentType::Float), None),
        Ok(ImageViewPlan::Incompatible(
            ImageViewIncompatibility::ComponentTypeMismatch,
        ))
    );
}

#[path = "image_views_depth_tests.rs"]
mod depth_tests;
