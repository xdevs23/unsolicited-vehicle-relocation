// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    ComponentSwizzle, ImageComponentType, ImageHandle, ImageViewKind, ImageViewSpec, PixelFormat,
};

use crate::image_mutable_format::{MutableViewPolicy, select_mutable_view_policy};
use crate::image_views_custom::{
    CustomViewSource, ImageViewIncompatibility, ImageViewPlan, plan_custom_sampled_view,
    plan_custom_storage_view,
};

fn rgba8_features(fmt: vk::Format) -> vk::FormatFeatureFlags {
    match fmt {
        vk::Format::R8G8B8A8_SRGB => {
            vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT
        }
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_UINT | vk::Format::R8G8B8A8_SINT => {
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::STORAGE_IMAGE
                | vk::FormatFeatureFlags::COLOR_ATTACHMENT
        }
        _ => vk::FormatFeatureFlags::empty(),
    }
}

#[test]
fn rgba8_selects_combined_srgb_and_bit_compatible_policy() {
    let expected_family = [
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::R8G8B8A8_SRGB,
        vk::Format::R8G8B8A8_UINT,
        vk::Format::R8G8B8A8_SINT,
    ];
    let (alt_color, policy) = select_mutable_view_policy(
        PixelFormat::Rgba8Unorm,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT,
        false,
        rgba8_features,
    );
    assert_eq!(alt_color, Some(vk::Format::R8G8B8A8_SRGB));
    assert_eq!(
        policy,
        MutableViewPolicy::BitCompatibleWithSrgb(expected_family)
    );
    for fmt in expected_family {
        assert!(policy.allows_format(fmt));
    }
    assert_eq!(
        policy.reinterpret_component(ImageComponentType::Float),
        Some(vk::Format::R8G8B8A8_UNORM)
    );
    assert_eq!(
        policy.reinterpret_component(ImageComponentType::Uint),
        Some(vk::Format::R8G8B8A8_UINT)
    );
    assert_eq!(
        policy.reinterpret_component(ImageComponentType::Sint),
        Some(vk::Format::R8G8B8A8_SINT)
    );
    let mut scratch = [vk::Format::UNDEFINED; 2];
    assert_eq!(
        policy.format_list_slice(vk::Format::R8G8B8A8_UNORM, &mut scratch),
        &expected_family
    );

    let (srgb_alt, srgb_policy) = select_mutable_view_policy(
        PixelFormat::Rgba8UnormSrgb,
        vk::Format::R8G8B8A8_SRGB,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
        false,
        rgba8_features,
    );
    assert_eq!(srgb_alt, Some(vk::Format::R8G8B8A8_UNORM));
    assert_eq!(
        srgb_policy,
        MutableViewPolicy::BitCompatibleWithSrgb(expected_family)
    );
}

#[test]
fn rgba8_plans_srgb_and_integer_reinterpreted_views() {
    let (alt_color, policy) = select_mutable_view_policy(
        PixelFormat::Rgba8Unorm,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT,
        false,
        rgba8_features,
    );
    let src = CustomViewSource {
        handle: ImageHandle::new(NonZeroU64::MIN),
        image: vk::Image::from_raw(7),
        image_type: vk::ImageType::TYPE_2D,
        view_type: vk::ImageViewType::TYPE_2D,
        create_flags: vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
        samples: vk::SampleCountFlags::TYPE_1,
        pixel_format: PixelFormat::Rgba8Unorm,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        alt_color_format: alt_color,
        mutable_view_policy: policy,
        aspect: vk::ImageAspectFlags::COLOR,
        sampling_swizzle: None,
        mip_levels: 1,
        array_layers: 1,
        usage: vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT,
    };
    let srgb_spec = ImageViewSpec {
        format: PixelFormat::Rgba8UnormSrgb,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
        view_kind: None,
    };
    let srgb_plan = plan_custom_sampled_view(
        &src,
        Some(srgb_spec),
        Some(ImageComponentType::Float),
        Some(ImageViewKind::Dim2D),
    );
    let Ok(ImageViewPlan::Custom(srgb_key)) = srgb_plan else {
        panic!("expected custom sRGB view, got {srgb_plan:?}");
    };
    assert_eq!(srgb_key.format, vk::Format::R8G8B8A8_SRGB);

    let uint_plan = plan_custom_storage_view(
        &src,
        None,
        Some(ImageComponentType::Uint),
        Some(ImageViewKind::Dim2D),
    );
    let Ok(ImageViewPlan::Custom(uint_key)) = uint_plan else {
        panic!("expected custom UINT storage view, got {uint_plan:?}");
    };
    assert_eq!(uint_key.format, vk::Format::R8G8B8A8_UINT);

    let sint_plan = plan_custom_sampled_view(
        &src,
        None,
        Some(ImageComponentType::Sint),
        Some(ImageViewKind::Dim2D),
    );
    let Ok(ImageViewPlan::Custom(sint_key)) = sint_plan else {
        panic!("expected custom SINT sampled view, got {sint_plan:?}");
    };
    assert_eq!(sint_key.format, vk::Format::R8G8B8A8_SINT);
}

#[test]
fn r32g32_and_rgba16_enable_r64_uint_view_only_when_int64_image_atomics_supported() {
    let feat_64 = |fmt: vk::Format| match fmt {
        vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT
        | vk::Format::R16G16B16A16_UNORM => {
            vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE
        }
        vk::Format::R64_UINT => {
            vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC
        }
        _ => vk::FormatFeatureFlags::empty(),
    };
    let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE;
    let (_, policy) = select_mutable_view_policy(
        PixelFormat::Rg32Uint,
        vk::Format::R32G32_UINT,
        usage,
        true,
        feat_64,
    );
    let expected_list = [
        vk::Format::R32G32_SFLOAT,
        vk::Format::R32G32_UINT,
        vk::Format::R32G32_SINT,
        vk::Format::R64_UINT,
    ];
    assert_eq!(
        policy,
        MutableViewPolicy::BitCompatibleWithAtomicUint64(expected_list)
    );
    assert!(policy.allows_format(vk::Format::R64_UINT));
    assert_eq!(
        policy.reinterpret_component(ImageComponentType::AtomicUint64),
        Some(vk::Format::R64_UINT)
    );
    let mut scratch = [vk::Format::UNDEFINED; 2];
    assert_eq!(
        policy.format_list_slice(vk::Format::R32G32_UINT, &mut scratch),
        &expected_list
    );

    let src = CustomViewSource {
        handle: ImageHandle::new(NonZeroU64::MIN),
        image: vk::Image::from_raw(11),
        image_type: vk::ImageType::TYPE_2D,
        view_type: vk::ImageViewType::TYPE_2D,
        create_flags: vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
        samples: vk::SampleCountFlags::TYPE_1,
        pixel_format: PixelFormat::Rg32Uint,
        vk_format: vk::Format::R32G32_UINT,
        alt_color_format: None,
        mutable_view_policy: policy,
        aspect: vk::ImageAspectFlags::COLOR,
        sampling_swizzle: None,
        mip_levels: 1,
        array_layers: 1,
        usage,
    };
    let atomic64_plan = plan_custom_storage_view(
        &src,
        None,
        Some(ImageComponentType::AtomicUint64),
        Some(ImageViewKind::Dim2D),
    );
    let Ok(ImageViewPlan::Custom(key)) = atomic64_plan else {
        panic!("expected custom R64_UINT storage view, got {atomic64_plan:?}");
    };
    assert_eq!(key.format, vk::Format::R64_UINT);
    assert_eq!(key.usage_override, vk::ImageUsageFlags::STORAGE);

    let (_, unorm_policy) = select_mutable_view_policy(
        PixelFormat::Rgba16Unorm,
        vk::Format::R16G16B16A16_UNORM,
        usage,
        true,
        feat_64,
    );
    assert_eq!(unorm_policy, MutableViewPolicy::AtomicUint64Only);
    assert_eq!(
        unorm_policy.format_list_slice(vk::Format::R16G16B16A16_UNORM, &mut scratch),
        &[vk::Format::R16G16B16A16_UNORM, vk::Format::R64_UINT]
    );

    let (_, disabled_policy) = select_mutable_view_policy(
        PixelFormat::Rg32Uint,
        vk::Format::R32G32_UINT,
        usage,
        false,
        feat_64,
    );
    assert_eq!(
        disabled_policy,
        MutableViewPolicy::BitCompatibleFamily([
            vk::Format::R32G32_SFLOAT,
            vk::Format::R32G32_UINT,
            vk::Format::R32G32_SINT,
        ])
    );
    assert_eq!(
        disabled_policy.reinterpret_component(ImageComponentType::AtomicUint64),
        None
    );
}

fn r32_features(
    shared_exponent: vk::FormatFeatureFlags,
) -> impl Fn(vk::Format) -> vk::FormatFeatureFlags {
    move |fmt| match fmt {
        vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT => {
            vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE
        }
        vk::Format::E5B9G9R9_UFLOAT_PACK32 => shared_exponent,
        _ => vk::FormatFeatureFlags::empty(),
    }
}

#[test]
fn r32_uint_images_allow_shared_exponent_views_for_sampling_only() {
    let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE;
    let policy_for = |usage, shared_exponent| {
        select_mutable_view_policy(
            PixelFormat::R32Uint,
            vk::Format::R32_UINT,
            usage,
            false,
            r32_features(shared_exponent),
        )
        .1
    };
    let policy = policy_for(usage, vk::FormatFeatureFlags::SAMPLED_IMAGE);
    let mut scratch = [vk::Format::UNDEFINED; 2];
    assert_eq!(
        policy.format_list_slice(vk::Format::R32_UINT, &mut scratch),
        &[
            vk::Format::R32_SFLOAT,
            vk::Format::R32_UINT,
            vk::Format::R32_SINT,
            vk::Format::E5B9G9R9_UFLOAT_PACK32,
        ]
    );
    for denied in [
        policy_for(usage, vk::FormatFeatureFlags::empty()),
        policy_for(
            vk::ImageUsageFlags::STORAGE,
            vk::FormatFeatureFlags::SAMPLED_IMAGE,
        ),
    ] {
        assert!(!denied.allows_format(vk::Format::E5B9G9R9_UFLOAT_PACK32));
    }

    let src = CustomViewSource {
        handle: ImageHandle::new(NonZeroU64::MIN),
        image: vk::Image::from_raw(7),
        image_type: vk::ImageType::TYPE_2D,
        view_type: vk::ImageViewType::TYPE_2D,
        create_flags: vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE,
        samples: vk::SampleCountFlags::TYPE_1,
        pixel_format: PixelFormat::R32Uint,
        vk_format: vk::Format::R32_UINT,
        alt_color_format: None,
        mutable_view_policy: policy,
        aspect: vk::ImageAspectFlags::COLOR,
        sampling_swizzle: None,
        mip_levels: 1,
        array_layers: 1,
        usage,
    };
    let spec = Some(ImageViewSpec {
        format: PixelFormat::Rgb9E5Ufloat,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
        view_kind: None,
    });
    let sampled = plan_custom_sampled_view(&src, spec, Some(ImageComponentType::Float), None);
    let Ok(ImageViewPlan::Custom(key)) = sampled else {
        panic!("expected a shared exponent sampled view, got {sampled:?}");
    };
    assert_eq!(
        (key.format, key.usage_override),
        (
            vk::Format::E5B9G9R9_UFLOAT_PACK32,
            vk::ImageUsageFlags::SAMPLED
        )
    );
    assert_eq!(
        plan_custom_storage_view(&src, spec, None, None),
        Ok(ImageViewPlan::Incompatible(
            ImageViewIncompatibility::ViewFormatMismatch
        ))
    );
}
