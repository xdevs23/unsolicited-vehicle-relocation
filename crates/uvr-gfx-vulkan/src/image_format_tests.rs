// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroU64};

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    GfxError, ImageComponentType, ImageDesc, ImageDimension, ImageHandle, ImageUsageFlags,
    ImageViewKind, PixelFormat,
};

use crate::image_format::{
    cached_optimal_features, filter_image_usage, format_aspect_mask, format_sampling_swizzle,
    map_image_geometry, select_image_format_and_features, vk_format_copy_block_layout,
};
use crate::image_mutable_format::{
    MutableViewPolicy, select_bit_compatible_mutable_family, select_mutable_view_policy,
};
use crate::image_views::derive_image_create_flags;
use crate::image_views_custom::{
    CustomViewSource, ImageViewIncompatibility, ImageViewPlan, plan_custom_sampled_view,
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
    let d32_feats =
        vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE;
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

    let native = select_image_format_and_features(PixelFormat::A8Unorm, true, |fmt| match fmt {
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

    let empty_a8 = select_image_format_and_features(PixelFormat::A8Unorm, true, |fmt| match fmt {
        vk::Format::R8_UNORM => r8_feats,
        _ => vk::FormatFeatureFlags::empty(),
    });
    assert_eq!(empty_a8.ok(), Some((vk::Format::R8_UNORM, r8_feats)));

    let no_m5 = select_image_format_and_features(PixelFormat::A8Unorm, false, |fmt| match fmt {
        vk::Format::A8_UNORM_KHR => full_feats,
        vk::Format::R8_UNORM => r8_feats,
        _ => vk::FormatFeatureFlags::empty(),
    });
    assert_eq!(no_m5.ok(), Some((vk::Format::R8_UNORM, r8_feats)));
}

#[test]
fn swizzles_a8_unorm_backed_by_r8_unorm_to_alpha_channel() {
    let Some(swizzle) = format_sampling_swizzle(PixelFormat::A8Unorm, vk::Format::R8_UNORM) else {
        panic!("expected sampling swizzle for A8Unorm backed by R8_UNORM");
    };
    assert_eq!(swizzle.r, vk::ComponentSwizzle::ZERO);
    assert_eq!(swizzle.g, vk::ComponentSwizzle::ZERO);
    assert_eq!(swizzle.b, vk::ComponentSwizzle::ZERO);
    assert_eq!(swizzle.a, vk::ComponentSwizzle::R);
    assert!(format_sampling_swizzle(PixelFormat::A8Unorm, vk::Format::A8_UNORM_KHR).is_none());
    assert!(format_sampling_swizzle(PixelFormat::R8Unorm, vk::Format::R8_UNORM).is_none());
    assert!(format_sampling_swizzle(PixelFormat::A8Unorm, vk::Format::R8G8B8A8_UNORM).is_none());
}

#[test]
fn selects_bit_compatible_mutable_families_for_sampled_and_storage_usages() {
    let r8_family = [
        vk::Format::R8_UNORM,
        vk::Format::R8_UINT,
        vk::Format::R8_SINT,
    ];
    let r32_family = [
        vk::Format::R32_SFLOAT,
        vk::Format::R32_UINT,
        vk::Format::R32_SINT,
    ];
    let rgba16_family = [
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Format::R16G16B16A16_UINT,
        vk::Format::R16G16B16A16_SINT,
    ];
    assert_eq!(
        select_bit_compatible_mutable_family(
            vk::Format::R8_UINT,
            vk::ImageUsageFlags::STORAGE,
            |_| vk::FormatFeatureFlags::STORAGE_IMAGE,
        ),
        Some(r8_family)
    );
    assert_eq!(
        select_bit_compatible_mutable_family(
            vk::Format::R32_SFLOAT,
            vk::ImageUsageFlags::SAMPLED,
            |_| vk::FormatFeatureFlags::SAMPLED_IMAGE,
        ),
        Some(r32_family)
    );
    assert_eq!(
        select_bit_compatible_mutable_family(
            vk::Format::R32_SFLOAT,
            vk::ImageUsageFlags::STORAGE,
            |_| vk::FormatFeatureFlags::STORAGE_IMAGE,
        ),
        Some(r32_family)
    );
    assert_eq!(
        select_bit_compatible_mutable_family(
            vk::Format::R32_SFLOAT,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
            |_| vk::FormatFeatureFlags::SAMPLED_IMAGE,
        ),
        None
    );
    assert_eq!(
        select_bit_compatible_mutable_family(
            vk::Format::R32_SFLOAT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
            |_| vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE,
        ),
        None
    );
    assert_eq!(
        select_bit_compatible_mutable_family(
            vk::Format::R16G16B16A16_UINT,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
            |_| vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE,
        ),
        Some(rgba16_family)
    );
    assert_eq!(
        select_bit_compatible_mutable_family(
            vk::Format::BC7_UNORM_BLOCK,
            vk::ImageUsageFlags::SAMPLED,
            |_| vk::FormatFeatureFlags::SAMPLED_IMAGE,
        ),
        None
    );
}

#[test]
fn derives_vk_format_copy_block_layouts_for_native_compressed_and_fallback_formats() {
    assert_eq!(
        vk_format_copy_block_layout(vk::Format::R5G6B5_UNORM_PACK16, vk::ImageAspectFlags::COLOR),
        Some((2, 1, 1))
    );
    assert_eq!(
        vk_format_copy_block_layout(vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR),
        Some((4, 1, 1))
    );
    assert_eq!(
        vk_format_copy_block_layout(vk::Format::A8_UNORM_KHR, vk::ImageAspectFlags::COLOR),
        Some((1, 1, 1))
    );
    assert_eq!(
        vk_format_copy_block_layout(
            vk::Format::BC1_RGBA_UNORM_BLOCK,
            vk::ImageAspectFlags::COLOR
        ),
        Some((8, 4, 4))
    );
    assert_eq!(
        vk_format_copy_block_layout(vk::Format::BC7_SRGB_BLOCK, vk::ImageAspectFlags::COLOR),
        Some((16, 4, 4))
    );
    assert_eq!(
        vk_format_copy_block_layout(vk::Format::D16_UNORM_S8_UINT, vk::ImageAspectFlags::DEPTH),
        Some((2, 1, 1))
    );
    assert_eq!(
        vk_format_copy_block_layout(vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::DEPTH),
        Some((4, 1, 1))
    );
    assert_eq!(
        vk_format_copy_block_layout(
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::ImageAspectFlags::STENCIL
        ),
        Some((1, 1, 1))
    );
    assert_eq!(
        vk_format_copy_block_layout(vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::STENCIL),
        None
    );
    assert_eq!(
        vk_format_copy_block_layout(vk::Format::UNDEFINED, vk::ImageAspectFlags::COLOR),
        None
    );
}

fn nz(value: u32) -> NonZeroU32 {
    let Some(val) = NonZeroU32::new(value) else {
        panic!("test dimension must be non-zero");
    };
    val
}

fn cube_base_desc() -> ImageDesc {
    ImageDesc {
        dimension: ImageDimension::Tex2D,
        width: nz(64),
        height: nz(64),
        depth_or_layers: nz(6),
        mip_levels: nz(1),
        format: PixelFormat::Rgba8Unorm,
        sample_count: nz(1),
        usage: ImageUsageFlags::SAMPLED,
    }
}

fn view_source_for_desc(
    desc: &ImageDesc,
    samples: vk::SampleCountFlags,
    vk_usage: vk::ImageUsageFlags,
) -> (vk::ImageCreateFlags, CustomViewSource) {
    let (img_type, view_type, extent, layers) = map_image_geometry(desc);
    let flags = derive_image_create_flags(
        desc,
        img_type,
        extent,
        layers,
        samples,
        vk_usage,
        MutableViewPolicy::None,
    );
    let src = CustomViewSource {
        handle: ImageHandle::new(NonZeroU64::MIN),
        image: vk::Image::from_raw(9),
        image_type: img_type,
        view_type,
        create_flags: flags,
        samples,
        pixel_format: desc.format,
        vk_format: vk::Format::R8G8B8A8_UNORM,
        alt_color_format: None,
        mutable_view_policy: MutableViewPolicy::None,
        aspect: vk::ImageAspectFlags::COLOR,
        sampling_swizzle: None,
        mip_levels: desc.mip_levels.get(),
        array_layers: layers,
        usage: vk_usage,
    };
    (flags, src)
}

#[test]
fn derives_cube_compatible_flag_and_plans_cube_view_for_eligible_2d_images() {
    let cube_desc = cube_base_desc();
    let (cube_flags, src) = view_source_for_desc(
        &cube_desc,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageUsageFlags::SAMPLED,
    );
    assert!(cube_flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE));
    let cube_plan = plan_custom_sampled_view(
        &src,
        None,
        Some(ImageComponentType::Float),
        Some(ImageViewKind::Cube),
    );
    let Ok(ImageViewPlan::Custom(cube_key)) = cube_plan else {
        panic!("expected custom cube view, got {cube_plan:?}");
    };
    assert_eq!(cube_key.view_type, vk::ImageViewType::CUBE);
    assert_eq!(cube_key.layer_count, 6);
}

#[test]
fn omits_cube_compatible_flag_for_ineligible_2d_images() {
    let cube_desc = cube_base_desc();
    let ineligible = [
        (
            ImageDesc {
                width: nz(128),
                ..cube_desc
            },
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::SAMPLED,
        ),
        (
            ImageDesc {
                depth_or_layers: nz(4),
                ..cube_desc
            },
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::SAMPLED,
        ),
        (
            ImageDesc {
                sample_count: nz(4),
                ..cube_desc
            },
            vk::SampleCountFlags::TYPE_4,
            vk::ImageUsageFlags::SAMPLED,
        ),
        (
            ImageDesc {
                usage: ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | ImageUsageFlags::SAMPLED,
                ..cube_desc
            },
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        ),
    ];
    for (desc, samples, vk_usage) in ineligible {
        let (flags, bad_src) = view_source_for_desc(&desc, samples, vk_usage);
        assert!(!flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE));
        assert_eq!(
            plan_custom_sampled_view(
                &bad_src,
                None,
                Some(ImageComponentType::Float),
                Some(ImageViewKind::Cube),
            ),
            Ok(ImageViewPlan::Incompatible(
                ImageViewIncompatibility::ViewTypeMismatch,
            ))
        );
    }
}

#[test]
fn caches_optimal_format_features_with_one_query_per_distinct_format() {
    let mut cache = HashMap::new();
    let mut query_counts: HashMap<vk::Format, u32> = HashMap::new();

    let features_for = |fmt: vk::Format| match fmt {
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
            vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT
        }
        vk::Format::R32_SFLOAT | vk::Format::R32_UINT | vk::Format::R32_SINT => {
            vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE
        }
        _ => vk::FormatFeatureFlags::empty(),
    };

    for _ in 0..8 {
        let rgba = cached_optimal_features(&mut cache, vk::Format::R8G8B8A8_UNORM, |fmt| {
            *query_counts.entry(fmt).or_insert(0) += 1;
            features_for(fmt)
        });
        assert_eq!(rgba, features_for(vk::Format::R8G8B8A8_UNORM));

        let empty = cached_optimal_features(&mut cache, vk::Format::B4G4R4A4_UNORM_PACK16, |fmt| {
            *query_counts.entry(fmt).or_insert(0) += 1;
            features_for(fmt)
        });
        assert_eq!(empty, vk::FormatFeatureFlags::empty());

        let selected = select_image_format_and_features(PixelFormat::R32Float, false, |fmt| {
            cached_optimal_features(&mut cache, fmt, |f| {
                *query_counts.entry(f).or_insert(0) += 1;
                features_for(f)
            })
        });
        assert_eq!(
            selected.ok(),
            Some((vk::Format::R32_SFLOAT, features_for(vk::Format::R32_SFLOAT)))
        );

        let (_, policy) = select_mutable_view_policy(
            PixelFormat::R32Float,
            vk::Format::R32_SFLOAT,
            vk::ImageUsageFlags::SAMPLED,
            false,
            |fmt| {
                cached_optimal_features(&mut cache, fmt, |f| {
                    *query_counts.entry(f).or_insert(0) += 1;
                    features_for(f)
                })
            },
        );
        assert_eq!(
            policy,
            MutableViewPolicy::BitCompatibleFamily([
                vk::Format::R32_SFLOAT,
                vk::Format::R32_UINT,
                vk::Format::R32_SINT,
            ])
        );
    }

    assert_eq!(query_counts.get(&vk::Format::R8G8B8A8_UNORM), Some(&1));
    assert_eq!(
        query_counts.get(&vk::Format::B4G4R4A4_UNORM_PACK16),
        Some(&1)
    );
    assert_eq!(query_counts.get(&vk::Format::R32_SFLOAT), Some(&1));
    assert_eq!(query_counts.get(&vk::Format::R32_UINT), Some(&1));
    assert_eq!(query_counts.get(&vk::Format::R32_SINT), Some(&1));
    assert_eq!(query_counts.len(), 5);
}
