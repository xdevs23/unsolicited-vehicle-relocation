// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxError, ImageUsageFlags, PixelFormat};

use crate::image_format::{
    filter_image_usage, format_aspect_mask, format_sampling_swizzle, select_32bit_mutable_family,
    select_image_format_and_features, vk_format_copy_block_layout,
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
fn selects_32bit_mutable_family_for_sampled_and_storage_usages() {
    let r32_family = [
        vk::Format::R32_SFLOAT,
        vk::Format::R32_UINT,
        vk::Format::R32_SINT,
    ];
    assert_eq!(
        select_32bit_mutable_family(vk::Format::R32_SFLOAT, vk::ImageUsageFlags::SAMPLED, |_| {
            vk::FormatFeatureFlags::SAMPLED_IMAGE
        },),
        Some(r32_family)
    );
    assert_eq!(
        select_32bit_mutable_family(vk::Format::R32_SFLOAT, vk::ImageUsageFlags::STORAGE, |_| {
            vk::FormatFeatureFlags::STORAGE_IMAGE
        },),
        Some(r32_family)
    );
    assert_eq!(
        select_32bit_mutable_family(
            vk::Format::R32_SFLOAT,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
            |_| vk::FormatFeatureFlags::SAMPLED_IMAGE,
        ),
        None
    );
    assert_eq!(
        select_32bit_mutable_family(
            vk::Format::R32_SFLOAT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST,
            |_| vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE,
        ),
        None
    );
    assert_eq!(
        select_32bit_mutable_family(
            vk::Format::R16G16B16A16_UINT,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
            |_| vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE,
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
