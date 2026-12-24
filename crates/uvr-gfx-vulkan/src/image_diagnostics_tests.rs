// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{
    ComponentSwizzle, GfxError, ImageComponentType, ImageHandle, ImageViewSpec, PixelFormat,
};

use super::{
    DroppedImageView, ImageDiagnostics, ImageViewAccess, ImageViewLocation,
    NarrowIntStorageAsFloat, image_view_incompatibility,
};
use crate::image_views_custom::{ImageViewIncompatibility, ImageViewPlan};

#[test]
fn dropped_image_view_is_reported_once_per_access_location_format_pair_and_reason() {
    let mut diagnostics = ImageDiagnostics::default();
    let dropped = DroppedImageView {
        access: ImageViewAccess::Storage,
        location: ImageViewLocation::FixedBinding {
            set: 3,
            binding: 10,
        },
        resource_format: PixelFormat::D16UnormS8Uint,
        view_format: PixelFormat::R16Unorm,
        reason: ImageViewIncompatibility::MissingUsage,
    };
    assert!(diagnostics.is_first_dropped_view(dropped));
    assert!(!diagnostics.is_first_dropped_view(dropped));
    for other in [
        DroppedImageView {
            access: ImageViewAccess::Sampled,
            ..dropped
        },
        DroppedImageView {
            location: ImageViewLocation::FixedBinding { set: 3, binding: 5 },
            ..dropped
        },
        DroppedImageView {
            location: ImageViewLocation::ResourceHeap,
            ..dropped
        },
        DroppedImageView {
            resource_format: PixelFormat::D32Float,
            ..dropped
        },
        DroppedImageView {
            view_format: PixelFormat::R16Uint,
            ..dropped
        },
        DroppedImageView {
            reason: ImageViewIncompatibility::ViewTypeMismatch,
            ..dropped
        },
    ] {
        assert!(diagnostics.is_first_dropped_view(other));
    }
}

#[test]
fn failed_view_plans_report_missing_usage_before_format_and_subresource_causes() {
    let handle = ImageHandle::new(NonZeroU64::MIN);
    let storage = vk::ImageUsageFlags::STORAGE;
    let depth_only = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    let format_error = Err(GfxError::UnsupportedImageFormat {
        format: PixelFormat::R16Unorm,
    });
    let subresource_error = Err(GfxError::InvalidImageSubresource {
        handle,
        base_mip: 4,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    });
    let swizzle_error = Err(GfxError::InvalidImageUsage { handle });
    assert_eq!(
        [
            image_view_incompatibility(ImageViewAccess::Storage, depth_only, &format_error),
            image_view_incompatibility(ImageViewAccess::Storage, storage, &format_error),
            image_view_incompatibility(ImageViewAccess::Storage, storage, &subresource_error),
            image_view_incompatibility(ImageViewAccess::Storage, storage, &swizzle_error),
            image_view_incompatibility(
                ImageViewAccess::Storage,
                storage,
                &Ok(ImageViewPlan::Default)
            ),
            image_view_incompatibility(ImageViewAccess::Sampled, storage, &format_error),
            image_view_incompatibility(
                ImageViewAccess::Sampled,
                vk::ImageUsageFlags::SAMPLED,
                &format_error
            ),
        ],
        [
            Some(ImageViewIncompatibility::MissingUsage),
            Some(ImageViewIncompatibility::ViewFormatMismatch),
            Some(ImageViewIncompatibility::SubresourceOutOfBounds),
            Some(ImageViewIncompatibility::SwizzledStorageView),
            None,
            Some(ImageViewIncompatibility::MissingUsage),
            Some(ImageViewIncompatibility::ViewFormatMismatch),
        ]
    );
}

#[test]
fn narrow_integer_storage_view_as_float_is_reported_once_per_key() {
    let mut diagnostics = ImageDiagnostics::default();
    let fixed = ImageViewLocation::FixedBinding { set: 3, binding: 2 };
    let r8_unorm_view = Some(ImageViewSpec {
        format: PixelFormat::R8Unorm,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip: 0,
        mip_count: 0,
        base_layer: 0,
        layer_count: 0,
        view_kind: None,
    });
    let expected = NarrowIntStorageAsFloat {
        location: fixed,
        resource_format: PixelFormat::R8Uint,
        view_format: PixelFormat::R8Uint,
        vk_format: vk::Format::R8_UNORM,
    };

    assert_eq!(
        diagnostics.record_narrow_int_storage_as_float(
            fixed,
            PixelFormat::R8Uint,
            None,
            Some(ImageComponentType::Float),
            vk::Format::R8_UNORM,
        ),
        Some(expected)
    );
    assert_eq!(
        diagnostics.record_narrow_int_storage_as_float(
            fixed,
            PixelFormat::R8Uint,
            None,
            Some(ImageComponentType::Float),
            vk::Format::R8_UNORM,
        ),
        None
    );

    for (loc, res_fmt, view, comp, vk_fmt, want) in [
        (
            ImageViewLocation::ResourceHeap,
            PixelFormat::R8Uint,
            r8_unorm_view,
            None,
            vk::Format::R8_UNORM,
            NarrowIntStorageAsFloat {
                location: ImageViewLocation::ResourceHeap,
                resource_format: PixelFormat::R8Uint,
                view_format: PixelFormat::R8Unorm,
                vk_format: vk::Format::R8_UNORM,
            },
        ),
        (
            fixed,
            PixelFormat::R16Sint,
            None,
            Some(ImageComponentType::Float),
            vk::Format::R16_SFLOAT,
            NarrowIntStorageAsFloat {
                location: fixed,
                resource_format: PixelFormat::R16Sint,
                view_format: PixelFormat::R16Sint,
                vk_format: vk::Format::R16_SFLOAT,
            },
        ),
        (
            fixed,
            PixelFormat::R8Uint,
            None,
            Some(ImageComponentType::Float),
            vk::Format::R8_SNORM,
            NarrowIntStorageAsFloat {
                location: fixed,
                resource_format: PixelFormat::R8Uint,
                view_format: PixelFormat::R8Uint,
                vk_format: vk::Format::R8_SNORM,
            },
        ),
    ] {
        assert_eq!(
            diagnostics.record_narrow_int_storage_as_float(loc, res_fmt, view, comp, vk_fmt),
            Some(want)
        );
        assert_eq!(
            diagnostics.record_narrow_int_storage_as_float(loc, res_fmt, view, comp, vk_fmt),
            None
        );
    }
}

#[test]
fn narrow_integer_storage_view_as_float_ignores_32bit_and_matching_int() {
    let mut diagnostics = ImageDiagnostics::default();
    let fixed = ImageViewLocation::FixedBinding { set: 3, binding: 2 };
    for (res_fmt, comp, vk_fmt) in [
        (
            PixelFormat::R32Uint,
            Some(ImageComponentType::Float),
            vk::Format::R32_SFLOAT,
        ),
        (
            PixelFormat::Rgba32Sint,
            Some(ImageComponentType::Float),
            vk::Format::R32G32B32A32_SFLOAT,
        ),
        (
            PixelFormat::R8Uint,
            Some(ImageComponentType::Uint),
            vk::Format::R8_UINT,
        ),
        (
            PixelFormat::R16Sint,
            Some(ImageComponentType::Sint),
            vk::Format::R16_SINT,
        ),
        (
            PixelFormat::R8Unorm,
            Some(ImageComponentType::Float),
            vk::Format::R8_UNORM,
        ),
    ] {
        assert_eq!(
            diagnostics.record_narrow_int_storage_as_float(fixed, res_fmt, None, comp, vk_fmt),
            None
        );
    }
}
