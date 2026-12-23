// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{GfxError, ImageHandle, PixelFormat};

use super::{
    DroppedStorageView, ImageDiagnostics, StorageViewLocation, storage_view_incompatibility,
};
use crate::image_views_custom::{ImageViewIncompatibility, ImageViewPlan};

#[test]
fn dropped_storage_view_is_reported_once_per_location_format_pair_and_reason() {
    let mut diagnostics = ImageDiagnostics::default();
    let dropped = DroppedStorageView {
        location: StorageViewLocation::FixedBinding {
            set: 3,
            binding: 10,
        },
        resource_format: PixelFormat::D16UnormS8Uint,
        view_format: PixelFormat::R16Unorm,
        reason: ImageViewIncompatibility::MissingUsage,
    };
    assert!(diagnostics.is_first_dropped_storage_view(dropped));
    assert!(!diagnostics.is_first_dropped_storage_view(dropped));
    for other in [
        DroppedStorageView {
            location: StorageViewLocation::FixedBinding { set: 3, binding: 5 },
            ..dropped
        },
        DroppedStorageView {
            location: StorageViewLocation::ResourceHeap,
            ..dropped
        },
        DroppedStorageView {
            resource_format: PixelFormat::D32Float,
            ..dropped
        },
        DroppedStorageView {
            view_format: PixelFormat::R16Uint,
            ..dropped
        },
        DroppedStorageView {
            reason: ImageViewIncompatibility::ViewTypeMismatch,
            ..dropped
        },
    ] {
        assert!(diagnostics.is_first_dropped_storage_view(other));
    }
}

#[test]
fn failed_view_plans_report_missing_storage_usage_before_format_and_subresource_causes() {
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
            storage_view_incompatibility(depth_only, &format_error),
            storage_view_incompatibility(storage, &format_error),
            storage_view_incompatibility(storage, &subresource_error),
            storage_view_incompatibility(storage, &swizzle_error),
            storage_view_incompatibility(storage, &Ok(ImageViewPlan::Default)),
        ],
        [
            Some(ImageViewIncompatibility::MissingUsage),
            Some(ImageViewIncompatibility::ViewFormatMismatch),
            Some(ImageViewIncompatibility::SubresourceOutOfBounds),
            Some(ImageViewIncompatibility::SwizzledStorageView),
            None,
        ]
    );
}
