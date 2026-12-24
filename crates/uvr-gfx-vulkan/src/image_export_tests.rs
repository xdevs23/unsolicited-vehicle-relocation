// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{ImageHandle, ImageSubresourceRange};

use super::{ImageExportEndpoint, ImageExportIncompatibility, ImageExportPlan, plan_image_export};
use crate::image_format::MutableViewPolicy;

const WHOLE_IMAGE: ImageSubresourceRange = ImageSubresourceRange {
    base_mip: 0,
    mip_count: 0,
    base_layer: 0,
    layer_count: 0,
};

fn endpoint(id: u64, vk_format: vk::Format, usage: vk::ImageUsageFlags) -> ImageExportEndpoint {
    let Some(id) = NonZeroU64::new(id) else {
        panic!("image id must be non-zero");
    };
    ImageExportEndpoint {
        handle: ImageHandle::new(id),
        image_type: vk::ImageType::TYPE_2D,
        samples: vk::SampleCountFlags::TYPE_1,
        vk_format,
        mutable_view_policy: MutableViewPolicy::None,
        usage: usage | vk::ImageUsageFlags::SAMPLED,
        extent: vk::Extent3D {
            width: 64,
            height: 32,
            depth: 1,
        },
        mip_levels: 3,
        array_layers: 2,
    }
}

fn color(id: u64, format: vk::Format) -> ImageExportEndpoint {
    endpoint(id, format, vk::ImageUsageFlags::COLOR_ATTACHMENT)
}

fn depth(id: u64, format: vk::Format) -> ImageExportEndpoint {
    endpoint(id, format, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
}

fn plan(
    src: &ImageExportEndpoint,
    dst: &ImageExportEndpoint,
) -> Result<ImageExportPlan, ImageExportIncompatibility> {
    plan_image_export(src, dst, WHOLE_IMAGE, |_| {
        vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::COLOR_ATTACHMENT
    })
}

#[test]
fn whole_image_export_covers_every_mip_and_layer_in_both_directions() {
    let unorm = color(1, vk::Format::R16_UNORM);
    let stencil_depth = depth(2, vk::Format::D32_SFLOAT_S8_UINT);
    let every_subresource = ImageSubresourceRange {
        base_mip: 0,
        mip_count: 3,
        base_layer: 0,
        layer_count: 2,
    };
    assert_eq!(
        plan(&unorm, &stencil_depth),
        Ok(ImageExportPlan {
            src_format: vk::Format::R16_UNORM,
            dst_format: vk::Format::D32_SFLOAT_S8_UINT,
            subresource: every_subresource,
        })
    );
    assert_eq!(
        plan(&stencil_depth, &unorm),
        Ok(ImageExportPlan {
            src_format: vk::Format::D32_SFLOAT_S8_UINT,
            dst_format: vk::Format::R16_UNORM,
            subresource: every_subresource,
        })
    );
}

#[test]
fn integer_images_export_through_their_normalized_view_only_when_the_device_allows_it() {
    let target = depth(2, vk::Format::D16_UNORM);
    let fixed = color(1, vk::Format::R16_UINT);
    assert_eq!(
        plan(&fixed, &target),
        Err(ImageExportIncompatibility::UnsupportedFormat)
    );
    let mutable = ImageExportEndpoint {
        mutable_view_policy: MutableViewPolicy::SrgbSibling(vk::Format::R16_UNORM),
        ..fixed
    };
    assert_eq!(
        plan(&mutable, &target).map(|plan| plan.src_format),
        Ok(vk::Format::R16_UNORM)
    );
    assert_eq!(
        plan_image_export(&target, &mutable, WHOLE_IMAGE, |_| {
            vk::FormatFeatureFlags::SAMPLED_IMAGE
        }),
        Err(ImageExportIncompatibility::UnsupportedFormat)
    );
}

#[test]
fn incompatible_endpoints_are_rejected_with_the_violated_requirement() {
    let src = color(1, vk::Format::R16_UNORM);
    let dst = depth(2, vk::Format::D16_UNORM_S8_UINT);
    let cases = [
        (src, src, ImageExportIncompatibility::SameImage),
        (
            ImageExportEndpoint {
                image_type: vk::ImageType::TYPE_3D,
                ..src
            },
            dst,
            ImageExportIncompatibility::UnsupportedImageType,
        ),
        (
            src,
            ImageExportEndpoint {
                samples: vk::SampleCountFlags::TYPE_4,
                ..dst
            },
            ImageExportIncompatibility::Multisampled,
        ),
        (
            src,
            ImageExportEndpoint {
                extent: vk::Extent3D {
                    width: 32,
                    ..dst.extent
                },
                ..dst
            },
            ImageExportIncompatibility::ExtentMismatch,
        ),
        (
            src,
            ImageExportEndpoint {
                mip_levels: 1,
                ..dst
            },
            ImageExportIncompatibility::SubresourceMismatch,
        ),
        (
            color(1, vk::Format::R8G8B8A8_UNORM),
            dst,
            ImageExportIncompatibility::UnsupportedFormat,
        ),
        (
            ImageExportEndpoint {
                usage: vk::ImageUsageFlags::STORAGE,
                ..src
            },
            dst,
            ImageExportIncompatibility::SourceNotSampleable,
        ),
        (
            dst,
            ImageExportEndpoint {
                usage: vk::ImageUsageFlags::STORAGE,
                ..src
            },
            ImageExportIncompatibility::TargetNotRenderable,
        ),
    ];
    for (src, dst, reason) in cases {
        assert_eq!(plan(&src, &dst), Err(reason));
    }
}

#[test]
fn stencil_transfer_export_plans_both_directions_and_checks_transfer_usage() {
    let stencil_depth = endpoint(
        1,
        vk::Format::D16_UNORM_S8_UINT,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST,
    );
    let r8 = endpoint(
        2,
        vk::Format::R8_UINT,
        vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST,
    );
    let every_subresource = ImageSubresourceRange {
        base_mip: 0,
        mip_count: 3,
        base_layer: 0,
        layer_count: 2,
    };
    assert_eq!(
        plan(&stencil_depth, &r8),
        Ok(ImageExportPlan {
            src_format: vk::Format::D16_UNORM_S8_UINT,
            dst_format: vk::Format::R8_UINT,
            subresource: every_subresource,
        })
    );
    assert_eq!(
        plan(&r8, &stencil_depth),
        Ok(ImageExportPlan {
            src_format: vk::Format::R8_UINT,
            dst_format: vk::Format::D16_UNORM_S8_UINT,
            subresource: every_subresource,
        })
    );
    let no_src = ImageExportEndpoint {
        usage: vk::ImageUsageFlags::TRANSFER_DST,
        ..r8
    };
    assert_eq!(
        plan(&no_src, &stencil_depth),
        Err(ImageExportIncompatibility::SourceNotSampleable)
    );
    let no_dst = ImageExportEndpoint {
        usage: vk::ImageUsageFlags::TRANSFER_SRC,
        ..r8
    };
    assert_eq!(
        plan(&stencil_depth, &no_dst),
        Err(ImageExportIncompatibility::TargetNotRenderable)
    );
}
