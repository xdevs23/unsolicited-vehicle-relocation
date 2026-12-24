// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    ComponentSwizzle, GfxError, ImageComponentType, ImageHandle, ImageSubresourceRange,
    ImageViewKind, ImageViewSpec, PixelFormat,
};

use super::{family_policy, sample_source};
use crate::image_format::MutableViewPolicy;
use crate::image_views_custom::{
    CustomViewSource, ImageViewIncompatibility, ImageViewPlan, ResolvedImageViewKey,
    plan_custom_attachment_view, plan_custom_sampled_view, plan_custom_storage_view,
};

fn default_view_spec() -> ImageViewSpec {
    ImageViewSpec {
        format: PixelFormat::Unknown,
        swizzle: [ComponentSwizzle::Identity; 4],
        base_mip: 0,
        mip_count: 0,
        base_layer: 0,
        layer_count: 0,
        view_kind: None,
    }
}

fn depth_source(
    pixel_format: PixelFormat,
    vk_format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> CustomViewSource {
    CustomViewSource {
        handle: ImageHandle::new(NonZeroU64::MIN),
        image: vk::Image::from_raw(2),
        image_type: vk::ImageType::TYPE_2D,
        view_type: vk::ImageViewType::TYPE_2D,
        create_flags: vk::ImageCreateFlags::empty(),
        samples: vk::SampleCountFlags::TYPE_1,
        pixel_format,
        vk_format,
        alt_color_format: None,
        mutable_view_policy: MutableViewPolicy::None,
        aspect,
        sampling_swizzle: None,
        mip_levels: 3,
        array_layers: 1,
        usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    }
}

fn sampled_view_key(
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    swizzle: [vk::ComponentSwizzle; 4],
    base_mip: u32,
    mip_count: u32,
) -> ResolvedImageViewKey {
    ResolvedImageViewKey {
        view_type: vk::ImageViewType::TYPE_2D,
        format,
        aspect,
        swizzle_r: swizzle[0],
        swizzle_g: swizzle[1],
        swizzle_b: swizzle[2],
        swizzle_a: swizzle[3],
        base_mip,
        mip_count,
        base_layer: 0,
        layer_count: 1,
        usage_override: vk::ImageUsageFlags::SAMPLED,
    }
}

#[test]
fn depth_sampled_views_resolve_compatible_srv_formats() {
    let id = [vk::ComponentSwizzle::IDENTITY; 4];
    let d16 = depth_source(
        PixelFormat::D16Unorm,
        vk::Format::D16_UNORM,
        vk::ImageAspectFlags::DEPTH,
    );
    assert_eq!(
        plan_custom_sampled_view(
            &d16,
            Some(ImageViewSpec {
                format: PixelFormat::R16Unorm,
                ..default_view_spec()
            }),
            Some(ImageComponentType::Float),
            None,
        ),
        Ok(ImageViewPlan::Default)
    );
    assert_eq!(
        plan_custom_sampled_view(
            &d16,
            Some(ImageViewSpec {
                format: PixelFormat::R16Unorm,
                base_mip: 1,
                mip_count: 1,
                ..default_view_spec()
            }),
            Some(ImageComponentType::Float),
            None,
        ),
        Ok(ImageViewPlan::Custom(sampled_view_key(
            vk::Format::D16_UNORM,
            vk::ImageAspectFlags::DEPTH,
            id,
            1,
            1,
        )))
    );

    let d32 = depth_source(
        PixelFormat::D32Float,
        vk::Format::D32_SFLOAT,
        vk::ImageAspectFlags::DEPTH,
    );
    assert_eq!(
        plan_custom_sampled_view(
            &d32,
            Some(ImageViewSpec {
                format: PixelFormat::R32Float,
                base_mip: 2,
                mip_count: 1,
                ..default_view_spec()
            }),
            Some(ImageComponentType::Float),
            None,
        ),
        Ok(ImageViewPlan::Custom(sampled_view_key(
            vk::Format::D32_SFLOAT,
            vk::ImageAspectFlags::DEPTH,
            id,
            2,
            1,
        )))
    );
}

fn assert_stencil_g_srv_views(src: &CustomViewSource, s_fmt: PixelFormat) {
    let stencil_g_default = [
        vk::ComponentSwizzle::ZERO,
        vk::ComponentSwizzle::R,
        vk::ComponentSwizzle::ZERO,
        vk::ComponentSwizzle::ONE,
    ];
    let cases = [
        ([ComponentSwizzle::Identity; 4], stencil_g_default),
        (
            [
                ComponentSwizzle::G,
                ComponentSwizzle::Zero,
                ComponentSwizzle::Zero,
                ComponentSwizzle::One,
            ],
            [
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::ZERO,
                vk::ComponentSwizzle::ONE,
            ],
        ),
        ([ComponentSwizzle::G; 4], [vk::ComponentSwizzle::R; 4]),
    ];
    for (swizzle, expected_swizzle) in cases {
        assert_eq!(
            plan_custom_sampled_view(
                src,
                Some(ImageViewSpec {
                    format: s_fmt,
                    swizzle,
                    ..default_view_spec()
                }),
                Some(ImageComponentType::Uint),
                None,
            ),
            Ok(ImageViewPlan::Custom(sampled_view_key(
                src.vk_format,
                vk::ImageAspectFlags::STENCIL,
                expected_swizzle,
                0,
                3,
            )))
        );
    }
}

fn assert_depth_stencil_srv_views(
    src: &CustomViewSource,
    depth_fmt: PixelFormat,
    dxgi_depth_fmt: Option<PixelFormat>,
    dxgi_stencil_fmt: Option<PixelFormat>,
) {
    let id = [vk::ComponentSwizzle::IDENTITY; 4];
    for d_fmt in [Some(depth_fmt), dxgi_depth_fmt].into_iter().flatten() {
        assert_eq!(
            plan_custom_sampled_view(
                src,
                Some(ImageViewSpec {
                    format: d_fmt,
                    ..default_view_spec()
                }),
                Some(ImageComponentType::Float),
                None,
            ),
            Ok(ImageViewPlan::Default)
        );
        assert_eq!(
            plan_custom_sampled_view(
                src,
                Some(ImageViewSpec {
                    format: d_fmt,
                    base_mip: 1,
                    mip_count: 1,
                    ..default_view_spec()
                }),
                Some(ImageComponentType::Float),
                None,
            ),
            Ok(ImageViewPlan::Custom(sampled_view_key(
                src.vk_format,
                vk::ImageAspectFlags::DEPTH,
                id,
                1,
                1,
            )))
        );
    }
    assert_eq!(
        plan_custom_sampled_view(
            src,
            Some(ImageViewSpec {
                format: PixelFormat::R8Uint,
                ..default_view_spec()
            }),
            Some(ImageComponentType::Uint),
            None,
        ),
        Ok(ImageViewPlan::Custom(sampled_view_key(
            src.vk_format,
            vk::ImageAspectFlags::STENCIL,
            id,
            0,
            3,
        )))
    );
    if let Some(s_fmt) = dxgi_stencil_fmt {
        assert_stencil_g_srv_views(src, s_fmt);
    }
}

#[test]
fn stencil_and_depth_srv_views_map_fallback_and_native_d24_aspects_and_g_swizzle() {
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
    let d24_s8_native = depth_source(
        PixelFormat::D24UnormS8Uint,
        vk::Format::D24_UNORM_S8_UINT,
        ds_aspect,
    );
    let d16_s8 = depth_source(
        PixelFormat::D16UnormS8Uint,
        vk::Format::D16_UNORM_S8_UINT,
        ds_aspect,
    );
    for (src, depth_fmt, dxgi_depth_fmt, dxgi_stencil_fmt) in [
        (
            &d32_s8,
            PixelFormat::R32Float,
            Some(PixelFormat::R32FloatX8X24Typeless),
            Some(PixelFormat::X32TypelessG8X24Uint),
        ),
        (
            &d24_s8_fallback,
            PixelFormat::R32Float,
            Some(PixelFormat::R24UnormX8Typeless),
            Some(PixelFormat::X24TypelessG8Uint),
        ),
        (
            &d24_s8_native,
            PixelFormat::R32Float,
            Some(PixelFormat::R24UnormX8Typeless),
            Some(PixelFormat::X24TypelessG8Uint),
        ),
        (
            &d16_s8,
            PixelFormat::R16Unorm,
            Some(PixelFormat::R16UnormX8Typeless),
            Some(PixelFormat::X16TypelessG8Uint),
        ),
    ] {
        assert_depth_stencil_srv_views(src, depth_fmt, dxgi_depth_fmt, dxgi_stencil_fmt);
    }
}

#[test]
fn incompatible_depth_and_stencil_srv_views_are_rejected() {
    let ds_aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    let d32_s8 = depth_source(
        PixelFormat::D32FloatS8X24Uint,
        vk::Format::D32_SFLOAT_S8_UINT,
        ds_aspect,
    );
    let d24_s8_native = depth_source(
        PixelFormat::D24UnormS8Uint,
        vk::Format::D24_UNORM_S8_UINT,
        ds_aspect,
    );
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
    let d24_no_stencil = depth_source(
        PixelFormat::D24UnormS8Uint,
        vk::Format::D24_UNORM_S8_UINT,
        vk::ImageAspectFlags::DEPTH,
    );
    for (src, bad_fmt) in [
        (&d16, PixelFormat::Rgba8Unorm),
        (&d32, PixelFormat::R8Uint),
        (&d32, PixelFormat::X32TypelessG8X24Uint),
        (&d16, PixelFormat::R32Float),
        (&d16, PixelFormat::X16TypelessG8Uint),
        (&d32_s8, PixelFormat::X16TypelessG8Uint),
        (&d24_s8_native, PixelFormat::R32FloatX8X24Typeless),
        (&d24_s8_native, PixelFormat::X32TypelessG8X24Uint),
        (&d32_s8, PixelFormat::R24UnormX8Typeless),
        (&d32_s8, PixelFormat::X24TypelessG8Uint),
        (&d24_no_stencil, PixelFormat::X24TypelessG8Uint),
    ] {
        assert_eq!(
            plan_custom_sampled_view(
                src,
                Some(ImageViewSpec {
                    format: bad_fmt,
                    ..default_view_spec()
                }),
                None,
                None,
            ),
            Err(GfxError::UnsupportedImageFormat { format: bad_fmt })
        );
    }
    assert_eq!(
        plan_custom_storage_view(
            &d16,
            Some(ImageViewSpec {
                format: PixelFormat::R16Unorm,
                ..default_view_spec()
            }),
            Some(ImageComponentType::Float),
            None,
        ),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::R16Unorm,
        })
    );
    assert_eq!(
        plan_custom_attachment_view(
            &d24_s8_native,
            PixelFormat::X24TypelessG8Uint,
            false,
            ImageSubresourceRange {
                base_mip: 0,
                mip_count: 1,
                base_layer: 0,
                layer_count: 1,
            },
        ),
        Err(GfxError::UnsupportedImageFormat {
            format: PixelFormat::X24TypelessG8Uint,
        })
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
