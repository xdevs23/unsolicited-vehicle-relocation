// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    GfxError, GfxOperation, ImageDesc, ImageDimension, ImageUsageFlags, PixelFormat,
};

use crate::error::VulkanError;
use crate::image_format::MutableViewPolicy;
use crate::pixel_format::map_pixel_format;

#[derive(Clone, Copy)]
pub(crate) struct ImageSpec {
    pub image_type: vk::ImageType,
    pub view_type: vk::ImageViewType,
    pub create_flags: vk::ImageCreateFlags,
    pub format: vk::Format,
    pub alt_color_format: Option<vk::Format>,
    pub mutable_view_policy: MutableViewPolicy,
    pub aspect: vk::ImageAspectFlags,
    pub sampling_swizzle: Option<vk::ComponentMapping>,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
}

#[derive(Clone, Copy)]
pub(crate) struct CreatedImageViews {
    pub view: vk::ImageView,
    pub sampled_view: Option<vk::ImageView>,
    pub attachment_view: Option<vk::ImageView>,
    pub alt_color_view: Option<(vk::Format, vk::ImageView)>,
}

pub(crate) struct ImageHandles {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub sampled_view: Option<vk::ImageView>,
    pub attachment_view: Option<vk::ImageView>,
    pub alt_color_view: Option<vk::ImageView>,
    pub custom_views: Vec<vk::ImageView>,
}

#[derive(Clone, Copy)]
pub(crate) struct ViewCreateParams {
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub components: vk::ComponentMapping,
    pub base_mip: u32,
    pub level_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    pub usage_override: Option<vk::ImageUsageFlags>,
}

#[must_use]
pub(crate) fn derive_image_create_flags(
    desc: &ImageDesc,
    image_type: vk::ImageType,
    extent: vk::Extent3D,
    array_layers: u32,
    samples: vk::SampleCountFlags,
    vk_usage: vk::ImageUsageFlags,
    mutable_view_policy: MutableViewPolicy,
) -> vk::ImageCreateFlags {
    let mut flags = if matches!(mutable_view_policy, MutableViewPolicy::None) {
        vk::ImageCreateFlags::empty()
    } else {
        vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
    };
    if desc.dimension == ImageDimension::Tex2D
        && image_type == vk::ImageType::TYPE_2D
        && array_layers >= 6
        && extent.width == extent.height
        && samples == vk::SampleCountFlags::TYPE_1
        && !desc
            .usage
            .contains(ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        && !vk_usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    {
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    flags
}

pub(crate) fn mip_extent_2d(extent: vk::Extent3D, mip: u32) -> vk::Extent2D {
    let shift = mip.min(31);
    vk::Extent2D {
        width: (extent.width >> shift).max(1),
        height: (extent.height >> shift).max(1),
    }
}

pub(crate) fn select_color_attachment_view(
    primary_pixel_format: PixelFormat,
    primary_vk_format: vk::Format,
    primary_attachment: vk::ImageView,
    alt: Option<(vk::Format, vk::ImageView)>,
    requested_format: PixelFormat,
) -> Result<(vk::ImageView, bool), GfxError> {
    if requested_format == PixelFormat::Unknown || requested_format == primary_pixel_format {
        return Ok((primary_attachment, false));
    }
    let req_vk = map_pixel_format(requested_format);
    if req_vk == primary_vk_format {
        return Ok((primary_attachment, false));
    }
    if let Some((alt_fmt, alt_view)) = alt
        && req_vk == alt_fmt
    {
        return Ok((alt_view, true));
    }
    Err(GfxError::UnsupportedImageFormat {
        format: requested_format,
    })
}

pub(crate) fn needs_single_mip_attachment_view(spec: &ImageSpec) -> bool {
    spec.mip_levels > 1
        && spec.usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )
}

fn sampled_view_plan(spec: &ImageSpec) -> Option<(vk::ImageAspectFlags, vk::ComponentMapping)> {
    if spec.aspect == (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        Some((
            vk::ImageAspectFlags::DEPTH,
            spec.sampling_swizzle.unwrap_or_default(),
        ))
    } else if spec.usage.contains(vk::ImageUsageFlags::SAMPLED) {
        spec.sampling_swizzle.map(|swizzle| (spec.aspect, swizzle))
    } else {
        None
    }
}

pub(crate) fn create_vk_image_view(
    device: &ash::Device,
    image: vk::Image,
    view_type: vk::ImageViewType,
    params: ViewCreateParams,
) -> Result<vk::ImageView, VulkanError> {
    let subresource_range = vk::ImageSubresourceRange::default()
        .aspect_mask(params.aspect)
        .base_mip_level(params.base_mip)
        .level_count(params.level_count)
        .base_array_layer(params.base_layer)
        .layer_count(params.layer_count);
    let mut usage_info = params
        .usage_override
        .map(|u| vk::ImageViewUsageCreateInfo::default().usage(u));
    let mut view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(view_type)
        .format(params.format)
        .components(params.components)
        .subresource_range(subresource_range);
    if let Some(info) = usage_info.as_mut() {
        view_info = view_info.push_next(info);
    }
    // SAFETY: `image` is bound to device memory on `device` and `view_info` (and optional `usage_info`) matches its validated format and subresource bounds.
    unsafe { device.create_image_view(&view_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateImageView, err))
}

fn create_image_view(
    device: &ash::Device,
    image: vk::Image,
    spec: &ImageSpec,
    params: ViewCreateParams,
) -> Result<vk::ImageView, VulkanError> {
    create_vk_image_view(device, image, spec.view_type, params)
}

fn destroy_optional_views(device: &ash::Device, views: &[Option<vk::ImageView>]) {
    for view in views.iter().flatten().copied() {
        // SAFETY: Caller verified no active GPU submission references `view`.
        unsafe { device.destroy_image_view(view, None) };
    }
}

pub(crate) fn create_image_views(
    device: &ash::Device,
    image: vk::Image,
    spec: &ImageSpec,
) -> Result<CreatedImageViews, VulkanError> {
    let view = create_image_view(
        device,
        image,
        spec,
        ViewCreateParams {
            format: spec.format,
            aspect: spec.aspect,
            components: vk::ComponentMapping::default(),
            base_mip: 0,
            level_count: spec.mip_levels,
            base_layer: 0,
            layer_count: spec.array_layers,
            usage_override: None,
        },
    )?;
    let sampled_view = if let Some((sampled_aspect, swizzle)) = sampled_view_plan(spec) {
        let usage_override = spec
            .usage
            .contains(vk::ImageUsageFlags::SAMPLED)
            .then_some(vk::ImageUsageFlags::SAMPLED);
        match create_image_view(
            device,
            image,
            spec,
            ViewCreateParams {
                format: spec.format,
                aspect: sampled_aspect,
                components: swizzle,
                base_mip: 0,
                level_count: spec.mip_levels,
                base_layer: 0,
                layer_count: spec.array_layers,
                usage_override,
            },
        ) {
            Ok(sv) => Some(sv),
            Err(err) => {
                destroy_optional_views(device, &[Some(view)]);
                return Err(err);
            }
        }
    } else {
        None
    };
    let attachment_view = if needs_single_mip_attachment_view(spec) {
        match create_image_view(
            device,
            image,
            spec,
            ViewCreateParams {
                format: spec.format,
                aspect: spec.aspect,
                components: vk::ComponentMapping::default(),
                base_mip: 0,
                level_count: 1,
                base_layer: 0,
                layer_count: spec.array_layers,
                usage_override: None,
            },
        ) {
            Ok(av) => Some(av),
            Err(err) => {
                destroy_optional_views(device, &[sampled_view, Some(view)]);
                return Err(err);
            }
        }
    } else {
        None
    };
    let alt_color_view = if let Some(alt_fmt) = spec.alt_color_format {
        match create_image_view(
            device,
            image,
            spec,
            ViewCreateParams {
                format: alt_fmt,
                aspect: spec.aspect,
                components: vk::ComponentMapping::default(),
                base_mip: 0,
                level_count: 1,
                base_layer: 0,
                layer_count: spec.array_layers,
                usage_override: Some(vk::ImageUsageFlags::COLOR_ATTACHMENT),
            },
        ) {
            Ok(av) => Some((alt_fmt, av)),
            Err(err) => {
                destroy_optional_views(device, &[attachment_view, sampled_view, Some(view)]);
                return Err(err);
            }
        }
    } else {
        None
    };
    Ok(CreatedImageViews {
        view,
        sampled_view,
        attachment_view,
        alt_color_view,
    })
}

pub(crate) fn destroy_created_image_views(device: &ash::Device, views: CreatedImageViews) {
    destroy_optional_views(
        device,
        &[
            views.alt_color_view.map(|(_, v)| v),
            views.attachment_view,
            views.sampled_view,
            Some(views.view),
        ],
    );
}

pub(crate) fn destroy_image_handles(device: &ash::Device, handles: ImageHandles) {
    for view in handles.custom_views {
        // SAFETY: Caller verified no active GPU submission references `view`.
        unsafe { device.destroy_image_view(view, None) };
    }
    destroy_optional_views(
        device,
        &[
            handles.alt_color_view,
            handles.attachment_view,
            handles.sampled_view,
            Some(handles.view),
        ],
    );
    // SAFETY: Caller verified no active GPU submission references `handles.image`.
    unsafe { device.destroy_image(handles.image, None) };
}

#[cfg(test)]
mod tests {
    use ash::vk::{self, Handle};
    use uvr_gfx_core::{GfxError, PixelFormat};

    use crate::image_format::{MutableViewPolicy, format_sampling_swizzle};
    use crate::image_views::{
        ImageSpec, needs_single_mip_attachment_view, sampled_view_plan,
        select_color_attachment_view,
    };

    fn base_spec(
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        sampling_swizzle: Option<vk::ComponentMapping>,
        usage: vk::ImageUsageFlags,
    ) -> ImageSpec {
        ImageSpec {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            create_flags: vk::ImageCreateFlags::empty(),
            format,
            alt_color_format: None,
            mutable_view_policy: MutableViewPolicy::None,
            aspect,
            sampling_swizzle,
            extent: vk::Extent3D {
                width: 64,
                height: 64,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
        }
    }

    #[test]
    fn sampled_view_plan_covers_a8_swizzle_and_depth_stencil() {
        let a8_swizzle = format_sampling_swizzle(PixelFormat::A8Unorm, vk::Format::R8_UNORM);
        let a8_sampled = base_spec(
            vk::Format::R8_UNORM,
            vk::ImageAspectFlags::COLOR,
            a8_swizzle,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
        );
        let Some((aspect, mapping)) = sampled_view_plan(&a8_sampled) else {
            panic!("expected sampled view plan for A8Unorm");
        };
        assert_eq!(aspect, vk::ImageAspectFlags::COLOR);
        assert_eq!(mapping.r, vk::ComponentSwizzle::ZERO);
        assert_eq!(mapping.g, vk::ComponentSwizzle::ZERO);
        assert_eq!(mapping.b, vk::ComponentSwizzle::ZERO);
        assert_eq!(mapping.a, vk::ComponentSwizzle::R);

        let a8_unsampled = base_spec(
            vk::Format::R8_UNORM,
            vk::ImageAspectFlags::COLOR,
            a8_swizzle,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        );
        assert!(sampled_view_plan(&a8_unsampled).is_none());

        let r8_plain = base_spec(
            vk::Format::R8_UNORM,
            vk::ImageAspectFlags::COLOR,
            None,
            vk::ImageUsageFlags::SAMPLED,
        );
        assert!(sampled_view_plan(&r8_plain).is_none());

        let ds_spec = base_spec(
            vk::Format::D24_UNORM_S8_UINT,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            None,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        );
        let Some((ds_aspect, ds_mapping)) = sampled_view_plan(&ds_spec) else {
            panic!("expected depth-only sampled view plan for depth-stencil image");
        };
        assert_eq!(ds_aspect, vk::ImageAspectFlags::DEPTH);
        assert_eq!(ds_mapping.r, vk::ComponentSwizzle::IDENTITY);
        assert_eq!(ds_mapping.a, vk::ComponentSwizzle::IDENTITY);
    }

    #[test]
    fn selects_alternate_srgb_view_and_rejects_mismatched_formats() {
        let primary = vk::ImageView::from_raw(11);
        let alt = vk::ImageView::from_raw(22);
        let srgb_alt = Some((vk::Format::R8G8B8A8_SRGB, alt));
        assert_eq!(
            select_color_attachment_view(
                PixelFormat::Rgba8Unorm,
                vk::Format::R8G8B8A8_UNORM,
                primary,
                srgb_alt,
                PixelFormat::Rgba8UnormSrgb,
            ),
            Ok((alt, true))
        );
        assert_eq!(
            select_color_attachment_view(
                PixelFormat::Rgba8Unorm,
                vk::Format::R8G8B8A8_UNORM,
                primary,
                srgb_alt,
                PixelFormat::Rgba8Unorm,
            ),
            Ok((primary, false))
        );
        assert_eq!(
            select_color_attachment_view(
                PixelFormat::Rgba8Unorm,
                vk::Format::R8G8B8A8_UNORM,
                primary,
                srgb_alt,
                PixelFormat::Unknown,
            ),
            Ok((primary, false))
        );
        assert_eq!(
            select_color_attachment_view(
                PixelFormat::Rgba8Unorm,
                vk::Format::R8G8B8A8_UNORM,
                primary,
                None,
                PixelFormat::Rgba8UnormSrgb,
            ),
            Err(GfxError::UnsupportedImageFormat {
                format: PixelFormat::Rgba8UnormSrgb,
            })
        );
        assert_eq!(
            select_color_attachment_view(
                PixelFormat::Rgba8Unorm,
                vk::Format::R8G8B8A8_UNORM,
                primary,
                srgb_alt,
                PixelFormat::Rgba16Float,
            ),
            Err(GfxError::UnsupportedImageFormat {
                format: PixelFormat::Rgba16Float,
            })
        );

        let mut mipmapped_rt = base_spec(
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageAspectFlags::COLOR,
            None,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        );
        assert!(!needs_single_mip_attachment_view(&mipmapped_rt));
        mipmapped_rt.mip_levels = 4;
        assert!(needs_single_mip_attachment_view(&mipmapped_rt));
        mipmapped_rt.usage = vk::ImageUsageFlags::SAMPLED;
        assert!(!needs_single_mip_attachment_view(&mipmapped_rt));
    }
}
