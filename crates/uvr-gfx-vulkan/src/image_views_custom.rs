// SPDX-License-Identifier: MIT

use std::collections::HashMap;

use ash::vk;
use uvr_gfx_core::{
    GfxError, ImageComponentType, ImageHandle, ImageSubresourceRange, ImageViewKind, ImageViewSpec,
    PixelFormat,
};

use crate::error::VulkanError;
use crate::image_format::MutableViewPolicy;
use crate::image_mutable_format::is_sampled_only_format;
use crate::image_view_compat::{
    compose_swizzle, is_effective_identity, matches_expected_component,
    resolve_depth_stencil_sampled_view, resolve_expected_view_type,
};
use crate::image_views::{ViewCreateParams, create_vk_image_view};
use crate::pixel_format::map_pixel_format;

#[derive(Clone, Copy)]
pub(crate) struct CustomViewSource {
    pub handle: ImageHandle,
    pub image: vk::Image,
    pub image_type: vk::ImageType,
    pub view_type: vk::ImageViewType,
    pub create_flags: vk::ImageCreateFlags,
    pub samples: vk::SampleCountFlags,
    pub pixel_format: PixelFormat,
    pub vk_format: vk::Format,
    pub alt_color_format: Option<vk::Format>,
    pub mutable_view_policy: MutableViewPolicy,
    pub aspect: vk::ImageAspectFlags,
    pub sampling_swizzle: Option<vk::ComponentMapping>,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub usage: vk::ImageUsageFlags,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ImageViewIncompatibility {
    MissingUsage,
    ViewTypeMismatch,
    ComponentTypeMismatch,
    ViewFormatMismatch,
    SubresourceOutOfBounds,
    SwizzledStorageView,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageViewPlan {
    Default,
    Custom(ResolvedImageViewKey),
    Incompatible(ImageViewIncompatibility),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ResolvedImageViewKey {
    pub view_type: vk::ImageViewType,
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub swizzle_r: vk::ComponentSwizzle,
    pub swizzle_g: vk::ComponentSwizzle,
    pub swizzle_b: vk::ComponentSwizzle,
    pub swizzle_a: vk::ComponentSwizzle,
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    pub usage_override: vk::ImageUsageFlags,
}

impl ResolvedImageViewKey {
    pub const fn new(
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        components: vk::ComponentMapping,
        range: ImageSubresourceRange,
        usage_override: vk::ImageUsageFlags,
    ) -> Self {
        Self {
            view_type,
            format,
            aspect,
            swizzle_r: components.r,
            swizzle_g: components.g,
            swizzle_b: components.b,
            swizzle_a: components.a,
            base_mip: range.base_mip,
            mip_count: range.mip_count,
            base_layer: range.base_layer,
            layer_count: range.layer_count,
            usage_override,
        }
    }

    pub const fn components(self) -> vk::ComponentMapping {
        vk::ComponentMapping {
            r: self.swizzle_r,
            g: self.swizzle_g,
            b: self.swizzle_b,
            a: self.swizzle_a,
        }
    }
}

fn resolve_range_axis(total: u32, base: u32, count: u32) -> Option<u32> {
    let limit = total.max(1);
    let avail = limit.checked_sub(base).filter(|&rem| rem > 0)?;
    if count == 0 || count == u32::MAX {
        Some(avail)
    } else if count <= avail {
        Some(count)
    } else {
        None
    }
}

pub(crate) fn resolve_subresource_range(
    handle: ImageHandle,
    mip_levels: u32,
    array_layers: u32,
    range: ImageSubresourceRange,
) -> Result<ImageSubresourceRange, GfxError> {
    let invalid = || GfxError::InvalidImageSubresource {
        handle,
        base_mip: range.base_mip,
        mip_count: range.mip_count,
        base_layer: range.base_layer,
        layer_count: range.layer_count,
    };
    let mip_count =
        resolve_range_axis(mip_levels, range.base_mip, range.mip_count).ok_or_else(invalid)?;
    let layer_count = resolve_range_axis(array_layers, range.base_layer, range.layer_count)
        .ok_or_else(invalid)?;
    Ok(ImageSubresourceRange {
        base_mip: range.base_mip,
        mip_count,
        base_layer: range.base_layer,
        layer_count,
    })
}

fn default_sampled_aspect(aspect: vk::ImageAspectFlags) -> vk::ImageAspectFlags {
    if aspect == (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        vk::ImageAspectFlags::DEPTH
    } else {
        aspect
    }
}

fn resolve_view_format(
    src: &CustomViewSource,
    requested: PixelFormat,
) -> Result<vk::Format, GfxError> {
    if requested == PixelFormat::Unknown || requested == src.pixel_format {
        return Ok(src.vk_format);
    }
    let req = map_pixel_format(requested);
    if req == src.vk_format || src.mutable_view_policy.allows_format(req) {
        Ok(req)
    } else {
        Err(GfxError::UnsupportedImageFormat { format: requested })
    }
}

fn apply_component_type(
    policy: MutableViewPolicy,
    base_format: vk::Format,
    aspect: vk::ImageAspectFlags,
    expected_component: Option<ImageComponentType>,
) -> vk::Format {
    if matches_expected_component(base_format, aspect, expected_component) {
        return base_format;
    }
    expected_component
        .and_then(|comp| policy.reinterpret_component(comp))
        .unwrap_or(base_format)
}

fn full_subresource_range(src: &CustomViewSource) -> ImageSubresourceRange {
    ImageSubresourceRange {
        base_mip: 0,
        mip_count: src.mip_levels.max(1),
        base_layer: 0,
        layer_count: src.array_layers.max(1),
    }
}

fn resolve_spec_subresource(
    src: &CustomViewSource,
    spec: ImageViewSpec,
) -> Result<ImageSubresourceRange, GfxError> {
    resolve_subresource_range(
        src.handle,
        src.mip_levels,
        src.array_layers,
        ImageSubresourceRange {
            base_mip: spec.base_mip,
            mip_count: spec.mip_count,
            base_layer: spec.base_layer,
            layer_count: spec.layer_count,
        },
    )
}

fn is_full_subresource(src: &CustomViewSource, range: ImageSubresourceRange) -> bool {
    range == full_subresource_range(src)
}

fn resolve_attachment_format(
    src: &CustomViewSource,
    requested: PixelFormat,
    is_color: bool,
) -> Result<(vk::Format, bool), GfxError> {
    if requested == PixelFormat::Unknown || requested == src.pixel_format {
        return Ok((src.vk_format, false));
    }
    let req = map_pixel_format(requested);
    if req == src.vk_format {
        return Ok((src.vk_format, false));
    }
    if is_color && Some(req) == src.alt_color_format {
        return Ok((req, true));
    }
    Err(GfxError::UnsupportedImageFormat { format: requested })
}

pub(crate) fn plan_custom_sampled_view(
    src: &CustomViewSource,
    spec: Option<ImageViewSpec>,
    expected_component: Option<ImageComponentType>,
    expected_view_kind: Option<ImageViewKind>,
) -> Result<ImageViewPlan, GfxError> {
    let default_aspect = default_sampled_aspect(src.aspect);
    let (base_format, aspect, base_range, components) = match spec {
        None => (
            src.vk_format,
            default_aspect,
            full_subresource_range(src),
            src.sampling_swizzle.unwrap_or_default(),
        ),
        Some(spec) => {
            let (fmt, aspect, base_swizzle) =
                if spec.format == PixelFormat::Unknown || spec.format == src.pixel_format {
                    (src.vk_format, default_aspect, src.sampling_swizzle)
                } else if let Some((aspect, swizzle)) = resolve_depth_stencil_sampled_view(
                    src.aspect,
                    src.pixel_format,
                    src.sampling_swizzle,
                    spec.format,
                ) {
                    (src.vk_format, aspect, swizzle)
                } else {
                    (
                        resolve_view_format(src, spec.format)?,
                        default_aspect,
                        src.sampling_swizzle,
                    )
                };
            let range = resolve_spec_subresource(src, spec)?;
            let components = compose_swizzle(spec.swizzle, base_swizzle);
            (fmt, aspect, range, components)
        }
    };
    if !src.usage.contains(vk::ImageUsageFlags::SAMPLED) {
        return Ok(ImageViewPlan::Incompatible(
            ImageViewIncompatibility::MissingUsage,
        ));
    }
    let Some((view_type, range)) = resolve_expected_view_type(
        src.image_type,
        src.view_type,
        src.create_flags,
        src.samples,
        base_range,
        expected_view_kind,
    ) else {
        return Ok(ImageViewPlan::Incompatible(
            ImageViewIncompatibility::ViewTypeMismatch,
        ));
    };
    let format = apply_component_type(
        src.mutable_view_policy,
        base_format,
        aspect,
        expected_component,
    );
    if !matches_expected_component(format, aspect, expected_component) {
        return Ok(ImageViewPlan::Incompatible(
            ImageViewIncompatibility::ComponentTypeMismatch,
        ));
    }
    if view_type == src.view_type
        && format == src.vk_format
        && aspect == default_aspect
        && is_full_subresource(src, range)
        && is_effective_identity(components, src.sampling_swizzle)
    {
        return Ok(ImageViewPlan::Default);
    }
    Ok(ImageViewPlan::Custom(ResolvedImageViewKey::new(
        view_type,
        format,
        aspect,
        components,
        range,
        src.usage & vk::ImageUsageFlags::SAMPLED,
    )))
}

const fn srgb_to_linear_storage_format(format: vk::Format) -> Option<vk::Format> {
    match format {
        vk::Format::R8G8B8A8_SRGB => Some(vk::Format::R8G8B8A8_UNORM),
        vk::Format::B8G8R8A8_SRGB => Some(vk::Format::B8G8R8A8_UNORM),
        _ => None,
    }
}

pub(crate) fn plan_custom_storage_view(
    src: &CustomViewSource,
    spec: Option<ImageViewSpec>,
    expected_component: Option<ImageComponentType>,
    expected_view_kind: Option<ImageViewKind>,
) -> Result<ImageViewPlan, GfxError> {
    let (base_format, base_range) = match spec {
        None => (src.vk_format, full_subresource_range(src)),
        Some(spec) => {
            let base_format = resolve_view_format(src, spec.format)?;
            let components = compose_swizzle(spec.swizzle, None);
            if !is_effective_identity(components, None) {
                return Err(GfxError::InvalidImageUsage { handle: src.handle });
            }
            (base_format, resolve_spec_subresource(src, spec)?)
        }
    };
    if !src.usage.contains(vk::ImageUsageFlags::STORAGE) {
        return Ok(ImageViewPlan::Incompatible(
            ImageViewIncompatibility::MissingUsage,
        ));
    }
    let Some((view_type, range)) = resolve_expected_view_type(
        src.image_type,
        src.view_type,
        src.create_flags,
        src.samples,
        base_range,
        expected_view_kind,
    ) else {
        return Ok(ImageViewPlan::Incompatible(
            ImageViewIncompatibility::ViewTypeMismatch,
        ));
    };
    let mut format = apply_component_type(
        src.mutable_view_policy,
        base_format,
        src.aspect,
        expected_component,
    );
    if let Some(linear) = srgb_to_linear_storage_format(format) {
        if src.mutable_view_policy.allows_format(linear) || src.vk_format == linear {
            format = linear;
        } else {
            return Ok(ImageViewPlan::Incompatible(
                ImageViewIncompatibility::MissingUsage,
            ));
        }
    }
    if !matches_expected_component(format, src.aspect, expected_component) {
        return Ok(ImageViewPlan::Incompatible(
            ImageViewIncompatibility::ComponentTypeMismatch,
        ));
    }
    if is_sampled_only_format(format) {
        return Ok(ImageViewPlan::Incompatible(
            ImageViewIncompatibility::ViewFormatMismatch,
        ));
    }
    if view_type == src.view_type && format == src.vk_format && is_full_subresource(src, range) {
        return Ok(ImageViewPlan::Default);
    }
    Ok(ImageViewPlan::Custom(ResolvedImageViewKey::new(
        view_type,
        format,
        src.aspect,
        vk::ComponentMapping::default(),
        range,
        src.usage & vk::ImageUsageFlags::STORAGE,
    )))
}

pub(crate) fn plan_custom_attachment_view(
    src: &CustomViewSource,
    requested_format: PixelFormat,
    is_color: bool,
    subresource: ImageSubresourceRange,
) -> Result<(Option<ResolvedImageViewKey>, bool, u32), GfxError> {
    let (format, uses_alt_format) = resolve_attachment_format(src, requested_format, is_color)?;
    if subresource.mip_count != 0 && subresource.mip_count != 1 {
        return Err(GfxError::InvalidImageSubresource {
            handle: src.handle,
            base_mip: subresource.base_mip,
            mip_count: subresource.mip_count,
            base_layer: subresource.base_layer,
            layer_count: subresource.layer_count,
        });
    }
    let resolved = resolve_subresource_range(
        src.handle,
        src.mip_levels,
        src.array_layers,
        ImageSubresourceRange {
            mip_count: 1,
            ..subresource
        },
    )?;
    let total_layers = src.array_layers.max(1);
    if resolved.base_mip == 0 && resolved.base_layer == 0 && resolved.layer_count == total_layers {
        return Ok((None, uses_alt_format, resolved.layer_count));
    }
    let usage_override = if uses_alt_format {
        vk::ImageUsageFlags::COLOR_ATTACHMENT
    } else {
        vk::ImageUsageFlags::empty()
    };
    Ok((
        Some(ResolvedImageViewKey::new(
            src.view_type,
            format,
            src.aspect,
            vk::ComponentMapping::default(),
            resolved,
            usage_override,
        )),
        uses_alt_format,
        resolved.layer_count,
    ))
}

pub(crate) fn get_or_insert_custom_view<E>(
    cache: &mut HashMap<ResolvedImageViewKey, vk::ImageView>,
    default_view: vk::ImageView,
    key: Option<ResolvedImageViewKey>,
    create: impl FnOnce(ResolvedImageViewKey) -> Result<vk::ImageView, E>,
) -> Result<vk::ImageView, E> {
    let Some(key) = key else {
        return Ok(default_view);
    };
    if let Some(&existing) = cache.get(&key) {
        return Ok(existing);
    }
    let view = create(key)?;
    cache.extend([(key, view)]);
    Ok(view)
}

pub(crate) fn get_or_create_custom_view(
    device: &ash::Device,
    cache: &mut HashMap<ResolvedImageViewKey, vk::ImageView>,
    default_view: vk::ImageView,
    src: &CustomViewSource,
    key: Option<ResolvedImageViewKey>,
) -> Result<vk::ImageView, VulkanError> {
    get_or_insert_custom_view(cache, default_view, key, |resolved| {
        let usage_override =
            (!resolved.usage_override.is_empty()).then_some(resolved.usage_override);
        create_vk_image_view(
            device,
            src.image,
            resolved.view_type,
            ViewCreateParams {
                format: resolved.format,
                aspect: resolved.aspect,
                components: resolved.components(),
                base_mip: resolved.base_mip,
                level_count: resolved.mip_count,
                base_layer: resolved.base_layer,
                layer_count: resolved.layer_count,
                usage_override,
            },
        )
    })
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "image_views_custom_tests.rs"]
mod tests;
