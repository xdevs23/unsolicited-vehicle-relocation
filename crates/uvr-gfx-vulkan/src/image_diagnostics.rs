// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use ash::vk;
use uvr_gfx_core::{
    DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec, DescriptorBindingWrite,
    DescriptorResourceRef, GfxError, ImageComponentType, ImageHandle, ImageViewKind, ImageViewSpec,
    PixelFormat,
};

use crate::command_descriptors::ResolvedDescriptorBinding;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::image_export::ImageExportIncompatibility;
use crate::image_view_compat::vk_format_component_type;
use crate::image_views_custom::{ImageViewIncompatibility, ImageViewPlan};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ImageViewAccess {
    Sampled,
    Storage,
}

impl ImageViewAccess {
    const fn from_binding(kind: DescriptorBindingKind) -> Option<Self> {
        match kind {
            DescriptorBindingKind::SampledTexture => Some(Self::Sampled),
            DescriptorBindingKind::StorageTexture => Some(Self::Storage),
            DescriptorBindingKind::UniformBuffer
            | DescriptorBindingKind::StorageBuffer
            | DescriptorBindingKind::Sampler => None,
        }
    }

    const fn required_usage(self) -> vk::ImageUsageFlags {
        match self {
            Self::Sampled => vk::ImageUsageFlags::SAMPLED,
            Self::Storage => vk::ImageUsageFlags::STORAGE,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ImageViewLocation {
    FixedBinding { set: u32, binding: u32 },
    ResourceHeap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DroppedImageView {
    access: ImageViewAccess,
    location: ImageViewLocation,
    resource_format: PixelFormat,
    view_format: PixelFormat,
    reason: ImageViewIncompatibility,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct NarrowIntStorageAsFloat {
    location: ImageViewLocation,
    resource_format: PixelFormat,
    view_format: PixelFormat,
    vk_format: vk::Format,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SkippedExport {
    pub(crate) src_format: PixelFormat,
    pub(crate) dst_format: PixelFormat,
    pub(crate) reason: ImageExportIncompatibility,
}

#[derive(Default)]
pub(crate) struct ImageDiagnostics {
    dropped_views: HashSet<DroppedImageView>,
    narrow_int_storage_as_float: HashSet<NarrowIntStorageAsFloat>,
    skipped_exports: HashSet<SkippedExport>,
}

const fn is_narrow_integer_format(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::R8Uint
            | PixelFormat::R8Sint
            | PixelFormat::Rg8Uint
            | PixelFormat::Rg8Sint
            | PixelFormat::Rgba8Uint
            | PixelFormat::Rgba8Sint
            | PixelFormat::R16Uint
            | PixelFormat::R16Sint
            | PixelFormat::Rg16Uint
            | PixelFormat::Rg16Sint
            | PixelFormat::Rgba16Uint
            | PixelFormat::Rgba16Sint
            | PixelFormat::Rgb10A2Uint
    )
}

fn effective_view_format(resource_format: PixelFormat, view: Option<ImageViewSpec>) -> PixelFormat {
    view.map(|spec| spec.format)
        .filter(|&format| format != PixelFormat::Unknown)
        .unwrap_or(resource_format)
}

fn classify_narrow_int_storage_as_float(
    location: ImageViewLocation,
    resource_format: PixelFormat,
    view: Option<ImageViewSpec>,
    expected_component: Option<ImageComponentType>,
    vk_format: vk::Format,
) -> Option<NarrowIntStorageAsFloat> {
    let view_format = effective_view_format(resource_format, view);
    if !is_narrow_integer_format(resource_format) && !is_narrow_integer_format(view_format) {
        return None;
    }
    let viewed_as_float = expected_component == Some(ImageComponentType::Float)
        || vk_format_component_type(vk_format, vk::ImageAspectFlags::COLOR)
            == Some(ImageComponentType::Float);
    viewed_as_float.then_some(NarrowIntStorageAsFloat {
        location,
        resource_format,
        view_format,
        vk_format,
    })
}

impl ImageDiagnostics {
    fn is_first_dropped_view(&mut self, dropped: DroppedImageView) -> bool {
        self.dropped_views.insert(dropped)
    }

    fn record_narrow_int_storage_as_float(
        &mut self,
        location: ImageViewLocation,
        resource_format: PixelFormat,
        view: Option<ImageViewSpec>,
        expected_component: Option<ImageComponentType>,
        vk_format: vk::Format,
    ) -> Option<NarrowIntStorageAsFloat> {
        let event = classify_narrow_int_storage_as_float(
            location,
            resource_format,
            view,
            expected_component,
            vk_format,
        )?;
        self.narrow_int_storage_as_float
            .insert(event)
            .then_some(event)
    }

    pub(crate) fn log_narrow_int_storage_as_float_once(
        &mut self,
        location: ImageViewLocation,
        resource_format: PixelFormat,
        view: Option<ImageViewSpec>,
        expected_component: Option<ImageComponentType>,
        vk_format: vk::Format,
    ) {
        if let Some(event) = self.record_narrow_int_storage_as_float(
            location,
            resource_format,
            view,
            expected_component,
            vk_format,
        ) {
            eprintln!(
                "uvr-gfx-vulkan: narrow integer storage image viewed as float: location={:?} resource_format={:?} view_format={:?} vk_format={:?}",
                event.location, event.resource_format, event.view_format, event.vk_format
            );
        }
    }

    pub(crate) fn log_skipped_export_once(&mut self, skipped: SkippedExport) {
        if self.skipped_exports.insert(skipped) {
            eprintln!(
                "uvr-gfx-vulkan: image export skipped: src_format={:?} dst_format={:?} reason={:?}",
                skipped.src_format, skipped.dst_format, skipped.reason
            );
        }
    }
}

pub(crate) fn image_view_incompatibility(
    access: ImageViewAccess,
    usage: vk::ImageUsageFlags,
    plan: &Result<ImageViewPlan, GfxError>,
) -> Option<ImageViewIncompatibility> {
    match plan {
        Ok(ImageViewPlan::Default | ImageViewPlan::Custom(_)) => None,
        Ok(ImageViewPlan::Incompatible(reason)) => Some(*reason),
        Err(_) if !usage.contains(access.required_usage()) => {
            Some(ImageViewIncompatibility::MissingUsage)
        }
        Err(GfxError::InvalidImageSubresource { .. }) => {
            Some(ImageViewIncompatibility::SubresourceOutOfBounds)
        }
        Err(GfxError::InvalidImageUsage { .. }) => {
            Some(ImageViewIncompatibility::SwizzledStorageView)
        }
        Err(_) => Some(ImageViewIncompatibility::ViewFormatMismatch),
    }
}

impl ImageTable {
    pub(crate) fn get_or_create_storage_view_logged(
        &mut self,
        device: &ash::Device,
        location: ImageViewLocation,
        image: ImageHandle,
        view: Option<ImageViewSpec>,
        expected_component: Option<ImageComponentType>,
        expected_view_kind: Option<ImageViewKind>,
    ) -> Result<Option<vk::ImageView>, VulkanError> {
        let (resolved, resource_format) = {
            let record = self.get_mut(image)?;
            let resource_format = record.pixel_format;
            let resolved = record.get_or_create_storage_view(
                device,
                image,
                view,
                expected_component,
                expected_view_kind,
            )?;
            (resolved, resource_format)
        };
        let Some((vk_view, vk_format)) = resolved else {
            return Ok(None);
        };
        self.diagnostics.log_narrow_int_storage_as_float_once(
            location,
            resource_format,
            view,
            expected_component,
            vk_format,
        );
        Ok(Some(vk_view))
    }

    pub(crate) fn note_dropped_image_view(
        &mut self,
        access: ImageViewAccess,
        location: ImageViewLocation,
        image: ImageHandle,
        view: Option<ImageViewSpec>,
        expected_component: Option<ImageComponentType>,
        expected_view_kind: Option<ImageViewKind>,
    ) {
        let Ok(record) = self.get(image) else {
            return;
        };
        let plan = match access {
            ImageViewAccess::Sampled => {
                record.plan_sampled_view(image, view, expected_component, expected_view_kind)
            }
            ImageViewAccess::Storage => {
                record.plan_storage_view(image, view, expected_component, expected_view_kind)
            }
        };
        let Some(reason) = image_view_incompatibility(access, record.usage, &plan) else {
            return;
        };
        let resource_format = record.pixel_format;
        let dropped = DroppedImageView {
            access,
            location,
            resource_format,
            view_format: effective_view_format(resource_format, view),
            reason,
        };
        if self.diagnostics.is_first_dropped_view(dropped) {
            eprintln!(
                "uvr-gfx-vulkan: image binding dropped: access={:?} location={:?} resource_format={:?} view_format={:?} reason={:?}",
                dropped.access,
                dropped.location,
                dropped.resource_format,
                dropped.view_format,
                dropped.reason
            );
        }
    }

    pub(crate) fn note_dropped_image_bindings(
        &mut self,
        bindings: &[DescriptorBindingSpec],
        writes: &[DescriptorBindingWrite],
        resolved: &[ResolvedDescriptorBinding],
    ) {
        for spec in bindings {
            let Some(access) = ImageViewAccess::from_binding(spec.kind)
                .filter(|_| spec.shape == DescriptorBindingShape::Fixed)
            else {
                continue;
            };
            let requested = writes
                .iter()
                .rfind(|write| write.set == spec.set && write.binding == spec.binding);
            let Some(DescriptorResourceRef::Image { image, view }) =
                requested.map(|write| write.resource)
            else {
                continue;
            };
            let is_bound = resolved.iter().any(|entry| {
                entry.set == spec.set
                    && entry.binding == spec.binding
                    && entry.resource == DescriptorResourceRef::Image { image, view }
            });
            if !is_bound {
                self.note_dropped_image_view(
                    access,
                    ImageViewLocation::FixedBinding {
                        set: spec.set,
                        binding: spec.binding,
                    },
                    image,
                    view,
                    spec.image_component_type,
                    spec.image_view_kind
                        .or_else(|| view.and_then(|spec| spec.view_kind)),
                );
            }
        }
    }
}

#[cfg(test)]
#[path = "image_diagnostics_tests.rs"]
mod tests;
