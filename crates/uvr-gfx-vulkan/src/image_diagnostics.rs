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
pub(crate) enum StorageViewLocation {
    FixedBinding { set: u32, binding: u32 },
    ResourceHeap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DroppedStorageView {
    location: StorageViewLocation,
    resource_format: PixelFormat,
    view_format: PixelFormat,
    reason: ImageViewIncompatibility,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct NarrowIntStorageAsFloat {
    location: StorageViewLocation,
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
    dropped_storage_views: HashSet<DroppedStorageView>,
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
    location: StorageViewLocation,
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
    fn is_first_dropped_storage_view(&mut self, dropped: DroppedStorageView) -> bool {
        self.dropped_storage_views.insert(dropped)
    }

    fn record_narrow_int_storage_as_float(
        &mut self,
        location: StorageViewLocation,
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
        location: StorageViewLocation,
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

pub(crate) fn storage_view_incompatibility(
    usage: vk::ImageUsageFlags,
    plan: &Result<ImageViewPlan, GfxError>,
) -> Option<ImageViewIncompatibility> {
    match plan {
        Ok(ImageViewPlan::Default | ImageViewPlan::Custom(_)) => None,
        Ok(ImageViewPlan::Incompatible(reason)) => Some(*reason),
        Err(_) if !usage.contains(vk::ImageUsageFlags::STORAGE) => {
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
        location: StorageViewLocation,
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

    pub(crate) fn note_dropped_storage_view(
        &mut self,
        location: StorageViewLocation,
        image: ImageHandle,
        view: Option<ImageViewSpec>,
        expected_component: Option<ImageComponentType>,
        expected_view_kind: Option<ImageViewKind>,
    ) {
        let Ok(record) = self.get(image) else {
            return;
        };
        let plan = record.plan_storage_view(image, view, expected_component, expected_view_kind);
        let Some(reason) = storage_view_incompatibility(record.usage, &plan) else {
            return;
        };
        let resource_format = record.pixel_format;
        let dropped = DroppedStorageView {
            location,
            resource_format,
            view_format: effective_view_format(resource_format, view),
            reason,
        };
        if self.diagnostics.is_first_dropped_storage_view(dropped) {
            eprintln!(
                "uvr-gfx-vulkan: storage image binding dropped: location={:?} resource_format={:?} view_format={:?} reason={:?}",
                dropped.location, dropped.resource_format, dropped.view_format, dropped.reason
            );
        }
    }

    pub(crate) fn note_dropped_storage_bindings(
        &mut self,
        bindings: &[DescriptorBindingSpec],
        writes: &[DescriptorBindingWrite],
        resolved: &[ResolvedDescriptorBinding],
    ) {
        for spec in bindings {
            if spec.kind != DescriptorBindingKind::StorageTexture
                || spec.shape != DescriptorBindingShape::Fixed
            {
                continue;
            }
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
                self.note_dropped_storage_view(
                    StorageViewLocation::FixedBinding {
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
