// SPDX-License-Identifier: MIT

use uvr_gfx_core::{ImageUsageFlags, ImageViewSpec, ResourceHeapSlot};

use crate::abi::D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
use crate::image_binding_resolve::{
    ImageWriteOverlay, resolve_bound_image_with_overlay, resolve_redirected_image_with_overlay,
};
use crate::state::{CbvSrvUavDescriptor, ImageDescriptorAccess, ObjectTables};
use crate::storage_companion::{CompanionPlane, can_bind_color_image_as_storage};
use crate::uma_mirror::UmaStagingView;

fn resolve_image_heap_slot(
    tables: &ObjectTables,
    dev_handle: u64,
    resource_handle: u64,
    access: ImageDescriptorAccess,
    view: Option<ImageViewSpec>,
    overlay: Option<&ImageWriteOverlay>,
) -> Option<ResourceHeapSlot> {
    let res = tables.resources.get(&resource_handle)?;
    match access {
        ImageDescriptorAccess::Srv => {
            let (image, view) =
                resolve_bound_image_with_overlay(tables, resource_handle, false, view, overlay)?;
            Some(ResourceHeapSlot::SampledImage { image, view })
        }
        ImageDescriptorAccess::Uav => {
            let (image, view) =
                resolve_bound_image_with_overlay(tables, resource_handle, true, view, overlay)?;
            let denies_sampling = (res.desc.flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != 0;
            Some(if denies_sampling {
                ResourceHeapSlot::StorageImage { image, view }
            } else {
                ResourceHeapSlot::SampledAndStorageImage {
                    image,
                    storage_image: image,
                    view,
                }
            })
        }
        ImageDescriptorAccess::RawTSharp => {
            if let Some((image, view)) =
                resolve_redirected_image_with_overlay(tables, resource_handle, false, view, overlay)
            {
                return Some(ResourceHeapSlot::SampledImage { image, view });
            }
            let sampled = res
                .gpu_image
                .filter(|_| res.gpu_image_usage.contains(ImageUsageFlags::SAMPLED));
            let storage = tables
                .devices
                .get(&dev_handle)
                .filter(|dev| {
                    dev.storage_companions
                        .companion_of(resource_handle, CompanionPlane::Depth)
                        .is_some()
                        || can_bind_color_image_as_storage(res, &dev.depth_aliases)
                })
                .and_then(|_| {
                    resolve_bound_image_with_overlay(tables, resource_handle, true, view, overlay)
                });
            match (sampled, storage) {
                (Some(image), Some((storage_image, _))) => {
                    Some(ResourceHeapSlot::SampledAndStorageImage {
                        image,
                        storage_image,
                        view,
                    })
                }
                (Some(image), None) => Some(ResourceHeapSlot::SampledImage { image, view }),
                (None, Some((image, view))) => Some(ResourceHeapSlot::StorageImage { image, view }),
                (None, None) => None,
            }
        }
    }
}

pub(crate) fn resolve_resource_heap_slot(
    tables: &ObjectTables,
    dev_handle: u64,
    uma_staging: Option<UmaStagingView<'_>>,
    desc: CbvSrvUavDescriptor,
    overlay: Option<&ImageWriteOverlay>,
) -> ResourceHeapSlot {
    match desc {
        CbvSrvUavDescriptor::Buffer {
            resource_handle,
            offset,
            size,
            element,
            ..
        } => {
            let Some(res) = tables.resources.get(&resource_handle) else {
                return ResourceHeapSlot::Empty;
            };
            let Some(buffer) = res.gpu_buffer else {
                return ResourceHeapSlot::Empty;
            };
            let remaining = res.byte_size.saturating_sub(offset).max(1);
            let range = if size == 0 {
                remaining
            } else {
                size.min(remaining).max(1)
            };
            ResourceHeapSlot::Buffer {
                buffer,
                offset,
                range,
                element,
            }
        }
        CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va,
            size,
            element,
            ..
        } => {
            let resolved = tables
                .devices
                .get(&dev_handle)
                .and_then(|dev| dev.raw_uma_heap_buffers.resolve(gpu_va, size))
                .or_else(|| uma_staging.and_then(|s| s.resolve(gpu_va, size)));
            let Some((buffer, offset)) = resolved else {
                return ResourceHeapSlot::Empty;
            };
            ResourceHeapSlot::Buffer {
                buffer,
                offset,
                range: size.max(1),
                element,
            }
        }
        CbvSrvUavDescriptor::Image {
            resource_handle,
            access,
            view,
        } => resolve_image_heap_slot(tables, dev_handle, resource_handle, access, view, overlay)
            .unwrap_or(ResourceHeapSlot::Empty),
    }
}
