// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    GfxError, GraphicsDevice, ImageCopyOp, ImageHandle, ImageUsageFlags, QueueRole, RecordedGpuOp,
    SubmissionTicket,
};

use crate::abi::{D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12ResourceDesc, effective_mip_levels};
use crate::depth_color_alias::{AliasAspect, AliasIdentity};
use crate::resource_heap_sync::{
    mark_resource_heap_slots_dirty, track_resource_heap_storage_slots,
};
use crate::resource_subresource::mip_dimensions;
use crate::state::ObjectTables;
use crate::storage_companion::{CompanionPlane, has_split_stencil_plane};
use crate::uma_image_sync::mark_cpu_dirty_image;

pub(crate) fn copy_upgraded_image_contents(
    gpu_device: &Arc<dyn GraphicsDevice>,
    old_image: ImageHandle,
    new_image: ImageHandle,
    desc: &D3D12ResourceDesc,
) -> Result<SubmissionTicket, GfxError> {
    let mips = effective_mip_levels(desc).max(1);
    let layers = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.depth_or_array_size.max(1))
    };
    let mut ops = Vec::new();
    for array_layer in 0..layers {
        for mip in 0..mips {
            let Some((w, h, d)) = mip_dimensions(desc, mip) else {
                continue;
            };
            ops.push(RecordedGpuOp::CopyImage(ImageCopyOp {
                src: old_image,
                src_mip: mip,
                src_layer: array_layer,
                src_offset: [0, 0, 0],
                dst: new_image,
                dst_mip: mip,
                dst_layer: array_layer,
                dst_offset: [0, 0, 0],
                extent: [w, h, d],
            }));
        }
    }
    if ops.is_empty() {
        return Err(GfxError::ImageCopyOutOfBounds { handle: old_image });
    }
    gpu_device.submit_ops(QueueRole::Graphics, &ops, &[])
}

fn sync_stencil_pairing_for_resource(
    tables: &mut ObjectTables,
    device_handle: u64,
    resource_handle: u64,
    image: ImageHandle,
) {
    let is_split_stencil = tables
        .resources
        .get(&resource_handle)
        .is_some_and(has_split_stencil_plane);
    let stencil_companion_img = tables
        .devices
        .get(&device_handle)
        .and_then(|dev| {
            dev.storage_companions
                .companion_of(resource_handle, CompanionPlane::Stencil)
        })
        .and_then(|comp| tables.resources.get(&comp)?.gpu_image);
    let stencil_owner_img = tables
        .devices
        .get(&device_handle)
        .and_then(|dev| {
            dev.storage_companions
                .is_stencil_companion(resource_handle)
                .then(|| dev.storage_companions.owner_of(resource_handle))
                .flatten()
        })
        .and_then(|owner| tables.resources.get(&owner)?.gpu_image);
    let Some(dev) = tables.devices.get_mut(&device_handle) else {
        return;
    };
    if is_split_stencil {
        dev.image_tracking.stencil_aliases.register_dsv(image);
        if let Some(comp_img) = stencil_companion_img {
            dev.image_tracking
                .stencil_aliases
                .pair_companion(image, comp_img);
        }
    }
    if let Some(dsv_img) = stencil_owner_img {
        dev.image_tracking
            .stencil_aliases
            .pair_companion(dsv_img, image);
    }
}

pub(crate) fn attach_image_to_resource(
    tables: &mut ObjectTables,
    device_handle: u64,
    resource_handle: u64,
    image: ImageHandle,
    usage: ImageUsageFlags,
) {
    let mark_dirty = tables.resources.get_mut(&resource_handle).is_some_and(|r| {
        r.gpu_image = Some(image);
        r.gpu_image_usage = usage;
        r.backing_flags.take_pending_cpu_image_dirty()
    });
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        dev.image_tracking.attach_resource(image, resource_handle);
    }
    sync_stencil_pairing_for_resource(tables, device_handle, resource_handle, image);
    if mark_dirty {
        mark_cpu_dirty_image(tables, device_handle, image);
    }
    mark_resource_heap_slots_dirty(tables, device_handle, resource_handle);
}

#[derive(Clone, Copy)]
pub(crate) struct AdoptedImage {
    pub(crate) device_handle: u64,
    pub(crate) resource_handle: u64,
    pub(crate) image: ImageHandle,
    pub(crate) refcount: usize,
    pub(crate) used_as_dsv: bool,
}

pub(crate) fn adopt_image_backing(tables: &mut ObjectTables, adopted: AdoptedImage) {
    let AdoptedImage {
        device_handle,
        resource_handle,
        image,
        refcount,
        used_as_dsv,
    } = adopted;
    let res = tables.resources.get(&resource_handle);
    let identity =
        res.and_then(|res| AliasIdentity::from_resource(res.gpu_va, &res.desc, used_as_dsv));
    let is_stencil_companion = tables
        .devices
        .get(&device_handle)
        .is_some_and(|dev| dev.storage_companions.is_stencil_companion(resource_handle));
    let Some(dev) = tables.devices.get_mut(&device_handle) else {
        return;
    };
    dev.image_refcounts.extend([(image, refcount)]);
    dev.image_tracking.attach_resource(image, resource_handle);
    if is_stencil_companion {
        dev.storage_companions.mark_uncleared_stencil(image);
    }
    sync_stencil_pairing_for_resource(tables, device_handle, resource_handle, image);
    let Some(identity) = identity else {
        return;
    };
    let Some(dev) = tables.devices.get_mut(&device_handle) else {
        return;
    };
    dev.depth_aliases.register(image, identity);
    if dev.depth_aliases.has_written_paired_sibling(image) {
        dev.image_sync.entry(image).or_default().gpu_written = true;
    }
    if identity.aspect == AliasAspect::Depth {
        track_resource_heap_storage_slots(tables, device_handle, resource_handle);
    }
}

#[cfg(test)]
#[path = "tests_resource_image_adopt.rs"]
mod tests;
