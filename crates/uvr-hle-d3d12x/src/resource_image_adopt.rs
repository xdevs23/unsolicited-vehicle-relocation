// SPDX-License-Identifier: MIT

use uvr_gfx_core::ImageHandle;

use crate::depth_color_alias::{AliasAspect, AliasIdentity};
use crate::resource_heap_sync::mark_resource_heap_uav_companions_pending;
use crate::state::ObjectTables;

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
    let identity = tables
        .resources
        .get(&resource_handle)
        .and_then(|res| AliasIdentity::from_resource(res.gpu_va, &res.desc, used_as_dsv));
    let Some(dev) = tables.devices.get_mut(&device_handle) else {
        return;
    };
    dev.image_refcounts.extend([(image, refcount)]);
    let Some(identity) = identity else {
        return;
    };
    dev.depth_aliases.register(image, identity);
    if dev.depth_aliases.has_written_paired_sibling(image) {
        dev.image_sync.entry(image).or_default().gpu_written = true;
    }
    if identity.aspect == AliasAspect::Depth {
        mark_resource_heap_uav_companions_pending(tables, device_handle, resource_handle);
    }
}

#[cfg(test)]
#[path = "tests_resource_image_adopt.rs"]
mod tests;
