// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::{ImageHandle, ImageUsageFlags, ImageViewSpec, PixelFormat};

use crate::abi::{
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
    D3D12ResourceDesc,
};
use crate::depth_color_alias::{
    AliasAspect, DepthColorAliasTracker, DepthTexelWidth, classify_alias_resource,
};
use crate::device_resources::create_companion_resource;
use crate::pso_enums::encode_dxgi_format;
use crate::resource_heap_sync::mark_resource_heap_slots_dirty;
use crate::state::{ObjectTables, ResourceState, evict_map_key, evict_set_key};
use crate::state_services::D3D12XServices;

#[derive(Default)]
pub struct StorageCompanionMap {
    owner_to_companion: HashMap<u64, u64>,
    companion_to_owner: HashMap<u64, u64>,
    failed_owners: HashSet<u64>,
}

impl StorageCompanionMap {
    #[must_use]
    pub fn companion_of(&self, owner: u64) -> Option<u64> {
        self.owner_to_companion.get(&owner).copied()
    }

    #[must_use]
    pub fn owner_of(&self, companion: u64) -> Option<u64> {
        self.companion_to_owner.get(&companion).copied()
    }

    #[must_use]
    pub fn has_failed(&self, owner: u64) -> bool {
        self.failed_owners.contains(&owner)
    }

    pub fn insert(&mut self, owner: u64, companion: u64) {
        evict_set_key(&mut self.failed_owners, &owner);
        self.owner_to_companion.extend([(owner, companion)]);
        self.companion_to_owner.extend([(companion, owner)]);
    }

    pub fn mark_failed(&mut self, owner: u64) -> bool {
        self.failed_owners.insert(owner)
    }

    pub fn remove_owner(&mut self, owner: u64) -> Option<u64> {
        evict_set_key(&mut self.failed_owners, &owner);
        let companion = self.owner_to_companion.remove(&owner)?;
        evict_map_key(&mut self.companion_to_owner, &companion);
        Some(companion)
    }

    pub fn drain_companions(&mut self) -> Vec<u64> {
        self.companion_to_owner.clear();
        self.failed_owners.clear();
        self.owner_to_companion.drain().map(|(_, c)| c).collect()
    }
}

const fn storage_format_for_depth(texel_width: DepthTexelWidth) -> PixelFormat {
    match texel_width {
        DepthTexelWidth::Bits16 => PixelFormat::R16Unorm,
        DepthTexelWidth::Bits32 => PixelFormat::R32Float,
    }
}

#[must_use]
pub(crate) fn depth_storage_format(
    desc: &D3D12ResourceDesc,
    used_as_dsv: bool,
) -> Option<PixelFormat> {
    match classify_alias_resource(desc, used_as_dsv)? {
        (AliasAspect::Depth, texel_width) => Some(storage_format_for_depth(texel_width)),
        (AliasAspect::Color, _) => None,
    }
}

fn companion_desc(
    res: &ResourceState,
    depth_aliases: &DepthColorAliasTracker,
) -> Option<D3D12ResourceDesc> {
    let shares_depth_image = || {
        res.gpu_image
            .is_some_and(|image| depth_aliases.aspect(image) == Some(AliasAspect::Depth))
    };
    let used_as_dsv = res.backing_flags.used_as_dsv() || shares_depth_image();
    let format = depth_storage_format(&res.desc, used_as_dsv)?;
    Some(D3D12ResourceDesc {
        format: encode_dxgi_format(format),
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..res.desc
    })
}

#[must_use]
pub(crate) fn storage_image_resource(tables: &ObjectTables, resource_handle: u64) -> u64 {
    tables
        .resources
        .get(&resource_handle)
        .and_then(|res| tables.devices.get(&res.device_handle))
        .and_then(|dev| dev.storage_companions.companion_of(resource_handle))
        .unwrap_or(resource_handle)
}

#[must_use]
pub(crate) fn resolve_bound_image(
    tables: &ObjectTables,
    resource_handle: u64,
    is_uav: bool,
    view: Option<ImageViewSpec>,
) -> Option<(ImageHandle, Option<ImageViewSpec>)> {
    let bound = if is_uav {
        let resolved = storage_image_resource(tables, resource_handle);
        if resolved == resource_handle && needs_storage_companion(tables, resource_handle) {
            return None;
        }
        resolved
    } else {
        resource_handle
    };
    let image = tables.resources.get(&bound)?.gpu_image?;
    let view = view.map(|spec| {
        let spec = if is_uav {
            spec.with_identity_swizzle()
        } else {
            spec
        };
        if bound != resource_handle && spec.format.is_depth_stencil() {
            ImageViewSpec {
                format: PixelFormat::Unknown,
                ..spec
            }
        } else {
            spec
        }
    });
    Some((image, view))
}

fn required_companion(
    tables: &ObjectTables,
    resource_handle: u64,
) -> Option<(u64, D3D12ResourceDesc)> {
    let res = tables.resources.get(&resource_handle)?;
    let dev = tables.devices.get(&res.device_handle)?;
    Some((res.device_handle, companion_desc(res, &dev.depth_aliases)?))
}

#[must_use]
pub(crate) fn needs_storage_companion(tables: &ObjectTables, resource_handle: u64) -> bool {
    required_companion(tables, resource_handle).is_some()
}

#[must_use]
pub(crate) const fn is_uav_only_raw_storage_resource(res: &ResourceState) -> bool {
    let required =
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
    (res.desc.flags & required) == required
}

#[must_use]
pub(crate) fn can_bind_color_image_as_storage(
    res: &ResourceState,
    depth_aliases: &DepthColorAliasTracker,
) -> bool {
    (res.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0
        && res.gpu_image_usage.contains(ImageUsageFlags::STORAGE)
        && companion_desc(res, depth_aliases).is_none()
}

pub(crate) fn ensure_storage_companion(
    services: &D3D12XServices,
    tables: &mut ObjectTables,
    resource_handle: u64,
) -> Option<u64> {
    let (device_handle, desc) = required_companion(tables, resource_handle)?;
    if let Some(dev) = tables.devices.get(&device_handle) {
        if let Some(existing) = dev.storage_companions.companion_of(resource_handle) {
            return Some(existing);
        }
        if dev.storage_companions.has_failed(resource_handle) {
            return None;
        }
    }
    match create_companion_resource(services, tables, resource_handle, desc) {
        Ok(companion) => {
            if let Some(dev) = tables.devices.get_mut(&device_handle) {
                dev.storage_companions.insert(resource_handle, companion);
            }
            mark_resource_heap_slots_dirty(tables, device_handle, resource_handle);
            Some(companion)
        }
        Err(err) => {
            if let Some(dev) = tables.devices.get_mut(&device_handle)
                && dev.storage_companions.mark_failed(resource_handle)
            {
                eprintln!(
                    "uvr-hle-d3d12x: storage companion creation skipped for resource 0x{resource_handle:x}: {err}"
                );
            }
            None
        }
    }
}
