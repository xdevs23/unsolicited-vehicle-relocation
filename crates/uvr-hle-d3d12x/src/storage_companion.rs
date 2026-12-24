// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};

use uvr_gfx_core::{ImageHandle, ImageUsageFlags, PixelFormat};

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
    D3D12ResourceDesc,
};
use crate::depth_color_alias::{
    AliasAspect, DepthColorAliasTracker, DepthTexelWidth, classify_alias_resource,
};
use crate::device_resources::{CompanionBacking, create_companion_resource};
use crate::pso_enums::{decode_dxgi_format, encode_dxgi_format};
use crate::resource_heap_sync::mark_resource_heap_slots_dirty;
use crate::state::{ObjectTables, ResourceState, evict_map_key, evict_set_key};
use crate::state_services::D3D12XServices;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompanionPlane {
    Depth,
    Stencil,
}

#[derive(Default)]
pub struct StorageCompanionMap {
    owner_to_companion: HashMap<(u64, CompanionPlane), u64>,
    companion_to_owner: HashMap<u64, u64>,
    failed_owners: HashSet<(u64, CompanionPlane)>,
    uncleared_stencil: Vec<ImageHandle>,
}

impl StorageCompanionMap {
    const PLANES: [CompanionPlane; 2] = [CompanionPlane::Depth, CompanionPlane::Stencil];

    #[must_use]
    pub fn companion_of(&self, owner: u64, plane: CompanionPlane) -> Option<u64> {
        self.owner_to_companion.get(&(owner, plane)).copied()
    }

    #[must_use]
    pub fn owner_of(&self, companion: u64) -> Option<u64> {
        self.companion_to_owner.get(&companion).copied()
    }

    #[must_use]
    pub fn is_stencil_companion(&self, companion: u64) -> bool {
        self.owner_of(companion).is_some_and(|owner| {
            self.companion_of(owner, CompanionPlane::Stencil) == Some(companion)
        })
    }

    #[must_use]
    pub fn has_failed(&self, owner: u64, plane: CompanionPlane) -> bool {
        self.failed_owners.contains(&(owner, plane))
    }

    pub fn insert(&mut self, owner: u64, plane: CompanionPlane, companion: u64) {
        evict_set_key(&mut self.failed_owners, &(owner, plane));
        self.owner_to_companion
            .extend([((owner, plane), companion)]);
        self.companion_to_owner.extend([(companion, owner)]);
    }

    pub fn mark_failed(&mut self, owner: u64, plane: CompanionPlane) -> bool {
        self.failed_owners.insert((owner, plane))
    }

    pub fn remove_owner(&mut self, owner: u64) -> Vec<u64> {
        let mut removed = Vec::new();
        for plane in Self::PLANES {
            evict_set_key(&mut self.failed_owners, &(owner, plane));
            if let Some(companion) = self.owner_to_companion.remove(&(owner, plane)) {
                evict_map_key(&mut self.companion_to_owner, &companion);
                removed.push(companion);
            }
        }
        removed
    }

    pub fn drain_companions(&mut self) -> Vec<u64> {
        self.companion_to_owner.clear();
        self.failed_owners.clear();
        self.uncleared_stencil.clear();
        self.owner_to_companion.drain().map(|(_, c)| c).collect()
    }

    #[must_use]
    pub(crate) fn has_uncleared_stencil(&self) -> bool {
        !self.uncleared_stencil.is_empty()
    }

    pub(crate) fn mark_uncleared_stencil(&mut self, image: ImageHandle) {
        if !self.uncleared_stencil.contains(&image) {
            self.uncleared_stencil.push(image);
        }
    }

    pub(crate) fn forget_uncleared_stencil_image(&mut self, image: ImageHandle) {
        self.uncleared_stencil.retain(|&held| held != image);
    }

    pub(crate) fn claim_uncleared_stencil(
        &mut self,
        referenced: &HashSet<ImageHandle>,
    ) -> Vec<ImageHandle> {
        let mut claimed = Vec::new();
        self.uncleared_stencil.retain(|&image| {
            if referenced.contains(&image) {
                claimed.push(image);
                false
            } else {
                true
            }
        });
        claimed
    }

    pub(crate) fn restore_uncleared_stencil(
        &mut self,
        images: &[ImageHandle],
        is_live: impl Fn(ImageHandle) -> bool,
    ) {
        for &image in images {
            if is_live(image) && !self.uncleared_stencil.contains(&image) {
                self.uncleared_stencil.push(image);
            }
        }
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

fn stencil_companion_desc(res: &ResourceState) -> Option<D3D12ResourceDesc> {
    let is_single_sampled_2d =
        res.desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && res.desc.sample_desc.count <= 1;
    (is_single_sampled_2d && has_split_stencil_plane(res)).then_some(D3D12ResourceDesc {
        format: encode_dxgi_format(PixelFormat::R8Uint),
        flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..res.desc
    })
}

#[must_use]
pub(crate) fn has_split_stencil_plane(res: &ResourceState) -> bool {
    decode_dxgi_format(res.desc.format) == PixelFormat::D16UnormS8Uint
}

#[must_use]
pub(crate) fn viewed_plane(
    tables: &ObjectTables,
    resource_handle: u64,
    view_format: Option<PixelFormat>,
) -> CompanionPlane {
    let views_stencil = view_format
        .is_some_and(|format| format == PixelFormat::R8Uint || format.is_stencil_plane_view());
    if views_stencil
        && tables
            .resources
            .get(&resource_handle)
            .is_some_and(has_split_stencil_plane)
    {
        CompanionPlane::Stencil
    } else {
        CompanionPlane::Depth
    }
}

#[must_use]
pub(crate) fn companion_resource(
    tables: &ObjectTables,
    resource_handle: u64,
    plane: CompanionPlane,
) -> Option<u64> {
    let res = tables.resources.get(&resource_handle)?;
    tables
        .devices
        .get(&res.device_handle)?
        .storage_companions
        .companion_of(resource_handle, plane)
}

#[must_use]
pub(crate) fn storage_image_resource(
    tables: &ObjectTables,
    resource_handle: u64,
    view_format: Option<PixelFormat>,
) -> u64 {
    let plane = viewed_plane(tables, resource_handle, view_format);
    companion_resource(tables, resource_handle, plane).unwrap_or(resource_handle)
}

fn required_companion(
    tables: &ObjectTables,
    resource_handle: u64,
    plane: CompanionPlane,
) -> Option<(u64, D3D12ResourceDesc)> {
    let res = tables.resources.get(&resource_handle)?;
    let dev = tables.devices.get(&res.device_handle)?;
    let desc = match plane {
        CompanionPlane::Depth => companion_desc(res, &dev.depth_aliases)?,
        CompanionPlane::Stencil => stencil_companion_desc(res)?,
    };
    Some((res.device_handle, desc))
}

#[must_use]
pub(crate) fn needs_storage_companion(
    tables: &ObjectTables,
    resource_handle: u64,
    plane: CompanionPlane,
) -> bool {
    required_companion(tables, resource_handle, plane).is_some()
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
    plane: CompanionPlane,
) -> Option<u64> {
    let (device_handle, desc) = required_companion(tables, resource_handle, plane)?;
    if let Some(dev) = tables.devices.get(&device_handle) {
        if let Some(existing) = dev.storage_companions.companion_of(resource_handle, plane) {
            return Some(existing);
        }
        if dev.storage_companions.has_failed(resource_handle, plane) {
            return None;
        }
    }
    let backing = match plane {
        CompanionPlane::Depth => CompanionBacking::OwnerMemory,
        CompanionPlane::Stencil => CompanionBacking::GpuOnly,
    };
    match create_companion_resource(services, tables, resource_handle, desc, backing) {
        Ok(companion) => {
            let pair = if plane == CompanionPlane::Stencil {
                tables
                    .resources
                    .get(&resource_handle)
                    .and_then(|r| r.gpu_image)
                    .zip(tables.resources.get(&companion).and_then(|r| r.gpu_image))
            } else {
                None
            };
            if let Some(dev) = tables.devices.get_mut(&device_handle) {
                dev.storage_companions
                    .insert(resource_handle, plane, companion);
                if let Some((dsv_img, comp_img)) = pair {
                    dev.image_tracking
                        .stencil_aliases
                        .pair_companion(dsv_img, comp_img);
                }
            }
            mark_resource_heap_slots_dirty(tables, device_handle, resource_handle);
            Some(companion)
        }
        Err(err) => {
            if let Some(dev) = tables.devices.get_mut(&device_handle)
                && dev.storage_companions.mark_failed(resource_handle, plane)
            {
                eprintln!(
                    "uvr-hle-d3d12x: {plane:?} storage companion creation skipped for resource 0x{resource_handle:x}: {err}"
                );
            }
            None
        }
    }
}
