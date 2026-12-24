// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{ImageHandle, ImageUsageFlags};

use super::{AdoptedImage, adopt_image_backing};
use crate::abi::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
use crate::depth_color_alias::AliasAspect;
use crate::image_binding_resolve::resolve_bound_image_with_overlay;
use crate::release::remove_resource;
use crate::resource_image::{BackingCreateOutcome, ImageCommitOutcome};
use crate::resource_image_upgrade::{ImageUpgradeCommit, commit_image_upgrade};
use crate::storage_companion::{CompanionPlane, ensure_storage_companion};
use crate::tests::direct::DirectTables;
use crate::tests::ptr_u64;
use crate::tests::render_present_tests::tex2d_desc;
use crate::uma_image_sync::{
    commit_gpu_written_images, is_pending_uma_image_resource, mark_cpu_dirty_image,
};

const SHARED_VA: u64 = 0x0000_0800_0000_0000;

struct AdoptRig {
    dt: DirectTables,
    dev: u64,
}

impl AdoptRig {
    fn adopt(&mut self, format: u32, image_id: u64, used_as_dsv: bool) -> (u64, ImageHandle) {
        let desc = tex2d_desc(64, 32, format, 0);
        let mut out = 0u64;
        let dev = uvr_runtime_core::CreatedComObject {
            iface_id: uvr_bridge_abi::ComInterfaceId::D3D12Device.as_u32(),
            handle: self.dev,
            out_arg_index: 3,
            flags: 0,
        };
        let args = [
            SHARED_VA,
            ptr_u64(&raw const desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ];
        let resource_handle = self.dt.create_com_obj(dev, 133, &args).handle;
        let Some(id) = NonZeroU64::new(image_id) else {
            panic!("image id must be non-zero");
        };
        let image = ImageHandle::new(id);
        adopt_image_backing(
            &mut self.dt.tables,
            AdoptedImage {
                device_handle: self.dev,
                resource_handle,
                image,
                refcount: 1,
                used_as_dsv,
            },
        );
        if let Some(res) = self.dt.tables.resources.get_mut(&resource_handle) {
            res.gpu_image = Some(image);
        }
        (resource_handle, image)
    }

    fn is_pending_guest_upload(&self, resource_handle: u64) -> bool {
        let (Some(res), Some(dev)) = (
            self.dt.tables.resources.get(&resource_handle),
            self.dt.tables.devices.get(&self.dev),
        ) else {
            panic!("resource and device must exist");
        };
        is_pending_uma_image_resource(res, &dev.image_sync)
    }
}

fn rig() -> AdoptRig {
    let mut dt = DirectTables::new();
    let dev = dt.create_device(None, None).handle;
    AdoptRig { dt, dev }
}

#[test]
fn sampled_sibling_of_gpu_written_depth_never_uploads_guest_memory() {
    for sibling_exists_before_write in [true, false] {
        let mut rig = rig();
        let (_, depth) = rig.adopt(118, 1, false);
        let early = sibling_exists_before_write.then(|| rig.adopt(56, 2, false).0);
        if let Some(sampled) = early {
            assert!(rig.is_pending_guest_upload(sampled));
        }
        commit_gpu_written_images(&mut rig.dt.tables, rig.dev, &[depth], &[depth], &[]);
        let sampled = early.unwrap_or_else(|| rig.adopt(56, 2, false).0);
        assert!(!rig.is_pending_guest_upload(sampled));
    }

    for sibling_exists_before_draw in [true, false] {
        let mut rig = rig();
        let (_, depth) = rig.adopt(118, 1, false);
        let early = sibling_exists_before_draw.then(|| rig.adopt(56, 2, false).0);
        if let Some(sampled) = early {
            assert!(rig.is_pending_guest_upload(sampled));
        }
        commit_gpu_written_images(&mut rig.dt.tables, rig.dev, &[depth], &[], &[]);
        let sampled = early.unwrap_or_else(|| rig.adopt(56, 2, false).0);
        assert!(rig.is_pending_guest_upload(sampled));
    }
}

#[test]
fn typeless_image_joins_the_depth_side_when_any_holder_binds_it_as_depth() {
    let mut rig = rig();
    let (_, color) = rig.adopt(53, 1, false);
    let (_, depth) = rig.adopt(53, 2, true);
    let Some(dev) = rig.dt.tables.devices.get(&rig.dev) else {
        panic!("device must exist");
    };
    assert_eq!(dev.depth_aliases.aspect(color), Some(AliasAspect::Color));
    assert_eq!(dev.depth_aliases.aspect(depth), Some(AliasAspect::Depth));
    assert!(dev.depth_aliases.is_in_paired_group(color));
}

#[test]
fn missing_old_holders_image_upgrade_inherits_prior_alias_version() {
    let mut rig = rig();
    let (old_color_res, old_color) = rig.adopt(56, 1, false);
    let (_, depth) = rig.adopt(118, 2, true);
    let desc = tex2d_desc(64, 32, 56, 0);
    let mut out = 0u64;
    let dev_obj = uvr_runtime_core::CreatedComObject {
        iface_id: uvr_bridge_abi::ComInterfaceId::D3D12Device.as_u32(),
        handle: rig.dev,
        out_arg_index: 3,
        flags: 0,
    };
    let args = [
        SHARED_VA,
        ptr_u64(&raw const desc),
        0,
        0,
        0,
        ptr_u64(&raw mut out),
    ];
    let new_color_res = rig.dt.create_com_obj(dev_obj, 133, &args).handle;

    let Some(dev) = rig.dt.tables.devices.get_mut(&rig.dev) else {
        panic!("device must exist");
    };
    dev.depth_aliases.plan_write(old_color);
    assert!(!dev.depth_aliases.finish_plan().is_empty());
    let old_content_version = dev.depth_aliases.content_version(old_color).unwrap_or(0);
    assert!(old_content_version > 0);

    drop(remove_resource(&mut rig.dt.tables, old_color_res));
    assert_eq!(
        rig.dt
            .tables
            .devices
            .get(&rig.dev)
            .and_then(|dev| dev.depth_aliases.content_version(old_color)),
        None
    );

    let Some(new_id) = NonZeroU64::new(3) else {
        panic!("image id must be non-zero");
    };
    let new_color = ImageHandle::new(new_id);
    let outcome = commit_image_upgrade(
        &mut rig.dt.tables,
        ImageUpgradeCommit {
            resource_handle: new_color_res,
            device_handle: rig.dev,
            old_image: old_color,
            old_content_version,
            old_stencil_version: 0,
            required_usage: ImageUsageFlags::STORAGE,
            copied_gpu_contents: true,
        },
        BackingCreateOutcome::Created((new_color, ImageUsageFlags::STORAGE)),
    );
    assert_eq!(outcome, ImageCommitOutcome::Done { discard: None });
    let Some(dev) = rig.dt.tables.devices.get_mut(&rig.dev) else {
        panic!("device must exist");
    };
    assert_eq!(dev.depth_aliases.plan_refresh(new_color), None);
    assert_eq!(dev.depth_aliases.plan_refresh(depth), Some(new_color));
}

#[test]
fn refreshed_image_commit_never_wipes_sibling_cpu_dirty_or_marks_sibling_gpu_written() {
    let mut rig = rig();
    let (color_res, color) = rig.adopt(56, 1, false);
    let (_, depth) = rig.adopt(118, 2, true);
    mark_cpu_dirty_image(&mut rig.dt.tables, rig.dev, color);

    commit_gpu_written_images(&mut rig.dt.tables, rig.dev, &[depth], &[], &[depth]);

    assert!(rig.is_pending_guest_upload(color_res));
    let sync = rig
        .dt
        .tables
        .devices
        .get(&rig.dev)
        .and_then(|dev| dev.image_sync.get(&color))
        .map(|s| (s.gpu_written, s.cpu_image_dirty));
    assert_eq!(sync, Some((false, true)));
}

#[test]
fn failed_companion_creation_drops_only_uav_binding_and_reverse_map_tracks_owner() {
    let mut rig = rig();
    let (depth_res, depth_img) = rig.adopt(118, 1, true);
    if let Some(res) = rig.dt.tables.resources.get_mut(&depth_res) {
        res.desc.flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    }
    let companion = ensure_storage_companion(
        &rig.dt.services,
        &mut rig.dt.tables,
        depth_res,
        CompanionPlane::Depth,
    );
    let Some(companion_res) = companion else {
        panic!("companion creation must succeed for valid depth resource");
    };
    let Some(dev) = rig.dt.tables.devices.get(&rig.dev) else {
        panic!("device must exist");
    };
    assert_eq!(
        dev.storage_companions.owner_of(companion_res),
        Some(depth_res)
    );
    assert_eq!(
        dev.storage_companions
            .companion_of(depth_res, CompanionPlane::Depth),
        Some(companion_res)
    );

    let (broken_res, _) = rig.adopt(118, 2, true);
    if let Some(res) = rig.dt.tables.resources.get_mut(&broken_res) {
        res.desc.width = 0;
    }
    assert_eq!(
        ensure_storage_companion(
            &rig.dt.services,
            &mut rig.dt.tables,
            broken_res,
            CompanionPlane::Depth
        ),
        None
    );
    assert_eq!(
        resolve_bound_image_with_overlay(&rig.dt.tables, broken_res, true, None, None),
        None
    );
    assert_eq!(
        resolve_bound_image_with_overlay(&rig.dt.tables, depth_res, false, None, None),
        Some((depth_img, None))
    );
}
