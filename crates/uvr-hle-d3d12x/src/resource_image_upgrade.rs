// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    GfxError, GraphicsDevice, ImageCopyOp, ImageHandle, ImageUsageFlags, QueueRole, RecordedGpuOp,
    SubmissionTicket,
};

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12ResourceDesc,
    effective_mip_levels,
};
use crate::error::D3D12XError;
use crate::resource_heap_sync::{
    mark_resource_heap_slots_dirty, retire_gpu_handle_from_resource_heaps,
};
use crate::resource_image::{
    BackingCreateOutcome, ImageCommitOutcome, ImageUsageHints, MaterializeStep,
    create_backing_gpu_image, destroy_backing_gpu, find_compatible_materialized_image,
    image_desc_from_d3d12, release_image_ref, retain_image_ref, sibling_image_usage_flags,
};
use crate::resource_image_adopt::{AdoptedImage, adopt_image_backing};
use crate::resource_subresource::mip_dimensions;
use crate::state::{D3D12XInner, ObjectTables, ResourceState};
use crate::uma_image_sync::mark_cpu_dirty_image;

pub(crate) struct ImageUpgradePlan {
    pub device_handle: u64,
    pub gpu_device: Arc<dyn GraphicsDevice>,
    pub old_image: ImageHandle,
    pub old_content_version: u64,
    pub desc: D3D12ResourceDesc,
    pub hints: ImageUsageHints,
    pub required_usage: ImageUsageFlags,
    pub copy_old_contents: bool,
}

#[must_use]
pub(crate) fn resource_needs_image_upgrade(res: &ResourceState) -> bool {
    if res.gpu_image.is_none() || res.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return false;
    }
    let hints = ImageUsageHints::from_resource(&res.desc, res.backing_flags);
    if !hints.rtv && !hints.dsv && !hints.uav {
        return false;
    }
    image_desc_from_d3d12(&res.desc, hints)
        .is_some_and(|required| !res.gpu_image_usage.contains(required.usage))
}

#[must_use]
pub(crate) fn image_upgrade_hints(
    tables: &ObjectTables,
    device_handle: u64,
    resource_handle: u64,
    old_image: ImageHandle,
    gpu_va: u64,
    desc: &D3D12ResourceDesc,
    own_hints: ImageUsageHints,
) -> ImageUsageHints {
    let mut hints = own_hints;
    for r in tables.resources.values() {
        if r.device_handle == device_handle && r.gpu_image == Some(old_image) {
            hints = hints.union(ImageUsageHints::from_resource(&r.desc, r.backing_flags));
        }
    }
    hints.union(sibling_image_usage_flags(
        tables,
        device_handle,
        resource_handle,
        gpu_va,
        desc,
        hints.dsv,
    ))
}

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

#[derive(Clone, Copy)]
pub(crate) struct ImageUpgradeCommit {
    pub resource_handle: u64,
    pub device_handle: u64,
    pub old_image: ImageHandle,
    pub old_content_version: u64,
    pub required_usage: ImageUsageFlags,
    pub copied_gpu_contents: bool,
}

fn attach_resource_to_image(
    tables: &mut ObjectTables,
    device_handle: u64,
    resource_handle: u64,
    img: ImageHandle,
    usage: ImageUsageFlags,
) {
    let mark_dirty = tables.resources.get_mut(&resource_handle).is_some_and(|r| {
        r.gpu_image = Some(img);
        r.gpu_image_usage = usage;
        r.backing_flags.take_pending_cpu_image_dirty()
    });
    if mark_dirty {
        mark_cpu_dirty_image(tables, device_handle, img);
    }
    mark_resource_heap_slots_dirty(tables, device_handle, resource_handle);
}

fn handle_missing_old_holders(
    tables: &mut ObjectTables,
    commit: ImageUpgradeCommit,
    res_va: u64,
    res_desc: &D3D12ResourceDesc,
    res_dsv: bool,
    new_img: ImageHandle,
    new_usage: ImageUsageFlags,
) -> ImageCommitOutcome {
    if res_va != 0
        && let Some((other_img, other_usage)) = find_compatible_materialized_image(
            tables,
            commit.device_handle,
            commit.resource_handle,
            res_va,
            res_desc,
            res_dsv,
        )
    {
        return if other_usage.contains(commit.required_usage)
            && let Some(retained) = retain_image_ref(tables, commit.device_handle, other_img)
        {
            attach_resource_to_image(
                tables,
                commit.device_handle,
                commit.resource_handle,
                retained,
                other_usage,
            );
            ImageCommitOutcome::Done {
                discard: Some(new_img),
            }
        } else {
            ImageCommitOutcome::Retry { discard: new_img }
        };
    }
    if !tables.devices.contains_key(&commit.device_handle) {
        return ImageCommitOutcome::Done {
            discard: Some(new_img),
        };
    }
    adopt_image_backing(
        tables,
        AdoptedImage {
            device_handle: commit.device_handle,
            resource_handle: commit.resource_handle,
            image: new_img,
            refcount: 1,
            used_as_dsv: res_dsv,
        },
    );
    if commit.copied_gpu_contents
        && let Some(dev) = tables.devices.get_mut(&commit.device_handle)
    {
        dev.depth_aliases
            .inherit_contents(commit.old_image, new_img);
        dev.depth_aliases
            .set_content_version(new_img, commit.old_content_version);
        dev.image_sync.entry(new_img).or_default().gpu_written = true;
    }
    attach_resource_to_image(
        tables,
        commit.device_handle,
        commit.resource_handle,
        new_img,
        new_usage,
    );
    ImageCommitOutcome::Done { discard: None }
}

fn apply_image_upgrade(
    tables: &mut ObjectTables,
    commit: ImageUpgradeCommit,
    old_holders: &[u64],
    attach_self: bool,
    new_img: ImageHandle,
    new_usage: ImageUsageFlags,
) -> ImageCommitOutcome {
    let Some(dev) = tables.devices.get(&commit.device_handle) else {
        return ImageCommitOutcome::Done {
            discard: Some(new_img),
        };
    };
    let (old_was_gpu_written, old_cpu_dirty, old_had_uma_digest) = dev
        .image_sync
        .get(&commit.old_image)
        .map_or((false, false, false), |s| {
            (
                s.gpu_written,
                s.cpu_image_dirty,
                s.last_uma_image_digest.is_some(),
            )
        });
    if old_was_gpu_written && !commit.copied_gpu_contents {
        return ImageCommitOutcome::Retry { discard: new_img };
    }

    let mut explicit_cpu_dirty = old_cpu_dirty;
    let mut any_uma_backed = false;
    let mut update_res = |res_h: u64| {
        if let Some(res) = tables.resources.get_mut(&res_h) {
            res.gpu_image = Some(new_img);
            res.gpu_image_usage = new_usage;
            if res.backing_flags.take_pending_cpu_image_dirty() {
                explicit_cpu_dirty = true;
            }
            if res.is_uma_backed {
                any_uma_backed = true;
            }
        }
    };
    for &res_h in old_holders {
        update_res(res_h);
    }
    if attach_self {
        update_res(commit.resource_handle);
    }
    for &res_h in old_holders {
        mark_resource_heap_slots_dirty(tables, commit.device_handle, res_h);
    }
    if attach_self {
        mark_resource_heap_slots_dirty(tables, commit.device_handle, commit.resource_handle);
    }

    let old_holder_count = old_holders.len();
    let new_refcount = old_holder_count + usize::from(attach_self);
    let preserved_gpu_contents = old_was_gpu_written || commit.copied_gpu_contents;
    let mut destroy_old = None;
    let used_as_dsv = old_holders
        .iter()
        .chain([&commit.resource_handle])
        .filter_map(|res_h| tables.resources.get(res_h))
        .any(|res| res.backing_flags.used_as_dsv());
    adopt_image_backing(
        tables,
        AdoptedImage {
            device_handle: commit.device_handle,
            resource_handle: commit.resource_handle,
            image: new_img,
            refcount: new_refcount,
            used_as_dsv,
        },
    );
    if let Some(dev) = tables.devices.get_mut(&commit.device_handle) {
        if preserved_gpu_contents {
            dev.depth_aliases
                .inherit_contents(commit.old_image, new_img);
            dev.depth_aliases
                .set_content_version(new_img, commit.old_content_version);
        }
        for _ in 0..old_holder_count {
            if release_image_ref(dev, commit.old_image) {
                destroy_old = Some(commit.old_image);
            }
        }
        if preserved_gpu_contents {
            dev.image_sync.entry(new_img).or_default().gpu_written = true;
        }
    }
    if let Some(old_img) = destroy_old
        && let Some(gpu_dev) = tables.gpu_device_for(commit.device_handle)
    {
        retire_gpu_handle_from_resource_heaps(
            tables,
            commit.device_handle,
            gpu_dev.as_ref(),
            None,
            Some(old_img),
        );
    }
    let implicit_uma_upload = !preserved_gpu_contents && (old_had_uma_digest || any_uma_backed);
    if explicit_cpu_dirty || implicit_uma_upload {
        mark_cpu_dirty_image(tables, commit.device_handle, new_img);
    }
    ImageCommitOutcome::Done {
        discard: destroy_old,
    }
}

pub(crate) fn commit_image_upgrade(
    tables: &mut ObjectTables,
    commit: ImageUpgradeCommit,
    created: BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>,
) -> ImageCommitOutcome {
    let (new_img, new_usage) = match created {
        BackingCreateOutcome::Created(pair) => pair,
        BackingCreateOutcome::PermanentFailure => {
            if let Some(res) = tables.resources.get_mut(&commit.resource_handle) {
                res.backing_flags.set_backing_failed();
            }
            return ImageCommitOutcome::Done { discard: None };
        }
        BackingCreateOutcome::TransientFailure => {
            return ImageCommitOutcome::Done { discard: None };
        }
    };

    let Some(res) = tables.resources.get(&commit.resource_handle) else {
        return ImageCommitOutcome::Done {
            discard: Some(new_img),
        };
    };
    let (attach_self, res_va, res_desc, res_dsv) = match res.gpu_image {
        Some(img) => {
            if res.gpu_image_usage.contains(commit.required_usage) {
                return ImageCommitOutcome::Done {
                    discard: Some(new_img),
                };
            }
            if img != commit.old_image {
                return ImageCommitOutcome::Retry { discard: new_img };
            }
            (false, res.gpu_va, res.desc, res.backing_flags.used_as_dsv())
        }
        None => (true, res.gpu_va, res.desc, res.backing_flags.used_as_dsv()),
    };

    let old_holders: Vec<u64> = tables
        .resources
        .iter()
        .filter_map(|(&res_h, r)| {
            (r.device_handle == commit.device_handle && r.gpu_image == Some(commit.old_image))
                .then_some(res_h)
        })
        .collect();
    if old_holders.is_empty() {
        if !attach_self {
            return ImageCommitOutcome::Done {
                discard: Some(new_img),
            };
        }
        return handle_missing_old_holders(
            tables, commit, res_va, &res_desc, res_dsv, new_img, new_usage,
        );
    }

    if attach_self
        && let Some(existing_usage) = tables
            .resources
            .get(&old_holders[0])
            .map(|r| r.gpu_image_usage)
            .filter(|usage| usage.contains(commit.required_usage))
    {
        return if let Some(retained) =
            retain_image_ref(tables, commit.device_handle, commit.old_image)
        {
            attach_resource_to_image(
                tables,
                commit.device_handle,
                commit.resource_handle,
                retained,
                existing_usage,
            );
            ImageCommitOutcome::Done {
                discard: Some(new_img),
            }
        } else {
            ImageCommitOutcome::Retry { discard: new_img }
        };
    }

    apply_image_upgrade(
        tables,
        commit,
        &old_holders,
        attach_self,
        new_img,
        new_usage,
    )
}

pub(crate) fn execute_image_upgrade(
    inner: &D3D12XInner,
    resource_handle: u64,
    plan: &ImageUpgradePlan,
) -> Result<MaterializeStep, D3D12XError> {
    let outcome = create_backing_gpu_image(
        &inner.services,
        Some(&plan.gpu_device),
        &plan.desc,
        plan.hints,
    );
    let copy_ticket = if plan.copy_old_contents
        && let BackingCreateOutcome::Created((new_img, _)) = outcome
    {
        match copy_upgraded_image_contents(&plan.gpu_device, plan.old_image, new_img, &plan.desc) {
            Ok(ticket) => Some(ticket),
            Err(err) => {
                destroy_backing_gpu(Some(&plan.gpu_device), None, Some(new_img));
                return Err(D3D12XError::from(err));
            }
        }
    } else {
        None
    };
    let commit = ImageUpgradeCommit {
        resource_handle,
        device_handle: plan.device_handle,
        old_image: plan.old_image,
        old_content_version: plan.old_content_version,
        required_usage: plan.required_usage,
        copied_gpu_contents: copy_ticket.is_some(),
    };
    let commit_outcome = match inner.tables.commit_image_upgrade(commit, outcome) {
        Ok(commit_outcome) => commit_outcome,
        Err(err) => {
            if let BackingCreateOutcome::Created((img, _)) = outcome {
                destroy_backing_gpu(Some(&plan.gpu_device), None, Some(img));
            }
            return Err(err);
        }
    };
    match commit_outcome {
        ImageCommitOutcome::Done { discard } => {
            destroy_backing_gpu(Some(&plan.gpu_device), None, discard);
            Ok(MaterializeStep::Done)
        }
        ImageCommitOutcome::Retry { discard } => {
            destroy_backing_gpu(Some(&plan.gpu_device), None, Some(discard));
            Ok(MaterializeStep::Retry)
        }
    }
}
