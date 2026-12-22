// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::{GfxError, GraphicsDevice, ImageDesc, ImageHandle, ImageUsageFlags};

use crate::abi::D3D12ResourceDesc;
use crate::error::D3D12XError;
use crate::resource_heap_sync::mark_resource_heap_slots_dirty;
use crate::resource_image::{
    BackingCreateOutcome, ImageUsageHints, MaterializeStep, destroy_backing_gpu,
    find_compatible_materialized_image, image_desc_from_d3d12, images_can_alias_with_dsv,
    is_permanent_backing_error, retain_image_ref,
};
use crate::resource_materialize::{commit_materialized_backing, ensure_resource_backing_gpu};
use crate::state::{D3D12XInner, ObjectTables};
use crate::uma_image_sync::mark_cpu_dirty_image;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageBatchCommitKind {
    Created(BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>),
    AliasOfLeader(BackingCreateOutcome<()>),
}

pub(crate) struct ImageBatchCommitEntry {
    pub(crate) resource_handle: u64,
    pub(crate) device_handle: u64,
    pub(crate) kind: ImageBatchCommitKind,
}

pub(crate) struct ImageBatchCommitOutcome {
    pub(crate) discard_images: Vec<ImageHandle>,
    pub(crate) retry_handles: Vec<u64>,
}

pub(super) struct PendingImageSpec {
    pub(super) resource_handle: u64,
    pub(super) device_handle: u64,
    pub(super) gpu_device: Arc<dyn GraphicsDevice>,
    pub(super) gpu_va: u64,
    pub(super) desc: D3D12ResourceDesc,
    pub(super) hints: ImageUsageHints,
}

struct ImageLeaderEntry {
    resource_handle: u64,
    device_handle: u64,
    desc: D3D12ResourceDesc,
    hints: ImageUsageHints,
    desc_idx: Option<(usize, ImageUsageFlags)>,
}

struct ImageFollowerEntry {
    resource_handle: u64,
    device_handle: u64,
    leader_idx: usize,
}

fn image_outcome_marker(
    outcome: BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>,
) -> BackingCreateOutcome<()> {
    match outcome {
        BackingCreateOutcome::Created(_) => BackingCreateOutcome::Created(()),
        BackingCreateOutcome::PermanentFailure => BackingCreateOutcome::PermanentFailure,
        BackingCreateOutcome::TransientFailure => BackingCreateOutcome::TransientFailure,
    }
}

fn commit_image_alias_follower(
    tables: &mut ObjectTables,
    resource_handle: u64,
    device_handle: u64,
    leader_outcome: BackingCreateOutcome<()>,
) -> bool {
    let Some((gpu_va, desc, own_hints)) = tables.resources.get(&resource_handle).and_then(|res| {
        if res.gpu_buffer.is_some()
            || res.gpu_image.is_some()
            || !tables.devices.contains_key(&device_handle)
        {
            return None;
        }
        Some((
            res.gpu_va,
            res.desc,
            ImageUsageHints::from_resource(&res.desc, res.backing_flags),
        ))
    }) else {
        return false;
    };

    match leader_outcome {
        BackingCreateOutcome::Created(()) => {
            if gpu_va == 0 {
                return true;
            }
            let Some(own_desc) = image_desc_from_d3d12(&desc, own_hints) else {
                if let Some(res) = tables.resources.get_mut(&resource_handle) {
                    res.backing_flags.set_backing_failed();
                }
                return false;
            };
            let Some((existing_img, existing_usage)) = find_compatible_materialized_image(
                tables,
                device_handle,
                resource_handle,
                gpu_va,
                &desc,
                own_hints.dsv,
            ) else {
                return true;
            };
            if !existing_usage.contains(own_desc.usage) {
                return true;
            }
            let Some(retained) = retain_image_ref(tables, device_handle, existing_img) else {
                return true;
            };
            let mark_dirty = tables.resources.get_mut(&resource_handle).is_some_and(|r| {
                r.gpu_image = Some(retained);
                r.gpu_image_usage = existing_usage;
                r.backing_flags.take_pending_cpu_image_dirty()
            });
            if mark_dirty {
                mark_cpu_dirty_image(tables, device_handle, retained);
            }
            mark_resource_heap_slots_dirty(tables, device_handle, resource_handle);
            false
        }
        BackingCreateOutcome::PermanentFailure => {
            if let Some(res) = tables.resources.get_mut(&resource_handle) {
                res.backing_flags.set_backing_failed();
            }
            false
        }
        BackingCreateOutcome::TransientFailure => false,
    }
}

pub(crate) fn commit_materialized_images(
    tables: &mut ObjectTables,
    entries: Vec<ImageBatchCommitEntry>,
) -> ImageBatchCommitOutcome {
    let mut discard_images = Vec::new();
    let mut retry_handles = Vec::new();
    for entry in entries {
        match entry.kind {
            ImageBatchCommitKind::Created(outcome) => {
                let (_, discard_img, step) = commit_materialized_backing(
                    tables,
                    entry.resource_handle,
                    entry.device_handle,
                    None,
                    Some(outcome),
                );
                if let Some(img) = discard_img {
                    discard_images.push(img);
                }
                if step == MaterializeStep::Retry {
                    retry_handles.push(entry.resource_handle);
                }
            }
            ImageBatchCommitKind::AliasOfLeader(leader_outcome) => {
                if commit_image_alias_follower(
                    tables,
                    entry.resource_handle,
                    entry.device_handle,
                    leader_outcome,
                ) {
                    retry_handles.push(entry.resource_handle);
                }
            }
        }
    }
    ImageBatchCommitOutcome {
        discard_images,
        retry_handles,
    }
}

fn create_image_batch_outcomes(
    inner: &D3D12XInner,
    gpu_device: &Arc<dyn GraphicsDevice>,
    descs: &[ImageDesc],
    dxgi_formats: &[u32],
) -> Result<Vec<BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>>, D3D12XError> {
    if descs.is_empty() {
        return Ok(Vec::new());
    }
    match gpu_device.create_images(descs) {
        Ok(results) => {
            if results.len() != descs.len() {
                let got = results.len();
                let expected = descs.len();
                for ih in results.into_iter().flatten() {
                    destroy_backing_gpu(Some(gpu_device), None, Some(ih));
                }
                eprintln!(
                    "uvr-hle-d3d12x: create_images contract violation: expected {expected} results, got {got}"
                );
                return Err(D3D12XError::from(GfxError::AllocatorStateCorrupted));
            }
            Ok(results
                .into_iter()
                .zip(descs.iter().zip(dxgi_formats.iter()))
                .map(|(res, (desc, &dxgi_format))| match res {
                    Ok(handle) => BackingCreateOutcome::Created((handle, desc.usage)),
                    Err(err) => {
                        if inner.services.should_log_image_format_failure(dxgi_format) {
                            eprintln!(
                                "uvr-hle-d3d12x: GPU image creation skipped for dxgi_format={dxgi_format} ({err})"
                            );
                        }
                        if is_permanent_backing_error(&err) {
                            BackingCreateOutcome::PermanentFailure
                        } else {
                            BackingCreateOutcome::TransientFailure
                        }
                    }
                })
                .collect())
        }
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: GPU batched image allocation fallback ({err})");
            let failure = if is_permanent_backing_error(&err) {
                BackingCreateOutcome::PermanentFailure
            } else {
                BackingCreateOutcome::TransientFailure
            };
            Ok(vec![failure; descs.len()])
        }
    }
}

pub(super) fn materialize_image_device_group(
    inner: &D3D12XInner,
    gpu_device: &Arc<dyn GraphicsDevice>,
    group: &[PendingImageSpec],
) -> Result<(), D3D12XError> {
    let mut leaders: Vec<ImageLeaderEntry> = Vec::with_capacity(group.len());
    let mut followers: Vec<ImageFollowerEntry> = Vec::new();
    let mut va_leaders: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
    let mut descs: Vec<ImageDesc> = Vec::with_capacity(group.len());
    let mut dxgi_formats: Vec<u32> = Vec::with_capacity(group.len());

    for item in group {
        if item.gpu_va != 0
            && let Some(bucket) = va_leaders.get(&(item.device_handle, item.gpu_va))
            && let Some(&leader_idx) = bucket.iter().find(|&&idx| {
                let leader = &leaders[idx];
                images_can_alias_with_dsv(
                    &leader.desc,
                    leader.hints.dsv,
                    &item.desc,
                    item.hints.dsv,
                )
            })
        {
            followers.push(ImageFollowerEntry {
                resource_handle: item.resource_handle,
                device_handle: item.device_handle,
                leader_idx,
            });
            continue;
        }
        let desc_idx = image_desc_from_d3d12(&item.desc, item.hints).map(|desc| {
            let idx = descs.len();
            let usage = desc.usage;
            descs.push(desc);
            dxgi_formats.push(item.desc.format);
            (idx, usage)
        });
        let leader_idx = leaders.len();
        leaders.push(ImageLeaderEntry {
            resource_handle: item.resource_handle,
            device_handle: item.device_handle,
            desc: item.desc,
            hints: item.hints,
            desc_idx,
        });
        if item.gpu_va != 0 {
            va_leaders
                .entry((item.device_handle, item.gpu_va))
                .or_default()
                .push(leader_idx);
        }
    }

    let created_outcomes = create_image_batch_outcomes(inner, gpu_device, &descs, &dxgi_formats)?;
    let mut leader_outcomes: Vec<BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>> =
        Vec::with_capacity(leaders.len());
    let mut created_handles: Vec<ImageHandle> = Vec::with_capacity(created_outcomes.len());
    let mut commit_entries: Vec<ImageBatchCommitEntry> =
        Vec::with_capacity(leaders.len() + followers.len());

    for leader in &leaders {
        let outcome = match leader.desc_idx {
            Some((idx, _)) => created_outcomes[idx],
            None => BackingCreateOutcome::PermanentFailure,
        };
        if let Some((ih, _)) = outcome.into_created() {
            created_handles.push(ih);
        }
        leader_outcomes.push(outcome);
        commit_entries.push(ImageBatchCommitEntry {
            resource_handle: leader.resource_handle,
            device_handle: leader.device_handle,
            kind: ImageBatchCommitKind::Created(outcome),
        });
    }

    for follower in followers {
        let leader_marker = image_outcome_marker(leader_outcomes[follower.leader_idx]);
        commit_entries.push(ImageBatchCommitEntry {
            resource_handle: follower.resource_handle,
            device_handle: follower.device_handle,
            kind: ImageBatchCommitKind::AliasOfLeader(leader_marker),
        });
    }

    let commit_outcome = match inner.tables.commit_materialized_images(commit_entries) {
        Ok(outcome) => outcome,
        Err(err) => {
            for ih in created_handles {
                destroy_backing_gpu(Some(gpu_device), None, Some(ih));
            }
            return Err(err);
        }
    };

    for discard_img in commit_outcome.discard_images {
        destroy_backing_gpu(Some(gpu_device), None, Some(discard_img));
    }
    for retry_handle in commit_outcome.retry_handles {
        ensure_resource_backing_gpu(inner, retry_handle)?;
    }
    Ok(())
}
