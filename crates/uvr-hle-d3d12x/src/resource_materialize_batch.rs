// SPDX-License-Identifier: MIT

#[path = "resource_materialize_batch_images.rs"]
mod images;

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::{BufferDesc, BufferHandle, GfxError, GraphicsDevice, ImageHandle, MemoryRole};

pub(crate) use self::images::{
    ImageBatchCommitEntry, ImageBatchCommitOutcome, commit_materialized_images,
};
use self::images::{PendingImageSpec, materialize_image_device_group};
use crate::abi::D3D12HeapProperties;
use crate::error::D3D12XError;
use crate::resource_image::{
    BackingCreateOutcome, MaterializeStep, backing_outcome_from_buffer_result,
    buffer_desc_for_backing, destroy_backing_gpu, is_permanent_backing_error, map_memory_role,
};
use crate::resource_materialize::{
    MaterializePlan, commit_materialized_backing, ensure_resource_backing_gpu,
    execute_materialize_plan, prepare_materialization, try_attach_aliased_placed_buffer,
};
use crate::state::{D3D12XInner, ObjectTables};

#[cfg(test)]
#[path = "tests_batch_materialize.rs"]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BufferBatchCommitKind {
    Created(BackingCreateOutcome<BufferHandle>),
    AliasOfLeader(BackingCreateOutcome<()>),
}

pub(crate) struct BufferBatchCommitEntry {
    pub(crate) resource_handle: u64,
    pub(crate) device_handle: u64,
    pub(crate) kind: BufferBatchCommitKind,
}

pub(crate) struct BufferBatchCommitOutcome {
    pub(crate) discard_buffers: Vec<BufferHandle>,
    pub(crate) retry_handles: Vec<u64>,
}

pub(crate) fn prepare_materializations(
    tables: &mut ObjectTables,
    resource_handles: &[u64],
) -> Vec<(u64, MaterializePlan)> {
    let mut plans = Vec::with_capacity(resource_handles.len());
    for &handle in resource_handles {
        plans.push((handle, prepare_materialization(tables, handle)));
    }
    plans
}

fn commit_alias_follower(
    tables: &mut ObjectTables,
    resource_handle: u64,
    device_handle: u64,
    leader_outcome: BackingCreateOutcome<()>,
) -> bool {
    let Some((is_placed, gpu_va, byte_size, role)) =
        tables.resources.get(&resource_handle).and_then(|res| {
            if res.gpu_buffer.is_some()
                || res.gpu_image.is_some()
                || !tables.devices.contains_key(&device_handle)
            {
                return None;
            }
            Some((
                res.is_placed,
                res.gpu_va,
                res.byte_size,
                map_memory_role(&res.heap_props),
            ))
        })
    else {
        return false;
    };

    match leader_outcome {
        BackingCreateOutcome::Created(()) => !try_attach_aliased_placed_buffer(
            tables,
            device_handle,
            resource_handle,
            is_placed,
            gpu_va,
            byte_size,
            role,
        ),
        BackingCreateOutcome::PermanentFailure => {
            if let Some(res) = tables.resources.get_mut(&resource_handle) {
                res.backing_flags.set_backing_failed();
            }
            false
        }
        BackingCreateOutcome::TransientFailure => false,
    }
}

pub(crate) fn commit_materialized_buffers(
    tables: &mut ObjectTables,
    entries: Vec<BufferBatchCommitEntry>,
) -> BufferBatchCommitOutcome {
    let mut discard_buffers = Vec::new();
    let mut retry_handles = Vec::new();
    for entry in entries {
        match entry.kind {
            BufferBatchCommitKind::Created(outcome) => {
                let (discard_buf, _, _) = commit_materialized_backing(
                    tables,
                    entry.resource_handle,
                    entry.device_handle,
                    Some(outcome),
                    None,
                );
                if let Some(buf) = discard_buf {
                    discard_buffers.push(buf);
                }
            }
            BufferBatchCommitKind::AliasOfLeader(leader_outcome) => {
                if commit_alias_follower(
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
    BufferBatchCommitOutcome {
        discard_buffers,
        retry_handles,
    }
}

struct PendingBufferSpec {
    resource_handle: u64,
    device_handle: u64,
    gpu_device: Arc<dyn GraphicsDevice>,
    byte_size: u64,
    heap_props: D3D12HeapProperties,
    is_placed: bool,
    gpu_va: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PlacedBufferAliasKey {
    device_handle: u64,
    gpu_va: u64,
    byte_size: u64,
    role: MemoryRole,
}

struct LeaderEntry {
    resource_handle: u64,
    device_handle: u64,
    desc_idx: Option<usize>,
}

struct FollowerEntry {
    resource_handle: u64,
    device_handle: u64,
    leader_idx: usize,
}

fn outcome_marker(outcome: BackingCreateOutcome<BufferHandle>) -> BackingCreateOutcome<()> {
    match outcome {
        BackingCreateOutcome::Created(_) => BackingCreateOutcome::Created(()),
        BackingCreateOutcome::PermanentFailure => BackingCreateOutcome::PermanentFailure,
        BackingCreateOutcome::TransientFailure => BackingCreateOutcome::TransientFailure,
    }
}

fn create_buffer_batch_outcomes(
    gpu_device: &Arc<dyn GraphicsDevice>,
    descs: &[BufferDesc],
) -> Result<Vec<BackingCreateOutcome<BufferHandle>>, D3D12XError> {
    if descs.is_empty() {
        return Ok(Vec::new());
    }
    match gpu_device.create_buffers(descs) {
        Ok(results) => {
            if results.len() != descs.len() {
                let got = results.len();
                let expected = descs.len();
                for bh in results.into_iter().flatten() {
                    destroy_backing_gpu(Some(gpu_device), Some(bh), None);
                }
                eprintln!(
                    "uvr-hle-d3d12x: create_buffers contract violation: expected {expected} results, got {got}"
                );
                return Err(D3D12XError::from(GfxError::AllocatorStateCorrupted));
            }
            Ok(results
                .into_iter()
                .map(backing_outcome_from_buffer_result)
                .collect())
        }
        Err(err) => {
            eprintln!("uvr-hle-d3d12x: GPU batched buffer allocation fallback ({err})");
            let failure = if is_permanent_backing_error(&err) {
                BackingCreateOutcome::PermanentFailure
            } else {
                BackingCreateOutcome::TransientFailure
            };
            Ok(vec![failure; descs.len()])
        }
    }
}

fn materialize_buffer_device_group(
    inner: &D3D12XInner,
    gpu_device: &Arc<dyn GraphicsDevice>,
    group: &[PendingBufferSpec],
) -> Result<(), D3D12XError> {
    let mut leaders: Vec<LeaderEntry> = Vec::with_capacity(group.len());
    let mut followers: Vec<FollowerEntry> = Vec::new();
    let mut alias_leaders: HashMap<PlacedBufferAliasKey, usize> = HashMap::new();
    let mut descs: Vec<BufferDesc> = Vec::with_capacity(group.len());

    for item in group {
        if item.is_placed && item.gpu_va != 0 {
            let key = PlacedBufferAliasKey {
                device_handle: item.device_handle,
                gpu_va: item.gpu_va,
                byte_size: item.byte_size,
                role: map_memory_role(&item.heap_props),
            };
            if let Some(&leader_idx) = alias_leaders.get(&key) {
                followers.push(FollowerEntry {
                    resource_handle: item.resource_handle,
                    device_handle: item.device_handle,
                    leader_idx,
                });
                continue;
            }
            let leader_idx = leaders.len();
            alias_leaders.extend([(key, leader_idx)]);
        }

        let desc_idx =
            buffer_desc_for_backing(gpu_device.as_ref(), item.byte_size, &item.heap_props).map(
                |desc| {
                    let idx = descs.len();
                    descs.push(desc);
                    idx
                },
            );
        leaders.push(LeaderEntry {
            resource_handle: item.resource_handle,
            device_handle: item.device_handle,
            desc_idx,
        });
    }

    let created_outcomes = create_buffer_batch_outcomes(gpu_device, &descs)?;
    let mut leader_outcomes: Vec<BackingCreateOutcome<BufferHandle>> =
        Vec::with_capacity(leaders.len());
    let mut created_handles: Vec<BufferHandle> = Vec::with_capacity(created_outcomes.len());
    let mut commit_entries: Vec<BufferBatchCommitEntry> =
        Vec::with_capacity(leaders.len() + followers.len());

    for leader in &leaders {
        let outcome = match leader.desc_idx {
            Some(idx) => created_outcomes[idx],
            None => BackingCreateOutcome::PermanentFailure,
        };
        if let Some(bh) = outcome.into_created() {
            created_handles.push(bh);
        }
        leader_outcomes.push(outcome);
        commit_entries.push(BufferBatchCommitEntry {
            resource_handle: leader.resource_handle,
            device_handle: leader.device_handle,
            kind: BufferBatchCommitKind::Created(outcome),
        });
    }

    for follower in followers {
        let leader_marker = outcome_marker(leader_outcomes[follower.leader_idx]);
        commit_entries.push(BufferBatchCommitEntry {
            resource_handle: follower.resource_handle,
            device_handle: follower.device_handle,
            kind: BufferBatchCommitKind::AliasOfLeader(leader_marker),
        });
    }

    let commit_outcome = match inner.tables.commit_materialized_buffers(commit_entries) {
        Ok(outcome) => outcome,
        Err(err) => {
            for bh in created_handles {
                destroy_backing_gpu(Some(gpu_device), Some(bh), None);
            }
            return Err(err);
        }
    };

    for discard_buf in commit_outcome.discard_buffers {
        destroy_backing_gpu(Some(gpu_device), Some(discard_buf), None);
    }
    for retry_handle in commit_outcome.retry_handles {
        ensure_resource_backing_gpu(inner, retry_handle)?;
    }
    Ok(())
}

pub(crate) fn materialize_resource_batch(
    inner: &D3D12XInner,
    pending: Vec<u64>,
) -> Result<(), D3D12XError> {
    let plans = inner.tables.prepare_materializations(pending)?;
    let mut buffer_specs: Vec<PendingBufferSpec> = Vec::new();
    let mut image_specs: Vec<PendingImageSpec> = Vec::new();
    let mut upgrade_plans: Vec<(u64, MaterializePlan)> = Vec::new();

    for (resource_handle, plan) in plans {
        match plan {
            MaterializePlan::AlreadyReady => {}
            MaterializePlan::CreateBuffer {
                device_handle,
                gpu_device,
                byte_size,
                heap_props,
                is_placed,
                gpu_va,
            } => {
                buffer_specs.push(PendingBufferSpec {
                    resource_handle,
                    device_handle,
                    gpu_device,
                    byte_size,
                    heap_props,
                    is_placed,
                    gpu_va,
                });
            }
            MaterializePlan::CreateImage {
                device_handle,
                gpu_device,
                gpu_va,
                desc,
                hints,
            } => {
                image_specs.push(PendingImageSpec {
                    resource_handle,
                    device_handle,
                    gpu_device,
                    gpu_va,
                    desc,
                    hints,
                });
            }
            plan @ MaterializePlan::UpgradeImage(_) => {
                upgrade_plans.push((resource_handle, plan));
            }
        }
    }

    let mut buffer_groups: Vec<(Arc<dyn GraphicsDevice>, Vec<PendingBufferSpec>)> = Vec::new();
    for spec in buffer_specs {
        if let Some((_, list)) = buffer_groups
            .iter_mut()
            .find(|(dev, _)| Arc::ptr_eq(dev, &spec.gpu_device))
        {
            list.push(spec);
        } else {
            let dev = Arc::clone(&spec.gpu_device);
            buffer_groups.push((dev, vec![spec]));
        }
    }
    for (gpu_device, group) in buffer_groups {
        materialize_buffer_device_group(inner, &gpu_device, &group)?;
    }

    let mut image_groups: Vec<(Arc<dyn GraphicsDevice>, Vec<PendingImageSpec>)> = Vec::new();
    for spec in image_specs {
        if let Some((_, list)) = image_groups
            .iter_mut()
            .find(|(dev, _)| Arc::ptr_eq(dev, &spec.gpu_device))
        {
            list.push(spec);
        } else {
            let dev = Arc::clone(&spec.gpu_device);
            image_groups.push((dev, vec![spec]));
        }
    }
    for (gpu_device, group) in image_groups {
        materialize_image_device_group(inner, &gpu_device, &group)?;
    }

    let mut upgraded_images: Vec<(u64, ImageHandle)> = Vec::new();
    for (resource_handle, plan) in upgrade_plans {
        let aliases_earlier = match &plan {
            MaterializePlan::UpgradeImage(upgrade) => {
                let key = (upgrade.device_handle, upgrade.old_image);
                let matched = upgraded_images.contains(&key);
                if !matched {
                    upgraded_images.push(key);
                }
                matched
            }
            MaterializePlan::AlreadyReady
            | MaterializePlan::CreateBuffer { .. }
            | MaterializePlan::CreateImage { .. } => false,
        };
        if aliases_earlier
            || execute_materialize_plan(inner, resource_handle, plan)? == MaterializeStep::Retry
        {
            ensure_resource_backing_gpu(inner, resource_handle)?;
        }
    }
    Ok(())
}
