// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice, ImageHandle, ImageUsageFlags, MemoryRole};

use crate::abi::{D3D12_RESOURCE_DIMENSION_BUFFER, D3D12HeapProperties, D3D12ResourceDesc};
use crate::error::D3D12XError;
use crate::resource_heap_sync::mark_resource_heap_slots_dirty;
use crate::resource_image::{
    BackingCreateOutcome, ImageCommitOutcome, ImageUsageHints, MaterializeStep,
    create_backing_gpu_buffer, create_backing_gpu_image, destroy_backing_gpu,
    find_and_retain_aliased_buffer, find_compatible_materialized_image, image_desc_from_d3d12,
    map_memory_role, retain_image_ref, sibling_image_usage_flags,
};
use crate::resource_image_adopt::{AdoptedImage, adopt_image_backing};
use crate::resource_image_upgrade::{
    ImageUpgradePlan, execute_image_upgrade, image_upgrade_hints, resource_needs_image_upgrade,
};
pub(crate) use crate::resource_materialize_ops::{
    mark_resource_attachment_usage, materialize_recorded_ops_resources,
};
use crate::state::{D3D12XInner, ObjectTables, ResourceBackingFlags};
use crate::uma_image_sync::mark_cpu_dirty_image;

pub(crate) enum MaterializePlan {
    AlreadyReady,
    CreateBuffer {
        device_handle: u64,
        gpu_device: Arc<dyn GraphicsDevice>,
        byte_size: u64,
        heap_props: D3D12HeapProperties,
        is_placed: bool,
        gpu_va: u64,
    },
    CreateImage {
        device_handle: u64,
        gpu_device: Arc<dyn GraphicsDevice>,
        gpu_va: u64,
        desc: D3D12ResourceDesc,
        hints: ImageUsageHints,
    },
    UpgradeImage(ImageUpgradePlan),
}

struct ResourceSnapshot {
    device_handle: u64,
    desc: D3D12ResourceDesc,
    byte_size: u64,
    heap_props: D3D12HeapProperties,
    is_placed: bool,
    gpu_va: u64,
    backing_flags: ResourceBackingFlags,
    gpu_device: Arc<dyn GraphicsDevice>,
}

fn attach_buffer_to_resource(
    tables: &mut ObjectTables,
    device_handle: u64,
    resource_handle: u64,
    gpu_va: u64,
    is_placed: bool,
    buffer: BufferHandle,
) {
    if let Some(res) = tables.resources.get_mut(&resource_handle) {
        res.gpu_buffer = Some(buffer);
    }
    if let Some(dev) = tables.devices.get_mut(&device_handle) {
        dev.va_map
            .set_buffer(gpu_va, resource_handle, is_placed, buffer);
    }
    mark_resource_heap_slots_dirty(tables, device_handle, resource_handle);
}

pub(crate) fn try_attach_aliased_placed_buffer(
    tables: &mut ObjectTables,
    device_handle: u64,
    resource_handle: u64,
    is_placed: bool,
    gpu_va: u64,
    byte_size: u64,
    role: MemoryRole,
) -> bool {
    if !is_placed || gpu_va == 0 {
        return false;
    }
    let Some(aliased_buf) = find_and_retain_aliased_buffer(
        tables,
        device_handle,
        resource_handle,
        gpu_va,
        byte_size,
        role,
    ) else {
        return false;
    };
    attach_buffer_to_resource(
        tables,
        device_handle,
        resource_handle,
        gpu_va,
        is_placed,
        aliased_buf,
    );
    true
}

fn prepare_buffer_materialization(
    tables: &mut ObjectTables,
    resource_handle: u64,
    snap: ResourceSnapshot,
) -> MaterializePlan {
    if try_attach_aliased_placed_buffer(
        tables,
        snap.device_handle,
        resource_handle,
        snap.is_placed,
        snap.gpu_va,
        snap.byte_size,
        map_memory_role(&snap.heap_props),
    ) {
        return MaterializePlan::AlreadyReady;
    }
    MaterializePlan::CreateBuffer {
        device_handle: snap.device_handle,
        gpu_device: snap.gpu_device,
        byte_size: snap.byte_size,
        heap_props: snap.heap_props,
        is_placed: snap.is_placed,
        gpu_va: snap.gpu_va,
    }
}

fn build_upgrade_plan(
    tables: &ObjectTables,
    resource_handle: u64,
    snap: ResourceSnapshot,
    old_image: ImageHandle,
    own_hints: ImageUsageHints,
) -> MaterializePlan {
    let hints = image_upgrade_hints(
        tables,
        snap.device_handle,
        resource_handle,
        old_image,
        snap.gpu_va,
        &snap.desc,
        own_hints,
    );
    let Some(target) = image_desc_from_d3d12(&snap.desc, hints) else {
        return MaterializePlan::AlreadyReady;
    };
    let (copy_old_contents, old_content_version) =
        tables
            .devices
            .get(&snap.device_handle)
            .map_or((false, 0), |dev| {
                let gpu_written = dev
                    .image_sync
                    .get(&old_image)
                    .is_some_and(|s| s.gpu_written);
                let version = dev.depth_aliases.content_version(old_image).unwrap_or(0);
                (gpu_written, version)
            });
    MaterializePlan::UpgradeImage(ImageUpgradePlan {
        device_handle: snap.device_handle,
        gpu_device: snap.gpu_device,
        old_image,
        old_content_version,
        desc: snap.desc,
        hints,
        required_usage: target.usage,
        copy_old_contents,
    })
}

fn prepare_image_materialization(
    tables: &mut ObjectTables,
    resource_handle: u64,
    snap: ResourceSnapshot,
) -> MaterializePlan {
    let own_hints = ImageUsageHints::from_resource(&snap.desc, snap.backing_flags);
    if snap.gpu_va != 0
        && let Some(own_desc) = image_desc_from_d3d12(&snap.desc, own_hints)
        && let Some((existing_img, existing_usage)) = find_compatible_materialized_image(
            tables,
            snap.device_handle,
            resource_handle,
            snap.gpu_va,
            &snap.desc,
            own_hints.dsv,
        )
    {
        if existing_usage.contains(own_desc.usage) {
            if let Some(retained) = retain_image_ref(tables, snap.device_handle, existing_img) {
                let mark_dirty = tables
                    .resources
                    .get_mut(&resource_handle)
                    .is_some_and(|res| {
                        res.gpu_image = Some(retained);
                        res.gpu_image_usage = existing_usage;
                        res.backing_flags.take_pending_cpu_image_dirty()
                    });
                if mark_dirty {
                    mark_cpu_dirty_image(tables, snap.device_handle, retained);
                }
                mark_resource_heap_slots_dirty(tables, snap.device_handle, resource_handle);
            }
            return MaterializePlan::AlreadyReady;
        }
        return build_upgrade_plan(tables, resource_handle, snap, existing_img, own_hints);
    }

    let sibling_hints = sibling_image_usage_flags(
        tables,
        snap.device_handle,
        resource_handle,
        snap.gpu_va,
        &snap.desc,
        own_hints.dsv,
    );
    MaterializePlan::CreateImage {
        device_handle: snap.device_handle,
        gpu_device: snap.gpu_device,
        gpu_va: snap.gpu_va,
        desc: snap.desc,
        hints: own_hints.union(sibling_hints),
    }
}

pub(crate) fn prepare_materialization(
    tables: &mut ObjectTables,
    resource_handle: u64,
) -> MaterializePlan {
    let Some((snap, existing_image)) = tables.resources.get(&resource_handle).and_then(|res| {
        if res.gpu_buffer.is_some()
            || res.backing_flags.backing_failed()
            || !tables.devices.contains_key(&res.device_handle)
        {
            return None;
        }
        if res.gpu_image.is_some() && !resource_needs_image_upgrade(res) {
            return None;
        }
        let gpu_device = res.gpu_device.as_ref().map(Arc::clone)?;
        Some((
            ResourceSnapshot {
                device_handle: res.device_handle,
                desc: res.desc,
                byte_size: res.byte_size,
                heap_props: res.heap_props,
                is_placed: res.is_placed,
                gpu_va: res.gpu_va,
                backing_flags: res.backing_flags,
                gpu_device,
            },
            res.gpu_image,
        ))
    }) else {
        return MaterializePlan::AlreadyReady;
    };

    if let Some(old_image) = existing_image {
        let own_hints = ImageUsageHints::from_resource(&snap.desc, snap.backing_flags);
        return build_upgrade_plan(tables, resource_handle, snap, old_image, own_hints);
    }

    if snap.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        prepare_buffer_materialization(tables, resource_handle, snap)
    } else {
        prepare_image_materialization(tables, resource_handle, snap)
    }
}

struct CommitTarget {
    resource_handle: u64,
    device_handle: u64,
    is_placed: bool,
    gpu_va: u64,
    byte_size: u64,
    role: uvr_gfx_core::MemoryRole,
    desc: D3D12ResourceDesc,
    used_as_dsv: bool,
}

fn commit_created_buffer(
    tables: &mut ObjectTables,
    target: &CommitTarget,
    outcome: BackingCreateOutcome<BufferHandle>,
) -> Option<BufferHandle> {
    match outcome {
        BackingCreateOutcome::Created(buf) => {
            if try_attach_aliased_placed_buffer(
                tables,
                target.device_handle,
                target.resource_handle,
                target.is_placed,
                target.gpu_va,
                target.byte_size,
                target.role,
            ) {
                return Some(buf);
            }
            if let Some(dev) = tables.devices.get_mut(&target.device_handle) {
                dev.buffer_refcounts.extend([(buf, 1)]);
            }
            attach_buffer_to_resource(
                tables,
                target.device_handle,
                target.resource_handle,
                target.gpu_va,
                target.is_placed,
                buf,
            );
            None
        }
        BackingCreateOutcome::PermanentFailure => {
            if let Some(res) = tables.resources.get_mut(&target.resource_handle) {
                res.backing_flags.set_backing_failed();
            }
            None
        }
        BackingCreateOutcome::TransientFailure => None,
    }
}

fn commit_created_image(
    tables: &mut ObjectTables,
    target: &CommitTarget,
    outcome: BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>,
) -> ImageCommitOutcome {
    match outcome {
        BackingCreateOutcome::Created((img, usage)) => {
            let (installed, installed_usage, discard) = if target.gpu_va != 0
                && let Some((aliased, aliased_usage)) = find_compatible_materialized_image(
                    tables,
                    target.device_handle,
                    target.resource_handle,
                    target.gpu_va,
                    &target.desc,
                    target.used_as_dsv,
                ) {
                if aliased_usage.contains(usage)
                    && let Some(retained) = retain_image_ref(tables, target.device_handle, aliased)
                {
                    (retained, aliased_usage, Some(img))
                } else {
                    return ImageCommitOutcome::Retry { discard: img };
                }
            } else {
                adopt_image_backing(
                    tables,
                    AdoptedImage {
                        device_handle: target.device_handle,
                        resource_handle: target.resource_handle,
                        image: img,
                        refcount: 1,
                        used_as_dsv: target.used_as_dsv,
                    },
                );
                (img, usage, None)
            };
            let mark_dirty = tables
                .resources
                .get_mut(&target.resource_handle)
                .is_some_and(|r| {
                    r.gpu_image = Some(installed);
                    r.gpu_image_usage = installed_usage;
                    r.backing_flags.take_pending_cpu_image_dirty()
                });
            if mark_dirty {
                mark_cpu_dirty_image(tables, target.device_handle, installed);
            }
            mark_resource_heap_slots_dirty(tables, target.device_handle, target.resource_handle);
            ImageCommitOutcome::Done { discard }
        }
        BackingCreateOutcome::PermanentFailure => {
            if let Some(res) = tables.resources.get_mut(&target.resource_handle) {
                res.backing_flags.set_backing_failed();
            }
            ImageCommitOutcome::Done { discard: None }
        }
        BackingCreateOutcome::TransientFailure => ImageCommitOutcome::Done { discard: None },
    }
}

pub(crate) fn commit_materialized_backing(
    tables: &mut ObjectTables,
    resource_handle: u64,
    device_handle: u64,
    created_buffer: Option<BackingCreateOutcome<BufferHandle>>,
    created_image: Option<BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>>,
) -> (Option<BufferHandle>, Option<ImageHandle>, MaterializeStep) {
    let raw_buf = created_buffer.and_then(BackingCreateOutcome::into_created);
    let raw_img = created_image.and_then(BackingCreateOutcome::into_created_image);
    let Some(target) = tables.resources.get(&resource_handle).and_then(|res| {
        if res.gpu_buffer.is_some()
            || res.gpu_image.is_some()
            || !tables.devices.contains_key(&device_handle)
        {
            return None;
        }
        Some(CommitTarget {
            resource_handle,
            device_handle,
            is_placed: res.is_placed,
            gpu_va: res.gpu_va,
            byte_size: res.byte_size,
            role: map_memory_role(&res.heap_props),
            desc: res.desc,
            used_as_dsv: res.backing_flags.used_as_dsv(),
        })
    }) else {
        return (raw_buf, raw_img, MaterializeStep::Done);
    };
    if let Some(outcome) = created_buffer {
        return (
            commit_created_buffer(tables, &target, outcome),
            None,
            MaterializeStep::Done,
        );
    }
    if let Some(outcome) = created_image {
        return match commit_created_image(tables, &target, outcome) {
            ImageCommitOutcome::Done { discard } => (None, discard, MaterializeStep::Done),
            ImageCommitOutcome::Retry { discard } => (None, Some(discard), MaterializeStep::Retry),
        };
    }
    (None, None, MaterializeStep::Done)
}

pub(crate) fn execute_materialize_plan(
    inner: &D3D12XInner,
    resource_handle: u64,
    plan: MaterializePlan,
) -> Result<MaterializeStep, D3D12XError> {
    let (device_handle, gpu_device, created_buffer, created_image) = match plan {
        MaterializePlan::AlreadyReady => return Ok(MaterializeStep::Done),
        MaterializePlan::UpgradeImage(upgrade) => {
            return execute_image_upgrade(inner, resource_handle, &upgrade);
        }
        MaterializePlan::CreateBuffer {
            device_handle,
            gpu_device,
            byte_size,
            heap_props,
            ..
        } => {
            let buf = create_backing_gpu_buffer(Some(&gpu_device), byte_size, &heap_props);
            (device_handle, gpu_device, Some(buf), None)
        }
        MaterializePlan::CreateImage {
            device_handle,
            gpu_device,
            desc,
            hints,
            ..
        } => {
            let img = create_backing_gpu_image(&inner.services, Some(&gpu_device), &desc, hints);
            (device_handle, gpu_device, None, Some(img))
        }
    };

    let (discard_buf, discard_img, step) = match inner.tables.commit_materialized_backing(
        resource_handle,
        device_handle,
        created_buffer,
        created_image,
    ) {
        Ok(outcome) => outcome,
        Err(err) => {
            let buf = created_buffer.and_then(BackingCreateOutcome::into_created);
            let img = created_image.and_then(BackingCreateOutcome::into_created_image);
            destroy_backing_gpu(Some(&gpu_device), buf, img);
            return Err(err);
        }
    };
    destroy_backing_gpu(Some(&gpu_device), discard_buf, discard_img);
    Ok(step)
}

pub(crate) fn ensure_resource_backing_gpu(
    inner: &D3D12XInner,
    resource_handle: u64,
) -> Result<(), D3D12XError> {
    loop {
        let plan = inner.tables.prepare_materialization(resource_handle)?;
        if execute_materialize_plan(inner, resource_handle, plan)? == MaterializeStep::Done {
            return Ok(());
        }
    }
}
