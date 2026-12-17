// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice, ImageHandle, ImageUsageFlags};

use crate::abi::{
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12HeapProperties, D3D12ResourceDesc,
};
use crate::error::D3D12XError;
use crate::resource_image::{
    BackingCreateOutcome, commit_image_upgrade, create_backing_gpu_buffer,
    create_backing_gpu_image, destroy_backing_gpu, find_and_retain_aliased_buffer,
    find_and_retain_aliased_image, image_desc_from_d3d12, images_can_alias_with_dsv,
    map_memory_role, resource_needs_image_upgrade,
};
pub(crate) use crate::resource_materialize_ops::materialize_recorded_ops_resources;
use crate::state::{D3D12XInner, ObjectTables, ResourceBackingFlags};
use crate::uma_image_sync::mark_cpu_dirty_image;

enum MaterializePlan {
    AlreadyReady,
    CreateBuffer {
        device_handle: u64,
        gpu_device: Arc<dyn GraphicsDevice>,
        byte_size: u64,
        heap_props: D3D12HeapProperties,
        is_uma_backed: bool,
    },
    CreateImage {
        device_handle: u64,
        gpu_device: Arc<dyn GraphicsDevice>,
        desc: D3D12ResourceDesc,
        used_as_rtv: bool,
        used_as_dsv: bool,
    },
    UpgradeImage {
        device_handle: u64,
        gpu_device: Arc<dyn GraphicsDevice>,
        old_image: ImageHandle,
        desc: D3D12ResourceDesc,
        used_as_rtv: bool,
        used_as_dsv: bool,
        required_usage: ImageUsageFlags,
    },
}

pub(crate) fn mark_resource_attachment_usage(
    tables: &mut ObjectTables,
    resource_handle: u64,
    is_dsv: bool,
) {
    if let Some(res) = tables.resources.get_mut(&resource_handle) {
        if is_dsv {
            res.backing_flags.set_used_as_dsv();
        } else {
            res.backing_flags.set_used_as_rtv();
        }
    }
}

fn placed_sibling_attachment_flags(
    tables: &ObjectTables,
    device_handle: u64,
    exclude_handle: u64,
    gpu_va: u64,
    desc: &D3D12ResourceDesc,
    used_as_dsv: bool,
) -> (bool, bool) {
    let mut sibling_rtv = false;
    let mut sibling_dsv = false;
    for (&res_h, r) in &tables.resources {
        if res_h == exclude_handle
            || r.device_handle != device_handle
            || !r.is_placed
            || r.gpu_va != gpu_va
            || !images_can_alias_with_dsv(&r.desc, r.backing_flags.used_as_dsv(), desc, used_as_dsv)
        {
            continue;
        }
        if r.backing_flags.used_as_rtv()
            || (r.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0
        {
            sibling_rtv = true;
        }
        if r.backing_flags.used_as_dsv()
            || (r.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
        {
            sibling_dsv = true;
        }
    }
    (sibling_rtv, sibling_dsv)
}

struct ResourceSnapshot {
    device_handle: u64,
    desc: D3D12ResourceDesc,
    byte_size: u64,
    heap_props: D3D12HeapProperties,
    is_placed: bool,
    is_uma_backed: bool,
    gpu_va: u64,
    backing_flags: ResourceBackingFlags,
    gpu_device: Arc<dyn GraphicsDevice>,
}

fn prepare_buffer_materialization(
    tables: &mut ObjectTables,
    resource_handle: u64,
    snap: ResourceSnapshot,
) -> MaterializePlan {
    if snap.is_placed && snap.gpu_va != 0 {
        let role = map_memory_role(&snap.heap_props, snap.is_uma_backed);
        if let Some(aliased_buf) = find_and_retain_aliased_buffer(
            tables,
            snap.device_handle,
            resource_handle,
            snap.gpu_va,
            snap.byte_size,
            role,
        ) {
            if let Some(res) = tables.resources.get_mut(&resource_handle) {
                res.gpu_buffer = Some(aliased_buf);
            }
            if let Some(dev) = tables.devices.get_mut(&snap.device_handle) {
                dev.va_map
                    .set_buffer(snap.gpu_va, resource_handle, snap.is_placed, aliased_buf);
            }
            return MaterializePlan::AlreadyReady;
        }
    }
    MaterializePlan::CreateBuffer {
        device_handle: snap.device_handle,
        gpu_device: snap.gpu_device,
        byte_size: snap.byte_size,
        heap_props: snap.heap_props,
        is_uma_backed: snap.is_uma_backed,
    }
}

fn prepare_image_materialization(
    tables: &mut ObjectTables,
    resource_handle: u64,
    snap: ResourceSnapshot,
) -> MaterializePlan {
    let used_as_rtv = snap.backing_flags.used_as_rtv();
    let used_as_dsv = snap.backing_flags.used_as_dsv();
    if snap.is_placed
        && snap.gpu_va != 0
        && let Some(target_desc) = image_desc_from_d3d12(&snap.desc, used_as_rtv, used_as_dsv)
        && let Some((aliased_img, aliased_usage)) = find_and_retain_aliased_image(
            tables,
            snap.device_handle,
            resource_handle,
            snap.gpu_va,
            &snap.desc,
            used_as_dsv,
            target_desc.usage,
        )
    {
        let mut mark_dirty = false;
        if let Some(res) = tables.resources.get_mut(&resource_handle) {
            res.gpu_image = Some(aliased_img);
            res.gpu_image_usage = aliased_usage;
            mark_dirty = res.backing_flags.take_pending_cpu_image_dirty();
        }
        if mark_dirty {
            mark_cpu_dirty_image(tables, snap.device_handle, aliased_img);
        }
        return MaterializePlan::AlreadyReady;
    }

    let (sibling_rtv, sibling_dsv) = if snap.is_placed && snap.gpu_va != 0 {
        placed_sibling_attachment_flags(
            tables,
            snap.device_handle,
            resource_handle,
            snap.gpu_va,
            &snap.desc,
            used_as_dsv,
        )
    } else {
        (false, false)
    };
    MaterializePlan::CreateImage {
        device_handle: snap.device_handle,
        gpu_device: snap.gpu_device,
        desc: snap.desc,
        used_as_rtv: used_as_rtv || sibling_rtv,
        used_as_dsv: used_as_dsv || sibling_dsv,
    }
}

fn prepare_materialization(tables: &mut ObjectTables, resource_handle: u64) -> MaterializePlan {
    let Some((snap, existing_image)) = tables.resources.get(&resource_handle).and_then(|res| {
        if res.gpu_buffer.is_some() || res.backing_flags.backing_failed() {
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
                is_uma_backed: res.is_uma_backed,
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
        let mut used_as_rtv = snap.backing_flags.used_as_rtv();
        let mut used_as_dsv = snap.backing_flags.used_as_dsv();
        for r in tables.resources.values() {
            if r.device_handle == snap.device_handle && r.gpu_image == Some(old_image) {
                used_as_rtv |= r.backing_flags.used_as_rtv()
                    || (r.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0;
                used_as_dsv |= r.backing_flags.used_as_dsv()
                    || (r.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
            }
        }
        if snap.is_placed && snap.gpu_va != 0 {
            let (s_rtv, s_dsv) = placed_sibling_attachment_flags(
                tables,
                snap.device_handle,
                resource_handle,
                snap.gpu_va,
                &snap.desc,
                used_as_dsv,
            );
            used_as_rtv |= s_rtv;
            used_as_dsv |= s_dsv;
        }
        let Some(target) = image_desc_from_d3d12(&snap.desc, used_as_rtv, used_as_dsv) else {
            return MaterializePlan::AlreadyReady;
        };
        return MaterializePlan::UpgradeImage {
            device_handle: snap.device_handle,
            gpu_device: snap.gpu_device,
            old_image,
            desc: snap.desc,
            used_as_rtv,
            used_as_dsv,
            required_usage: target.usage,
        };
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
            let (installed, discard) = if target.is_placed
                && target.gpu_va != 0
                && let Some(aliased) = find_and_retain_aliased_buffer(
                    tables,
                    target.device_handle,
                    target.resource_handle,
                    target.gpu_va,
                    target.byte_size,
                    target.role,
                ) {
                (aliased, Some(buf))
            } else {
                if let Some(dev) = tables.devices.get_mut(&target.device_handle) {
                    dev.buffer_refcounts.extend([(buf, 1)]);
                }
                (buf, None)
            };
            if let Some(res) = tables.resources.get_mut(&target.resource_handle) {
                res.gpu_buffer = Some(installed);
            }
            if let Some(dev) = tables.devices.get_mut(&target.device_handle) {
                dev.va_map.set_buffer(
                    target.gpu_va,
                    target.resource_handle,
                    target.is_placed,
                    installed,
                );
            }
            discard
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
) -> Option<ImageHandle> {
    match outcome {
        BackingCreateOutcome::Created((img, usage)) => {
            let (installed, installed_usage, discard) = if target.is_placed
                && target.gpu_va != 0
                && let Some((aliased, aliased_usage)) = find_and_retain_aliased_image(
                    tables,
                    target.device_handle,
                    target.resource_handle,
                    target.gpu_va,
                    &target.desc,
                    target.used_as_dsv,
                    usage,
                ) {
                (aliased, aliased_usage, Some(img))
            } else {
                if let Some(dev) = tables.devices.get_mut(&target.device_handle) {
                    dev.image_refcounts.extend([(img, 1)]);
                }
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
            discard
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

fn commit_materialized_backing(
    tables: &mut ObjectTables,
    resource_handle: u64,
    device_handle: u64,
    created_buffer: Option<BackingCreateOutcome<BufferHandle>>,
    created_image: Option<BackingCreateOutcome<(ImageHandle, ImageUsageFlags)>>,
) -> (Option<BufferHandle>, Option<ImageHandle>) {
    let raw_buf = created_buffer.and_then(BackingCreateOutcome::into_created);
    let raw_img = created_image
        .and_then(BackingCreateOutcome::into_created)
        .map(|(img, _)| img);
    let Some(target) = tables.resources.get(&resource_handle).and_then(|res| {
        if res.gpu_buffer.is_some() || res.gpu_image.is_some() {
            return None;
        }
        Some(CommitTarget {
            resource_handle,
            device_handle,
            is_placed: res.is_placed,
            gpu_va: res.gpu_va,
            byte_size: res.byte_size,
            role: map_memory_role(&res.heap_props, res.is_uma_backed),
            desc: res.desc,
            used_as_dsv: res.backing_flags.used_as_dsv(),
        })
    }) else {
        return (raw_buf, raw_img);
    };
    if let Some(outcome) = created_buffer {
        return (commit_created_buffer(tables, &target, outcome), None);
    }
    if let Some(outcome) = created_image {
        return (None, commit_created_image(tables, &target, outcome));
    }
    (None, None)
}

pub(crate) fn ensure_resource_backing_gpu(
    inner: &D3D12XInner,
    resource_handle: u64,
) -> Result<(), D3D12XError> {
    let plan = {
        let mut tables = inner.lock_tables()?;
        prepare_materialization(&mut tables, resource_handle)
    };
    let (device_handle, gpu_device, created_buffer, created_image) = match plan {
        MaterializePlan::AlreadyReady => return Ok(()),
        MaterializePlan::UpgradeImage {
            device_handle,
            gpu_device,
            old_image,
            desc,
            used_as_rtv,
            used_as_dsv,
            required_usage,
        } => {
            let outcome =
                create_backing_gpu_image(inner, Some(&gpu_device), &desc, used_as_rtv, used_as_dsv);
            let discard_img = match inner.lock_tables() {
                Ok(mut tables) => commit_image_upgrade(
                    &mut tables,
                    resource_handle,
                    device_handle,
                    old_image,
                    required_usage,
                    outcome,
                ),
                Err(err) => {
                    if let BackingCreateOutcome::Created((img, _)) = outcome {
                        destroy_backing_gpu(Some(&gpu_device), None, Some(img));
                    }
                    return Err(err);
                }
            };
            destroy_backing_gpu(Some(&gpu_device), None, discard_img);
            return Ok(());
        }
        MaterializePlan::CreateBuffer {
            device_handle,
            gpu_device,
            byte_size,
            heap_props,
            is_uma_backed,
        } => {
            let buf =
                create_backing_gpu_buffer(Some(&gpu_device), byte_size, &heap_props, is_uma_backed);
            (device_handle, gpu_device, Some(buf), None)
        }
        MaterializePlan::CreateImage {
            device_handle,
            gpu_device,
            desc,
            used_as_rtv,
            used_as_dsv,
        } => {
            let img =
                create_backing_gpu_image(inner, Some(&gpu_device), &desc, used_as_rtv, used_as_dsv);
            (device_handle, gpu_device, None, Some(img))
        }
    };

    let (discard_buf, discard_img) = match inner.lock_tables() {
        Ok(mut tables) => commit_materialized_backing(
            &mut tables,
            resource_handle,
            device_handle,
            created_buffer,
            created_image,
        ),
        Err(err) => {
            let buf = created_buffer.and_then(BackingCreateOutcome::into_created);
            let img = created_image
                .and_then(BackingCreateOutcome::into_created)
                .map(|(i, _)| i);
            destroy_backing_gpu(Some(&gpu_device), buf, img);
            return Err(err);
        }
    };
    destroy_backing_gpu(Some(&gpu_device), discard_buf, discard_img);
    Ok(())
}
