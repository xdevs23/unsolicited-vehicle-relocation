// SPDX-License-Identifier: MIT

use uvr_gfx_core::{ImageHandle, PixelFormat};

use super::{ImageDigestCommit, ImageUnreadableCommit};
use crate::image_binding_resolve::packed_float_siblings_of;
use crate::pso_enums::decode_dxgi_format;
use crate::resource_heap_sync::mark_slots_for_reresolve;
use crate::state::{CbvSrvUavDescriptor, DeviceState, ImageSyncState, ObjectTables, evict_set_key};

fn forget_uploaded_digests(sync: &mut ImageSyncState) {
    sync.last_uma_image_digest = None;
    sync.last_subresource_digests = None;
}

fn clear_pending_uma_image_resource(
    tables: &mut ObjectTables,
    dev_handle: u64,
    resource_handle: u64,
) {
    if resource_handle == 0 {
        return;
    }
    let Some(refs) = tables
        .devices
        .get(&dev_handle)
        .and_then(|dev| dev.resource_to_heap_slots.get(&resource_handle))
    else {
        return;
    };
    let heap_handles: Vec<u64> = refs.iter().map(|&(heap_h, _)| heap_h).collect();
    for heap_h in heap_handles {
        if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_h) {
            evict_set_key(&mut heap.pending_uma_image_resources, &resource_handle);
        }
    }
}

pub(crate) fn commit_uma_image_digests(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &[ImageDigestCommit],
) {
    let mut cleared_resources = Vec::new();
    let mut requeued_images = Vec::new();
    let mut uploaded_packed_float = Vec::new();
    {
        let Some(dev) = tables.devices.get_mut(&dev_handle) else {
            return;
        };
        for commit in commits {
            if !dev.image_refcounts.contains_key(&commit.image) {
                continue;
            }
            let next_write = commit
                .uploaded
                .then(|| dev.image_tracking.alloc_write_seq());
            let sync = dev.image_sync.entry(commit.image).or_default();
            if let Some(seq) = next_write {
                sync.last_write_seq = seq;
                if tables
                    .resources
                    .get(&commit.resource_handle)
                    .is_some_and(|r| decode_dxgi_format(r.desc.format) == PixelFormat::Rgb9E5Ufloat)
                {
                    uploaded_packed_float.push(commit.resource_handle);
                }
            }
            if sync.dirty_generation == commit.dirty_generation {
                sync.last_uma_image_digest = Some(commit.digest);
                if commit.subresource_digests.is_some() {
                    sync.last_subresource_digests
                        .clone_from(&commit.subresource_digests);
                }
                sync.cpu_image_dirty = false;
                sync.heap_unreadable_checked = false;
                sync.pending_since_seq = None;
                cleared_resources.push(commit.resource_handle);
            } else if commit.uploaded && sync.last_uma_image_digest != Some(commit.digest) {
                forget_uploaded_digests(sync);
                sync.cpu_image_dirty = true;
                sync.heap_unreadable_checked = false;
                sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
                if sync.pending_since_seq.is_none() {
                    sync.pending_since_seq = Some(dev.image_tracking.alloc_pending_seq());
                }
                requeued_images.push(commit.image);
            }
        }
    }
    for res_h in cleared_resources {
        clear_pending_uma_image_resource(tables, dev_handle, res_h);
    }
    if !uploaded_packed_float.is_empty() {
        mark_slots_for_reresolve(tables, dev_handle, &uploaded_packed_float);
    }
    for img in requeued_images {
        requeue_image_in_descriptor_heaps(tables, dev_handle, img);
    }
}

pub(crate) fn commit_uma_unreadable_images(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &[ImageUnreadableCommit],
) {
    let mut cleared_resources = Vec::new();
    {
        let Some(dev) = tables.devices.get_mut(&dev_handle) else {
            return;
        };
        for commit in commits {
            if !dev.image_refcounts.contains_key(&commit.image) {
                continue;
            }
            let sync = dev.image_sync.entry(commit.image).or_default();
            if sync.dirty_generation == commit.dirty_generation {
                sync.heap_unreadable_checked = true;
                sync.pending_since_seq = None;
                cleared_resources.push(commit.resource_handle);
            }
        }
    }
    for res_h in cleared_resources {
        clear_pending_uma_image_resource(tables, dev_handle, res_h);
    }
}

fn requeue_image_in_descriptor_heaps(tables: &mut ObjectTables, dev_handle: u64, img: ImageHandle) {
    let tracked_heaps: Vec<(u64, u64)> = tables
        .devices
        .get(&dev_handle)
        .map(|dev| {
            dev.image_tracking
                .resources_for(img)
                .filter_map(|res_h| {
                    dev.resource_to_heap_slots
                        .get(&res_h)
                        .map(|slots| slots.iter().map(move |&(heap_h, _)| (heap_h, res_h)))
                })
                .flatten()
                .collect()
        })
        .unwrap_or_default();
    for (heap_h, res_h) in tracked_heaps {
        if let Some(heap) = tables.descriptor_heaps.get_mut(&heap_h) {
            heap.pending_uma_image_resources.extend([res_h]);
        }
    }
    for heap in tables.descriptor_heaps.values_mut() {
        if heap.device_handle != dev_handle {
            continue;
        }
        if let Some(slots) = heap.image_to_synced_slots.get(&img) {
            for &slot_idx in slots {
                if let Some(&CbvSrvUavDescriptor::Image {
                    resource_handle, ..
                }) = heap.decoded_guest_slots.get(&slot_idx)
                {
                    heap.pending_uma_image_resources.extend([resource_handle]);
                }
            }
        }
    }
}

fn queue_image_recheck(tables: &mut ObjectTables, dev_handle: u64, img: ImageHandle) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        let needs_seq = dev
            .image_sync
            .get(&img)
            .is_none_or(|sync| sync.pending_since_seq.is_none());
        let new_seq = needs_seq.then(|| dev.image_tracking.alloc_pending_seq());
        let sync = dev.image_sync.entry(img).or_default();
        sync.cpu_image_dirty = true;
        sync.heap_unreadable_checked = false;
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
        if let Some(seq) = new_seq {
            sync.pending_since_seq = Some(seq);
        }
    }
    requeue_image_in_descriptor_heaps(tables, dev_handle, img);
}

pub(crate) fn mark_cpu_dirty_image(tables: &mut ObjectTables, dev_handle: u64, img: ImageHandle) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        forget_uploaded_digests(dev.image_sync.entry(img).or_default());
    }
    queue_image_recheck(tables, dev_handle, img);
}

pub(crate) fn mark_remapped_image(tables: &mut ObjectTables, dev_handle: u64, img: ImageHandle) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        let sync = dev.image_sync.entry(img).or_default();
        if sync.gpu_written {
            sync.gpu_written = false;
            forget_uploaded_digests(sync);
        }
    }
    queue_image_recheck(tables, dev_handle, img);
}

fn mark_image_gpu_written(dev: &mut DeviceState, img: ImageHandle) {
    if !dev.image_refcounts.contains_key(&img) {
        return;
    }
    let write_seq = dev.image_tracking.alloc_write_seq();
    let sync = dev.image_sync.entry(img).or_default();
    sync.gpu_written = true;
    sync.cpu_image_dirty = false;
    sync.heap_unreadable_checked = false;
    sync.pending_since_seq = None;
    sync.last_write_seq = write_seq;
    sync.last_gpu_write_seq = write_seq;
    sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
}

pub(crate) fn commit_gpu_written_images(
    tables: &mut ObjectTables,
    dev_handle: u64,
    images: &[ImageHandle],
    alias_written_images: &[ImageHandle],
    refreshed_images: &[ImageHandle],
) {
    let mut reresolve_resources = Vec::new();
    if let Some(dev) = tables.devices.get(&dev_handle) {
        for &img in images {
            for res_h in dev.image_tracking.resources_for(img) {
                if let Some(res) = tables.resources.get(&res_h) {
                    match decode_dxgi_format(res.desc.format) {
                        PixelFormat::R32Uint => {
                            reresolve_resources.extend(packed_float_siblings_of(tables, dev, res));
                        }
                        PixelFormat::Rgb9E5Ufloat => {
                            reresolve_resources.push(res_h);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    {
        let Some(dev) = tables.devices.get_mut(&dev_handle) else {
            return;
        };
        for &img in images {
            mark_image_gpu_written(dev, img);
        }
        for &img in refreshed_images {
            if !dev
                .image_sync
                .get(&img)
                .is_some_and(|sync| sync.cpu_image_dirty)
            {
                mark_image_gpu_written(dev, img);
            }
        }
        for &img in alias_written_images {
            dev.depth_aliases.record_committed_write(img);
        }
        let aliased: Vec<ImageHandle> = alias_written_images
            .iter()
            .flat_map(|&img| dev.depth_aliases.paired_siblings(img))
            .collect();
        for &img in alias_written_images.iter().chain(&aliased) {
            mark_image_gpu_written(dev, img);
        }
    }
    if !reresolve_resources.is_empty() {
        reresolve_resources.sort_unstable();
        reresolve_resources.dedup();
        mark_slots_for_reresolve(tables, dev_handle, &reresolve_resources);
    }
}
