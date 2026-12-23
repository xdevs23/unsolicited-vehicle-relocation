// SPDX-License-Identifier: MIT

use uvr_gfx_core::ImageHandle;

use super::{ImageDigestCommit, ImageUnreadableCommit};
use crate::state::{
    CbvSrvUavDescriptor, DeviceState, ImageDescriptorAccess, ImageSyncState, ObjectTables,
    evict_set_key,
};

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
                sync.last_uma_image_digest = Some(commit.digest);
                if commit.subresource_digests.is_some() {
                    sync.last_subresource_digests
                        .clone_from(&commit.subresource_digests);
                }
                sync.cpu_image_dirty = false;
                sync.heap_unreadable_checked = false;
                cleared_resources.push(commit.resource_handle);
            } else if commit.uploaded && sync.last_uma_image_digest != Some(commit.digest) {
                forget_uploaded_digests(sync);
                sync.cpu_image_dirty = true;
                sync.heap_unreadable_checked = false;
                sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
                requeued_images.push(commit.image);
            }
        }
    }
    for res_h in cleared_resources {
        clear_pending_uma_image_resource(tables, dev_handle, res_h);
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
                cleared_resources.push(commit.resource_handle);
            }
        }
    }
    for res_h in cleared_resources {
        clear_pending_uma_image_resource(tables, dev_handle, res_h);
    }
}

fn requeue_image_in_descriptor_heaps(tables: &mut ObjectTables, dev_handle: u64, img: ImageHandle) {
    for heap in tables.descriptor_heaps.values_mut() {
        if heap.device_handle != dev_handle {
            continue;
        }
        if let Some(slots) = heap.image_to_synced_slots.get(&img) {
            for &slot_idx in slots {
                if let Some(&CbvSrvUavDescriptor::Image {
                    resource_handle,
                    access: ImageDescriptorAccess::Srv | ImageDescriptorAccess::RawTSharp,
                    ..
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
        let sync = dev.image_sync.entry(img).or_default();
        sync.cpu_image_dirty = true;
        sync.heap_unreadable_checked = false;
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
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
    let sync = dev.image_sync.entry(img).or_default();
    sync.gpu_written = true;
    sync.cpu_image_dirty = false;
    sync.heap_unreadable_checked = false;
    sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
}

pub(crate) fn commit_gpu_written_images(
    tables: &mut ObjectTables,
    dev_handle: u64,
    images: &[ImageHandle],
    alias_written_images: &[ImageHandle],
    refreshed_images: &[ImageHandle],
) {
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
