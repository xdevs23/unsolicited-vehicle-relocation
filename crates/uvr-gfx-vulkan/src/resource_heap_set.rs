// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, GfxError, ImageHandle, ResourceHeapSetHandle, ResourceHeapUpdate,
    SubmissionTicket,
};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::buffer::BufferTable;
use crate::command_record::NullDescriptorSupport;
use crate::error::VulkanError;
use crate::image::ImageTable;
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_commit::decrement_image_refs;
pub(crate) use crate::resource_heap_raw::ResourceHeapVulkanSets;
use crate::resource_heap_raw::{
    FallbackStrideBuffer, ResourceHeapSetEntry, RetiredResourceHeapSet,
    create_raw_resource_heap_entry, create_zeroed_stride_buffer, destroy_descriptor_resources,
    free_allocation_with_pressure,
};
pub(crate) use crate::resource_heap_update::ResourceHeapUpdateContext;
use crate::resource_heap_update::apply_resource_heap_updates;
use crate::sync::CompletionEngine;

pub struct ResourceHeapSetPool {
    entries: HashMap<ResourceHeapSetHandle, ResourceHeapSetEntry>,
    retired: Vec<RetiredResourceHeapSet>,
    default_fallback: Option<ResourceHeapSetEntry>,
    default_fallback_stride: Option<FallbackStrideBuffer>,
    dirty_heap_images: HashSet<ImageHandle>,
    next_id: Option<NonZeroU64>,
}

impl ResourceHeapSetPool {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            retired: Vec::new(),
            default_fallback: None,
            default_fallback_stride: None,
            dirty_heap_images: HashSet::new(),
            next_id: Some(NonZeroU64::MIN),
        }
    }

    pub fn create(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
        null_descriptor: NullDescriptorSupport,
        descriptor_count: u32,
    ) -> Result<ResourceHeapSetHandle, VulkanError> {
        let handle_nz = self
            .next_id
            .ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
        let handle = ResourceHeapSetHandle::new(handle_nz);
        let entry = create_raw_resource_heap_entry(
            ctx,
            allocator,
            null_descriptor,
            descriptor_count,
            false,
        )?;
        self.next_id = handle_nz.checked_add(1);
        self.entries.extend([(handle, entry)]);
        Ok(handle)
    }

    pub(crate) fn update(
        &mut self,
        ctx: &mut ResourceHeapUpdateContext<'_>,
        handle: ResourceHeapSetHandle,
        updates: &[ResourceHeapUpdate],
    ) -> Result<(), VulkanError> {
        let entry = self
            .entries
            .get_mut(&handle)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidResourceHeapSetHandle { handle }))?;
        if updates.is_empty() {
            return Ok(());
        }
        apply_resource_heap_updates(ctx, entry, updates)
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
        buffers: &mut BufferTable,
        images: &mut ImageTable,
        allocator: &mut VulkanAllocator,
        handle: ResourceHeapSetHandle,
    ) -> Result<(), VulkanError> {
        self.reap_retired(device, completion)?;
        let pending = self
            .entries
            .get(&handle)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidResourceHeapSetHandle { handle }))?
            .tickets
            .pending_tickets(completion)?;
        let mut entry = self
            .entries
            .remove(&handle)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidResourceHeapSetHandle { handle }))?;
        let drained = entry.tracker.drain_all_resources();
        let mut refcount_err: Option<VulkanError> = None;
        for (buf_handle, count) in drained.buffers {
            if let Err(err) = buffers.decrement_resource_heap_refs(buf_handle, count)
                && refcount_err.is_none()
            {
                refcount_err = Some(err);
            }
            buffers.record_tickets(buf_handle, entry.tickets);
        }
        for (img_handle, sampled, storage) in drained.images {
            images.record_tickets(img_handle, entry.tickets);
            if let Err(err) = decrement_image_refs(images, img_handle, sampled, storage)
                && refcount_err.is_none()
            {
                refcount_err = Some(err);
            }
        }
        if pending.is_empty() {
            destroy_descriptor_resources(device, entry.pool, entry.layouts());
            // SAFETY: No active GPU submission references `entry.stride_buffer`.
            unsafe { device.destroy_buffer(entry.stride_buffer, None) };
            free_allocation_with_pressure(device, allocator, entry.stride_allocation)?;
        } else {
            allocator.retire_resource(Some(entry.stride_buffer), entry.stride_allocation, pending);
            self.retired.push(RetiredResourceHeapSet {
                buffers_layout: entry.buffers_layout,
                sampled_images_layout: entry.sampled_images_layout,
                storage_images_layout: entry.storage_images_layout,
                pool: entry.pool,
                tickets: entry.tickets,
            });
        }
        if let Some(err) = refcount_err {
            return Err(err);
        }
        Ok(())
    }

    pub(crate) fn get_sets_and_tickets(
        &self,
        handle: ResourceHeapSetHandle,
    ) -> Result<(ResourceHeapVulkanSets, QueueTicketSet), VulkanError> {
        self.entries
            .get(&handle)
            .map(|entry| (entry.sets(), entry.tickets))
            .ok_or_else(|| VulkanError::from(GfxError::InvalidResourceHeapSetHandle { handle }))
    }

    #[must_use]
    pub fn active_tickets(&self) -> QueueTicketSet {
        let mut out = QueueTicketSet::default();
        for entry in self.entries.values() {
            out.merge(entry.tickets);
        }
        out
    }

    pub(crate) fn merge_tickets_for_image(&self, handle: ImageHandle, out: &mut QueueTicketSet) {
        for entry in self.entries.values() {
            if entry.tracker.contains_image(handle) {
                out.merge(entry.tickets);
            }
        }
    }

    pub(crate) fn get_or_create_fallback(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
        null_descriptor: NullDescriptorSupport,
    ) -> Result<ResourceHeapVulkanSets, VulkanError> {
        if let Some(ref entry) = self.default_fallback {
            return Ok(entry.sets());
        }
        let entry = create_raw_resource_heap_entry(ctx, allocator, null_descriptor, 1, true)?;
        let sets = entry.sets();
        self.default_fallback = Some(entry);
        Ok(sets)
    }

    pub(crate) fn get_or_create_fallback_stride(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
    ) -> Result<(vk::Buffer, u64), VulkanError> {
        if let Some(ref entry) = self.default_fallback {
            return Ok((entry.stride_buffer, entry.stride_buffer_size));
        }
        if let Some(ref fallback) = self.default_fallback_stride {
            return Ok((fallback.buffer, fallback.size));
        }
        let (buffer, allocation, size) = create_zeroed_stride_buffer(ctx, allocator, 1)?;
        self.default_fallback_stride = Some(FallbackStrideBuffer {
            buffer,
            allocation,
            size,
        });
        Ok((buffer, size))
    }

    pub(crate) fn pending_layout_images(
        &self,
        handle: ResourceHeapSetHandle,
    ) -> Result<&HashSet<ImageHandle>, VulkanError> {
        self.entries
            .get(&handle)
            .map(|entry| entry.tracker.pending_layout_images())
            .ok_or_else(|| VulkanError::from(GfxError::InvalidResourceHeapSetHandle { handle }))
    }

    pub(crate) fn clear_pending_layout_images(
        &mut self,
        handle: ResourceHeapSetHandle,
        images: &[ImageHandle],
    ) {
        if let Some(entry) = self.entries.get_mut(&handle) {
            entry.tracker.remove_pending_layout_images(images);
        }
    }

    #[must_use]
    pub(crate) fn dirty_heap_images_snapshot(&self) -> HashSet<ImageHandle> {
        self.dirty_heap_images.clone()
    }

    pub(crate) fn replace_dirty_heap_images(&mut self, dirty: HashSet<ImageHandle>) {
        self.dirty_heap_images = dirty;
    }

    pub(crate) fn mark_image_dirty(&mut self, image: ImageHandle) {
        self.dirty_heap_images.extend([image]);
    }

    pub(crate) fn on_buffer_destroyed(&mut self, buffer: BufferHandle) {
        for entry in self.entries.values_mut() {
            entry.tracker.on_buffer_destroyed(buffer);
        }
    }

    pub(crate) fn on_image_destroyed(&mut self, image: ImageHandle) {
        self.dirty_heap_images.retain(|&h| h != image);
        for entry in self.entries.values_mut() {
            entry.tracker.on_image_destroyed(image);
        }
    }

    pub fn record_ticket(&mut self, handle: ResourceHeapSetHandle, ticket: SubmissionTicket) {
        if let Some(entry) = self.entries.get_mut(&handle) {
            entry.tickets.record(ticket);
        }
    }

    pub fn reap_retired(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<(), VulkanError> {
        let mut ready_indices = Vec::new();
        for (idx, item) in self.retired.iter().enumerate() {
            if item
                .tickets
                .all_completed_with(|ticket| completion.is_completed(ticket))?
            {
                ready_indices.push(idx);
            }
        }
        for idx in ready_indices.into_iter().rev() {
            let item = self.retired.swap_remove(idx);
            destroy_descriptor_resources(
                device,
                item.pool,
                [
                    item.buffers_layout,
                    item.sampled_images_layout,
                    item.storage_images_layout,
                ],
            );
        }
        Ok(())
    }

    pub fn destroy_all(
        &mut self,
        device: &ash::Device,
        buffers: &mut BufferTable,
        images: &mut ImageTable,
        allocator: &mut VulkanAllocator,
    ) {
        if let Some(fallback) = self.default_fallback_stride.take() {
            // SAFETY: Device is idle during shutdown before destroying fallback stride buffer.
            unsafe { device.destroy_buffer(fallback.buffer, None) };
            allocator.free_allocation_on_shutdown(device, fallback.allocation);
        }
        if let Some(mut entry) = self.default_fallback.take() {
            let drained = entry.tracker.drain_all_resources();
            for (buf_handle, count) in drained.buffers {
                if let Err(err) = buffers.decrement_resource_heap_refs(buf_handle, count) {
                    eprintln!(
                        "uvr-gfx-vulkan: fallback heap buffer refcount cleanup failed: {err}"
                    );
                }
                buffers.record_tickets(buf_handle, entry.tickets);
            }
            for (img_handle, sampled, storage) in drained.images {
                images.record_tickets(img_handle, entry.tickets);
                if let Err(err) = decrement_image_refs(images, img_handle, sampled, storage) {
                    eprintln!("uvr-gfx-vulkan: fallback heap refcount cleanup failed: {err}");
                }
            }
            destroy_descriptor_resources(device, entry.pool, entry.layouts());
            // SAFETY: Device is idle during shutdown before destroying fallback stride buffer.
            unsafe { device.destroy_buffer(entry.stride_buffer, None) };
            allocator.free_allocation_on_shutdown(device, entry.stride_allocation);
        }
        for (_, mut entry) in self.entries.drain() {
            let drained = entry.tracker.drain_all_resources();
            for (buf_handle, count) in drained.buffers {
                if let Err(err) = buffers.decrement_resource_heap_refs(buf_handle, count) {
                    eprintln!(
                        "uvr-gfx-vulkan: heap buffer refcount cleanup failed during teardown: {err}"
                    );
                }
                buffers.record_tickets(buf_handle, entry.tickets);
            }
            for (img_handle, sampled, storage) in drained.images {
                images.record_tickets(img_handle, entry.tickets);
                if let Err(err) = decrement_image_refs(images, img_handle, sampled, storage) {
                    eprintln!(
                        "uvr-gfx-vulkan: heap refcount cleanup failed during teardown: {err}"
                    );
                }
            }
            destroy_descriptor_resources(device, entry.pool, entry.layouts());
            // SAFETY: Device is idle during shutdown before destroying stride buffer.
            unsafe { device.destroy_buffer(entry.stride_buffer, None) };
            allocator.free_allocation_on_shutdown(device, entry.stride_allocation);
        }
        for item in self.retired.drain(..) {
            destroy_descriptor_resources(
                device,
                item.pool,
                [
                    item.buffers_layout,
                    item.sampled_images_layout,
                    item.storage_images_layout,
                ],
            );
        }
        self.dirty_heap_images.clear();
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "resource_heap_set_tests.rs"]
mod tests;

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "resource_heap_pool_tests.rs"]
mod pool_tests;
