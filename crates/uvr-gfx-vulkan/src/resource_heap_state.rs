// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

use ash::vk;
use uvr_gfx_core::{
    BufferElement, BufferHandle, GfxError, GpuCapabilities, GpuFeatureFlags, ImageHandle,
    RESOURCE_HEAP_META_STRIDE_BYTES, SubmissionTicket,
};

use crate::error::VulkanError;
use crate::queue_tickets::QueueTicketSet;

#[must_use]
pub(crate) const fn image_heap_target_layout(
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
) -> vk::ImageLayout {
    if usage.contains(vk::ImageUsageFlags::STORAGE) {
        vk::ImageLayout::GENERAL
    } else if aspect.contains(vk::ImageAspectFlags::DEPTH) {
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    }
}

pub(crate) fn validate_resource_heap_size(
    caps: &GpuCapabilities,
    descriptor_count: u32,
) -> Result<u32, VulkanError> {
    if !caps
        .features
        .contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING)
    {
        return Err(VulkanError::from(GfxError::UnsupportedFeature {
            missing: GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
        }));
    }
    let max_count = caps.max_resource_heap_descriptors();
    if descriptor_count == 0 || descriptor_count > max_count {
        return Err(VulkanError::from(GfxError::InvalidResourceHeapSize {
            descriptor_count,
            max_count,
        }));
    }
    Ok(max_count)
}

pub(crate) fn validate_resource_heap_index(
    index: u32,
    descriptor_count: u32,
) -> Result<(), VulkanError> {
    if index >= descriptor_count {
        return Err(VulkanError::from(GfxError::ResourceHeapIndexOutOfBounds {
            index,
            descriptor_count,
        }));
    }
    Ok(())
}

pub(crate) fn buffer_descriptor_offset_shift(
    buf_size: u64,
    offset: u64,
    info: &vk::DescriptorBufferInfo,
) -> Result<u32, VulkanError> {
    if offset >= buf_size {
        return Ok(0);
    }
    let shift = offset
        .checked_sub(info.offset)
        .ok_or_else(|| VulkanError::from(GfxError::InvalidAlignment { value: info.offset }))?;
    u32::try_from(shift).map_err(|_| VulkanError::from(GfxError::InvalidAlignment { value: shift }))
}

pub(crate) fn compute_meta_flush_span(
    min_index: u32,
    max_index: u32,
) -> Result<(u64, u64), VulkanError> {
    let stride = u64::from(RESOURCE_HEAP_META_STRIDE_BYTES);
    let min_off = u64::from(min_index)
        .checked_mul(stride)
        .ok_or_else(|| VulkanError::from(GfxError::InvalidBufferSize))?;
    let max_slot_end = u64::from(max_index)
        .checked_add(1)
        .and_then(|n| n.checked_mul(stride))
        .ok_or_else(|| VulkanError::from(GfxError::InvalidBufferSize))?;
    let span = max_slot_end
        .checked_sub(min_off)
        .ok_or_else(|| VulkanError::from(GfxError::InvalidBufferSize))?;
    Ok((min_off, span))
}

pub(crate) fn decrement_refcount_pair(
    sampled_refs: &mut u32,
    storage_refs: &mut u32,
    sampled: bool,
    storage: bool,
) -> Result<(), VulkanError> {
    let next_sampled = if sampled {
        sampled_refs
            .checked_sub(1)
            .ok_or_else(|| VulkanError::from(GfxError::AllocatorStateCorrupted))?
    } else {
        *sampled_refs
    };
    let next_storage = if storage {
        storage_refs
            .checked_sub(1)
            .ok_or_else(|| VulkanError::from(GfxError::AllocatorStateCorrupted))?
    } else {
        *storage_refs
    };
    *sampled_refs = next_sampled;
    *storage_refs = next_storage;
    Ok(())
}

pub(crate) fn increment_refcount_pair(
    sampled_refs: &mut u32,
    storage_refs: &mut u32,
    sampled: bool,
    storage: bool,
) -> Result<(), VulkanError> {
    let next_sampled = if sampled {
        sampled_refs
            .checked_add(1)
            .ok_or_else(|| VulkanError::from(GfxError::AllocatorStateCorrupted))?
    } else {
        *sampled_refs
    };
    let next_storage = if storage {
        storage_refs
            .checked_add(1)
            .ok_or_else(|| VulkanError::from(GfxError::AllocatorStateCorrupted))?
    } else {
        *storage_refs
    };
    *sampled_refs = next_sampled;
    *storage_refs = next_storage;
    Ok(())
}

pub(crate) fn collect_occupied_overwrite_wait_tickets<F>(
    tracker: &ResourceHeapSlotTracker,
    tickets: QueueTicketSet,
    target_indices: impl IntoIterator<Item = u32>,
    is_completed: F,
) -> Result<QueueTicketSet, VulkanError>
where
    F: FnMut(SubmissionTicket) -> Result<bool, VulkanError>,
{
    let touches_occupied = target_indices
        .into_iter()
        .any(|index| tracker.is_slot_occupied(index));
    if !touches_occupied {
        return Ok(QueueTicketSet::default());
    }
    tickets.pending_tickets_with(is_completed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotOccupancyChange {
    Empty,
    Buffer {
        buffer: BufferHandle,
        element: BufferElement,
        offset_shift: u32,
    },
    Image {
        image: ImageHandle,
        sampled: bool,
        storage: bool,
        needs_layout_transition: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct SlotTransitionActions {
    pub clear_buffer: bool,
    pub clear_sampled_image: bool,
    pub clear_storage_image: bool,
    pub meta_write: Option<[u32; 2]>,
    pub evicted_buffer: Option<BufferHandle>,
    pub inserted_buffer: Option<BufferHandle>,
    pub refcount_decrement: Option<(ImageHandle, bool, bool)>,
    pub refcount_increment: Option<(ImageHandle, bool, bool)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotRefTarget {
    Buffer(BufferHandle),
    Image {
        image: ImageHandle,
        sampled: bool,
        storage: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OccupiedSlot {
    Buffer(BufferHandle),
    Image {
        image: ImageHandle,
        sampled: bool,
        storage: bool,
    },
    DestroyedResource {
        had_buffer: bool,
        had_sampled: bool,
        had_storage: bool,
    },
}

pub(crate) struct DrainedHeapResources {
    pub buffers: Vec<(BufferHandle, u32)>,
    pub images: Vec<(ImageHandle, bool, bool)>,
}

#[derive(Default)]
pub(crate) struct ResourceHeapSlotTracker {
    slots: HashMap<u32, OccupiedSlot>,
    buffer_refcounts: HashMap<BufferHandle, u32>,
    image_refcounts: HashMap<ImageHandle, u32>,
    pending_layout_images: HashSet<ImageHandle>,
}

fn dec_refcount<K: Eq + std::hash::Hash>(map: &mut HashMap<K, u32>, key: K) {
    if let Entry::Occupied(mut occupied) = map.entry(key) {
        if *occupied.get() <= 1 {
            let prev = occupied.remove();
            debug_assert_eq!(prev, 1);
        } else {
            *occupied.get_mut() -= 1;
        }
    }
}

fn inc_refcount<K: Eq + std::hash::Hash>(map: &mut HashMap<K, u32>, key: K) {
    let entry = map.entry(key).or_insert(0);
    *entry = entry.saturating_add(1);
}

impl ResourceHeapSlotTracker {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub(crate) fn is_slot_occupied(&self, index: u32) -> bool {
        self.slots.contains_key(&index)
    }

    #[must_use]
    pub(crate) fn contains_image(&self, handle: ImageHandle) -> bool {
        self.image_refcounts.contains_key(&handle)
    }

    #[must_use]
    pub(crate) fn slot_ref_target(&self, index: u32) -> Option<SlotRefTarget> {
        match self.slots.get(&index).copied() {
            Some(OccupiedSlot::Buffer(buffer)) => Some(SlotRefTarget::Buffer(buffer)),
            Some(OccupiedSlot::Image {
                image,
                sampled,
                storage,
            }) => Some(SlotRefTarget::Image {
                image,
                sampled,
                storage,
            }),
            None | Some(OccupiedSlot::DestroyedResource { .. }) => None,
        }
    }

    pub(crate) fn apply_slot_change(
        &mut self,
        index: u32,
        next: SlotOccupancyChange,
    ) -> SlotTransitionActions {
        let prev = self.slots.remove(&index);
        let (had_buffer, had_sampled, had_storage, evicted_buffer, refcount_decrement) = match prev
        {
            None => (false, false, false, None, None),
            Some(OccupiedSlot::Buffer(old_buf)) => {
                dec_refcount(&mut self.buffer_refcounts, old_buf);
                (true, false, false, Some(old_buf), None)
            }
            Some(OccupiedSlot::Image {
                image,
                sampled,
                storage,
            }) => {
                dec_refcount(&mut self.image_refcounts, image);
                (
                    false,
                    sampled,
                    storage,
                    None,
                    Some((image, sampled, storage)),
                )
            }
            Some(OccupiedSlot::DestroyedResource {
                had_buffer,
                had_sampled,
                had_storage,
            }) => (had_buffer, had_sampled, had_storage, None, None),
        };
        let mut actions = SlotTransitionActions {
            evicted_buffer,
            refcount_decrement,
            ..SlotTransitionActions::default()
        };

        match next {
            SlotOccupancyChange::Empty => {
                actions.clear_buffer = true;
                actions.clear_sampled_image = true;
                actions.clear_storage_image = true;
                if had_buffer {
                    actions.meta_write = Some([0, 0]);
                }
            }
            SlotOccupancyChange::Buffer {
                buffer,
                element,
                offset_shift,
            } => {
                self.slots.extend([(index, OccupiedSlot::Buffer(buffer))]);
                inc_refcount(&mut self.buffer_refcounts, buffer);
                actions.inserted_buffer = Some(buffer);
                actions.meta_write = Some([element.pack(), offset_shift]);
                actions.clear_sampled_image = had_sampled;
                actions.clear_storage_image = had_storage;
            }
            SlotOccupancyChange::Image {
                image,
                sampled,
                storage,
                needs_layout_transition,
            } => {
                if had_buffer {
                    actions.clear_buffer = true;
                    actions.meta_write = Some([0, 0]);
                }
                actions.clear_sampled_image = had_sampled && !sampled;
                actions.clear_storage_image = had_storage && !storage;
                if sampled || storage {
                    self.slots.extend([(
                        index,
                        OccupiedSlot::Image {
                            image,
                            sampled,
                            storage,
                        },
                    )]);
                    inc_refcount(&mut self.image_refcounts, image);
                    actions.refcount_increment = Some((image, sampled, storage));
                    if needs_layout_transition {
                        self.pending_layout_images.extend([image]);
                    }
                }
            }
        }
        actions
    }

    pub(crate) fn drain_all_resources(&mut self) -> DrainedHeapResources {
        self.pending_layout_images.clear();
        let buffers: Vec<(BufferHandle, u32)> = self.buffer_refcounts.drain().collect();
        self.image_refcounts.clear();
        let mut images = Vec::new();
        for (_, slot) in self.slots.drain() {
            if let OccupiedSlot::Image {
                image,
                sampled,
                storage,
            } = slot
            {
                images.push((image, sampled, storage));
            }
        }
        DrainedHeapResources { buffers, images }
    }

    #[must_use]
    pub(crate) const fn pending_layout_images(&self) -> &HashSet<ImageHandle> {
        &self.pending_layout_images
    }

    pub(crate) fn remove_pending_layout_images(&mut self, images: &[ImageHandle]) {
        if images.is_empty() || self.pending_layout_images.is_empty() {
            return;
        }
        let to_remove: HashSet<ImageHandle> = images.iter().copied().collect();
        self.pending_layout_images
            .retain(|handle| !to_remove.contains(handle));
    }

    pub(crate) fn on_buffer_destroyed(&mut self, buffer: BufferHandle) {
        if self.buffer_refcounts.remove(&buffer).is_none() {
            return;
        }
        for slot in self.slots.values_mut() {
            if *slot == OccupiedSlot::Buffer(buffer) {
                *slot = OccupiedSlot::DestroyedResource {
                    had_buffer: true,
                    had_sampled: false,
                    had_storage: false,
                };
            }
        }
    }

    pub(crate) fn on_image_destroyed(&mut self, image: ImageHandle) {
        self.pending_layout_images.retain(|&h| h != image);
        if self.image_refcounts.remove(&image).is_none() {
            return;
        }
        for slot in self.slots.values_mut() {
            if let OccupiedSlot::Image {
                image: slot_image,
                sampled,
                storage,
            } = *slot
                && slot_image == image
            {
                *slot = OccupiedSlot::DestroyedResource {
                    had_buffer: false,
                    had_sampled: sampled,
                    had_storage: storage,
                };
            }
        }
    }
}

#[cfg(test)]
#[path = "resource_heap_state_tests.rs"]
mod tests;
