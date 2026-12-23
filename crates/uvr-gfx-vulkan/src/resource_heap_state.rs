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
use crate::resource_heap_slot_images::{HeapImageRef, HeapSlotImages};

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
        images: HeapSlotImages,
        pending_layouts: HeapSlotImages,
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
    pub evicted_images: HeapSlotImages,
    pub inserted_images: HeapSlotImages,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotRefTarget {
    Buffer(BufferHandle),
    Images(HeapSlotImages),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageOccupant {
    Vacant,
    Live(ImageHandle),
    Destroyed,
}

impl ImageOccupant {
    fn new(image: Option<ImageHandle>) -> Self {
        image.map_or(Self::Vacant, Self::Live)
    }

    const fn is_occupied(self) -> bool {
        !matches!(self, Self::Vacant)
    }

    const fn live(self) -> Option<ImageHandle> {
        match self {
            Self::Live(image) => Some(image),
            Self::Vacant | Self::Destroyed => None,
        }
    }

    fn mark_destroyed(&mut self, image: ImageHandle) {
        if *self == Self::Live(image) {
            *self = Self::Destroyed;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OccupiedSlot {
    Buffer(BufferHandle),
    Images {
        sampled: ImageOccupant,
        storage: ImageOccupant,
    },
    DestroyedBuffer,
}

const fn live_images(sampled: ImageOccupant, storage: ImageOccupant) -> HeapSlotImages {
    HeapSlotImages {
        sampled: sampled.live(),
        storage: storage.live(),
    }
}

pub(crate) struct DrainedHeapResources {
    pub buffers: Vec<(BufferHandle, u32)>,
    pub images: Vec<HeapImageRef>,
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
            Some(OccupiedSlot::Images { sampled, storage }) => {
                let images = live_images(sampled, storage);
                (!images.is_empty()).then_some(SlotRefTarget::Images(images))
            }
            None | Some(OccupiedSlot::DestroyedBuffer) => None,
        }
    }

    pub(crate) fn apply_slot_change(
        &mut self,
        index: u32,
        next: SlotOccupancyChange,
    ) -> SlotTransitionActions {
        let prev = self.slots.remove(&index);
        let no_images = HeapSlotImages::default();
        let (had_buffer, had_sampled, had_storage, evicted_buffer, evicted_images) = match prev {
            None => (false, false, false, None, no_images),
            Some(OccupiedSlot::Buffer(old_buf)) => {
                dec_refcount(&mut self.buffer_refcounts, old_buf);
                (true, false, false, Some(old_buf), no_images)
            }
            Some(OccupiedSlot::Images { sampled, storage }) => {
                let images = live_images(sampled, storage);
                for entry in images.refs() {
                    dec_refcount(&mut self.image_refcounts, entry.image);
                }
                (
                    false,
                    sampled.is_occupied(),
                    storage.is_occupied(),
                    None,
                    images,
                )
            }
            Some(OccupiedSlot::DestroyedBuffer) => (true, false, false, None, no_images),
        };
        let mut actions = SlotTransitionActions {
            evicted_buffer,
            evicted_images,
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
                images,
                pending_layouts,
            } => {
                if had_buffer {
                    actions.clear_buffer = true;
                    actions.meta_write = Some([0, 0]);
                }
                actions.clear_sampled_image = had_sampled && images.sampled.is_none();
                actions.clear_storage_image = had_storage && images.storage.is_none();
                if !images.is_empty() {
                    self.slots.extend([(
                        index,
                        OccupiedSlot::Images {
                            sampled: ImageOccupant::new(images.sampled),
                            storage: ImageOccupant::new(images.storage),
                        },
                    )]);
                    for entry in images.refs() {
                        inc_refcount(&mut self.image_refcounts, entry.image);
                    }
                    actions.inserted_images = images;
                    self.pending_layout_images
                        .extend(pending_layouts.refs().map(|entry| entry.image));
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
            if let OccupiedSlot::Images { sampled, storage } = slot {
                images.extend(live_images(sampled, storage).refs());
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
                *slot = OccupiedSlot::DestroyedBuffer;
            }
        }
    }

    pub(crate) fn on_image_destroyed(&mut self, image: ImageHandle) {
        self.pending_layout_images.retain(|&h| h != image);
        if self.image_refcounts.remove(&image).is_none() {
            return;
        }
        for slot in self.slots.values_mut() {
            if let OccupiedSlot::Images { sampled, storage } = slot {
                sampled.mark_destroyed(image);
                storage.mark_destroyed(image);
            }
        }
    }
}

#[cfg(test)]
#[path = "resource_heap_state_tests.rs"]
mod tests;
