// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    BufferElement, BufferFormat, BufferHandle, GfxError, ImageHandle, QueueRole, SubmissionTicket,
    TimelinePoint,
};

use super::{
    ResourceHeapSlotTracker, SlotOccupancyChange, SlotRefTarget, buffer_descriptor_offset_shift,
    collect_occupied_overwrite_wait_tickets, compute_meta_flush_span, decrement_refcount_pair,
    image_heap_target_layout, increment_refcount_pair, validate_resource_heap_index,
};
use crate::command_descriptor_bind::make_buffer_descriptor_info;
use crate::command_record::NullDescriptorSupport;
use crate::image::ImageTable;
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_commit::decrement_image_refs;
use crate::resource_heap_slot_images::{HeapImageRef, HeapSlotImages};

fn raw_element(stride: u32) -> BufferElement {
    let Some(element) = BufferElement::new(stride, BufferFormat::RAW) else {
        panic!("stride {stride} must be representable");
    };
    element
}

fn buf(id: u64) -> BufferHandle {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("test buffer id must be non-zero");
    };
    BufferHandle::new(nz)
}

fn img(id: u64) -> ImageHandle {
    let Some(nz) = NonZeroU64::new(id) else {
        panic!("test image id must be non-zero");
    };
    ImageHandle::new(nz)
}

const fn slot_images(sampled: Option<ImageHandle>, storage: Option<ImageHandle>) -> HeapSlotImages {
    HeapSlotImages { sampled, storage }
}

fn release_image_refs(
    refs: &mut HashMap<ImageHandle, (u32, u32)>,
    released: impl Iterator<Item = HeapImageRef>,
) {
    for old in released {
        let (sampled, storage) = refs.entry(old.image).or_insert((0, 0));
        assert!(decrement_refcount_pair(sampled, storage, old.sampled, old.storage).is_ok());
    }
}

fn ticket(role: QueueRole, raw: u64) -> SubmissionTicket {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("ticket point must be non-zero");
    };
    SubmissionTicket {
        role,
        point: TimelinePoint::new(nz),
    }
}

#[test]
fn resource_heap_index_validation_and_layout_target_selection_hold() {
    assert!(validate_resource_heap_index(0, 4).is_ok());
    assert!(validate_resource_heap_index(3, 4).is_ok());
    assert_eq!(
        validate_resource_heap_index(4, 4).map_err(GfxError::from),
        Err(GfxError::ResourceHeapIndexOutOfBounds {
            index: 4,
            descriptor_count: 4,
        })
    );

    assert_eq!(
        image_heap_target_layout(vk::ImageUsageFlags::SAMPLED, vk::ImageAspectFlags::COLOR),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    );
    assert_eq!(
        image_heap_target_layout(vk::ImageUsageFlags::SAMPLED, vk::ImageAspectFlags::DEPTH),
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    );
    assert_eq!(
        image_heap_target_layout(
            vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        ),
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    );
    assert_eq!(
        image_heap_target_layout(
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
            vk::ImageAspectFlags::COLOR,
        ),
        vk::ImageLayout::GENERAL
    );
    assert_eq!(
        image_heap_target_layout(vk::ImageUsageFlags::STORAGE, vk::ImageAspectFlags::DEPTH),
        vk::ImageLayout::GENERAL
    );
}

#[test]
fn slot_tracker_maintains_refcounts_evictions_meta_writes_and_destroyed_tombstones() {
    let mut tracker = ResourceHeapSlotTracker::new();
    let mut refs: HashMap<ImageHandle, (u32, u32)> = HashMap::new();
    let apply = |tracker: &mut ResourceHeapSlotTracker,
                 refs: &mut HashMap<ImageHandle, (u32, u32)>,
                 index: u32,
                 change: SlotOccupancyChange| {
        let actions = tracker.apply_slot_change(index, change);
        release_image_refs(refs, actions.evicted_images.refs());
        for new in actions.inserted_images.refs() {
            let (sampled, storage) = refs.entry(new.image).or_insert((0, 0));
            assert!(increment_refcount_pair(sampled, storage, new.sampled, new.storage).is_ok());
        }
        actions
    };

    let buf_a = buf(10);
    let buf_b = buf(11);
    let img_a = img(1);
    let img_b = img(2);

    assert!(!tracker.is_slot_occupied(0));
    let a1 = apply(
        &mut tracker,
        &mut refs,
        0,
        SlotOccupancyChange::Buffer {
            buffer: buf_a,
            element: raw_element(32),
            offset_shift: 12,
        },
    );
    assert_eq!(a1.meta_write, Some([32, 12]));
    assert!(!a1.clear_buffer);
    assert_eq!(a1.evicted_buffer, None);
    assert_eq!(a1.inserted_buffer, Some(buf_a));
    assert!(tracker.is_slot_occupied(0));

    let a2 = apply(
        &mut tracker,
        &mut refs,
        0,
        SlotOccupancyChange::Image {
            images: slot_images(Some(img_a), Some(img_a)),
            pending_layouts: slot_images(Some(img_a), Some(img_a)),
        },
    );
    assert!(a2.clear_buffer);
    assert_eq!(a2.evicted_buffer, Some(buf_a));
    assert_eq!(a2.inserted_buffer, None);
    assert_eq!(a2.meta_write, Some([0, 0]));
    assert!(tracker.contains_image(img_a));
    assert_eq!(refs.get(&img_a), Some(&(1, 1)));
    assert!(tracker.pending_layout_images().contains(&img_a));

    let a3 = apply(
        &mut tracker,
        &mut refs,
        0,
        SlotOccupancyChange::Image {
            images: slot_images(Some(img_b), None),
            pending_layouts: HeapSlotImages::default(),
        },
    );
    assert!(!a3.clear_sampled_image);
    assert!(a3.clear_storage_image);
    assert_eq!(a3.evicted_images, slot_images(Some(img_a), Some(img_a)));
    assert_eq!(refs.get(&img_a), Some(&(0, 0)));
    assert_eq!(refs.get(&img_b), Some(&(1, 0)));

    let a4 = apply(
        &mut tracker,
        &mut refs,
        1,
        SlotOccupancyChange::Buffer {
            buffer: buf_b,
            element: raw_element(16),
            offset_shift: 4,
        },
    );
    assert_eq!(a4.meta_write, Some([16, 4]));
    tracker.on_buffer_destroyed(buf_b);
    assert!(tracker.is_slot_occupied(1));
    let a5 = apply(&mut tracker, &mut refs, 1, SlotOccupancyChange::Empty);
    assert!(a5.clear_buffer && a5.clear_sampled_image && a5.clear_storage_image);
    assert_eq!(a5.meta_write, Some([0, 0]));
    assert_eq!(a5.evicted_buffer, None);
    assert!(!tracker.is_slot_occupied(1));

    let drained = tracker.drain_all_resources();
    assert_eq!(drained.buffers, []);
    assert_eq!(
        drained.images,
        vec![HeapImageRef {
            image: img_b,
            sampled: true,
            storage: false,
        }]
    );
    release_image_refs(&mut refs, drained.images.into_iter());
    assert_eq!(refs.get(&img_b), Some(&(0, 0)));
    assert!(tracker.pending_layout_images().is_empty());
}

#[test]
fn slot_with_separate_sampled_and_storage_images_tracks_and_tombstones_each_side() {
    let mut tracker = ResourceHeapSlotTracker::new();
    let (depth, companion) = (img(1), img(2));
    let split = slot_images(Some(depth), Some(companion));
    let inserted = tracker.apply_slot_change(
        0,
        SlotOccupancyChange::Image {
            images: split,
            pending_layouts: slot_images(None, Some(companion)),
        },
    );
    let refs: Vec<HeapImageRef> = inserted.inserted_images.refs().collect();
    assert_eq!(
        refs,
        vec![
            HeapImageRef {
                image: depth,
                sampled: true,
                storage: false,
            },
            HeapImageRef {
                image: companion,
                sampled: false,
                storage: true,
            },
        ]
    );
    assert!(tracker.contains_image(depth) && tracker.contains_image(companion));
    assert!(!tracker.pending_layout_images().contains(&depth));
    assert!(tracker.pending_layout_images().contains(&companion));

    tracker.on_image_destroyed(companion);
    assert_eq!(
        tracker.slot_ref_target(0),
        Some(SlotRefTarget::Images(slot_images(Some(depth), None)))
    );
    let replaced = tracker.apply_slot_change(
        0,
        SlotOccupancyChange::Image {
            images: slot_images(Some(depth), None),
            pending_layouts: HeapSlotImages::default(),
        },
    );
    assert!(replaced.clear_storage_image && !replaced.clear_sampled_image);
    assert_eq!(replaced.evicted_images, slot_images(Some(depth), None));
}

#[test]
fn slot_tracker_maintains_buffer_refcounts_across_write_overwrite_clear_and_drain() {
    let mut tracker = ResourceHeapSlotTracker::new();
    let mut buf_refs: HashMap<BufferHandle, u32> = HashMap::new();
    let apply_buf = |tracker: &mut ResourceHeapSlotTracker,
                     refs: &mut HashMap<BufferHandle, u32>,
                     index: u32,
                     change: SlotOccupancyChange| {
        let actions = tracker.apply_slot_change(index, change);
        if let Some(old_buf) = actions.evicted_buffer {
            let entry = refs.entry(old_buf).or_insert(0);
            assert!(*entry > 0);
            *entry -= 1;
        }
        if let Some(new_buf) = actions.inserted_buffer {
            let entry = refs.entry(new_buf).or_insert(0);
            *entry += 1;
        }
        actions
    };

    let buf_a = buf(20);
    let buf_b = buf(21);
    let mk_buf = |buffer: BufferHandle| SlotOccupancyChange::Buffer {
        buffer,
        element: raw_element(16),
        offset_shift: 0,
    };

    let w0 = apply_buf(&mut tracker, &mut buf_refs, 0, mk_buf(buf_a));
    assert_eq!(w0.evicted_buffer, None);
    assert_eq!(w0.inserted_buffer, Some(buf_a));
    assert_eq!(buf_refs.get(&buf_a), Some(&1));

    let w1 = apply_buf(&mut tracker, &mut buf_refs, 1, mk_buf(buf_a));
    assert_eq!(w1.inserted_buffer, Some(buf_a));
    assert_eq!(buf_refs.get(&buf_a), Some(&2));

    let ow = apply_buf(&mut tracker, &mut buf_refs, 0, mk_buf(buf_b));
    assert_eq!(ow.evicted_buffer, Some(buf_a));
    assert_eq!(ow.inserted_buffer, Some(buf_b));
    assert_eq!(buf_refs.get(&buf_a), Some(&1));
    assert_eq!(buf_refs.get(&buf_b), Some(&1));

    let clr = apply_buf(&mut tracker, &mut buf_refs, 0, SlotOccupancyChange::Empty);
    assert_eq!(clr.evicted_buffer, Some(buf_b));
    assert_eq!(clr.inserted_buffer, None);
    assert_eq!(buf_refs.get(&buf_b), Some(&0));

    let w2 = apply_buf(&mut tracker, &mut buf_refs, 2, mk_buf(buf_a));
    assert_eq!(w2.inserted_buffer, Some(buf_a));
    assert_eq!(buf_refs.get(&buf_a), Some(&2));

    let drained = tracker.drain_all_resources();
    assert_eq!(drained.buffers, vec![(buf_a, 2)]);
    for (h, count) in drained.buffers {
        let entry = buf_refs.entry(h).or_insert(0);
        *entry -= count;
    }
    assert_eq!(buf_refs.get(&buf_a), Some(&0));
}

#[test]
fn occupied_overwrite_waits_only_on_occupied_slots_with_pending_tickets() {
    let mut tracker = ResourceHeapSlotTracker::new();
    let mut tickets = QueueTicketSet::default();
    let gfx_t = ticket(QueueRole::Graphics, 3);
    let xfer_t = ticket(QueueRole::Transfer, 5);
    tickets.record(gfx_t);
    tickets.record(xfer_t);

    let fresh = collect_occupied_overwrite_wait_tickets(&tracker, tickets, [0, 1], |_| Ok(false));
    assert_eq!(fresh.ok(), Some(QueueTicketSet::default()));

    let inserted = tracker.apply_slot_change(
        1,
        SlotOccupancyChange::Buffer {
            buffer: buf(1),
            element: raw_element(16),
            offset_shift: 0,
        },
    );
    assert_eq!(inserted.meta_write, Some([16, 0]));
    let fresh_other =
        collect_occupied_overwrite_wait_tickets(&tracker, tickets, [0, 2], |_| Ok(false));
    assert_eq!(fresh_other.ok(), Some(QueueTicketSet::default()));

    let overwrite =
        collect_occupied_overwrite_wait_tickets(&tracker, tickets, [0, 1], |t| Ok(t == gfx_t));
    assert_eq!(overwrite.ok(), Some(QueueTicketSet::from_slice(&[xfer_t])));

    let completed = collect_occupied_overwrite_wait_tickets(&tracker, tickets, [1], |_| Ok(true));
    assert_eq!(completed.ok(), Some(QueueTicketSet::default()));

    tracker.on_buffer_destroyed(buf(1));
    let overwrite_tombstone =
        collect_occupied_overwrite_wait_tickets(&tracker, tickets, [1], |_| Ok(false));
    assert_eq!(overwrite_tombstone.ok(), Some(tickets));
}

#[test]
fn offset_shift_coalesced_meta_flush_span_and_refcount_errors_are_exact() {
    let raw_buf = vk::Buffer::from_raw(7);
    let unaligned = make_buffer_descriptor_info(
        raw_buf,
        1024,
        76,
        128,
        64,
        134_217_728,
        NullDescriptorSupport::Enabled,
    );
    assert_eq!(unaligned.offset, 64);
    assert_eq!(
        buffer_descriptor_offset_shift(1024, 76, &unaligned).ok(),
        Some(12)
    );

    let oob = make_buffer_descriptor_info(
        raw_buf,
        1024,
        2048,
        64,
        64,
        134_217_728,
        NullDescriptorSupport::Enabled,
    );
    assert_eq!(
        buffer_descriptor_offset_shift(1024, 2048, &oob).ok(),
        Some(0)
    );

    assert_eq!(compute_meta_flush_span(2, 5).ok(), Some((16, 32)));
    assert_eq!(compute_meta_flush_span(0, 0).ok(), Some((0, 8)));

    let mut sampled = 0u32;
    let mut storage = 1u32;
    assert_eq!(
        decrement_refcount_pair(&mut sampled, &mut storage, true, true).map_err(GfxError::from),
        Err(GfxError::AllocatorStateCorrupted)
    );
    assert_eq!(storage, 1);

    let mut max_s = u32::MAX;
    let mut max_u = 0u32;
    assert_eq!(
        increment_refcount_pair(&mut max_s, &mut max_u, true, true).map_err(GfxError::from),
        Err(GfxError::AllocatorStateCorrupted)
    );
    assert_eq!(max_u, 0);

    let mut empty_images = ImageTable::new();
    let missing = img(99);
    assert_eq!(
        decrement_image_refs(
            &mut empty_images,
            HeapImageRef {
                image: missing,
                sampled: true,
                storage: false,
            },
        )
        .map_err(GfxError::from),
        Err(GfxError::InvalidImageHandle { handle: missing })
    );
}
