// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    BufferElement, BufferHandle, BufferUsageFlags, GfxError, ImageHandle, MemoryPropertyFlags,
    MemoryTypeInfo, QueueRole, SubmissionTicket, TimelinePoint, UploadRoute,
};

use super::{BufferRecord, BufferTable};
use crate::image::ImageTable;
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_commit::apply_slot_changes_atomically;
use crate::resource_heap_slot_images::HeapSlotImages;
use crate::resource_heap_state::{ResourceHeapSlotTracker, SlotOccupancyChange, SlotRefTarget};
use crate::slab::{AllocationBacking, DedicatedBlock, MemoryAllocation};

fn buf_handle(raw: u64) -> BufferHandle {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("test buffer handle must be non-zero");
    };
    BufferHandle::new(nz)
}

fn ticket(role: QueueRole, raw: u64) -> SubmissionTicket {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("test ticket point must be non-zero");
    };
    SubmissionTicket {
        role,
        point: TimelinePoint::new(nz),
    }
}

fn insert_synthetic_buffer(
    table: &mut BufferTable,
    raw_id: u64,
    size: u64,
    usage: BufferUsageFlags,
) -> BufferHandle {
    let handle = buf_handle(raw_id);
    let mem_type = MemoryTypeInfo {
        type_index: 0,
        heap_index: 0,
        properties: MemoryPropertyFlags::DEVICE_LOCAL,
    };
    let allocation = MemoryAllocation {
        backing: AllocationBacking::Dedicated {
            block: DedicatedBlock {
                memory: vk::DeviceMemory::null(),
                size,
                memory_type: mem_type,
                is_mapped: false,
            },
        },
        memory: vk::DeviceMemory::null(),
        offset: 0,
        size,
        backing_total_size: size,
        memory_type: mem_type,
        mapped: None,
    };
    let record = BufferRecord {
        buffer: vk::Buffer::from_raw(raw_id),
        size,
        usage,
        allocation,
        resource_heap_refs: 0,
        tickets: QueueTicketSet::default(),
    };
    table.buffers.extend([(handle, record)]);
    handle
}

#[test]
fn resource_heap_refs_track_transitions_and_propagate_pending_upload_tickets() {
    let mut table = BufferTable::new();
    let buf_a = insert_synthetic_buffer(
        &mut table,
        1,
        256,
        BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_DST,
    );
    let buf_b = insert_synthetic_buffer(
        &mut table,
        2,
        256,
        BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_DST,
    );

    let pre_insert_xfer = ticket(QueueRole::Transfer, 4);
    table.record_ticket(buf_a, pre_insert_xfer);
    assert!(table.heap_buffer_upload_tickets().is_empty());

    assert!(table.increment_resource_heap_refs(buf_a).is_ok());
    assert_eq!(table.get(buf_a).map(|r| r.resource_heap_refs).ok(), Some(1));
    assert_eq!(
        table.heap_buffer_upload_tickets(),
        QueueTicketSet::from_slice(&[pre_insert_xfer])
    );

    assert!(table.increment_resource_heap_refs(buf_a).is_ok());
    assert_eq!(table.get(buf_a).map(|r| r.resource_heap_refs).ok(), Some(2));

    let in_heap_xfer = ticket(QueueRole::Transfer, 9);
    table.record_ticket(buf_a, in_heap_xfer);
    assert_eq!(
        table.heap_buffer_upload_tickets(),
        QueueTicketSet::from_slice(&[in_heap_xfer])
    );

    let unreferenced_xfer = ticket(QueueRole::Transfer, 15);
    table.record_ticket(buf_b, unreferenced_xfer);
    assert_eq!(
        table.heap_buffer_upload_tickets(),
        QueueTicketSet::from_slice(&[in_heap_xfer])
    );

    assert!(table.decrement_resource_heap_refs(buf_a, 2).is_ok());
    assert_eq!(table.get(buf_a).map(|r| r.resource_heap_refs).ok(), Some(0));
    assert_eq!(
        table
            .decrement_resource_heap_refs(buf_a, 1)
            .map_err(GfxError::from),
        Err(GfxError::AllocatorStateCorrupted)
    );

    if let Some(rec) = table.buffers.get_mut(&buf_b) {
        rec.resource_heap_refs = u32::MAX;
    }
    assert_eq!(
        table
            .increment_resource_heap_refs(buf_b)
            .map_err(GfxError::from),
        Err(GfxError::AllocatorStateCorrupted)
    );
}

#[test]
fn upload_target_copy_endpoint_and_effective_tickets_merge_heap_tickets_only_when_referenced() {
    let mut table = BufferTable::new();
    let bound = insert_synthetic_buffer(
        &mut table,
        10,
        512,
        BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_DST | BufferUsageFlags::TRANSFER_SRC,
    );
    let unbound = insert_synthetic_buffer(
        &mut table,
        11,
        512,
        BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_DST | BufferUsageFlags::TRANSFER_SRC,
    );

    let own_xfer = ticket(QueueRole::Transfer, 3);
    let heap_gfx = ticket(QueueRole::Graphics, 12);
    let heap_comp = ticket(QueueRole::Compute, 7);
    let heap_tickets = QueueTicketSet::from_slice(&[heap_gfx, heap_comp]);

    table.record_ticket(bound, own_xfer);
    table.record_ticket(unbound, own_xfer);
    assert!(table.increment_resource_heap_refs(bound).is_ok());

    let Ok(bound_target) = table.upload_target(bound, 0, 128, heap_tickets) else {
        panic!("bound upload_target must succeed");
    };
    assert_eq!(bound_target.route, UploadRoute::StagedCopy);
    assert_eq!(
        bound_target.tickets,
        QueueTicketSet::from_slice(&[own_xfer, heap_gfx, heap_comp])
    );

    let Ok(unbound_target) = table.upload_target(unbound, 0, 128, heap_tickets) else {
        panic!("unbound upload_target must succeed");
    };
    assert_eq!(
        unbound_target.tickets,
        QueueTicketSet::from_slice(&[own_xfer])
    );

    let Ok((_, bound_copy_tickets)) =
        table.copy_endpoint(bound, 0, 64, BufferUsageFlags::TRANSFER_DST, heap_tickets)
    else {
        panic!("bound copy_endpoint must succeed");
    };
    assert_eq!(
        bound_copy_tickets,
        QueueTicketSet::from_slice(&[own_xfer, heap_gfx, heap_comp])
    );

    let Ok((_, unbound_copy_tickets)) =
        table.copy_endpoint(unbound, 0, 64, BufferUsageFlags::TRANSFER_DST, heap_tickets)
    else {
        panic!("unbound copy_endpoint must succeed");
    };
    assert_eq!(
        unbound_copy_tickets,
        QueueTicketSet::from_slice(&[own_xfer])
    );

    let Ok(bound_rec) = table.get(bound) else {
        panic!("bound record must exist");
    };
    assert_eq!(
        BufferTable::effective_tickets(bound_rec, heap_tickets),
        QueueTicketSet::from_slice(&[own_xfer, heap_gfx, heap_comp])
    );

    assert!(table.decrement_resource_heap_refs(bound, 1).is_ok());
    let Ok(after_evict) = table.upload_target(bound, 0, 128, heap_tickets) else {
        panic!("upload_target after eviction must succeed");
    };
    assert_eq!(after_evict.tickets, QueueTicketSet::from_slice(&[own_xfer]));
}

fn slot_buf(buffer: BufferHandle) -> SlotOccupancyChange {
    SlotOccupancyChange::Buffer {
        buffer,
        element: BufferElement::UNSPECIFIED,
        offset_shift: 0,
    }
}

#[test]
fn atomic_slot_changes_apply_refcounts_eviction_tickets_and_same_slot_overwrites() {
    let mut table = BufferTable::new();
    let mut images = ImageTable::new();
    let mut tracker = ResourceHeapSlotTracker::new();
    let buf_a = insert_synthetic_buffer(&mut table, 30, 256, BufferUsageFlags::STORAGE);
    let buf_b = insert_synthetic_buffer(&mut table, 31, 256, BufferUsageFlags::STORAGE);

    let upload_t = ticket(QueueRole::Transfer, 5);
    let heap_gfx = ticket(QueueRole::Graphics, 14);
    let heap_tickets = QueueTicketSet::from_slice(&[heap_gfx]);
    table.record_ticket(buf_a, upload_t);

    assert!(
        apply_slot_changes_atomically(
            &mut tracker,
            heap_tickets,
            &mut table,
            &mut images,
            &[(0, slot_buf(buf_a)), (1, slot_buf(buf_b))],
        )
        .is_ok()
    );
    assert_eq!(table.get(buf_a).map(|r| r.resource_heap_refs).ok(), Some(1));
    assert_eq!(table.get(buf_b).map(|r| r.resource_heap_refs).ok(), Some(1));
    assert_eq!(
        table.heap_buffer_upload_tickets(),
        QueueTicketSet::from_slice(&[upload_t])
    );

    assert!(
        apply_slot_changes_atomically(
            &mut tracker,
            heap_tickets,
            &mut table,
            &mut images,
            &[(0, slot_buf(buf_b))],
        )
        .is_ok()
    );
    assert_eq!(table.get(buf_a).map(|r| r.resource_heap_refs).ok(), Some(0));
    assert_eq!(table.get(buf_b).map(|r| r.resource_heap_refs).ok(), Some(2));
    assert_eq!(
        table.get(buf_a).map(|r| r.tickets).ok(),
        Some(QueueTicketSet::from_slice(&[upload_t, heap_gfx]))
    );

    assert!(
        apply_slot_changes_atomically(
            &mut tracker,
            heap_tickets,
            &mut table,
            &mut images,
            &[(2, slot_buf(buf_a)), (2, SlotOccupancyChange::Empty)],
        )
        .is_ok()
    );
    assert!(!tracker.is_slot_occupied(2));
    assert_eq!(table.get(buf_a).map(|r| r.resource_heap_refs).ok(), Some(0));

    if let Some(rec) = table.buffers.get_mut(&buf_b) {
        rec.resource_heap_refs = u32::MAX;
    }
    assert!(
        apply_slot_changes_atomically(
            &mut tracker,
            heap_tickets,
            &mut table,
            &mut images,
            &[(1, slot_buf(buf_b))],
        )
        .is_ok()
    );
    assert_eq!(
        table.get(buf_b).map(|r| r.resource_heap_refs).ok(),
        Some(u32::MAX)
    );
}

#[test]
fn atomic_slot_changes_leave_tracker_and_refcounts_untouched_on_overflow() {
    let mut table = BufferTable::new();
    let mut images = ImageTable::new();
    let mut tracker = ResourceHeapSlotTracker::new();
    let buf_ok = insert_synthetic_buffer(&mut table, 40, 256, BufferUsageFlags::STORAGE);
    let buf_max = insert_synthetic_buffer(&mut table, 41, 256, BufferUsageFlags::STORAGE);
    let buf_near_max = insert_synthetic_buffer(&mut table, 42, 256, BufferUsageFlags::STORAGE);

    let heap_tickets = QueueTicketSet::from_slice(&[ticket(QueueRole::Graphics, 20)]);
    table.record_ticket(buf_ok, ticket(QueueRole::Transfer, 2));

    if let Some(rec) = table.buffers.get_mut(&buf_max) {
        rec.resource_heap_refs = u32::MAX;
    }
    if let Some(rec) = table.buffers.get_mut(&buf_near_max) {
        rec.resource_heap_refs = u32::MAX - 1;
    }

    assert_eq!(
        apply_slot_changes_atomically(
            &mut tracker,
            heap_tickets,
            &mut table,
            &mut images,
            &[(0, slot_buf(buf_ok)), (1, slot_buf(buf_max))],
        )
        .map_err(GfxError::from),
        Err(GfxError::AllocatorStateCorrupted)
    );
    assert!(!tracker.is_slot_occupied(0));
    assert!(!tracker.is_slot_occupied(1));
    assert_eq!(
        table.get(buf_ok).map(|r| r.resource_heap_refs).ok(),
        Some(0)
    );
    assert_eq!(
        table.get(buf_max).map(|r| r.resource_heap_refs).ok(),
        Some(u32::MAX)
    );
    assert!(table.heap_buffer_upload_tickets().is_empty());

    assert_eq!(
        apply_slot_changes_atomically(
            &mut tracker,
            heap_tickets,
            &mut table,
            &mut images,
            &[(2, slot_buf(buf_near_max)), (3, slot_buf(buf_near_max))],
        )
        .map_err(GfxError::from),
        Err(GfxError::AllocatorStateCorrupted)
    );
    assert!(!tracker.is_slot_occupied(2));
    assert!(!tracker.is_slot_occupied(3));
    assert_eq!(
        table.get(buf_near_max).map(|r| r.resource_heap_refs).ok(),
        Some(u32::MAX - 1)
    );
}

#[test]
fn atomic_slot_changes_leave_tracker_and_refcounts_untouched_on_underflow_or_missing_image() {
    let mut table = BufferTable::new();
    let mut images = ImageTable::new();
    let mut tracker = ResourceHeapSlotTracker::new();
    let buf_ok = insert_synthetic_buffer(&mut table, 40, 256, BufferUsageFlags::STORAGE);
    let buf_underflow = insert_synthetic_buffer(&mut table, 43, 256, BufferUsageFlags::STORAGE);
    let heap_tickets = QueueTicketSet::from_slice(&[ticket(QueueRole::Graphics, 20)]);

    assert!(
        apply_slot_changes_atomically(
            &mut tracker,
            heap_tickets,
            &mut table,
            &mut images,
            &[(4, slot_buf(buf_underflow))],
        )
        .is_ok()
    );
    if let Some(rec) = table.buffers.get_mut(&buf_underflow) {
        rec.resource_heap_refs = 0;
    }
    assert_eq!(
        apply_slot_changes_atomically(
            &mut tracker,
            heap_tickets,
            &mut table,
            &mut images,
            &[(0, slot_buf(buf_ok)), (4, SlotOccupancyChange::Empty)],
        )
        .map_err(GfxError::from),
        Err(GfxError::AllocatorStateCorrupted)
    );
    assert!(!tracker.is_slot_occupied(0));
    assert_eq!(
        tracker.slot_ref_target(4),
        Some(SlotRefTarget::Buffer(buf_underflow))
    );
    assert_eq!(
        table.get(buf_ok).map(|r| r.resource_heap_refs).ok(),
        Some(0)
    );
    assert_eq!(
        table.get(buf_underflow).map(|r| r.tickets).ok(),
        Some(QueueTicketSet::default())
    );

    let Some(img_nz) = NonZeroU64::new(999) else {
        panic!("999 is non-zero");
    };
    let missing_img = ImageHandle::new(img_nz);
    assert_eq!(
        apply_slot_changes_atomically(
            &mut tracker,
            heap_tickets,
            &mut table,
            &mut images,
            &[
                (0, slot_buf(buf_ok)),
                (
                    5,
                    SlotOccupancyChange::Image {
                        images: HeapSlotImages {
                            sampled: Some(missing_img),
                            storage: None,
                        },
                        pending_layouts: HeapSlotImages::default(),
                    },
                ),
            ],
        )
        .map_err(GfxError::from),
        Err(GfxError::InvalidImageHandle {
            handle: missing_img,
        })
    );
    assert!(!tracker.is_slot_occupied(0));
    assert!(!tracker.is_slot_occupied(5));
    assert_eq!(
        table.get(buf_ok).map(|r| r.resource_heap_refs).ok(),
        Some(0)
    );
}
