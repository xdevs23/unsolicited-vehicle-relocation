// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    BufferUsageFlags, DescriptorBindingKind, MemoryPropertyFlags, MemoryTypeInfo, QueueRole,
    ResourceHeapSetHandle, SubmissionTicket, TimelinePoint,
};

use super::ResourceHeapSetPool;
use crate::buffer::BufferRecord;
use crate::command_descriptor_bind::buffer_descriptor_wait_tickets;
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_raw::ResourceHeapSetEntry;
use crate::resource_heap_state::ResourceHeapSlotTracker;
use crate::slab::{AllocationBacking, DedicatedBlock, MemoryAllocation};

fn synthetic_heap_entry() -> ResourceHeapSetEntry {
    let mem_type = MemoryTypeInfo {
        type_index: 0,
        heap_index: 0,
        properties: MemoryPropertyFlags::HOST_VISIBLE,
    };
    ResourceHeapSetEntry {
        buffers_layout: vk::DescriptorSetLayout::null(),
        sampled_images_layout: vk::DescriptorSetLayout::null(),
        storage_images_layout: vk::DescriptorSetLayout::null(),
        pool: vk::DescriptorPool::null(),
        buffers_set: vk::DescriptorSet::null(),
        sampled_images_set: vk::DescriptorSet::null(),
        storage_images_set: vk::DescriptorSet::null(),
        stride_buffer: vk::Buffer::null(),
        stride_allocation: MemoryAllocation {
            backing: AllocationBacking::Dedicated {
                block: DedicatedBlock {
                    memory: vk::DeviceMemory::null(),
                    size: 64,
                    memory_type: mem_type,
                    is_mapped: false,
                },
            },
            memory: vk::DeviceMemory::null(),
            offset: 0,
            size: 64,
            backing_total_size: 64,
            memory_type: mem_type,
            mapped: None,
        },
        stride_buffer_size: 64,
        descriptor_count: 8,
        tracker: ResourceHeapSlotTracker::new(),
        tickets: QueueTicketSet::default(),
    }
}

#[test]
fn active_tickets_merges_across_all_live_resource_heaps() {
    let mut pool = ResourceHeapSetPool::new();
    assert!(pool.active_tickets().is_empty());
    let Some(id1) = NonZeroU64::new(1) else {
        panic!("1 is non-zero");
    };
    let Some(id2) = NonZeroU64::new(2) else {
        panic!("2 is non-zero");
    };
    let h1 = ResourceHeapSetHandle::new(id1);
    let h2 = ResourceHeapSetHandle::new(id2);
    pool.entries
        .extend([(h1, synthetic_heap_entry()), (h2, synthetic_heap_entry())]);
    let mk = |role: QueueRole, pt: u64| SubmissionTicket {
        role,
        point: TimelinePoint::new(NonZeroU64::new(pt).unwrap_or(NonZeroU64::MIN)),
    };
    pool.record_ticket(h1, mk(QueueRole::Graphics, 4));
    pool.record_ticket(h1, mk(QueueRole::Compute, 9));
    pool.record_ticket(h2, mk(QueueRole::Graphics, 7));
    assert_eq!(
        pool.active_tickets(),
        QueueTicketSet::from_slice(&[mk(QueueRole::Graphics, 7), mk(QueueRole::Compute, 9)])
    );
}

#[test]
fn storage_buffer_descriptor_bind_merges_active_heap_tickets_only_when_referenced() {
    let mut pool = ResourceHeapSetPool::new();
    let Some(id1) = NonZeroU64::new(1) else {
        panic!("1 is non-zero");
    };
    let Some(id2) = NonZeroU64::new(2) else {
        panic!("2 is non-zero");
    };
    let h1 = ResourceHeapSetHandle::new(id1);
    let h2 = ResourceHeapSetHandle::new(id2);
    pool.entries
        .extend([(h1, synthetic_heap_entry()), (h2, synthetic_heap_entry())]);

    let mk = |role: QueueRole, pt: u64| SubmissionTicket {
        role,
        point: TimelinePoint::new(NonZeroU64::new(pt).unwrap_or(NonZeroU64::MIN)),
    };
    let heap_gfx = mk(QueueRole::Graphics, 11);
    let heap_comp = mk(QueueRole::Compute, 6);
    let own_xfer = mk(QueueRole::Transfer, 3);
    pool.record_ticket(h1, heap_gfx);
    pool.record_ticket(h2, heap_comp);

    let mem_type = MemoryTypeInfo {
        type_index: 0,
        heap_index: 0,
        properties: MemoryPropertyFlags::DEVICE_LOCAL,
    };
    let mut record = BufferRecord {
        buffer: vk::Buffer::from_raw(42),
        size: 512,
        usage: BufferUsageFlags::STORAGE | BufferUsageFlags::UNIFORM,
        allocation: MemoryAllocation {
            backing: AllocationBacking::Dedicated {
                block: DedicatedBlock {
                    memory: vk::DeviceMemory::null(),
                    size: 512,
                    memory_type: mem_type,
                    is_mapped: false,
                },
            },
            memory: vk::DeviceMemory::null(),
            offset: 0,
            size: 512,
            backing_total_size: 512,
            memory_type: mem_type,
            mapped: None,
        },
        resource_heap_refs: 0,
        tickets: QueueTicketSet::from_slice(&[own_xfer]),
    };

    assert_eq!(
        buffer_descriptor_wait_tickets(&record, DescriptorBindingKind::StorageBuffer, &pool),
        QueueTicketSet::from_slice(&[own_xfer])
    );
    assert_eq!(
        buffer_descriptor_wait_tickets(&record, DescriptorBindingKind::UniformBuffer, &pool),
        QueueTicketSet::from_slice(&[own_xfer])
    );

    record.resource_heap_refs = 1;
    assert_eq!(
        buffer_descriptor_wait_tickets(&record, DescriptorBindingKind::StorageBuffer, &pool),
        QueueTicketSet::from_slice(&[own_xfer, heap_gfx, heap_comp])
    );
    assert_eq!(
        buffer_descriptor_wait_tickets(&record, DescriptorBindingKind::UniformBuffer, &pool),
        QueueTicketSet::from_slice(&[own_xfer])
    );
}
