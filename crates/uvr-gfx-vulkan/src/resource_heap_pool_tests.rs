// SPDX-License-Identifier: MIT

use std::num::{NonZeroU32, NonZeroU64};

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    BufferUsageFlags, DescriptorBindingKind, ImageDesc, ImageDimension, ImageUsageFlags,
    MemoryPropertyFlags, MemoryTypeInfo, PixelFormat, QueueRole, ResourceHeapSetHandle,
    SubmissionTicket, TimelinePoint,
};

use super::ResourceHeapSetPool;
use crate::buffer::BufferRecord;
use crate::command_descriptor_bind::buffer_descriptor_wait_tickets;
use crate::command_transfer::image_copy_wait_tickets;
use crate::image::ImageTable;
use crate::image_format::MutableViewPolicy;
use crate::image_views::{CreatedImageViews, ImageSpec};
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

fn synthetic_image_table_with_ticket(
    own_ticket: SubmissionTicket,
) -> (ImageTable, uvr_gfx_core::ImageHandle) {
    let mem_type = MemoryTypeInfo {
        type_index: 0,
        heap_index: 0,
        properties: MemoryPropertyFlags::DEVICE_LOCAL,
    };
    let Some(dim) = NonZeroU32::new(32) else {
        panic!("32 is non-zero");
    };
    let desc = ImageDesc {
        dimension: ImageDimension::Tex2D,
        width: dim,
        height: dim,
        depth_or_layers: NonZeroU32::MIN,
        mip_levels: NonZeroU32::MIN,
        format: PixelFormat::Rgba8Unorm,
        sample_count: NonZeroU32::MIN,
        usage: ImageUsageFlags::SAMPLED | ImageUsageFlags::TRANSFER_DST,
    };
    let spec = ImageSpec {
        image_type: vk::ImageType::TYPE_2D,
        view_type: vk::ImageViewType::TYPE_2D,
        create_flags: vk::ImageCreateFlags::empty(),
        format: vk::Format::R8G8B8A8_UNORM,
        alt_color_format: None,
        mutable_view_policy: MutableViewPolicy::None,
        aspect: vk::ImageAspectFlags::COLOR,
        sampling_swizzle: None,
        extent: vk::Extent3D {
            width: 32,
            height: 32,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    };
    let alloc = MemoryAllocation {
        backing: AllocationBacking::Dedicated {
            block: DedicatedBlock {
                memory: vk::DeviceMemory::null(),
                size: 4096,
                memory_type: mem_type,
                is_mapped: false,
            },
        },
        memory: vk::DeviceMemory::null(),
        offset: 0,
        size: 4096,
        backing_total_size: 4096,
        memory_type: mem_type,
        mapped: None,
    };
    let views = CreatedImageViews {
        view: vk::ImageView::from_raw(100),
        sampled_view: None,
        attachment_view: None,
        alt_color_view: None,
    };
    let mut images = ImageTable::new();
    let Ok(nz) = images.reserve_handle() else {
        panic!("image handle must reserve");
    };
    let img_handle = images.insert_created(nz, &desc, spec, vk::Image::from_raw(99), alloc, views);
    let Ok(img) = images.get_mut(img_handle) else {
        panic!("inserted image must exist");
    };
    img.tickets = QueueTicketSet::from_slice(&[own_ticket]);
    (images, img_handle)
}

#[test]
fn buffer_image_copy_wait_tickets_merge_active_resource_heap_tickets_when_image_is_bound() {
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
    let heap_gfx = mk(QueueRole::Graphics, 14);
    let heap_comp = mk(QueueRole::Compute, 8);
    let own_xfer = mk(QueueRole::Transfer, 2);
    pool.record_ticket(h1, heap_gfx);
    pool.record_ticket(h2, heap_comp);

    let (mut images, img_handle) = synthetic_image_table_with_ticket(own_xfer);
    let Ok(img) = images.get_mut(img_handle) else {
        panic!("inserted image must exist");
    };

    assert_eq!(
        image_copy_wait_tickets(img, &pool),
        QueueTicketSet::from_slice(&[own_xfer])
    );

    img.resource_heap_sampled_refs = 1;
    assert_eq!(
        image_copy_wait_tickets(img, &pool),
        QueueTicketSet::from_slice(&[own_xfer, heap_gfx, heap_comp])
    );

    img.resource_heap_sampled_refs = 0;
    img.resource_heap_storage_refs = 1;
    assert_eq!(
        image_copy_wait_tickets(img, &pool),
        QueueTicketSet::from_slice(&[own_xfer, heap_gfx, heap_comp])
    );
}
