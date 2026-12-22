// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    GfxError, MemoryPropertyFlags, MemoryTypeInfo, QueueRole, SubmissionTicket, TimelinePoint,
};

use super::{MemoryPool, RetiredHandle, VulkanAllocator};
use crate::error::VulkanError;
use crate::memory_select::{PoolKey, TilingClass};
use crate::queue_tickets::QueueTicketSet;
use crate::slab::{AllocationBacking, MemoryAllocation, MemorySlab};
use crate::sync_tracker::CompletionTracker;
use crate::tlsf::TlsfRegion;

fn synthetic_slab(id: u64, size: u64, mem_type: MemoryTypeInfo) -> MemorySlab {
    MemorySlab {
        id,
        memory: vk::DeviceMemory::null(),
        size,
        memory_type: mem_type,
        mapped: None,
        tlsf: TlsfRegion::new(size),
    }
}

fn point(raw: u64) -> TimelinePoint {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("timeline point must be non-zero");
    };
    TimelinePoint::new(nz)
}

fn ticket(role: QueueRole, raw: u64) -> SubmissionTicket {
    SubmissionTicket {
        role,
        point: point(raw),
    }
}

fn abandon_allocation(alloc: MemoryAllocation) {
    if let AllocationBacking::Slab { tlsf, .. } = alloc.backing {
        tlsf.abandon();
    }
}

fn drain_abandoned_buffers(
    allocator: &mut VulkanAllocator,
    tracker: &CompletionTracker,
) -> Result<(u64, Vec<vk::Buffer>), VulkanError> {
    let mut released_buffers = Vec::new();
    let freed = allocator.drain_retired_with(
        |t| tracker.is_completed(t.role, t.point),
        |_, item| {
            if let RetiredHandle::Buffer(buf) = item.handle {
                released_buffers.push(buf);
            }
            abandon_allocation(item.allocation);
            Ok(1024)
        },
    )?;
    Ok((freed, released_buffers))
}

fn drain_slab_buffers(
    allocator: &mut VulkanAllocator,
    tracker: &CompletionTracker,
) -> Result<(u64, Vec<vk::Buffer>), VulkanError> {
    let mut released_buffers = Vec::new();
    let freed = allocator.drain_retired_with(
        |t| tracker.is_completed(t.role, t.point),
        |alloc, item| {
            if let RetiredHandle::Buffer(buf) = item.handle {
                released_buffers.push(buf);
            }
            match item.allocation.backing {
                AllocationBacking::Slab {
                    pool_key,
                    slab_id,
                    tlsf,
                } => {
                    let reclaimed = alloc.release_slab_allocation(pool_key, slab_id, tlsf)?;
                    Ok(reclaimed.map_or(0, |slab| slab.size))
                }
                AllocationBacking::Dedicated { .. } => Ok(0),
            }
        },
    )?;
    Ok((freed, released_buffers))
}

#[test]
fn freeing_slab_allocations_reclaims_excess_empty_slabs_and_keeps_one_warm_slab() {
    let mem_type = MemoryTypeInfo {
        type_index: 0,
        heap_index: 0,
        properties: MemoryPropertyFlags::DEVICE_LOCAL,
    };
    let pool_key = PoolKey::new(0, TilingClass::NonLinear, false, false, 4096);
    let mut allocator = VulkanAllocator::new(1);

    let mut slab1 = synthetic_slab(1, 4096, mem_type);
    let mut slab2 = synthetic_slab(2, 8192, mem_type);
    let mut slab3 = synthetic_slab(3, 16_384, mem_type);
    let Some(alloc1) = slab1.allocate(pool_key, 2048, 256) else {
        panic!("slab1 allocation must succeed");
    };
    let Some(alloc2) = slab2.allocate(pool_key, 4096, 256) else {
        panic!("slab2 allocation must succeed");
    };
    let Some(alloc3) = slab3.allocate(pool_key, 8192, 256) else {
        panic!("slab3 allocation must succeed");
    };

    let mut pool = MemoryPool::default();
    pool.slabs.push(slab1);
    pool.slabs.push(slab2);
    pool.slabs.push(slab3);
    pool.last_slab_size = Some(16_384);
    allocator.pools.extend([(pool_key, pool)]);
    allocator.live_device_allocations = 3;
    allocator.heap_own_allocated[0] = 4096 + 8192 + 16_384;

    let AllocationBacking::Slab {
        pool_key: pk2,
        slab_id: sid2,
        tlsf: tlsf2,
    } = alloc2.backing
    else {
        panic!("expected slab backing for alloc2");
    };
    let Ok(reclaimed_first_empty) = allocator.release_slab_allocation(pk2, sid2, tlsf2) else {
        panic!("releasing alloc2 must succeed");
    };
    assert!(reclaimed_first_empty.is_none());
    assert_eq!(allocator.live_device_allocations, 3);
    assert_eq!(allocator.heap_own_allocated[0], 4096 + 8192 + 16_384);

    let AllocationBacking::Slab {
        pool_key: pk3,
        slab_id: sid3,
        tlsf: tlsf3,
    } = alloc3.backing
    else {
        panic!("expected slab backing for alloc3");
    };
    let Ok(reclaimed) = allocator.release_slab_allocation(pk3, sid3, tlsf3) else {
        panic!("releasing alloc3 must succeed");
    };
    let Some(reclaimed_slab) = reclaimed else {
        panic!("second emptied slab must be reclaimed");
    };
    assert_eq!(reclaimed_slab.id, 3);
    assert_eq!(reclaimed_slab.size, 16_384);
    assert_eq!(allocator.live_device_allocations, 2);
    assert_eq!(allocator.heap_own_allocated[0], 4096 + 8192);
    assert_eq!(
        allocator
            .pools
            .get(&pool_key)
            .and_then(|p| p.last_slab_size),
        Some(8192)
    );
    let stats = allocator.stats(0, 0);
    assert_eq!(stats.slab_count, 2);
    assert_eq!(stats.slab_capacity_bytes, 4096 + 8192);

    let AllocationBacking::Slab {
        pool_key: pk1,
        slab_id: sid1,
        tlsf: tlsf1,
    } = alloc1.backing
    else {
        panic!("expected slab backing for alloc1");
    };
    let Ok(reclaimed_second) = allocator.release_slab_allocation(pk1, sid1, tlsf1) else {
        panic!("releasing alloc1 must succeed");
    };
    let Some(reclaimed_slab1) = reclaimed_second else {
        panic!("emptying slab1 while slab2 is already empty must reclaim slab1");
    };
    assert_eq!(reclaimed_slab1.id, 1);
    assert_eq!(reclaimed_slab1.size, 4096);
    assert_eq!(allocator.live_device_allocations, 1);
    assert_eq!(allocator.heap_own_allocated[0], 8192);
    assert_eq!(allocator.stats(0, 0).slab_count, 1);
}

#[test]
fn retired_resources_wait_for_all_pending_queue_tickets_before_draining() {
    let mem_type = MemoryTypeInfo {
        type_index: 0,
        heap_index: 0,
        properties: MemoryPropertyFlags::DEVICE_LOCAL,
    };
    let pool_key = PoolKey::new(0, TilingClass::Linear, false, false, 4096);
    let mut slab = synthetic_slab(1, 16_384, mem_type);
    let Some(alloc_dual) = slab.allocate(pool_key, 1024, 256) else {
        panic!("dual allocation must succeed");
    };
    let Some(alloc_transfer) = slab.allocate(pool_key, 1024, 256) else {
        panic!("transfer allocation must succeed");
    };
    let Some(alloc_graphics) = slab.allocate(pool_key, 1024, 256) else {
        panic!("graphics allocation must succeed");
    };

    let mut allocator = VulkanAllocator::new(1);
    let buf_dual = vk::Buffer::from_raw(10);
    let buf_transfer = vk::Buffer::from_raw(20);
    let buf_graphics = vk::Buffer::from_raw(30);

    allocator.retire_resource(
        Some(buf_dual),
        alloc_dual,
        QueueTicketSet::from_slice(&[
            ticket(QueueRole::Graphics, 5),
            ticket(QueueRole::Transfer, 3),
        ]),
    );
    allocator.retire_resource(
        Some(buf_transfer),
        alloc_transfer,
        QueueTicketSet::from_slice(&[ticket(QueueRole::Transfer, 3)]),
    );
    allocator.retire_resource(
        Some(buf_graphics),
        alloc_graphics,
        QueueTicketSet::from_slice(&[ticket(QueueRole::Graphics, 2)]),
    );

    let Ok(tracker) = CompletionTracker::new() else {
        panic!("completion tracker must spawn");
    };
    tracker.mark_completed(QueueRole::Transfer, point(3));
    let Ok((freed_transfer, released_transfer)) = drain_abandoned_buffers(&mut allocator, &tracker)
    else {
        panic!("drain_retired_with must succeed");
    };
    assert_eq!(freed_transfer, 1024);
    assert_eq!(released_transfer, vec![buf_transfer]);
    assert_eq!(allocator.retired.len(), 2);

    tracker.mark_completed(QueueRole::Graphics, point(4));
    let Ok((freed_graphics, released_graphics)) = drain_abandoned_buffers(&mut allocator, &tracker)
    else {
        panic!("drain_retired_with must succeed");
    };
    assert_eq!(freed_graphics, 1024);
    assert_eq!(released_graphics, vec![buf_graphics]);
    assert_eq!(allocator.retired.len(), 1);

    let Ok(failing) = CompletionTracker::new() else {
        panic!("completion tracker must spawn");
    };
    failing.mark_failed();
    let err = drain_abandoned_buffers(&mut allocator, &failing)
        .err()
        .map(GfxError::from);
    assert_eq!(err, Some(GfxError::CompletionActorStopped));
    assert_eq!(allocator.retired.len(), 1);

    tracker.mark_completed(QueueRole::Graphics, point(5));
    let Ok((freed_dual, released_dual)) = drain_abandoned_buffers(&mut allocator, &tracker) else {
        panic!("drain_retired_with must succeed");
    };
    assert_eq!(freed_dual, 1024);
    assert_eq!(released_dual, vec![buf_dual]);
    assert!(allocator.retired.is_empty());
}

#[test]
fn drain_retired_preserves_remaining_items_when_release_fails() {
    let mem_type = MemoryTypeInfo {
        type_index: 0,
        heap_index: 0,
        properties: MemoryPropertyFlags::DEVICE_LOCAL,
    };
    let pool_key = PoolKey::new(0, TilingClass::Linear, false, false, 4096);
    let mut live_slab = synthetic_slab(1, 16_384, mem_type);
    let mut orphan_slab = synthetic_slab(99, 4096, mem_type);

    let Some(alloc_failing) = orphan_slab.allocate(pool_key, 1024, 256) else {
        panic!("orphan allocation must succeed");
    };
    let Some(alloc_ready_after) = live_slab.allocate(pool_key, 1024, 256) else {
        panic!("second ready allocation must succeed");
    };
    let Some(alloc_pending) = live_slab.allocate(pool_key, 1024, 256) else {
        panic!("pending allocation must succeed");
    };

    let mut allocator = VulkanAllocator::new(1);
    let mut pool = MemoryPool::default();
    pool.slabs.push(live_slab);
    pool.last_slab_size = Some(16_384);
    allocator.pools.extend([(pool_key, pool)]);
    allocator.live_device_allocations = 1;
    allocator.heap_own_allocated[0] = 16_384;

    let buf_failing = vk::Buffer::from_raw(100);
    let buf_ready_after = vk::Buffer::from_raw(200);
    let buf_pending = vk::Buffer::from_raw(300);

    allocator.retire_resource(
        Some(buf_failing),
        alloc_failing,
        QueueTicketSet::from_slice(&[ticket(QueueRole::Graphics, 1)]),
    );
    allocator.retire_resource(
        Some(buf_ready_after),
        alloc_ready_after,
        QueueTicketSet::from_slice(&[ticket(QueueRole::Graphics, 1)]),
    );
    allocator.retire_resource(
        Some(buf_pending),
        alloc_pending,
        QueueTicketSet::from_slice(&[ticket(QueueRole::Graphics, 5)]),
    );

    let Ok(tracker) = CompletionTracker::new() else {
        panic!("completion tracker must spawn");
    };
    tracker.mark_completed(QueueRole::Graphics, point(1));

    let err = drain_slab_buffers(&mut allocator, &tracker);
    assert!(matches!(err, Err(VulkanError::MissingSlab { slab_id: 99 })));
    assert_eq!(allocator.retired.len(), 2);

    let Ok((freed_ready, released_ready)) = drain_slab_buffers(&mut allocator, &tracker) else {
        panic!("subsequent drain must release remaining ready item");
    };
    assert_eq!(freed_ready, 0);
    assert_eq!(released_ready, vec![buf_ready_after]);
    assert_eq!(allocator.retired.len(), 1);

    tracker.mark_completed(QueueRole::Graphics, point(5));
    let Ok((freed_pending, released_pending)) = drain_slab_buffers(&mut allocator, &tracker) else {
        panic!("final drain must release pending item once complete");
    };
    assert_eq!(freed_pending, 0);
    assert_eq!(released_pending, vec![buf_pending]);
    assert!(allocator.retired.is_empty());
}
