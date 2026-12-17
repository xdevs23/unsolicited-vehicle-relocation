// SPDX-License-Identifier: MIT

mod backing;

use std::collections::{BTreeMap, VecDeque};

use ash::vk;
use uvr_gfx_core::{GfxError, GpuCapabilities, MemoryPoolStats, PressureCause, SubmissionTicket};

use crate::error::VulkanError;
use crate::image_views::{ImageHandles, destroy_image_handles};
use crate::instance::VulkanInstance;
use crate::memory_select::PoolKey;
use crate::pressure::PendingPressureEvent;
use crate::slab::{AllocationBacking, MemoryAllocation, MemorySlab};
use crate::sync::CompletionEngine;
use crate::tlsf::TlsfAllocation;

#[derive(Default)]
struct MemoryPool {
    slabs: Vec<MemorySlab>,
    last_slab_size: Option<u64>,
}

impl MemoryPool {
    fn refresh_last_slab_size(&mut self) {
        self.last_slab_size = self.slabs.iter().map(|s| s.size).max();
    }
}

enum RetiredHandle {
    None,
    Buffer(vk::Buffer),
    Image(ImageHandles),
}

struct RetiredResource {
    handle: RetiredHandle,
    allocation: MemoryAllocation,
    retire_after: SubmissionTicket,
}

fn destroy_retired_handle(device: &ash::Device, handle: RetiredHandle) {
    match handle {
        RetiredHandle::None => {}
        RetiredHandle::Buffer(buf) => {
            // SAFETY: The GPU submission referencing `buf` completed or the device is idle.
            unsafe { device.destroy_buffer(buf, None) };
        }
        RetiredHandle::Image(handles) => destroy_image_handles(device, handles),
    }
}

pub struct AllocatorContext<'a> {
    pub instance: &'a VulkanInstance,
    pub physical_device: vk::PhysicalDevice,
    pub device: &'a ash::Device,
    pub capabilities: &'a GpuCapabilities,
    pub has_memory_budget: bool,
    pub has_maintenance5: bool,
    pub queue_families: &'a [u32],
    pub completion: &'a CompletionEngine,
}

pub struct VulkanAllocator {
    pools: BTreeMap<PoolKey, MemoryPool>,
    next_slab_id: u64,
    dedicated_count: u32,
    dedicated_bytes: u64,
    live_device_allocations: u32,
    heap_own_allocated: Vec<u64>,
    retired: VecDeque<RetiredResource>,
    pressure_events: Vec<PendingPressureEvent>,
}

pub(super) fn heap_slot_index(heap_index: u32, heap_count: usize) -> Result<usize, VulkanError> {
    let idx = usize::try_from(heap_index)
        .map_err(|_| VulkanError::from(GfxError::MissingMemoryHeap { heap_index }))?;
    if idx >= heap_count {
        return Err(VulkanError::from(GfxError::MissingMemoryHeap {
            heap_index,
        }));
    }
    Ok(idx)
}

impl VulkanAllocator {
    #[must_use]
    pub fn new(heap_count: usize) -> Self {
        Self {
            pools: BTreeMap::new(),
            next_slab_id: 1,
            dedicated_count: 0,
            dedicated_bytes: 0,
            live_device_allocations: 0,
            heap_own_allocated: vec![0u64; heap_count],
            retired: VecDeque::new(),
            pressure_events: Vec::new(),
        }
    }

    #[must_use]
    pub fn own_allocated_by_heap(&self) -> &[u64] {
        &self.heap_own_allocated
    }

    pub fn take_pressure_events(&mut self) -> (Vec<PendingPressureEvent>, Vec<u64>) {
        (
            std::mem::take(&mut self.pressure_events),
            self.heap_own_allocated.clone(),
        )
    }

    pub fn queue_pressure_event(
        &mut self,
        cause: PressureCause,
        pending_request: Option<(u32, u64)>,
        allocation_failed: bool,
    ) {
        self.pressure_events.push(PendingPressureEvent {
            cause,
            pending_request,
            allocation_failed,
        });
    }

    #[must_use]
    pub fn stats(
        &self,
        staging_capacity_bytes: u64,
        staging_in_flight_bytes: u64,
    ) -> MemoryPoolStats {
        let mut slab_count = 0u32;
        let mut slab_capacity_bytes = 0u64;
        let mut allocated_bytes = self.dedicated_bytes;

        for pool in self.pools.values() {
            for slab in &pool.slabs {
                slab_count = slab_count.saturating_add(1);
                slab_capacity_bytes = slab_capacity_bytes.saturating_add(slab.size);
                allocated_bytes = allocated_bytes.saturating_add(slab.tlsf.allocated_bytes());
            }
        }

        MemoryPoolStats {
            slab_count,
            dedicated_count: self.dedicated_count,
            allocated_bytes,
            slab_capacity_bytes,
            staging_capacity_bytes,
            staging_in_flight_bytes,
            live_device_allocations: self.live_device_allocations,
        }
    }

    pub fn drain_retired(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<u64, VulkanError> {
        let mut released = 0u64;
        let count = self.retired.len();
        for _ in 0..count {
            let Some(item) = self.retired.pop_front() else {
                break;
            };
            let ready = match completion.is_completed(item.retire_after) {
                Ok(ready) => ready,
                Err(err) => {
                    self.retired.push_front(item);
                    return Err(err);
                }
            };
            if ready {
                destroy_retired_handle(device, item.handle);
                let freed = self.free_allocation(device, item.allocation)?;
                released = released.saturating_add(freed);
            } else {
                self.retired.push_back(item);
            }
        }
        Ok(released)
    }

    pub fn reclaim_empty_slabs(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
        target_bytes: u64,
    ) -> Result<(u64, u32), VulkanError> {
        let mut released_bytes = self.drain_retired(device, completion)?;
        let mut slabs_freed = 0u32;

        if released_bytes >= target_bytes {
            for pool in self.pools.values_mut() {
                if pool.slabs.is_empty() {
                    pool.last_slab_size = None;
                }
            }
            return Ok((released_bytes, slabs_freed));
        }

        let heap_count = self.heap_own_allocated.len();
        for pool in self.pools.values_mut() {
            let mut idx = 0usize;
            while idx < pool.slabs.len() && released_bytes < target_bytes {
                if pool.slabs[idx].tlsf.is_empty() {
                    let heap_idx =
                        heap_slot_index(pool.slabs[idx].memory_type.heap_index, heap_count)?;
                    let mut slab = pool.slabs.swap_remove(idx);
                    let slab_size = slab.size;
                    slab.destroy(device);
                    self.live_device_allocations = self.live_device_allocations.saturating_sub(1);
                    self.heap_own_allocated[heap_idx] =
                        self.heap_own_allocated[heap_idx].saturating_sub(slab_size);
                    released_bytes = released_bytes.saturating_add(slab_size);
                    slabs_freed = slabs_freed.saturating_add(1);
                } else {
                    idx += 1;
                }
            }
            pool.refresh_last_slab_size();
        }

        Ok((released_bytes, slabs_freed))
    }

    fn release_slab_allocation(
        &mut self,
        pool_key: PoolKey,
        slab_id: u64,
        tlsf: TlsfAllocation,
    ) -> Result<Option<MemorySlab>, VulkanError> {
        let heap_count = self.heap_own_allocated.len();
        let Some(pool) = self.pools.get_mut(&pool_key) else {
            tlsf.abandon();
            return Err(VulkanError::MissingSlab { slab_id });
        };
        let Some(slab_idx) = pool.slabs.iter().position(|s| s.id == slab_id) else {
            tlsf.abandon();
            return Err(VulkanError::MissingSlab { slab_id });
        };
        pool.slabs[slab_idx].tlsf.free(tlsf)?;
        let empty_slab_count = pool.slabs.iter().filter(|s| s.tlsf.is_empty()).count();
        if pool.slabs[slab_idx].tlsf.is_empty() && empty_slab_count >= 2 {
            let heap_idx =
                heap_slot_index(pool.slabs[slab_idx].memory_type.heap_index, heap_count)?;
            let slab = pool.slabs.swap_remove(slab_idx);
            let slab_size = slab.size;
            pool.refresh_last_slab_size();
            self.live_device_allocations = self.live_device_allocations.saturating_sub(1);
            self.heap_own_allocated[heap_idx] =
                self.heap_own_allocated[heap_idx].saturating_sub(slab_size);
            return Ok(Some(slab));
        }
        Ok(None)
    }

    pub fn free_allocation(
        &mut self,
        device: &ash::Device,
        alloc: MemoryAllocation,
    ) -> Result<u64, VulkanError> {
        match alloc.backing {
            AllocationBacking::Slab {
                pool_key,
                slab_id,
                tlsf,
            } => {
                if let Some(mut slab) = self.release_slab_allocation(pool_key, slab_id, tlsf)? {
                    let bytes = slab.size;
                    slab.destroy(device);
                    return Ok(bytes);
                }
                Ok(0)
            }
            AllocationBacking::Dedicated { mut block } => {
                let bytes = block.size;
                let heap_idx =
                    heap_slot_index(block.memory_type.heap_index, self.heap_own_allocated.len())?;
                block.destroy(device);
                self.dedicated_count = self.dedicated_count.saturating_sub(1);
                self.dedicated_bytes = self.dedicated_bytes.saturating_sub(bytes);
                self.live_device_allocations = self.live_device_allocations.saturating_sub(1);
                self.heap_own_allocated[heap_idx] =
                    self.heap_own_allocated[heap_idx].saturating_sub(bytes);
                Ok(bytes)
            }
        }
    }

    pub fn free_allocation_on_shutdown(&mut self, device: &ash::Device, alloc: MemoryAllocation) {
        match alloc.backing {
            AllocationBacking::Slab { tlsf, .. } => {
                tlsf.abandon();
            }
            AllocationBacking::Dedicated { mut block } => {
                let bytes = block.size;
                block.destroy(device);
                self.dedicated_count = self.dedicated_count.saturating_sub(1);
                self.dedicated_bytes = self.dedicated_bytes.saturating_sub(bytes);
                self.live_device_allocations = self.live_device_allocations.saturating_sub(1);
                if let Ok(heap_idx) =
                    heap_slot_index(block.memory_type.heap_index, self.heap_own_allocated.len())
                {
                    self.heap_own_allocated[heap_idx] =
                        self.heap_own_allocated[heap_idx].saturating_sub(bytes);
                }
            }
        }
    }

    pub fn retire_resource(
        &mut self,
        buffer: Option<vk::Buffer>,
        allocation: MemoryAllocation,
        retire_after: SubmissionTicket,
    ) {
        let handle = buffer.map_or(RetiredHandle::None, RetiredHandle::Buffer);
        self.retired.push_back(RetiredResource {
            handle,
            allocation,
            retire_after,
        });
    }

    pub fn retire_image(
        &mut self,
        handles: ImageHandles,
        allocation: MemoryAllocation,
        retire_after: SubmissionTicket,
    ) {
        self.retired.push_back(RetiredResource {
            handle: RetiredHandle::Image(handles),
            allocation,
            retire_after,
        });
    }

    pub fn destroy_all(&mut self, device: &ash::Device) {
        while let Some(item) = self.retired.pop_front() {
            destroy_retired_handle(device, item.handle);
            self.free_allocation_on_shutdown(device, item.allocation);
        }
        for pool in self.pools.values_mut() {
            for slab in &mut pool.slabs {
                slab.destroy(device);
            }
            pool.slabs.clear();
            pool.last_slab_size = None;
        }
        self.pools.clear();
        self.live_device_allocations = 0;
        self.dedicated_count = 0;
        self.dedicated_bytes = 0;
        self.heap_own_allocated.fill(0);
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use uvr_gfx_core::{MemoryPropertyFlags, MemoryTypeInfo};

    use super::{MemoryPool, VulkanAllocator};
    use crate::memory_select::{PoolKey, TilingClass};
    use crate::slab::{AllocationBacking, MemorySlab};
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

    #[test]
    fn freeing_slab_allocations_reclaims_excess_empty_slabs_and_keeps_one_warm_slab() {
        let mem_type = MemoryTypeInfo {
            type_index: 0,
            heap_index: 0,
            properties: MemoryPropertyFlags::DEVICE_LOCAL,
        };
        let pool_key = PoolKey::new(0, TilingClass::NonLinear, false, 4096);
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
}
