// SPDX-License-Identifier: MIT

mod backing;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, VecDeque};

use ash::vk;
use uvr_gfx_core::{
    GfxError, GpuCapabilities, MemoryBudget, MemoryPoolStats, PressureCause, SubmissionTicket,
};

use crate::error::VulkanError;
use crate::image_views::{ImageHandles, destroy_image_handles};
use crate::instance::VulkanInstance;
use crate::memory_select::PoolKey;
use crate::pressure::PendingPressureEvent;
use crate::queue_tickets::QueueTicketSet;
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
    retire_after: QueueTicketSet,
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
    cached_budgets: Option<Vec<MemoryBudget>>,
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
            cached_budgets: None,
            retired: VecDeque::new(),
            pressure_events: Vec::new(),
        }
    }

    pub(super) fn has_reclaimable_backing(&self) -> bool {
        !self.retired.is_empty()
            || self
                .pools
                .values()
                .any(|pool| pool.slabs.iter().any(|slab| slab.tlsf.is_empty()))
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

    fn drain_retired_with<F, R>(
        &mut self,
        mut is_completed: F,
        mut release_item: R,
    ) -> Result<u64, VulkanError>
    where
        F: FnMut(SubmissionTicket) -> Result<bool, VulkanError>,
        R: FnMut(&mut Self, RetiredResource) -> Result<u64, VulkanError>,
    {
        let mut released = 0u64;
        for _ in 0..self.retired.len() {
            let ready = {
                let Some(front) = self.retired.front() else {
                    break;
                };
                front.retire_after.all_completed_with(&mut is_completed)?
            };
            let Some(item) = self.retired.pop_front() else {
                break;
            };
            if ready {
                let freed = release_item(self, item)?;
                released = released.saturating_add(freed);
            } else {
                self.retired.push_back(item);
            }
        }
        Ok(released)
    }

    pub fn drain_retired(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<u64, VulkanError> {
        self.drain_retired_with(
            |ticket| completion.is_completed(ticket),
            |allocator, item| {
                destroy_retired_handle(device, item.handle);
                allocator.free_allocation(device, item.allocation)
            },
        )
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

        if released_bytes > 0 {
            self.cached_budgets = None;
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
                    self.cached_budgets = None;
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
                self.cached_budgets = None;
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
        retire_after: QueueTicketSet,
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
        retire_after: QueueTicketSet,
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
        self.cached_budgets = None;
    }
}

pub(crate) fn query_image_memory_requirements(
    device: &ash::Device,
    image: vk::Image,
) -> (vk::MemoryRequirements, crate::slab::DedicatedRequirement) {
    let req_info = vk::ImageMemoryRequirementsInfo2::default().image(image);
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mem_reqs = {
        let mut mem_reqs2 = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        // SAFETY: `image` belongs to `device` and `dedicated` outlives `mem_reqs2`.
        unsafe {
            device.get_image_memory_requirements2(&req_info, &mut mem_reqs2);
        }
        mem_reqs2.memory_requirements
    };
    let dedicated_req = crate::slab::DedicatedRequirement {
        required: dedicated.requires_dedicated_allocation == vk::TRUE,
        preferred: dedicated.prefers_dedicated_allocation == vk::TRUE,
    };
    (mem_reqs, dedicated_req)
}
