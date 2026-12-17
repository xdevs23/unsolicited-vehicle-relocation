// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    GfxError, MemoryBudget, MemoryPropertyFlags, MemoryRole, MemoryTypeInfo, PressureCause,
};

use super::{AllocatorContext, VulkanAllocator, heap_slot_index};
use crate::buffer::query_buffer_memory_requirements;
use crate::error::VulkanError;
use crate::memory_select::{
    PoolKey, SlabPlanInput, SlabSizePlan, TilingClass, halve_slab_candidate,
    plan_slab_or_dedicated, select_memory_type,
};
use crate::probe::query_memory_budgets;
use crate::slab::{DedicatedRequirement, DedicatedResource, MemoryAllocation, MemorySlab};

#[derive(Clone, Copy)]
struct BackingRequest {
    pool_key: PoolKey,
    mem_type: MemoryTypeInfo,
    request_size: u64,
    align: u64,
    device_address: bool,
    dedicated_resource: Option<DedicatedResource>,
    dedicated_required: bool,
}

fn query_image_memory_requirements(
    device: &ash::Device,
    image: vk::Image,
) -> (vk::MemoryRequirements, DedicatedRequirement) {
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
    let dedicated_req = DedicatedRequirement {
        required: dedicated.requires_dedicated_allocation == vk::TRUE,
        preferred: dedicated.prefers_dedicated_allocation == vk::TRUE,
    };
    (mem_reqs, dedicated_req)
}

#[derive(Clone, Copy)]
struct ResourceAllocationRequest {
    reqs: vk::MemoryRequirements,
    role: MemoryRole,
    is_linear: bool,
    device_address: bool,
    dedicated_resource: Option<DedicatedResource>,
    dedicated_required: bool,
}

impl VulkanAllocator {
    pub fn allocate_for_buffer(
        &mut self,
        ctx: &AllocatorContext<'_>,
        buffer: vk::Buffer,
        role: MemoryRole,
        device_address: bool,
    ) -> Result<MemoryAllocation, VulkanError> {
        let (reqs, dedicated_req) = query_buffer_memory_requirements(ctx.device, buffer);
        let dedicated_resource = (dedicated_req.required || dedicated_req.preferred)
            .then_some(DedicatedResource::Buffer(buffer));
        self.allocate_for_requirements(
            ctx,
            ResourceAllocationRequest {
                reqs,
                role,
                is_linear: true,
                device_address,
                dedicated_resource,
                dedicated_required: dedicated_req.required,
            },
        )
    }

    pub fn allocate_for_image(
        &mut self,
        ctx: &AllocatorContext<'_>,
        image: vk::Image,
    ) -> Result<MemoryAllocation, VulkanError> {
        let (reqs, dedicated_req) = query_image_memory_requirements(ctx.device, image);
        let dedicated_resource = (dedicated_req.required || dedicated_req.preferred)
            .then_some(DedicatedResource::Image(image));
        self.allocate_for_requirements(
            ctx,
            ResourceAllocationRequest {
                reqs,
                role: MemoryRole::GpuOnly,
                is_linear: false,
                device_address: false,
                dedicated_resource,
                dedicated_required: dedicated_req.required,
            },
        )
    }

    fn allocate_for_requirements(
        &mut self,
        ctx: &AllocatorContext<'_>,
        req: ResourceAllocationRequest,
    ) -> Result<MemoryAllocation, VulkanError> {
        let mem_type = select_memory_type(
            &ctx.capabilities.memory_types,
            req.reqs.memory_type_bits,
            req.role,
        )?;
        let atom_size = ctx.capabilities.limits.non_coherent_atom_size.get();
        let non_coherent_host = mem_type
            .properties
            .contains(MemoryPropertyFlags::HOST_VISIBLE)
            && !mem_type
                .properties
                .contains(MemoryPropertyFlags::HOST_COHERENT);
        let effective_align = if non_coherent_host {
            req.reqs.alignment.max(atom_size)
        } else {
            req.reqs.alignment.max(1)
        };

        let pool_key = PoolKey::new(
            mem_type.type_index,
            TilingClass::from_is_linear(req.is_linear),
            req.device_address,
            ctx.capabilities.limits.buffer_image_granularity.get(),
        );

        let drained = self.drain_retired(ctx.device, ctx.completion)?;
        if drained > 0 {
            self.queue_pressure_event(PressureCause::AllocationEvent, None, false);
        }

        if !req.dedicated_required
            && let Some(pool) = self.pools.get_mut(&pool_key)
        {
            for slab in &mut pool.slabs {
                if let Some(alloc) = slab.allocate(pool_key, req.reqs.size, effective_align) {
                    return Ok(alloc);
                }
            }
        }

        self.allocate_new_backing(
            ctx,
            BackingRequest {
                pool_key,
                mem_type,
                request_size: req.reqs.size,
                align: effective_align,
                device_address: req.device_address,
                dedicated_resource: req.dedicated_resource,
                dedicated_required: req.dedicated_required,
            },
        )
    }

    fn allocate_new_backing(
        &mut self,
        ctx: &AllocatorContext<'_>,
        req: BackingRequest,
    ) -> Result<MemoryAllocation, VulkanError> {
        let heap_idx = heap_slot_index(req.mem_type.heap_index, self.heap_own_allocated.len())?;
        let heap_size = ctx
            .capabilities
            .memory_heaps
            .iter()
            .find(|h| h.heap_index == req.mem_type.heap_index)
            .map(|h| h.size_bytes)
            .ok_or(VulkanError::from(GfxError::MissingMemoryHeap {
                heap_index: req.mem_type.heap_index,
            }))?;

        let max_allocs = ctx.capabilities.limits.max_memory_allocation_count;
        if self.live_device_allocations >= max_allocs {
            let (_, freed) =
                self.reclaim_empty_slabs(ctx.device, ctx.completion, req.request_size)?;
            if freed == 0 && self.live_device_allocations >= max_allocs {
                return Err(VulkanError::from(GfxError::AllocationCountLimitReached {
                    live_allocations: self.live_device_allocations,
                    max_allocations: max_allocs,
                }));
            }
        }

        let budgets = query_memory_budgets(
            ctx.instance,
            ctx.physical_device,
            ctx.capabilities.memory_heaps.len(),
            ctx.has_memory_budget,
        );
        let remaining_budget = remaining_heap_budget(budgets.as_deref(), req.mem_type.heap_index);
        let last_slab_size = self.pools.get(&req.pool_key).and_then(|p| p.last_slab_size);
        let atom_size = ctx.capabilities.limits.non_coherent_atom_size.get();

        let plan = plan_slab_or_dedicated(SlabPlanInput {
            request_size: req.request_size,
            atom_size,
            last_slab_size,
            max_memory_allocation_size: ctx.capabilities.limits.max_memory_allocation_size,
            heap_size_bytes: heap_size,
            remaining_heap_budget: remaining_budget,
            dedicated_required: req.dedicated_required,
        })?;

        if plan.use_dedicated {
            let dedicated_size = if req.dedicated_resource.is_some() {
                req.request_size
            } else {
                plan.candidate_size
            };
            return self.allocate_dedicated_tracked(
                ctx,
                &req,
                heap_idx,
                dedicated_size,
                remaining_budget,
            );
        }

        self.allocate_slab_with_fallback(ctx, &req, heap_idx, plan, atom_size, remaining_budget)
    }

    fn allocate_slab_with_fallback(
        &mut self,
        ctx: &AllocatorContext<'_>,
        req: &BackingRequest,
        heap_idx: usize,
        plan: SlabSizePlan,
        atom_size: u64,
        remaining_budget: Option<u64>,
    ) -> Result<MemoryAllocation, VulkanError> {
        let mut candidate = plan.candidate_size;
        loop {
            match self.try_create_slab_and_allocate(ctx, req, heap_idx, candidate) {
                Ok(Some(alloc)) => return Ok(alloc),
                Ok(None) => {
                    let dedicated_size = if req.dedicated_resource.is_some() {
                        req.request_size
                    } else {
                        plan.aligned_request
                    };
                    return self.allocate_dedicated_tracked(
                        ctx,
                        req,
                        heap_idx,
                        dedicated_size,
                        remaining_budget,
                    );
                }
                Err(VulkanError::Driver {
                    result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                    ..
                }) => {
                    self.queue_pressure_event(
                        PressureCause::AllocationFailure,
                        Some((req.mem_type.heap_index, candidate)),
                        true,
                    );
                    let (reclaimed, _) =
                        self.reclaim_empty_slabs(ctx.device, ctx.completion, candidate)?;
                    if let Some(smaller) =
                        halve_slab_candidate(candidate, plan.aligned_request, atom_size)
                    {
                        candidate = smaller;
                        continue;
                    }
                    if reclaimed > 0 {
                        match self.try_create_slab_and_allocate(
                            ctx,
                            req,
                            heap_idx,
                            plan.aligned_request,
                        ) {
                            Ok(Some(alloc)) => return Ok(alloc),
                            Ok(None)
                            | Err(VulkanError::Driver {
                                result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                                ..
                            }) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    return Err(VulkanError::from(GfxError::OutOfDeviceMemory {
                        requested_bytes: plan.aligned_request,
                        available_bytes: remaining_budget,
                    }));
                }
                Err(err) => return Err(err),
            }
        }
    }

    fn try_create_slab_and_allocate(
        &mut self,
        ctx: &AllocatorContext<'_>,
        req: &BackingRequest,
        heap_idx: usize,
        slab_size: u64,
    ) -> Result<Option<MemoryAllocation>, VulkanError> {
        let slab_id = self.next_slab_id;
        let next_id = slab_id
            .checked_add(1)
            .ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
        let mut slab = MemorySlab::new(
            ctx.device,
            slab_id,
            slab_size,
            req.mem_type,
            req.device_address,
        )?;
        self.next_slab_id = next_id;
        let Some(alloc) = slab.allocate(req.pool_key, req.request_size, req.align) else {
            slab.destroy(ctx.device);
            return Ok(None);
        };
        let pool = self.pools.entry(req.pool_key).or_default();
        pool.slabs.push(slab);
        pool.last_slab_size = Some(slab_size);
        self.record_device_allocation(heap_idx, slab_size, false);
        Ok(Some(alloc))
    }

    fn allocate_dedicated_tracked(
        &mut self,
        ctx: &AllocatorContext<'_>,
        req: &BackingRequest,
        heap_idx: usize,
        size: u64,
        available_bytes: Option<u64>,
    ) -> Result<MemoryAllocation, VulkanError> {
        let alloc = match MemoryAllocation::new_dedicated(
            ctx.device,
            size,
            req.mem_type,
            req.device_address,
            req.dedicated_resource,
        ) {
            Ok(alloc) => alloc,
            Err(VulkanError::Driver {
                result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                ..
            }) => {
                self.queue_pressure_event(
                    PressureCause::AllocationFailure,
                    Some((req.mem_type.heap_index, size)),
                    true,
                );
                let (reclaimed, _) = self.reclaim_empty_slabs(ctx.device, ctx.completion, size)?;
                if reclaimed > 0 {
                    match MemoryAllocation::new_dedicated(
                        ctx.device,
                        size,
                        req.mem_type,
                        req.device_address,
                        req.dedicated_resource,
                    ) {
                        Ok(alloc) => alloc,
                        Err(VulkanError::Driver {
                            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                            ..
                        }) => {
                            return Err(VulkanError::from(GfxError::OutOfDeviceMemory {
                                requested_bytes: size,
                                available_bytes,
                            }));
                        }
                        Err(err) => return Err(err),
                    }
                } else {
                    return Err(VulkanError::from(GfxError::OutOfDeviceMemory {
                        requested_bytes: size,
                        available_bytes,
                    }));
                }
            }
            Err(err) => return Err(err),
        };
        self.record_device_allocation(heap_idx, alloc.backing_total_size, true);
        Ok(alloc)
    }

    fn record_device_allocation(&mut self, heap_idx: usize, bytes: u64, dedicated: bool) {
        self.live_device_allocations = self.live_device_allocations.saturating_add(1);
        if dedicated {
            self.dedicated_count = self.dedicated_count.saturating_add(1);
            self.dedicated_bytes = self.dedicated_bytes.saturating_add(bytes);
        }
        self.heap_own_allocated[heap_idx] = self.heap_own_allocated[heap_idx].saturating_add(bytes);
        self.queue_pressure_event(PressureCause::AllocationEvent, None, false);
    }
}

fn remaining_heap_budget(budgets: Option<&[MemoryBudget]>, heap_index: u32) -> Option<u64> {
    let budget = budgets?.iter().find(|b| b.heap_index == heap_index)?;
    Some(budget.budget_bytes.saturating_sub(budget.usage_bytes))
}
