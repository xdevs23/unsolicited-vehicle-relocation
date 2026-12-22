// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    GfxError, MemoryBudget, MemoryPropertyFlags, MemoryRole, MemoryTypeInfo, PressureCause,
};

use super::{AllocatorContext, VulkanAllocator, heap_slot_index};
use crate::buffer::query_buffer_memory_requirements;
use crate::error::VulkanError;
use crate::memory_select::{
    PoolKey, SlabPlanInput, SlabSizePlan, TilingClass, align_up, halve_slab_candidate,
    plan_slab_or_dedicated, select_memory_type, select_spillover_memory_type,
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
    map_host_visible: bool,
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
    tiling: TilingClass,
    device_address: bool,
    map_host_visible: bool,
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
                tiling: TilingClass::Linear,
                device_address,
                map_host_visible: true,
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
                tiling: TilingClass::NonLinear,
                device_address: false,
                map_host_visible: false,
                dedicated_resource,
                dedicated_required: dedicated_req.required,
            },
        )
    }

    fn build_backing_request(
        ctx: &AllocatorContext<'_>,
        req: ResourceAllocationRequest,
        mem_type: MemoryTypeInfo,
    ) -> BackingRequest {
        let atom_size = ctx.capabilities.limits.non_coherent_atom_size.get();
        let mapped = req.map_host_visible
            && mem_type
                .properties
                .contains(MemoryPropertyFlags::HOST_VISIBLE);
        let non_coherent_host = mapped
            && !mem_type
                .properties
                .contains(MemoryPropertyFlags::HOST_COHERENT);
        let align = if non_coherent_host {
            req.reqs.alignment.max(atom_size)
        } else {
            req.reqs.alignment.max(1)
        };
        let pool_key = PoolKey::new(
            mem_type.type_index,
            req.tiling,
            req.device_address,
            mapped,
            ctx.capabilities.limits.buffer_image_granularity.get(),
        );
        BackingRequest {
            pool_key,
            mem_type,
            request_size: req.reqs.size,
            align,
            device_address: req.device_address,
            map_host_visible: req.map_host_visible,
            dedicated_resource: req.dedicated_resource,
            dedicated_required: req.dedicated_required,
        }
    }

    fn try_allocate_from_slabs(&mut self, req: BackingRequest) -> Option<MemoryAllocation> {
        if req.dedicated_required {
            return None;
        }
        let pool = self.pools.get_mut(&req.pool_key)?;
        for slab in pool.slabs.iter_mut().rev() {
            if let Some(alloc) = slab.allocate(req.pool_key, req.request_size, req.align) {
                return Some(alloc);
            }
        }
        None
    }

    fn current_budgets(&mut self, ctx: &AllocatorContext<'_>) -> Option<&[MemoryBudget]> {
        if !ctx.has_memory_budget {
            return None;
        }
        if self.cached_budgets.is_none() {
            self.cached_budgets = query_memory_budgets(
                ctx.instance,
                ctx.physical_device,
                ctx.capabilities.memory_heaps.len(),
                ctx.has_memory_budget,
            );
        }
        self.cached_budgets.as_deref()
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
        if !self.retired.is_empty() {
            let drained = self.drain_retired(ctx.device, ctx.completion)?;
            if drained > 0 {
                self.queue_pressure_event(PressureCause::AllocationEvent, None, false);
            }
        }

        let primary_req = Self::build_backing_request(ctx, req, mem_type);
        if let Some(alloc) = self.try_allocate_from_slabs(primary_req) {
            return Ok(alloc);
        }

        let spillover = select_spillover_memory_type(
            &ctx.capabilities.memory_types,
            req.reqs.memory_type_bits,
            req.role,
            mem_type.heap_index,
        );
        if let Some(spill_type) = spillover {
            let atom_size = ctx.capabilities.limits.non_coherent_atom_size.get();
            let needed =
                align_up(primary_req.request_size, atom_size).unwrap_or(primary_req.request_size);
            let mut rem = remaining_heap_budget(self.current_budgets(ctx), mem_type.heap_index);
            if rem.is_some_and(|avail| avail < needed) {
                if self.has_reclaimable_backing() {
                    let (reclaimed, _) =
                        self.reclaim_empty_slabs(ctx.device, ctx.completion, needed)?;
                    if reclaimed > 0 {
                        rem = remaining_heap_budget(self.current_budgets(ctx), mem_type.heap_index);
                    }
                }
                if rem.is_some_and(|avail| avail < needed) {
                    let spill_req = Self::build_backing_request(ctx, req, spill_type);
                    if let Some(alloc) = self.try_allocate_from_slabs(spill_req) {
                        return Ok(alloc);
                    }
                    let spill_budgets = self.current_budgets(ctx).map(<[MemoryBudget]>::to_vec);
                    return self.allocate_new_backing(ctx, spill_req, spill_budgets.as_deref());
                }
            }
        }

        let primary_budgets = self.current_budgets(ctx).map(<[MemoryBudget]>::to_vec);
        match self.allocate_new_backing(ctx, primary_req, primary_budgets.as_deref()) {
            Ok(alloc) => Ok(alloc),
            Err(VulkanError::Domain(GfxError::OutOfDeviceMemory { .. })) => {
                if let Some(spill_type) = spillover {
                    self.cached_budgets = None;
                    let spill_req = Self::build_backing_request(ctx, req, spill_type);
                    if let Some(alloc) = self.try_allocate_from_slabs(spill_req) {
                        return Ok(alloc);
                    }
                    let refreshed = self.current_budgets(ctx).map(<[MemoryBudget]>::to_vec);
                    self.allocate_new_backing(ctx, spill_req, refreshed.as_deref())
                } else {
                    Err(VulkanError::from(GfxError::OutOfDeviceMemory {
                        requested_bytes: primary_req.request_size,
                        available_bytes: remaining_heap_budget(
                            primary_budgets.as_deref(),
                            mem_type.heap_index,
                        ),
                    }))
                }
            }
            Err(err) => Err(err),
        }
    }

    fn allocate_new_backing(
        &mut self,
        ctx: &AllocatorContext<'_>,
        req: BackingRequest,
        budgets: Option<&[MemoryBudget]>,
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

        let remaining_budget = remaining_heap_budget(budgets, req.mem_type.heap_index);
        let last_slab_size = self.pools.get(&req.pool_key).and_then(|p| p.last_slab_size);
        let atom_size = ctx.capabilities.limits.non_coherent_atom_size.get();

        let plan = plan_slab_or_dedicated(SlabPlanInput {
            request_size: req.request_size,
            atom_size,
            last_slab_size,
            max_memory_allocation_size: ctx.capabilities.limits.max_memory_allocation_size,
            max_memory_allocation_count: max_allocs,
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
            req.map_host_visible,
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
            req.map_host_visible,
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
                        req.map_host_visible,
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
        self.cached_budgets = None;
        self.queue_pressure_event(PressureCause::AllocationEvent, None, false);
    }
}

fn remaining_heap_budget(budgets: Option<&[MemoryBudget]>, heap_index: u32) -> Option<u64> {
    let budget = budgets?.iter().find(|b| b.heap_index == heap_index)?;
    Some(budget.budget_bytes.saturating_sub(budget.usage_bytes))
}
