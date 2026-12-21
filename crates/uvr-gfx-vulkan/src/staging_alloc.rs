// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxError, GfxOperation, MemoryRole, PressureCause};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::buffer::create_raw_buffer;
use crate::error::VulkanError;
use crate::memory_select::{align_down, halve_slab_candidate, select_memory_type};
use crate::queue_tickets::QueueTicketSet;
use crate::slab::MemoryAllocation;
use crate::staging_cursor::RingCursor;

pub(crate) struct ActiveRing {
    pub(crate) buffer: vk::Buffer,
    pub(crate) allocation: MemoryAllocation,
    pub(crate) cursor: RingCursor,
}

pub(crate) const fn is_oom_error(err: &VulkanError) -> bool {
    matches!(
        err,
        VulkanError::Domain(GfxError::OutOfDeviceMemory { .. })
            | VulkanError::Driver {
                result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    | vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                ..
            }
    )
}

#[must_use]
pub(crate) fn compute_auto_grow_cap(ctx: &AllocatorContext<'_>, atom_size: u64) -> u64 {
    let heap_size =
        select_memory_type(&ctx.capabilities.memory_types, u32::MAX, MemoryRole::Upload)
            .ok()
            .and_then(|mem_type| {
                ctx.capabilities
                    .memory_heaps
                    .iter()
                    .find(|h| h.heap_index == mem_type.heap_index)
                    .map(|h| h.size_bytes)
            })
            .unwrap_or(0);
    let heap_share = align_down(heap_size / 16, atom_size);
    let alloc_limit = ctx
        .capabilities
        .limits
        .max_memory_allocation_size
        .min(ctx.capabilities.limits.max_buffer_size.unwrap_or(u64::MAX));
    heap_share.min(align_down(alloc_limit, atom_size))
}

pub(crate) fn try_allocate_ring_with_fallback(
    ctx: &AllocatorContext<'_>,
    allocator: &mut VulkanAllocator,
    initial_cap: u64,
    floor_cap: u64,
    atom_size: u64,
) -> Result<(ActiveRing, bool), VulkanError> {
    let mut candidate = initial_cap.max(floor_cap);
    let mut hit_oom_cap = false;
    loop {
        match allocate_ring_buffer(ctx, allocator, candidate) {
            Ok(ring) => return Ok((ring, hit_oom_cap)),
            Err(err) if is_oom_error(&err) => {
                hit_oom_cap = true;
                if let Some(smaller) = halve_slab_candidate(candidate, floor_cap, atom_size) {
                    candidate = smaller;
                    continue;
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        }
    }
}

pub(crate) fn allocate_ring_buffer(
    ctx: &AllocatorContext<'_>,
    allocator: &mut VulkanAllocator,
    capacity: u64,
) -> Result<ActiveRing, VulkanError> {
    let buffer = create_raw_buffer(
        ctx.device,
        capacity,
        vk::BufferUsageFlags::TRANSFER_SRC,
        ctx.queue_families,
    )?;
    let allocation = match allocator.allocate_for_buffer(ctx, buffer, MemoryRole::Upload, false) {
        Ok(alloc) => alloc,
        Err(err) => {
            // SAFETY: `buffer` was just created and allocation failed before binding.
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            return Err(err);
        }
    };
    // SAFETY: `buffer` and `allocation.memory` belong to `ctx.device` and `allocation.offset` is aligned.
    if let Err(err) = unsafe {
        ctx.device
            .bind_buffer_memory(buffer, allocation.memory, allocation.offset)
    } {
        // SAFETY: `buffer` failed binding and must be destroyed before freeing memory.
        unsafe { ctx.device.destroy_buffer(buffer, None) };
        let freed = allocator.free_allocation(ctx.device, allocation)?;
        if freed > 0 {
            allocator.queue_pressure_event(PressureCause::AllocationEvent, None, false);
        }
        return Err(VulkanError::driver(GfxOperation::BindBufferMemory, err));
    }

    Ok(ActiveRing {
        buffer,
        allocation,
        cursor: RingCursor::new(capacity),
    })
}

pub(crate) fn retire_ring_buffer(
    device: &ash::Device,
    allocator: &mut VulkanAllocator,
    ring: ActiveRing,
) -> Result<(), VulkanError> {
    if let Some(last) = ring.cursor.last_ticket() {
        allocator.retire_resource(
            Some(ring.buffer),
            ring.allocation,
            QueueTicketSet::from_slice(&[last]),
        );
    } else {
        // SAFETY: `ring.cursor` has no in-flight batches, so no GPU submission references `ring.buffer`.
        unsafe { device.destroy_buffer(ring.buffer, None) };
        let freed = allocator.free_allocation(device, ring.allocation)?;
        if freed > 0 {
            allocator.queue_pressure_event(PressureCause::AllocationEvent, None, false);
        }
    }
    Ok(())
}
