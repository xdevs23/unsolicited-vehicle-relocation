// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;

use ash::vk;
use uvr_gfx_core::{
    BufferDesc, BufferHandle, BufferUsageFlags, GfxError, GfxOperation, GpuFeatureFlags,
    PressureCause, SubmissionTicket, UploadRoute,
};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::error::VulkanError;
use crate::memory_select::derive_upload_route;
use crate::queue_tickets::QueueTicketSet;
use crate::slab::{DedicatedRequirement, MemoryAllocation};
use crate::sync::CompletionEngine;

pub struct BufferRecord {
    pub buffer: vk::Buffer,
    pub size: u64,
    pub usage: BufferUsageFlags,
    pub allocation: MemoryAllocation,
    pub resource_heap_refs: u32,
    pub tickets: QueueTicketSet,
}

#[derive(Debug, Clone, Copy)]
pub struct UploadTarget {
    pub buffer: vk::Buffer,
    pub route: UploadRoute,
    pub usage: BufferUsageFlags,
    pub tickets: QueueTicketSet,
}

impl UploadTarget {
    #[must_use]
    pub const fn accepts_staged_copy(&self) -> bool {
        self.usage.contains(BufferUsageFlags::TRANSFER_DST)
    }

    #[must_use]
    pub fn route_for_pending(&self, pending: QueueTicketSet) -> UploadRoute {
        if pending.is_empty() || !self.accepts_staged_copy() {
            self.route
        } else {
            UploadRoute::StagedCopy
        }
    }
}

pub fn map_buffer_usage(usage: BufferUsageFlags) -> vk::BufferUsageFlags {
    let mut out = vk::BufferUsageFlags::empty();
    let pairs = [
        (
            BufferUsageFlags::TRANSFER_SRC,
            vk::BufferUsageFlags::TRANSFER_SRC,
        ),
        (
            BufferUsageFlags::TRANSFER_DST,
            vk::BufferUsageFlags::TRANSFER_DST,
        ),
        (
            BufferUsageFlags::UNIFORM,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        ),
        (
            BufferUsageFlags::STORAGE,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        ),
        (
            BufferUsageFlags::VERTEX,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        ),
        (BufferUsageFlags::INDEX, vk::BufferUsageFlags::INDEX_BUFFER),
        (
            BufferUsageFlags::INDIRECT,
            vk::BufferUsageFlags::INDIRECT_BUFFER,
        ),
        (
            BufferUsageFlags::DEVICE_ADDRESS,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        ),
    ];
    for (flag, vk_flag) in pairs {
        if usage.contains(flag) {
            out |= vk_flag;
        }
    }
    out
}

pub fn create_raw_buffer(
    device: &ash::Device,
    size: u64,
    usage: vk::BufferUsageFlags,
    queue_families: &[u32],
) -> Result<vk::Buffer, VulkanError> {
    let mut create_info = vk::BufferCreateInfo::default().size(size).usage(usage);
    if queue_families.len() > 1 {
        create_info = create_info
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(queue_families);
    } else {
        create_info = create_info.sharing_mode(vk::SharingMode::EXCLUSIVE);
    }
    // SAFETY: `device` is a live logical device and `queue_families` outlives `create_info`.
    unsafe { device.create_buffer(&create_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateBuffer, err))
}

pub fn query_buffer_memory_requirements(
    device: &ash::Device,
    buffer: vk::Buffer,
) -> (vk::MemoryRequirements, DedicatedRequirement) {
    let req_info = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mem_reqs = {
        let mut mem_reqs2 = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        // SAFETY: `buffer` belongs to `device` and `dedicated` outlives `mem_reqs2`.
        unsafe {
            device.get_buffer_memory_requirements2(&req_info, &mut mem_reqs2);
        }
        mem_reqs2.memory_requirements
    };
    let dedicated_req = DedicatedRequirement {
        required: dedicated.requires_dedicated_allocation == vk::TRUE,
        preferred: dedicated.prefers_dedicated_allocation == vk::TRUE,
    };
    (mem_reqs, dedicated_req)
}

pub struct BufferTable {
    buffers: HashMap<BufferHandle, BufferRecord>,
    heap_buffer_upload_tickets: QueueTicketSet,
    next_id: Option<NonZeroU64>,
}

impl BufferTable {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffers: HashMap::new(),
            heap_buffer_upload_tickets: QueueTicketSet::default(),
            next_id: Some(NonZeroU64::MIN),
        }
    }

    #[must_use]
    pub const fn heap_buffer_upload_tickets(&self) -> QueueTicketSet {
        self.heap_buffer_upload_tickets
    }

    pub fn increment_resource_heap_refs(
        &mut self,
        handle: BufferHandle,
    ) -> Result<(), VulkanError> {
        let record = self
            .buffers
            .get_mut(&handle)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidBufferHandle { handle }))?;
        let next = record
            .resource_heap_refs
            .checked_add(1)
            .ok_or_else(|| VulkanError::from(GfxError::AllocatorStateCorrupted))?;
        if record.resource_heap_refs == 0 {
            self.heap_buffer_upload_tickets.merge(record.tickets);
        }
        record.resource_heap_refs = next;
        Ok(())
    }

    pub fn decrement_resource_heap_refs(
        &mut self,
        handle: BufferHandle,
        count: u32,
    ) -> Result<(), VulkanError> {
        let record = self
            .buffers
            .get_mut(&handle)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidBufferHandle { handle }))?;
        record.resource_heap_refs = record
            .resource_heap_refs
            .checked_sub(count)
            .ok_or_else(|| VulkanError::from(GfxError::AllocatorStateCorrupted))?;
        Ok(())
    }

    pub(crate) fn effective_tickets(
        record: &BufferRecord,
        heap_tickets: QueueTicketSet,
    ) -> QueueTicketSet {
        let mut tickets = record.tickets;
        if record.resource_heap_refs > 0 {
            tickets.merge(heap_tickets);
        }
        tickets
    }

    pub fn create(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
        desc: &BufferDesc,
    ) -> Result<BufferHandle, VulkanError> {
        let handle_nz = self
            .next_id
            .ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
        let handle = BufferHandle::new(handle_nz);
        if self.buffers.contains_key(&handle) {
            return Err(VulkanError::from(GfxError::HandleSpaceExhausted));
        }
        if desc.usage.is_empty() {
            return Err(VulkanError::from(GfxError::InvalidBufferUsage));
        }
        let wants_bda = desc.usage.contains(BufferUsageFlags::DEVICE_ADDRESS);
        if wants_bda
            && !ctx
                .capabilities
                .features
                .contains(GpuFeatureFlags::BUFFER_DEVICE_ADDRESS)
        {
            return Err(VulkanError::from(GfxError::UnsupportedFeature {
                missing: GpuFeatureFlags::BUFFER_DEVICE_ADDRESS,
            }));
        }
        let size = desc.size.get();
        if let Some(max_buf) = ctx.capabilities.limits.max_buffer_size
            && size > max_buf
        {
            return Err(VulkanError::from(GfxError::BufferSizeLimitExceeded {
                requested_bytes: size,
                max_bytes: max_buf,
            }));
        }

        let vk_usage = map_buffer_usage(desc.usage);
        let buffer = create_raw_buffer(ctx.device, size, vk_usage, ctx.queue_families)?;
        let allocation = match allocator.allocate_for_buffer(ctx, buffer, desc.role, wants_bda) {
            Ok(alloc) => alloc,
            Err(err) => {
                // SAFETY: `buffer` was just created and allocation failed before binding.
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };

        // SAFETY: `buffer` and `allocation.memory` belong to `ctx.device` and `allocation.offset` satisfies alignment requirements.
        if let Err(err) = unsafe {
            ctx.device
                .bind_buffer_memory(buffer, allocation.memory, allocation.offset)
        } {
            // SAFETY: `buffer` failed binding and must be destroyed before returning the allocation.
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            let freed = allocator.free_allocation(ctx.device, allocation)?;
            if freed > 0 {
                allocator.queue_pressure_event(PressureCause::AllocationEvent, None, false);
            }
            return Err(VulkanError::driver(GfxOperation::BindBufferMemory, err));
        }

        self.next_id = handle_nz.checked_add(1);
        let record = BufferRecord {
            buffer,
            size,
            usage: desc.usage,
            allocation,
            resource_heap_refs: 0,
            tickets: QueueTicketSet::default(),
        };
        self.buffers.extend([(handle, record)]);
        Ok(handle)
    }

    pub fn destroy(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
        handle: BufferHandle,
        heap_tickets: QueueTicketSet,
    ) -> Result<(), VulkanError> {
        let tickets = Self::effective_tickets(
            self.buffers
                .get(&handle)
                .ok_or(GfxError::InvalidBufferHandle { handle })?,
            heap_tickets,
        );
        let retire_after = tickets.pending_tickets(ctx.completion)?;
        let record = self
            .buffers
            .remove(&handle)
            .ok_or(GfxError::InvalidBufferHandle { handle })?;
        if retire_after.is_empty() {
            // SAFETY: No active GPU submission references `record.buffer`.
            unsafe { ctx.device.destroy_buffer(record.buffer, None) };
            let freed = allocator.free_allocation(ctx.device, record.allocation)?;
            if freed > 0 {
                allocator.queue_pressure_event(PressureCause::AllocationEvent, None, false);
            }
        } else {
            allocator.retire_resource(Some(record.buffer), record.allocation, retire_after);
        }
        Ok(())
    }

    pub fn copy_endpoint(
        &self,
        handle: BufferHandle,
        offset: u64,
        len: u64,
        required_usage: BufferUsageFlags,
        heap_tickets: QueueTicketSet,
    ) -> Result<(vk::Buffer, QueueTicketSet), VulkanError> {
        let record = self
            .buffers
            .get(&handle)
            .ok_or(GfxError::InvalidBufferHandle { handle })?;
        if !record.usage.contains(required_usage) {
            return Err(VulkanError::from(GfxError::InvalidBufferUsage));
        }
        let end = offset.checked_add(len).ok_or(GfxError::UploadOutOfBounds {
            offset,
            len,
            buffer_size: record.size,
        })?;
        if end > record.size {
            return Err(VulkanError::from(GfxError::UploadOutOfBounds {
                offset,
                len,
                buffer_size: record.size,
            }));
        }
        Ok((record.buffer, Self::effective_tickets(record, heap_tickets)))
    }

    pub fn upload_target(
        &self,
        handle: BufferHandle,
        dst_offset: u64,
        len: u64,
        heap_tickets: QueueTicketSet,
    ) -> Result<UploadTarget, VulkanError> {
        let record = self
            .buffers
            .get(&handle)
            .ok_or(GfxError::InvalidBufferHandle { handle })?;
        let end = dst_offset
            .checked_add(len)
            .ok_or(GfxError::UploadOutOfBounds {
                offset: dst_offset,
                len,
                buffer_size: record.size,
            })?;
        if end > record.size {
            return Err(VulkanError::from(GfxError::UploadOutOfBounds {
                offset: dst_offset,
                len,
                buffer_size: record.size,
            }));
        }
        let route = if record.allocation.mapped.is_some() {
            derive_upload_route(record.allocation.memory_type)
        } else {
            UploadRoute::StagedCopy
        };
        Ok(UploadTarget {
            buffer: record.buffer,
            route,
            usage: record.usage,
            tickets: Self::effective_tickets(record, heap_tickets),
        })
    }

    pub fn write_direct(
        &self,
        device: &ash::Device,
        handle: BufferHandle,
        dst_offset: u64,
        data: &[u8],
        atom_size: u64,
    ) -> Result<(), VulkanError> {
        let record = self
            .buffers
            .get(&handle)
            .ok_or(GfxError::InvalidBufferHandle { handle })?;
        record
            .allocation
            .write_and_flush(device, dst_offset, data, atom_size)
    }

    pub fn get(&self, handle: BufferHandle) -> Result<&BufferRecord, VulkanError> {
        self.buffers
            .get(&handle)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidBufferHandle { handle }))
    }

    pub fn device_address(
        &self,
        device: &ash::Device,
        handle: BufferHandle,
    ) -> Result<u64, VulkanError> {
        let record = self
            .buffers
            .get(&handle)
            .ok_or(GfxError::InvalidBufferHandle { handle })?;
        if !record.usage.contains(BufferUsageFlags::DEVICE_ADDRESS) {
            return Err(VulkanError::from(GfxError::UnsupportedFeature {
                missing: GpuFeatureFlags::BUFFER_DEVICE_ADDRESS,
            }));
        }
        let info = vk::BufferDeviceAddressInfo::default().buffer(record.buffer);
        // SAFETY: `device` is a live logical device with `bufferDeviceAddress` enabled (verified
        // at buffer creation whenever `BufferUsageFlags::DEVICE_ADDRESS` is present), and
        // `record.buffer` was created with `SHADER_DEVICE_ADDRESS` and bound to `DEVICE_ADDRESS` memory.
        Ok(unsafe { device.get_buffer_device_address(&info) })
    }

    pub fn record_ticket(&mut self, handle: BufferHandle, ticket: SubmissionTicket) {
        if let Some(record) = self.buffers.get_mut(&handle) {
            record.tickets.record(ticket);
            if record.resource_heap_refs > 0 {
                self.heap_buffer_upload_tickets.record(ticket);
            }
        }
    }

    pub fn record_tickets(&mut self, handle: BufferHandle, tickets: QueueTicketSet) {
        if let Some(record) = self.buffers.get_mut(&handle) {
            record.tickets.merge(tickets);
            if record.resource_heap_refs > 0 {
                self.heap_buffer_upload_tickets.merge(tickets);
            }
        }
    }

    pub fn clear_completed_tickets(
        &mut self,
        handle: BufferHandle,
        completion: &CompletionEngine,
    ) -> Result<(), VulkanError> {
        if let Some(record) = self.buffers.get_mut(&handle) {
            record.tickets.clear_completed(completion)?;
        }
        Ok(())
    }

    pub fn destroy_all(&mut self, device: &ash::Device, allocator: &mut VulkanAllocator) {
        for (_, record) in self.buffers.drain() {
            // SAFETY: Device is idle during shutdown before destroying remaining buffers.
            unsafe { device.destroy_buffer(record.buffer, None) };
            allocator.free_allocation_on_shutdown(device, record.allocation);
        }
        self.heap_buffer_upload_tickets = QueueTicketSet::default();
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "buffer_tests.rs"]
mod tests;
