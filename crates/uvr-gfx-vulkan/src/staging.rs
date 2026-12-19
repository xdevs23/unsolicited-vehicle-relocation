// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    BufferHandle, BufferUsageFlags, GfxError, GfxOperation, MemoryRole, PressureCause,
    StagingUploadResult, SubmissionTicket, UploadRoute,
};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::buffer::{BufferTable, create_raw_buffer};
use crate::error::VulkanError;
use crate::memory_select::align_up;
use crate::queue_tickets::QueueTicketSet;
use crate::slab::MemoryAllocation;
use crate::staging_cursor::{RingCursor, SlotAttempt};
use crate::sync::CompletionEngine;

struct ActiveRing {
    buffer: vk::Buffer,
    allocation: MemoryAllocation,
    cursor: RingCursor,
}

struct CommandSlot {
    cmd_buf: vk::CommandBuffer,
    in_flight: Option<SubmissionTicket>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagedUploadAttempt {
    Completed {
        ticket: SubmissionTicket,
        bytes_copied: u64,
    },
    WaitRequired(SubmissionTicket),
}

pub struct StagingRing {
    command_pool: vk::CommandPool,
    cmd_slots: Vec<CommandSlot>,
    active: Option<ActiveRing>,
    copy_align: u64,
    atom_size: u64,
    use_sync2: bool,
}

impl StagingRing {
    pub fn new(
        device: &ash::Device,
        transfer_queue_family: u32,
        optimal_copy_offset_align: u64,
        non_coherent_atom_size: u64,
        use_sync2: bool,
    ) -> Result<Self, VulkanError> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(transfer_queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: `device` is a live logical device and `transfer_queue_family` was enabled on it.
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateCommandPool, err))?;

        Ok(Self {
            command_pool,
            cmd_slots: Vec::new(),
            active: None,
            copy_align: optimal_copy_offset_align,
            atom_size: non_coherent_atom_size,
            use_sync2,
        })
    }

    pub fn reclaim_completed_batches(
        &mut self,
        completion: &CompletionEngine,
    ) -> Result<(), VulkanError> {
        if let Some(ring) = self.active.as_mut() {
            ring.cursor
                .reclaim_completed(|ticket| completion.is_completed(ticket))?;
        }

        for slot in &mut self.cmd_slots {
            if let Some(ticket) = slot.in_flight
                && completion.is_completed(ticket)?
            {
                slot.in_flight = None;
            }
        }
        Ok(())
    }

    pub fn capacity_and_in_flight(
        &mut self,
        completion: &CompletionEngine,
    ) -> Result<(u64, u64), VulkanError> {
        self.reclaim_completed_batches(completion)?;
        Ok(match self.active.as_ref() {
            Some(ring) => (ring.cursor.capacity(), ring.cursor.in_flight_bytes()),
            None => (0, 0),
        })
    }

    pub fn try_upload_staged(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
        dst_buffer: vk::Buffer,
        dst_offset: u64,
        data: &[u8],
        wait_tickets: QueueTicketSet,
    ) -> Result<StagedUploadAttempt, VulkanError> {
        let len = u64::try_from(data.len()).map_err(|_| GfxError::UploadOutOfBounds {
            offset: dst_offset,
            len: u64::MAX,
            buffer_size: 0,
        })?;
        let queue_role = ctx.completion.transfer_queue_role();

        self.reclaim_completed_batches(ctx.completion)?;
        let min_needed = align_up(len, self.atom_size.max(self.copy_align)).ok_or(
            GfxError::OutOfDeviceMemory {
                requested_bytes: len,
                available_bytes: None,
            },
        )?;

        let needs_alloc = match self.active.as_ref() {
            None => true,
            Some(ring) => min_needed > ring.cursor.capacity(),
        };
        if needs_alloc {
            let grown = self
                .active
                .as_ref()
                .map_or(0, |ring| ring.cursor.capacity().saturating_mul(2));
            let next_pow2 = min_needed.checked_next_power_of_two().unwrap_or(min_needed);
            let target_cap = align_up(grown.max(next_pow2), self.atom_size).ok_or(
                GfxError::OutOfDeviceMemory {
                    requested_bytes: next_pow2,
                    available_bytes: None,
                },
            )?;

            let new_ring = allocate_ring_buffer(ctx, allocator, target_cap)?;
            if let Some(old_ring) = self.active.replace(new_ring) {
                retire_ring_buffer(ctx.device, allocator, old_ring)?;
            }
        }

        let Some(ring) = self.active.as_mut() else {
            return Err(VulkanError::from(GfxError::OutOfDeviceMemory {
                requested_bytes: len,
                available_bytes: None,
            }));
        };
        let (src_buffer, phys_offset, batch_end) =
            match ring
                .cursor
                .reserve_slot(len, self.copy_align, self.atom_size)?
            {
                SlotAttempt::Reserved {
                    phys_offset,
                    batch_end,
                } => (ring.buffer, phys_offset, batch_end),
                SlotAttempt::WaitRequired(oldest) => {
                    return Ok(StagedUploadAttempt::WaitRequired(oldest));
                }
            };

        ring.allocation
            .write_and_flush(ctx.device, phys_offset, data, self.atom_size)?;

        let slot_idx = self.acquire_command_slot(ctx.device, ctx.completion)?;
        let cmd_buf = self.cmd_slots[slot_idx].cmd_buf;
        self.record_copy(
            ctx.device,
            cmd_buf,
            BufferCopySpec {
                src_buffer,
                src_offset: phys_offset,
                dst_buffer,
                dst_offset,
                size: len,
            },
        )?;

        let ticket =
            ctx.completion
                .submit_command_buffer_with_waits(queue_role, cmd_buf, wait_tickets)?;

        self.cmd_slots[slot_idx].in_flight = Some(ticket);
        if let Some(ring) = self.active.as_mut() {
            ring.cursor.commit_batch(ticket, batch_end);
        }

        Ok(StagedUploadAttempt::Completed {
            ticket,
            bytes_copied: len,
        })
    }

    pub fn shrink_on_reclaim(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
        allocator: &mut VulkanAllocator,
    ) -> Result<u64, VulkanError> {
        self.reclaim_completed_batches(completion)?;
        let Some(ring) = self.active.as_mut() else {
            return Ok(0);
        };
        if !ring.cursor.should_retire_on_reclaim(self.atom_size) {
            return Ok(0);
        }
        let Some(old) = self.active.take() else {
            return Ok(0);
        };
        let released = old.cursor.capacity();
        retire_ring_buffer(device, allocator, old)?;
        Ok(released)
    }

    pub fn destroy(&mut self, device: &ash::Device, allocator: &mut VulkanAllocator) {
        if let Some(ring) = self.active.take() {
            // SAFETY: Device is idle during shutdown before destroying the staging buffer.
            unsafe { device.destroy_buffer(ring.buffer, None) };
            allocator.free_allocation_on_shutdown(device, ring.allocation);
        }
        self.cmd_slots.clear();
        if self.command_pool != vk::CommandPool::null() {
            // SAFETY: Device is idle during shutdown and all command buffers from this pool are no longer in use.
            unsafe { device.destroy_command_pool(self.command_pool, None) };
            self.command_pool = vk::CommandPool::null();
        }
    }

    fn acquire_command_slot(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<usize, VulkanError> {
        for (idx, slot) in self.cmd_slots.iter_mut().enumerate() {
            let free = match slot.in_flight {
                None => true,
                Some(ticket) => completion.is_completed(ticket)?,
            };
            if free {
                slot.in_flight = None;
                // SAFETY: The previous submission on `slot.cmd_buf` has completed and `command_pool` was created with `RESET_COMMAND_BUFFER`.
                unsafe {
                    device.reset_command_buffer(slot.cmd_buf, vk::CommandBufferResetFlags::empty())
                }
                .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;
                return Ok(idx);
            }
        }

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `self.command_pool` belongs to `device` and is synchronized by the staging mutex.
        let bufs = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(|err| VulkanError::driver(GfxOperation::CreateCommandPool, err))?;
        let Some(&cmd_buf) = bufs.first() else {
            return Err(VulkanError::driver(
                GfxOperation::CreateCommandPool,
                vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            ));
        };
        let idx = self.cmd_slots.len();
        self.cmd_slots.push(CommandSlot {
            cmd_buf,
            in_flight: None,
        });
        Ok(idx)
    }

    fn record_copy(
        &self,
        device: &ash::Device,
        cmd_buf: vk::CommandBuffer,
        spec: BufferCopySpec,
    ) -> Result<(), VulkanError> {
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd_buf` was reset or freshly allocated and belongs to `device`.
        unsafe { device.begin_command_buffer(cmd_buf, &begin_info) }
            .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;

        if self.use_sync2 {
            let regions = [vk::BufferCopy2::default()
                .src_offset(spec.src_offset)
                .dst_offset(spec.dst_offset)
                .size(spec.size)];
            let copy_info = vk::CopyBufferInfo2::default()
                .src_buffer(spec.src_buffer)
                .dst_buffer(spec.dst_buffer)
                .regions(&regions);
            // SAFETY: `cmd_buf` is recording, `src_buffer` has `TRANSFER_SRC`, `dst_buffer` has `TRANSFER_DST`, and copy bounds were validated.
            unsafe { device.cmd_copy_buffer2(cmd_buf, &copy_info) };
        } else {
            let regions = [vk::BufferCopy::default()
                .src_offset(spec.src_offset)
                .dst_offset(spec.dst_offset)
                .size(spec.size)];
            // SAFETY: `cmd_buf` is recording, `src_buffer` has `TRANSFER_SRC`, `dst_buffer` has `TRANSFER_DST`, and copy bounds were validated.
            unsafe { device.cmd_copy_buffer(cmd_buf, spec.src_buffer, spec.dst_buffer, &regions) };
        }

        // SAFETY: `cmd_buf` is currently recording and has no open render pass.
        unsafe { device.end_command_buffer(cmd_buf) }
            .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))
    }
}

#[derive(Clone, Copy)]
struct BufferCopySpec {
    src_buffer: vk::Buffer,
    src_offset: u64,
    dst_buffer: vk::Buffer,
    dst_offset: u64,
    size: u64,
}

fn allocate_ring_buffer(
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UploadStep {
    Done(StagingUploadResult),
    Wait(SubmissionTicket),
}

pub struct UploadRequest<'a> {
    pub dst: BufferHandle,
    pub dst_offset: u64,
    pub data: &'a [u8],
    pub len_u64: u64,
    pub atom_size: u64,
}

pub fn execute_upload_step(
    ctx: &AllocatorContext<'_>,
    allocator: &mut VulkanAllocator,
    buffers: &mut BufferTable,
    staging: &mut StagingRing,
    req: &UploadRequest<'_>,
) -> Result<UploadStep, VulkanError> {
    let target = buffers.upload_target(req.dst, req.dst_offset, req.len_u64)?;
    if target.route == UploadRoute::StagedCopy
        && !target.usage.contains(BufferUsageFlags::TRANSFER_DST)
    {
        return Err(VulkanError::from(GfxError::InvalidBufferUsage));
    }
    if req.len_u64 == 0 {
        return Ok(UploadStep::Done(StagingUploadResult {
            ticket: None,
            bytes_copied: 0,
            route: target.route,
        }));
    }

    match target.route {
        UploadRoute::DirectWrite => {
            if let Some(ticket) = target.tickets.first_pending(ctx.completion)? {
                return Ok(UploadStep::Wait(ticket));
            }
            buffers.clear_completed_tickets(req.dst, ctx.completion)?;
            buffers.write_direct(ctx.device, req.dst, req.dst_offset, req.data, req.atom_size)?;
            Ok(UploadStep::Done(StagingUploadResult {
                ticket: None,
                bytes_copied: req.len_u64,
                route: UploadRoute::DirectWrite,
            }))
        }
        UploadRoute::StagedCopy => {
            let pending = target.tickets.pending_tickets(ctx.completion)?;
            match staging.try_upload_staged(
                ctx,
                allocator,
                target.buffer,
                req.dst_offset,
                req.data,
                pending,
            )? {
                StagedUploadAttempt::Completed {
                    ticket,
                    bytes_copied,
                } => {
                    buffers.record_ticket(req.dst, ticket);
                    Ok(UploadStep::Done(StagingUploadResult {
                        ticket: Some(ticket),
                        bytes_copied,
                        route: UploadRoute::StagedCopy,
                    }))
                }
                StagedUploadAttempt::WaitRequired(oldest) => Ok(UploadStep::Wait(oldest)),
            }
        }
    }
}

fn retire_ring_buffer(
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
