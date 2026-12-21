// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{GfxError, GfxOperation, SubmissionTicket};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::error::VulkanError;
use crate::memory_select::align_up;
use crate::queue_tickets::QueueTicketSet;
use crate::staging_alloc::{
    ActiveRing, compute_auto_grow_cap, is_oom_error, retire_ring_buffer,
    try_allocate_ring_with_fallback,
};
use crate::staging_cursor::{RingBatchBuilder, SlotAttempt};
use crate::sync::CompletionEngine;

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

    pub fn min_slot_bytes(&self, len: u64) -> Result<u64, VulkanError> {
        align_up(len, self.atom_size.max(self.copy_align)).ok_or_else(|| {
            VulkanError::from(GfxError::OutOfDeviceMemory {
                requested_bytes: len,
                available_bytes: None,
            })
        })
    }

    #[must_use]
    pub fn active_capacity(&self) -> u64 {
        self.active
            .as_ref()
            .map_or(0, |ring| ring.cursor.capacity())
    }

    #[must_use]
    pub fn auto_grow_cap(&self, ctx: &AllocatorContext<'_>) -> u64 {
        compute_auto_grow_cap(ctx, self.atom_size)
    }

    pub fn ensure_ring_for_batch(
        &mut self,
        ctx: &AllocatorContext<'_>,
        allocator: &mut VulkanAllocator,
        min_needed: u64,
        desired_bytes: u64,
        allow_opportunistic_grow: bool,
        growth_capped: &mut bool,
    ) -> Result<(), VulkanError> {
        let current_cap = self.active_capacity();
        if self.active.is_none() || min_needed > current_cap {
            let auto_cap = self.auto_grow_cap(ctx).max(min_needed);
            let grown = current_cap.saturating_mul(2);
            let next_pow2 = min_needed.checked_next_power_of_two().unwrap_or(min_needed);
            let raw_target = if desired_bytes > min_needed {
                desired_bytes
                    .min(auto_cap)
                    .max(grown.min(auto_cap))
                    .max(min_needed)
            } else {
                grown.max(next_pow2)
            };
            let target_cap =
                align_up(raw_target, self.atom_size).ok_or(GfxError::OutOfDeviceMemory {
                    requested_bytes: raw_target,
                    available_bytes: None,
                })?;
            let (new_ring, capped) = try_allocate_ring_with_fallback(
                ctx,
                allocator,
                target_cap,
                min_needed,
                self.atom_size,
            )?;
            if capped {
                *growth_capped = true;
            }
            if let Some(old_ring) = self.active.replace(new_ring) {
                retire_ring_buffer(ctx.device, allocator, old_ring)?;
            }
            return Ok(());
        }

        if !allow_opportunistic_grow || *growth_capped || desired_bytes <= current_cap {
            return Ok(());
        }
        let is_idle = self
            .active
            .as_ref()
            .is_some_and(|ring| ring.cursor.in_flight_bytes() == 0);
        if !is_idle {
            return Ok(());
        }
        let auto_cap = self.auto_grow_cap(ctx);
        if current_cap >= auto_cap {
            return Ok(());
        }
        let raw_target = desired_bytes.min(auto_cap);
        let Some(target_cap) = align_up(raw_target, self.atom_size) else {
            return Ok(());
        };
        let Some(floor_cap) = align_up(current_cap.saturating_add(1), self.atom_size) else {
            return Ok(());
        };
        if target_cap < floor_cap {
            return Ok(());
        }
        match try_allocate_ring_with_fallback(ctx, allocator, target_cap, floor_cap, self.atom_size)
        {
            Ok((new_ring, capped)) => {
                if capped {
                    *growth_capped = true;
                }
                if let Some(old_ring) = self.active.replace(new_ring) {
                    retire_ring_buffer(ctx.device, allocator, old_ring)?;
                }
                Ok(())
            }
            Err(err) if is_oom_error(&err) => {
                *growth_capped = true;
                Ok(())
            }
            Err(err) => Err(err),
        }
    }

    pub(crate) fn begin_batch(&self) -> Result<RingBatchBuilder, VulkanError> {
        let Some(ring) = self.active.as_ref() else {
            return Err(VulkanError::from(GfxError::OutOfDeviceMemory {
                requested_bytes: 0,
                available_bytes: None,
            }));
        };
        Ok(ring.cursor.begin_batch())
    }

    pub(crate) fn reserve_and_write_in_batch(
        &mut self,
        device: &ash::Device,
        batch: &mut RingBatchBuilder,
        data: &[u8],
        len: u64,
    ) -> Result<SlotAttempt, VulkanError> {
        let Some(ring) = self.active.as_mut() else {
            return Err(VulkanError::from(GfxError::OutOfDeviceMemory {
                requested_bytes: len,
                available_bytes: None,
            }));
        };
        let attempt = ring
            .cursor
            .reserve_in_batch(batch, len, self.copy_align, self.atom_size)?;
        if let SlotAttempt::Reserved { phys_offset } = attempt {
            ring.allocation
                .write_and_flush(device, phys_offset, data, self.atom_size)?;
        }
        Ok(attempt)
    }

    pub(crate) fn submit_batch_copies(
        &mut self,
        ctx: &AllocatorContext<'_>,
        batch: RingBatchBuilder,
        copies: &[BufferCopySpec],
        wait_tickets: QueueTicketSet,
    ) -> Result<SubmissionTicket, VulkanError> {
        let Some(ring) = self.active.as_ref() else {
            return Err(VulkanError::from(GfxError::OutOfDeviceMemory {
                requested_bytes: 0,
                available_bytes: None,
            }));
        };
        if ring.cursor.ring_id() != batch.ring_id() {
            return Err(VulkanError::from(GfxError::AllocatorStateCorrupted));
        }
        let src_buffer = ring.buffer;
        let queue_role = ctx.completion.transfer_queue_role();
        let slot_idx = self.acquire_command_slot(ctx.device, ctx.completion)?;
        let cmd_buf = self.cmd_slots[slot_idx].cmd_buf;
        self.record_copies(ctx.device, cmd_buf, src_buffer, copies)?;

        let ticket =
            ctx.completion
                .submit_command_buffer_with_waits(queue_role, cmd_buf, wait_tickets)?;

        self.cmd_slots[slot_idx].in_flight = Some(ticket);
        if let Some(ring) = self.active.as_mut() {
            ring.cursor.commit_built_batch(ticket, batch)?;
        }
        Ok(ticket)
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

        self.reclaim_completed_batches(ctx.completion)?;
        let min_needed = self.min_slot_bytes(len)?;
        let mut growth_capped = false;
        self.ensure_ring_for_batch(
            ctx,
            allocator,
            min_needed,
            min_needed,
            false,
            &mut growth_capped,
        )?;

        let mut batch = self.begin_batch()?;
        let phys_offset =
            match self.reserve_and_write_in_batch(ctx.device, &mut batch, data, len)? {
                SlotAttempt::Reserved { phys_offset } => phys_offset,
                SlotAttempt::WaitRequired(oldest) => {
                    return Ok(StagedUploadAttempt::WaitRequired(oldest));
                }
                SlotAttempt::BatchFull => {
                    return Err(VulkanError::from(GfxError::OutOfDeviceMemory {
                        requested_bytes: len,
                        available_bytes: Some(self.active_capacity()),
                    }));
                }
            };

        let spec = BufferCopySpec {
            src_offset: phys_offset,
            dst_buffer,
            dst_offset,
            size: len,
        };
        let ticket = self.submit_batch_copies(ctx, batch, &[spec], wait_tickets)?;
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

    fn record_copies(
        &self,
        device: &ash::Device,
        cmd_buf: vk::CommandBuffer,
        src_buffer: vk::Buffer,
        specs: &[BufferCopySpec],
    ) -> Result<(), VulkanError> {
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd_buf` was reset or freshly allocated and belongs to `device`.
        unsafe { device.begin_command_buffer(cmd_buf, &begin_info) }
            .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;

        for &spec in specs {
            if self.use_sync2 {
                let regions = [vk::BufferCopy2::default()
                    .src_offset(spec.src_offset)
                    .dst_offset(spec.dst_offset)
                    .size(spec.size)];
                let copy_info = vk::CopyBufferInfo2::default()
                    .src_buffer(src_buffer)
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
                unsafe { device.cmd_copy_buffer(cmd_buf, src_buffer, spec.dst_buffer, &regions) };
            }
        }

        // SAFETY: `cmd_buf` is currently recording and has no open render pass.
        unsafe { device.end_command_buffer(cmd_buf) }
            .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))
    }
}

#[derive(Clone, Copy)]
pub struct BufferCopySpec {
    pub src_offset: u64,
    pub dst_buffer: vk::Buffer,
    pub dst_offset: u64,
    pub size: u64,
}
