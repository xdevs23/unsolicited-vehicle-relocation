// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_gfx_core::{
    BufferHandle, BufferUsageFlags, GfxError, StagingUploadResult, SubmissionTicket, UploadRoute,
};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::buffer::{BufferTable, UploadTarget};
use crate::error::VulkanError;
use crate::queue_tickets::QueueTicketSet;
use crate::staging::{BufferCopySpec, StagedUploadAttempt, StagingRing};
use crate::staging_batch::{
    UploadBatchOps, UploadBatchState, UploadBatchStepOutcome, execute_upload_batch_step_with,
};
use crate::staging_cursor::{RingBatchBuilder, SlotAttempt};
use crate::sync::QueueStep;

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
    heap_tickets: QueueTicketSet,
    req: &UploadRequest<'_>,
) -> Result<QueueStep<StagingUploadResult>, VulkanError> {
    let target = buffers.upload_target(req.dst, req.dst_offset, req.len_u64, heap_tickets)?;
    if target.route == UploadRoute::StagedCopy
        && !target.usage.contains(BufferUsageFlags::TRANSFER_DST)
    {
        return Err(VulkanError::from(GfxError::InvalidBufferUsage));
    }
    if req.len_u64 == 0 {
        return Ok(QueueStep::Done(StagingUploadResult {
            ticket: None,
            bytes_copied: 0,
            route: target.route,
        }));
    }

    match target.route {
        UploadRoute::DirectWrite => {
            if let Some(ticket) = target.tickets.first_pending(ctx.completion)? {
                return Ok(QueueStep::Wait(ticket));
            }
            buffers.clear_completed_tickets(req.dst, ctx.completion)?;
            buffers.write_direct(ctx.device, req.dst, req.dst_offset, req.data, req.atom_size)?;
            Ok(QueueStep::Done(StagingUploadResult {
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
                    Ok(QueueStep::Done(StagingUploadResult {
                        ticket: Some(ticket),
                        bytes_copied,
                        route: UploadRoute::StagedCopy,
                    }))
                }
                StagedUploadAttempt::WaitRequired(oldest) => Ok(QueueStep::Wait(oldest)),
            }
        }
    }
}

struct VulkanUploadBatchOps<'a, 'b> {
    ctx: &'a AllocatorContext<'b>,
    allocator: &'a mut VulkanAllocator,
    buffers: &'a mut BufferTable,
    staging: &'a mut StagingRing,
    heap_tickets: QueueTicketSet,
}

impl UploadBatchOps for VulkanUploadBatchOps<'_, '_> {
    fn upload_target(
        &self,
        handle: BufferHandle,
        dst_offset: u64,
        len: u64,
    ) -> Result<UploadTarget, VulkanError> {
        self.buffers
            .upload_target(handle, dst_offset, len, self.heap_tickets)
    }

    fn first_pending_ticket(
        &self,
        tickets: QueueTicketSet,
    ) -> Result<Option<SubmissionTicket>, VulkanError> {
        tickets.first_pending(self.ctx.completion)
    }

    fn pending_tickets(&self, tickets: QueueTicketSet) -> Result<QueueTicketSet, VulkanError> {
        tickets.pending_tickets(self.ctx.completion)
    }

    fn clear_completed_tickets(&mut self, handle: BufferHandle) -> Result<(), VulkanError> {
        self.buffers
            .clear_completed_tickets(handle, self.ctx.completion)
    }

    fn write_direct(
        &mut self,
        handle: BufferHandle,
        dst_offset: u64,
        data: &[u8],
        atom_size: u64,
    ) -> Result<(), VulkanError> {
        self.buffers
            .write_direct(self.ctx.device, handle, dst_offset, data, atom_size)
    }

    fn record_buffer_ticket(&mut self, handle: BufferHandle, ticket: SubmissionTicket) {
        self.buffers.record_ticket(handle, ticket);
    }

    fn staging_reclaim_completed(&mut self) -> Result<(), VulkanError> {
        self.staging.reclaim_completed_batches(self.ctx.completion)
    }

    fn staging_min_slot_bytes(&self, len: u64) -> Result<u64, VulkanError> {
        self.staging.min_slot_bytes(len)
    }

    fn staging_capacity(&self) -> u64 {
        self.staging.active_capacity()
    }

    fn staging_auto_grow_cap(&self) -> u64 {
        self.staging.auto_grow_cap(self.ctx)
    }

    fn staging_ensure_ring(
        &mut self,
        min_needed: u64,
        desired_bytes: u64,
        growth_capped: &mut bool,
    ) -> Result<(), VulkanError> {
        self.staging.ensure_ring_for_batch(
            self.ctx,
            self.allocator,
            min_needed,
            desired_bytes,
            true,
            growth_capped,
        )
    }

    fn staging_begin_batch(&self) -> Result<RingBatchBuilder, VulkanError> {
        self.staging.begin_batch()
    }

    fn staging_reserve_and_write(
        &mut self,
        batch: &mut RingBatchBuilder,
        data: &[u8],
        len: u64,
    ) -> Result<SlotAttempt, VulkanError> {
        self.staging
            .reserve_and_write_in_batch(self.ctx.device, batch, data, len)
    }

    fn staging_submit_batch(
        &mut self,
        batch: RingBatchBuilder,
        copies: &[BufferCopySpec],
        wait_tickets: QueueTicketSet,
    ) -> Result<SubmissionTicket, VulkanError> {
        self.staging
            .submit_batch_copies(self.ctx, batch, copies, wait_tickets)
    }
}

pub fn execute_upload_batch_step(
    ctx: &AllocatorContext<'_>,
    allocator: &mut VulkanAllocator,
    buffers: &mut BufferTable,
    staging: &mut StagingRing,
    heap_tickets: QueueTicketSet,
    state: UploadBatchState,
    atom_size: u64,
) -> Result<UploadBatchStepOutcome, VulkanError> {
    let mut ops = VulkanUploadBatchOps {
        ctx,
        allocator,
        buffers,
        staging,
        heap_tickets,
    };
    execute_upload_batch_step_with(&mut ops, state, atom_size)
}
