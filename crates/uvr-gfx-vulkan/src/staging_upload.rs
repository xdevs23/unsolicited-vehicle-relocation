// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use ash::vk;
use uvr_gfx_core::{BufferHandle, GfxError, StagingUploadResult, SubmissionTicket, UploadRoute};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::buffer::{BufferTable, UploadTarget};
use crate::error::VulkanError;
use crate::queue_tickets::QueueTicketSet;
use crate::staging::{BufferCopySpec, StagedUploadAttempt, StagingRing};
use crate::staging_alloc::is_oom_error;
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

trait SingleUploadOps {
    fn upload_target(
        &self,
        handle: BufferHandle,
        dst_offset: u64,
        len: u64,
    ) -> Result<UploadTarget, VulkanError>;

    fn pending_tickets(&self, tickets: QueueTicketSet) -> Result<QueueTicketSet, VulkanError>;

    fn clear_completed_tickets(&mut self, handle: BufferHandle) -> Result<(), VulkanError>;

    fn write_direct(
        &mut self,
        handle: BufferHandle,
        dst_offset: u64,
        data: &[u8],
        atom_size: u64,
    ) -> Result<(), VulkanError>;

    fn record_buffer_ticket(&mut self, handle: BufferHandle, ticket: SubmissionTicket);

    fn try_upload_staged(
        &mut self,
        dst_buffer: vk::Buffer,
        dst_offset: u64,
        data: &[u8],
        wait_tickets: QueueTicketSet,
    ) -> Result<StagedUploadAttempt, VulkanError>;
}

fn execute_upload_step_with<O: SingleUploadOps>(
    ops: &mut O,
    req: &UploadRequest<'_>,
) -> Result<QueueStep<StagingUploadResult>, VulkanError> {
    let target = ops.upload_target(req.dst, req.dst_offset, req.len_u64)?;
    if target.route == UploadRoute::StagedCopy && !target.accepts_staged_copy() {
        return Err(VulkanError::from(GfxError::InvalidBufferUsage));
    }
    if req.len_u64 == 0 {
        return Ok(QueueStep::Done(StagingUploadResult {
            ticket: None,
            bytes_copied: 0,
            route: target.route,
        }));
    }

    let pending = ops.pending_tickets(target.tickets)?;
    match target.route_for_pending(pending) {
        UploadRoute::DirectWrite => {
            if let Some(ticket) = pending.into_iter().next() {
                return Ok(QueueStep::Wait(ticket));
            }
            ops.clear_completed_tickets(req.dst)?;
            ops.write_direct(req.dst, req.dst_offset, req.data, req.atom_size)?;
            Ok(QueueStep::Done(StagingUploadResult {
                ticket: None,
                bytes_copied: req.len_u64,
                route: UploadRoute::DirectWrite,
            }))
        }
        UploadRoute::StagedCopy => {
            match ops.try_upload_staged(target.buffer, req.dst_offset, req.data, pending) {
                Ok(StagedUploadAttempt::Completed {
                    ticket,
                    bytes_copied,
                }) => {
                    ops.record_buffer_ticket(req.dst, ticket);
                    Ok(QueueStep::Done(StagingUploadResult {
                        ticket: Some(ticket),
                        bytes_copied,
                        route: UploadRoute::StagedCopy,
                    }))
                }
                Ok(StagedUploadAttempt::WaitRequired(oldest)) => Ok(QueueStep::Wait(oldest)),
                Err(err) if is_oom_error(&err) && target.route == UploadRoute::DirectWrite => {
                    if let Some(ticket) = pending.into_iter().next() {
                        Ok(QueueStep::Wait(ticket))
                    } else {
                        Err(err)
                    }
                }
                Err(err) => Err(err),
            }
        }
    }
}

struct VulkanSingleUploadOps<'a, 'b> {
    ctx: &'a AllocatorContext<'b>,
    allocator: &'a mut VulkanAllocator,
    buffers: &'a mut BufferTable,
    staging: &'a mut StagingRing,
    heap_tickets: QueueTicketSet,
}

impl SingleUploadOps for VulkanSingleUploadOps<'_, '_> {
    fn upload_target(
        &self,
        handle: BufferHandle,
        dst_offset: u64,
        len: u64,
    ) -> Result<UploadTarget, VulkanError> {
        self.buffers
            .upload_target(handle, dst_offset, len, self.heap_tickets)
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

    fn try_upload_staged(
        &mut self,
        dst_buffer: vk::Buffer,
        dst_offset: u64,
        data: &[u8],
        wait_tickets: QueueTicketSet,
    ) -> Result<StagedUploadAttempt, VulkanError> {
        self.staging.try_upload_staged(
            self.ctx,
            self.allocator,
            dst_buffer,
            dst_offset,
            data,
            wait_tickets,
        )
    }
}

pub fn execute_upload_step(
    ctx: &AllocatorContext<'_>,
    allocator: &mut VulkanAllocator,
    buffers: &mut BufferTable,
    staging: &mut StagingRing,
    heap_tickets: QueueTicketSet,
    req: &UploadRequest<'_>,
) -> Result<QueueStep<StagingUploadResult>, VulkanError> {
    let mut ops = VulkanSingleUploadOps {
        ctx,
        allocator,
        buffers,
        staging,
        heap_tickets,
    };
    execute_upload_step_with(&mut ops, req)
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

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::num::NonZeroU64;

    use ash::vk::{self, Handle};
    use uvr_gfx_core::{
        BufferHandle, BufferUsageFlags, GfxError, QueueRole, StagingUploadResult, SubmissionTicket,
        TimelinePoint, UploadRoute,
    };

    use super::{SingleUploadOps, UploadRequest, execute_upload_step_with};
    use crate::buffer::UploadTarget;
    use crate::error::VulkanError;
    use crate::queue_tickets::QueueTicketSet;
    use crate::staging::StagedUploadAttempt;
    use crate::sync::QueueStep;

    struct MockSingleUploadEnv {
        target: UploadTarget,
        completed: HashSet<SubmissionTicket>,
        direct_writes: Vec<(u64, Vec<u8>)>,
        fail_staged_oom: bool,
    }

    impl SingleUploadOps for MockSingleUploadEnv {
        fn upload_target(
            &self,
            _handle: BufferHandle,
            _dst_offset: u64,
            _len: u64,
        ) -> Result<UploadTarget, VulkanError> {
            Ok(self.target)
        }

        fn pending_tickets(&self, tickets: QueueTicketSet) -> Result<QueueTicketSet, VulkanError> {
            tickets.pending_tickets_with(|t| Ok(self.completed.contains(&t)))
        }

        fn clear_completed_tickets(&mut self, _handle: BufferHandle) -> Result<(), VulkanError> {
            self.target
                .tickets
                .clear_completed_with(|t| Ok(self.completed.contains(&t)))
        }

        fn write_direct(
            &mut self,
            _handle: BufferHandle,
            dst_offset: u64,
            data: &[u8],
            _atom_size: u64,
        ) -> Result<(), VulkanError> {
            self.direct_writes.push((dst_offset, data.to_vec()));
            Ok(())
        }

        fn record_buffer_ticket(&mut self, _handle: BufferHandle, ticket: SubmissionTicket) {
            self.target.tickets.record(ticket);
        }

        fn try_upload_staged(
            &mut self,
            _dst_buffer: vk::Buffer,
            _dst_offset: u64,
            data: &[u8],
            _wait_tickets: QueueTicketSet,
        ) -> Result<StagedUploadAttempt, VulkanError> {
            if self.fail_staged_oom {
                return Err(VulkanError::from(GfxError::OutOfDeviceMemory {
                    requested_bytes: u64::try_from(data.len()).unwrap_or(0),
                    available_bytes: Some(0),
                }));
            }
            Ok(StagedUploadAttempt::Completed {
                ticket: SubmissionTicket {
                    role: QueueRole::Transfer,
                    point: TimelinePoint::new(NonZeroU64::MIN),
                },
                bytes_copied: u64::try_from(data.len()).unwrap_or(0),
            })
        }
    }

    #[test]
    fn busy_direct_write_falls_back_to_wait_then_direct_on_staging_oom_while_device_local_errors() {
        let reader = SubmissionTicket {
            role: QueueRole::Graphics,
            point: TimelinePoint::new(NonZeroU64::new(5).unwrap_or(NonZeroU64::MIN)),
        };
        let dst = BufferHandle::new(NonZeroU64::MIN);
        let payload = [0xABu8; 64];
        let req = UploadRequest {
            dst,
            dst_offset: 16,
            data: &payload,
            len_u64: 64,
            atom_size: 64,
        };

        let mut direct_env = MockSingleUploadEnv {
            target: UploadTarget {
                buffer: vk::Buffer::from_raw(1),
                route: UploadRoute::DirectWrite,
                usage: BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_DST,
                tickets: QueueTicketSet::from_slice(&[reader]),
            },
            completed: HashSet::new(),
            direct_writes: Vec::new(),
            fail_staged_oom: true,
        };
        assert_eq!(
            execute_upload_step_with(&mut direct_env, &req).ok(),
            Some(QueueStep::Wait(reader))
        );
        assert_eq!(direct_env.direct_writes, Vec::new());

        direct_env.completed.extend([reader]);
        assert_eq!(
            execute_upload_step_with(&mut direct_env, &req).ok(),
            Some(QueueStep::Done(StagingUploadResult {
                ticket: None,
                bytes_copied: 64,
                route: UploadRoute::DirectWrite,
            }))
        );
        assert_eq!(direct_env.direct_writes, vec![(16, payload.to_vec())]);

        let mut device_local_env = MockSingleUploadEnv {
            target: UploadTarget {
                buffer: vk::Buffer::from_raw(2),
                route: UploadRoute::StagedCopy,
                usage: BufferUsageFlags::STORAGE | BufferUsageFlags::TRANSFER_DST,
                tickets: QueueTicketSet::from_slice(&[reader]),
            },
            completed: HashSet::new(),
            direct_writes: Vec::new(),
            fail_staged_oom: true,
        };
        assert!(matches!(
            execute_upload_step_with(&mut device_local_env, &req),
            Err(VulkanError::Domain(GfxError::OutOfDeviceMemory { .. }))
        ));
    }
}
