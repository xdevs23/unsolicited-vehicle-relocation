// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;

use ash::vk::{self, Handle};
use uvr_gfx_core::{
    BufferHandle, BufferUsageFlags, GfxError, QueueRole, StagingUploadResult, SubmissionTicket,
    TimelinePoint, UploadRoute,
};

use super::super::{
    OwnedBufferUpload, UploadBatchOps, UploadBatchState, UploadBatchStepOutcome,
    execute_upload_batch_step_with,
};
use crate::buffer::UploadTarget;
use crate::error::VulkanError;
use crate::memory_select::align_up;
use crate::queue_tickets::QueueTicketSet;
use crate::staging::BufferCopySpec;
use crate::staging_cursor::{RingBatchBuilder, RingCursor, SlotAttempt};

pub(super) fn buf_handle(raw: u64) -> BufferHandle {
    BufferHandle::new(NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN))
}

pub(super) fn ticket(role: QueueRole, raw: u64) -> SubmissionTicket {
    SubmissionTicket {
        role,
        point: TimelinePoint::new(NonZeroU64::new(raw).unwrap_or(NonZeroU64::MIN)),
    }
}

pub(super) struct MockBuffer {
    pub(super) vk_buffer: vk::Buffer,
    pub(super) size: u64,
    pub(super) route: UploadRoute,
    pub(super) usage: BufferUsageFlags,
    pub(super) resource_heap_refs: u32,
    pub(super) tickets: QueueTicketSet,
    pub(super) direct_writes: Vec<(u64, Vec<u8>)>,
}

pub(super) struct RecordedSubmission {
    pub(super) ticket: SubmissionTicket,
    pub(super) waits: QueueTicketSet,
    pub(super) copies: Vec<(BufferCopySpec, Vec<u8>)>,
}

pub(super) struct MockUploadEnv {
    pub(super) buffers: HashMap<BufferHandle, MockBuffer>,
    pub(super) heap_tickets: QueueTicketSet,
    pub(super) completed: HashSet<SubmissionTicket>,
    pub(super) cursor: Option<RingCursor>,
    pub(super) ring_bytes: Vec<u8>,
    pub(super) copy_align: u64,
    pub(super) atom_size: u64,
    pub(super) auto_grow_cap: u64,
    pub(super) max_ring_cap: Option<u64>,
    pub(super) next_transfer_point: u64,
    pub(super) submissions: Vec<RecordedSubmission>,
}

impl MockUploadEnv {
    pub(super) fn new(initial_ring_cap: Option<u64>, auto_grow_cap: u64) -> Self {
        let (cursor, ring_bytes) = initial_ring_cap.map_or((None, Vec::new()), |cap| {
            (
                Some(RingCursor::new(cap)),
                vec![0u8; usize::try_from(cap).unwrap_or(0)],
            )
        });
        Self {
            buffers: HashMap::new(),
            heap_tickets: QueueTicketSet::default(),
            completed: HashSet::new(),
            cursor,
            ring_bytes,
            copy_align: 64,
            atom_size: 64,
            auto_grow_cap,
            max_ring_cap: None,
            next_transfer_point: 1,
            submissions: Vec::new(),
        }
    }

    pub(super) fn add_buffer(
        &mut self,
        raw_id: u64,
        size: u64,
        route: UploadRoute,
        usage: BufferUsageFlags,
        tickets: QueueTicketSet,
    ) -> BufferHandle {
        let handle = buf_handle(raw_id);
        let buf = MockBuffer {
            vk_buffer: vk::Buffer::from_raw(raw_id),
            size,
            route,
            usage,
            resource_heap_refs: 0,
            tickets,
            direct_writes: Vec::new(),
        };
        self.buffers.extend([(handle, buf)]);
        handle
    }

    pub(super) fn add_staged(
        &mut self,
        raw_id: u64,
        size: u64,
        tickets: QueueTicketSet,
    ) -> BufferHandle {
        self.add_buffer(
            raw_id,
            size,
            UploadRoute::StagedCopy,
            BufferUsageFlags::TRANSFER_DST,
            tickets,
        )
    }

    pub(super) fn complete(&mut self, t: SubmissionTicket) {
        self.completed.extend([t]);
    }

    pub(super) fn complete_all(&mut self) {
        self.completed
            .extend(self.submissions.iter().map(|s| s.ticket));
    }
}

impl UploadBatchOps for MockUploadEnv {
    fn upload_target(
        &self,
        handle: BufferHandle,
        dst_offset: u64,
        len: u64,
    ) -> Result<UploadTarget, VulkanError> {
        let rec = self
            .buffers
            .get(&handle)
            .ok_or(GfxError::InvalidBufferHandle { handle })?;
        let oob = || GfxError::UploadOutOfBounds {
            offset: dst_offset,
            len,
            buffer_size: rec.size,
        };
        if dst_offset.checked_add(len).ok_or_else(oob)? > rec.size {
            return Err(VulkanError::from(oob()));
        }
        let mut tickets = rec.tickets;
        if rec.resource_heap_refs > 0 {
            tickets.merge(self.heap_tickets);
        }
        Ok(UploadTarget {
            buffer: rec.vk_buffer,
            route: rec.route,
            usage: rec.usage,
            tickets,
        })
    }

    fn pending_tickets(&self, tickets: QueueTicketSet) -> Result<QueueTicketSet, VulkanError> {
        tickets.pending_tickets_with(|t| Ok(self.completed.contains(&t)))
    }

    fn clear_completed_tickets(&mut self, handle: BufferHandle) -> Result<(), VulkanError> {
        if let Some(rec) = self.buffers.get_mut(&handle) {
            rec.tickets
                .clear_completed_with(|t| Ok(self.completed.contains(&t)))?;
        }
        Ok(())
    }

    fn write_direct(
        &mut self,
        handle: BufferHandle,
        dst_offset: u64,
        data: &[u8],
        _atom_size: u64,
    ) -> Result<(), VulkanError> {
        let rec = self
            .buffers
            .get_mut(&handle)
            .ok_or(GfxError::InvalidBufferHandle { handle })?;
        rec.direct_writes.push((dst_offset, data.to_vec()));
        Ok(())
    }

    fn record_buffer_ticket(&mut self, handle: BufferHandle, t: SubmissionTicket) {
        if let Some(rec) = self.buffers.get_mut(&handle) {
            rec.tickets.record(t);
        }
    }

    fn staging_reclaim_completed(&mut self) -> Result<(), VulkanError> {
        if let Some(cursor) = self.cursor.as_mut() {
            cursor.reclaim_completed(|t| Ok::<bool, VulkanError>(self.completed.contains(&t)))?;
        }
        Ok(())
    }

    fn staging_min_slot_bytes(&self, len: u64) -> Result<u64, VulkanError> {
        align_up(len, self.atom_size.max(self.copy_align)).ok_or_else(|| oom_err(len))
    }

    fn staging_capacity(&self) -> u64 {
        self.cursor.as_ref().map_or(0, RingCursor::capacity)
    }

    fn staging_auto_grow_cap(&self) -> u64 {
        self.auto_grow_cap
    }

    fn staging_ensure_ring(
        &mut self,
        min_needed: u64,
        desired_bytes: u64,
        _growth_capped: &mut bool,
    ) -> Result<(), VulkanError> {
        let cur = self.staging_capacity();
        if self.cursor.is_none() || min_needed > cur {
            if self.max_ring_cap.is_some_and(|max| min_needed > max) {
                return Err(oom_err(min_needed));
            }
            let cap = desired_bytes
                .min(self.auto_grow_cap.max(min_needed))
                .max(min_needed);
            let cap = self.max_ring_cap.map_or(cap, |max| cap.min(max));
            let aligned = align_up(cap, self.atom_size).unwrap_or(cap);
            self.cursor = Some(RingCursor::new(aligned));
            self.ring_bytes = vec![0u8; usize::try_from(aligned).unwrap_or(0)];
        }
        Ok(())
    }

    fn staging_begin_batch(&self) -> Result<RingBatchBuilder, VulkanError> {
        self.cursor
            .as_ref()
            .map(RingCursor::begin_batch)
            .ok_or_else(|| oom_err(0))
    }

    fn staging_reserve_and_write(
        &mut self,
        batch: &mut RingBatchBuilder,
        data: &[u8],
        len: u64,
    ) -> Result<SlotAttempt, VulkanError> {
        let cursor = self.cursor.as_ref().ok_or_else(|| oom_err(len))?;
        let attempt = cursor.reserve_in_batch(batch, len, self.copy_align, self.atom_size)?;
        if let SlotAttempt::Reserved { phys_offset } = attempt {
            let start = usize::try_from(phys_offset).unwrap_or(0);
            self.ring_bytes[start..start + data.len()].copy_from_slice(data);
        }
        Ok(attempt)
    }

    fn staging_submit_batch(
        &mut self,
        batch: RingBatchBuilder,
        copies: &[BufferCopySpec],
        wait_tickets: QueueTicketSet,
    ) -> Result<SubmissionTicket, VulkanError> {
        let t = ticket(QueueRole::Transfer, self.next_transfer_point);
        self.next_transfer_point += 1;
        let recorded = copies
            .iter()
            .map(|&spec| {
                let start = usize::try_from(spec.src_offset).unwrap_or(0);
                let size = usize::try_from(spec.size).unwrap_or(0);
                (spec, self.ring_bytes[start..start + size].to_vec())
            })
            .collect();
        self.submissions.push(RecordedSubmission {
            ticket: t,
            waits: wait_tickets,
            copies: recorded,
        });
        if let Some(cursor) = self.cursor.as_mut() {
            cursor.commit_built_batch(t, batch)?;
        }
        Ok(t)
    }
}

fn oom_err(requested_bytes: u64) -> VulkanError {
    VulkanError::from(GfxError::OutOfDeviceMemory {
        requested_bytes,
        available_bytes: None,
    })
}

pub(super) fn owned_upload(dst: BufferHandle, dst_offset: u64, data: &[u8]) -> OwnedBufferUpload {
    OwnedBufferUpload {
        dst,
        dst_offset,
        data: data.to_vec(),
        len_u64: u64::try_from(data.len()).unwrap_or(0),
    }
}

pub(super) fn upload_res(
    ticket: Option<SubmissionTicket>,
    bytes_copied: u64,
    route: UploadRoute,
) -> StagingUploadResult {
    StagingUploadResult {
        ticket,
        bytes_copied,
        route,
    }
}

pub(super) fn run_done(
    env: &mut MockUploadEnv,
    uploads: Vec<OwnedBufferUpload>,
) -> Vec<Result<StagingUploadResult, GfxError>> {
    match execute_upload_batch_step_with(env, UploadBatchState::new(uploads), 64) {
        Ok(UploadBatchStepOutcome::Done(results)) => results,
        other => panic!("expected Done, got {}", outcome_tag(&other)),
    }
}

pub(super) fn outcome_tag<T>(outcome: &Result<UploadBatchStepOutcome, T>) -> &'static str {
    match outcome {
        Ok(UploadBatchStepOutcome::Done(_)) => "Done",
        Ok(UploadBatchStepOutcome::Wait { .. }) => "Wait",
        Err(_) => "Err",
    }
}
