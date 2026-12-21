// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::HashMap;

use uvr_gfx_core::{
    BufferHandle, BufferUsageFlags, GfxError, StagingUploadResult, SubmissionTicket, UploadRoute,
};

use crate::buffer::UploadTarget;
use crate::error::VulkanError;
use crate::queue_tickets::QueueTicketSet;
use crate::staging::BufferCopySpec;
use crate::staging_cursor::{RingBatchBuilder, SlotAttempt};

#[cfg(test)]
#[path = "staging_batch_tests.rs"]
mod tests;

pub struct OwnedBufferUpload {
    pub dst: BufferHandle,
    pub dst_offset: u64,
    pub data: Box<[u8]>,
    pub len_u64: u64,
}

pub struct UploadBatchState {
    uploads: Vec<OwnedBufferUpload>,
    next_idx: usize,
    results: Vec<Result<StagingUploadResult, GfxError>>,
}

impl UploadBatchState {
    #[must_use]
    pub fn new(uploads: Vec<OwnedBufferUpload>) -> Self {
        let cap = uploads.len();
        Self {
            uploads,
            next_idx: 0,
            results: Vec::with_capacity(cap),
        }
    }

    #[must_use]
    pub(crate) const fn next_index(&self) -> usize {
        self.next_idx
    }

    #[must_use]
    pub(crate) fn next_upload(&self) -> Option<&OwnedBufferUpload> {
        self.uploads.get(self.next_idx)
    }

    #[must_use]
    pub(crate) fn completed_results(&self) -> &[Result<StagingUploadResult, GfxError>] {
        &self.results
    }

    pub(crate) fn record_next_result(&mut self, result: Result<StagingUploadResult, GfxError>) {
        if let Some(item) = self.uploads.get_mut(self.next_idx) {
            item.data = Box::new([]);
            self.results.push(result);
            self.next_idx += 1;
        }
    }

    pub(crate) fn fail_remaining(&mut self, err: &GfxError) {
        while self.next_idx < self.uploads.len() {
            self.record_next_result(Err(err.clone()));
        }
    }

    #[must_use]
    pub(crate) fn into_results(self) -> Vec<Result<StagingUploadResult, GfxError>> {
        self.results
    }
}

pub enum UploadBatchStepOutcome {
    Done(Vec<Result<StagingUploadResult, GfxError>>),
    Wait {
        ticket: SubmissionTicket,
        state: UploadBatchState,
    },
}

pub(crate) trait UploadBatchOps {
    fn upload_target(
        &self,
        handle: BufferHandle,
        dst_offset: u64,
        len: u64,
    ) -> Result<UploadTarget, VulkanError>;

    fn first_pending_ticket(
        &self,
        tickets: QueueTicketSet,
    ) -> Result<Option<SubmissionTicket>, VulkanError>;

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

    fn staging_reclaim_completed(&mut self) -> Result<(), VulkanError>;

    fn staging_min_slot_bytes(&self, len: u64) -> Result<u64, VulkanError>;

    fn staging_capacity(&self) -> u64;

    fn staging_auto_grow_cap(&self) -> u64;

    fn staging_ensure_ring(
        &mut self,
        min_needed: u64,
        desired_bytes: u64,
        growth_capped: &mut bool,
    ) -> Result<(), VulkanError>;

    fn staging_begin_batch(&self) -> Result<RingBatchBuilder, VulkanError>;

    fn staging_reserve_and_write(
        &mut self,
        batch: &mut RingBatchBuilder,
        data: &[u8],
        len: u64,
    ) -> Result<SlotAttempt, VulkanError>;

    fn staging_submit_batch(
        &mut self,
        batch: RingBatchBuilder,
        copies: &[BufferCopySpec],
        wait_tickets: QueueTicketSet,
    ) -> Result<SubmissionTicket, VulkanError>;
}

enum PendingBatchItem {
    Staged { dst: BufferHandle, len: u64 },
    ZeroLen(StagingUploadResult),
}

fn ranges_overlap(existing: &[(u64, u64)], start: u64, end: u64) -> bool {
    existing.iter().any(|&(s, e)| start < e && s < end)
}

fn validate_upload_target<O: UploadBatchOps>(
    ops: &O,
    upload: &OwnedBufferUpload,
) -> Result<UploadTarget, VulkanError> {
    let target = ops.upload_target(upload.dst, upload.dst_offset, upload.len_u64)?;
    if target.route == UploadRoute::StagedCopy
        && !target.usage.contains(BufferUsageFlags::TRANSFER_DST)
    {
        return Err(VulkanError::from(GfxError::InvalidBufferUsage));
    }
    Ok(target)
}

fn peek_staged_run_bytes<O: UploadBatchOps>(
    ops: &O,
    uploads: &[OwnedBufferUpload],
    first_min: u64,
) -> u64 {
    let cap = ops.staging_auto_grow_cap().max(first_min);
    let mut total = 0u64;
    let mut dst_ranges: HashMap<BufferHandle, Vec<(u64, u64)>> = HashMap::new();
    for upload in uploads {
        let Ok(target) = validate_upload_target(ops, upload) else {
            break;
        };
        if upload.len_u64 == 0 {
            continue;
        }
        if target.route != UploadRoute::StagedCopy {
            break;
        }
        let Some(end) = upload.dst_offset.checked_add(upload.len_u64) else {
            break;
        };
        if dst_ranges
            .get(&upload.dst)
            .is_some_and(|ranges| ranges_overlap(ranges, upload.dst_offset, end))
        {
            break;
        }
        let Ok(slot_bytes) = ops.staging_min_slot_bytes(upload.len_u64) else {
            break;
        };
        total = total.saturating_add(slot_bytes);
        dst_ranges
            .entry(upload.dst)
            .or_default()
            .push((upload.dst_offset, end));
        if total >= cap {
            return cap;
        }
    }
    total.max(first_min)
}

enum StagedRunOutcome {
    Advanced,
    Wait(SubmissionTicket),
}

struct AccumulatedStagedBatch {
    ring_batch: RingBatchBuilder,
    copies: Vec<BufferCopySpec>,
    entries: Vec<PendingBatchItem>,
    merged_waits: QueueTicketSet,
    cursor: usize,
    wait_ticket: Option<SubmissionTicket>,
}

fn commit_accumulated_batch<O: UploadBatchOps>(
    ops: &mut O,
    state: &mut UploadBatchState,
    acc: AccumulatedStagedBatch,
) -> Result<(), VulkanError> {
    let ticket = ops.staging_submit_batch(acc.ring_batch, &acc.copies, acc.merged_waits)?;
    for entry in acc.entries {
        match entry {
            PendingBatchItem::Staged { dst, len } => {
                ops.record_buffer_ticket(dst, ticket);
                state.record_next_result(Ok(StagingUploadResult {
                    ticket: Some(ticket),
                    bytes_copied: len,
                    route: UploadRoute::StagedCopy,
                }));
            }
            PendingBatchItem::ZeroLen(res) => state.record_next_result(Ok(res)),
        }
    }
    Ok(())
}

enum AccumulateOutcome {
    Batch(AccumulatedStagedBatch),
    FailedFirst(GfxError),
}

fn accumulate_staged_batch<O: UploadBatchOps>(
    ops: &mut O,
    uploads: &[OwnedBufferUpload],
    start_idx: usize,
    ring_capacity: u64,
    ring_batch: RingBatchBuilder,
) -> Result<AccumulateOutcome, VulkanError> {
    let mut acc = AccumulatedStagedBatch {
        ring_batch,
        copies: Vec::new(),
        entries: Vec::new(),
        merged_waits: QueueTicketSet::default(),
        cursor: start_idx,
        wait_ticket: None,
    };
    let mut dst_ranges: HashMap<BufferHandle, Vec<(u64, u64)>> = HashMap::new();

    while acc.cursor < uploads.len() {
        let upload = &uploads[acc.cursor];
        let target = match validate_upload_target(ops, upload) {
            Ok(target) => target,
            Err(_) if !acc.copies.is_empty() => break,
            Err(err) => return Ok(AccumulateOutcome::FailedFirst(GfxError::from(err))),
        };
        if upload.len_u64 == 0 {
            acc.entries
                .push(PendingBatchItem::ZeroLen(StagingUploadResult {
                    ticket: None,
                    bytes_copied: 0,
                    route: target.route,
                }));
            acc.cursor += 1;
            continue;
        }
        if target.route != UploadRoute::StagedCopy {
            break;
        }
        let Some(end) = upload.dst_offset.checked_add(upload.len_u64) else {
            if !acc.copies.is_empty() {
                break;
            }
            return Ok(AccumulateOutcome::FailedFirst(
                GfxError::UploadOutOfBounds {
                    offset: upload.dst_offset,
                    len: upload.len_u64,
                    buffer_size: 0,
                },
            ));
        };
        if dst_ranges
            .get(&upload.dst)
            .is_some_and(|ranges| ranges_overlap(ranges, upload.dst_offset, end))
            || !ops
                .staging_min_slot_bytes(upload.len_u64)
                .is_ok_and(|slot| slot <= ring_capacity)
        {
            break;
        }
        match ops.staging_reserve_and_write(&mut acc.ring_batch, &upload.data, upload.len_u64) {
            Ok(SlotAttempt::Reserved { phys_offset }) => {
                acc.merged_waits.merge(ops.pending_tickets(target.tickets)?);
                acc.copies.push(BufferCopySpec {
                    src_offset: phys_offset,
                    dst_buffer: target.buffer,
                    dst_offset: upload.dst_offset,
                    size: upload.len_u64,
                });
                acc.entries.push(PendingBatchItem::Staged {
                    dst: upload.dst,
                    len: upload.len_u64,
                });
                dst_ranges
                    .entry(upload.dst)
                    .or_default()
                    .push((upload.dst_offset, end));
                acc.cursor += 1;
            }
            Ok(SlotAttempt::WaitRequired(oldest)) => {
                acc.wait_ticket = Some(oldest);
                break;
            }
            Ok(SlotAttempt::BatchFull) => break,
            Err(err) if acc.copies.is_empty() => {
                return Ok(AccumulateOutcome::FailedFirst(GfxError::from(err)));
            }
            Err(err) => return Err(err),
        }
    }
    Ok(AccumulateOutcome::Batch(acc))
}

fn execute_staged_run<O: UploadBatchOps>(
    ops: &mut O,
    state: &mut UploadBatchState,
    growth_capped: &mut bool,
) -> Result<StagedRunOutcome, VulkanError> {
    ops.staging_reclaim_completed()?;
    let start_idx = state.next_index();
    let first_len = state.uploads[start_idx].len_u64;
    let first_min = match ops.staging_min_slot_bytes(first_len) {
        Ok(bytes) => bytes,
        Err(err) => {
            state.record_next_result(Err(GfxError::from(err)));
            return Ok(StagedRunOutcome::Advanced);
        }
    };
    let desired_bytes = peek_staged_run_bytes(ops, &state.uploads[start_idx..], first_min);
    if let Err(err) = ops.staging_ensure_ring(first_min, desired_bytes, growth_capped) {
        state.record_next_result(Err(GfxError::from(err)));
        return Ok(StagedRunOutcome::Advanced);
    }

    let ring_capacity = ops.staging_capacity();
    let ring_batch = ops.staging_begin_batch()?;
    let acc =
        match accumulate_staged_batch(ops, &state.uploads, start_idx, ring_capacity, ring_batch)? {
            AccumulateOutcome::Batch(acc) => acc,
            AccumulateOutcome::FailedFirst(err) => {
                state.record_next_result(Err(err));
                return Ok(StagedRunOutcome::Advanced);
            }
        };

    if !acc.copies.is_empty() {
        commit_accumulated_batch(ops, state, acc)?;
        return Ok(StagedRunOutcome::Advanced);
    }
    if let Some(oldest) = acc.wait_ticket {
        return Ok(StagedRunOutcome::Wait(oldest));
    }
    state.record_next_result(Err(GfxError::OutOfDeviceMemory {
        requested_bytes: first_len,
        available_bytes: Some(ring_capacity),
    }));
    Ok(StagedRunOutcome::Advanced)
}

fn finish_or_err(
    mut state: UploadBatchState,
    err: VulkanError,
) -> Result<UploadBatchStepOutcome, VulkanError> {
    if state.completed_results().is_empty() {
        return Err(err);
    }
    let gfx_err = GfxError::from(err);
    state.fail_remaining(&gfx_err);
    Ok(UploadBatchStepOutcome::Done(state.into_results()))
}

pub(crate) fn execute_upload_batch_step_with<O: UploadBatchOps>(
    ops: &mut O,
    mut state: UploadBatchState,
    atom_size: u64,
) -> Result<UploadBatchStepOutcome, VulkanError> {
    let mut growth_capped = false;
    while let Some(upload) = state.next_upload() {
        let target = match validate_upload_target(ops, upload) {
            Ok(target) => target,
            Err(err) => {
                state.record_next_result(Err(GfxError::from(err)));
                continue;
            }
        };
        let dst = upload.dst;
        let dst_offset = upload.dst_offset;
        let len_u64 = upload.len_u64;
        if len_u64 == 0 {
            state.record_next_result(Ok(StagingUploadResult {
                ticket: None,
                bytes_copied: 0,
                route: target.route,
            }));
            continue;
        }
        match target.route {
            UploadRoute::DirectWrite => {
                match ops.first_pending_ticket(target.tickets) {
                    Ok(Some(ticket)) => {
                        return Ok(UploadBatchStepOutcome::Wait { ticket, state });
                    }
                    Ok(None) => {}
                    Err(err) => return finish_or_err(state, err),
                }
                if let Err(err) = ops.clear_completed_tickets(dst) {
                    return finish_or_err(state, err);
                }
                let write_res = ops.write_direct(
                    dst,
                    dst_offset,
                    &state.uploads[state.next_index()].data,
                    atom_size,
                );
                match write_res {
                    Ok(()) => state.record_next_result(Ok(StagingUploadResult {
                        ticket: None,
                        bytes_copied: len_u64,
                        route: UploadRoute::DirectWrite,
                    })),
                    Err(err) => state.record_next_result(Err(GfxError::from(err))),
                }
            }
            UploadRoute::StagedCopy => {
                match execute_staged_run(ops, &mut state, &mut growth_capped) {
                    Ok(StagedRunOutcome::Advanced) => {}
                    Ok(StagedRunOutcome::Wait(ticket)) => {
                        return Ok(UploadBatchStepOutcome::Wait { ticket, state });
                    }
                    Err(err) => return finish_or_err(state, err),
                }
            }
        }
    }
    Ok(UploadBatchStepOutcome::Done(state.into_results()))
}
