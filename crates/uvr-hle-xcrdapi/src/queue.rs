// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use uvr_bridge_abi::{ComInterfaceId, registered_com_vtbl};
use uvr_guest_mem::{GuestMemError, arg_u32_at, read_com_proxy_handle, read_slice, write_aligned};
use uvr_runtime_core::{ComCallOutcome, DecompressionCodec, TelemetrySink};

use crate::abi::{
    DSTORAGE_COMMAND_TYPE_EVENT, DSTORAGE_COMMAND_TYPE_REQUEST, DSTORAGE_COMMAND_TYPE_SIGNAL,
    DSTORAGE_COMMAND_TYPE_STATUS, DStorageQueueDesc, DStorageQueueInfo, IID_IDSTORAGE_QUEUE,
    IID_IDSTORAGE_QUEUE_X2, IID_IDSTORAGE_QUEUE1, IID_IDSTORAGE_QUEUE2, IID_IUNKNOWN,
    compression_support_flags,
};
use crate::com::{ObjectTables, XcrdModule, com_hresult, com_not_impl};
use crate::com_iid::handle_query_interface;
use crate::error::{
    HRESULT_E_ABORT, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_E_OUTOFMEMORY, HRESULT_S_OK,
    XcrdError,
};
use crate::factory::log_xcrd_error;
use crate::queue_request::{QueueAbiKind, stage_request};
use crate::status::{
    QueueBarrierTracker, QueueErrorTracker, QueueInFlightGate, StagedBarrier, StatusArrayState,
};
use crate::uring_actor::{ActorJob, JobCompletionMeta, JobDestination, JobSource};

pub struct StagedRequest {
    pub seq: u64,
    pub source: JobSource,
    pub uncompressed_len: usize,
    pub codec: DecompressionCodec,
    pub destination: JobDestination,
    pub cancellation_tag: u64,
    pub cancelled: Arc<AtomicBool>,
}

pub struct ActiveCancellation {
    pub cancellation_tag: u64,
    pub cancelled: Arc<AtomicBool>,
}

pub struct QueueState {
    pub desc: DStorageQueueDesc,
    pub abi: QueueAbiKind,
    pub auto_submit: bool,
    pub closed: bool,
    pub enqueued_seq: u64,
    pub last_status_seq: u64,
    pub staged: Vec<StagedRequest>,
    pub staged_barriers: Vec<StagedBarrier>,
    pub active_cancellations: Vec<ActiveCancellation>,
    pub barriers: Arc<QueueBarrierTracker>,
    pub errors: Arc<QueueErrorTracker>,
    pub in_flight_gate: Arc<QueueInFlightGate>,
}

impl QueueState {
    #[must_use]
    pub fn new(desc: DStorageQueueDesc, abi: QueueAbiKind, auto_submit: bool) -> Self {
        Self {
            desc,
            abi,
            auto_submit,
            closed: false,
            enqueued_seq: 0,
            last_status_seq: 0,
            staged: Vec::new(),
            staged_barriers: Vec::new(),
            active_cancellations: Vec::new(),
            barriers: Arc::new(QueueBarrierTracker::new()),
            errors: Arc::new(QueueErrorTracker::new()),
            in_flight_gate: Arc::new(QueueInFlightGate::new()),
        }
    }

    pub fn cancel_with_tag(&mut self, mask: u64, value: u64) {
        let mut idx = 0usize;
        while idx < self.staged.len() {
            if (self.staged[idx].cancellation_tag & mask) == value {
                let removed = self.staged.remove(idx);
                removed.cancelled.store(true, Ordering::Release);
                self.barriers.complete_seq(removed.seq, HRESULT_E_ABORT);
            } else {
                idx += 1;
            }
        }
        self.active_cancellations
            .retain(|entry| Arc::strong_count(&entry.cancelled) > 1);
        for entry in &self.active_cancellations {
            if (entry.cancellation_tag & mask) == value {
                entry.cancelled.store(true, Ordering::Release);
            }
        }
    }

    pub fn drain_for_submit<F>(
        &mut self,
        mut alloc_request_id: F,
        telemetry: &Arc<OnceLock<Arc<dyn TelemetrySink>>>,
    ) -> (Vec<ActorJob>, Arc<QueueBarrierTracker>, Vec<StagedBarrier>)
    where
        F: FnMut() -> u64,
    {
        let staged = std::mem::take(&mut self.staged);
        let staged_barriers = std::mem::take(&mut self.staged_barriers);
        self.active_cancellations
            .retain(|entry| Arc::strong_count(&entry.cancelled) > 1);

        let mut jobs = Vec::new();
        let reserved = jobs
            .try_reserve_exact(staged.len())
            .and_then(|()| self.active_cancellations.try_reserve(staged.len()));
        if reserved.is_err() {
            for req in staged {
                self.errors
                    .record_failure(HRESULT_E_OUTOFMEMORY, DSTORAGE_COMMAND_TYPE_REQUEST);
                self.barriers.complete_seq(req.seq, HRESULT_E_OUTOFMEMORY);
            }
            return (Vec::new(), Arc::clone(&self.barriers), staged_barriers);
        }

        for req in staged {
            self.active_cancellations.push(ActiveCancellation {
                cancellation_tag: req.cancellation_tag,
                cancelled: Arc::clone(&req.cancelled),
            });
            jobs.push(ActorJob {
                source: req.source,
                meta: JobCompletionMeta {
                    request_id: alloc_request_id(),
                    seq: req.seq,
                    uncompressed_len: req.uncompressed_len,
                    codec: req.codec,
                    destination: req.destination,
                    cancelled: req.cancelled,
                    queue_barriers: Some(Arc::clone(&self.barriers)),
                    queue_errors: Some(Arc::clone(&self.errors)),
                    queue_in_flight: Some(Arc::clone(&self.in_flight_gate)),
                    notify_hub: false,
                    inflight_recorded: false,
                    telemetry: Arc::clone(telemetry),
                },
            });
        }
        self.in_flight_gate.add_in_flight(jobs.len());
        (jobs, Arc::clone(&self.barriers), staged_barriers)
    }

    pub fn cancel_all(&mut self) {
        let staged = std::mem::take(&mut self.staged);
        for req in staged {
            req.cancelled.store(true, Ordering::Release);
            self.barriers.complete_seq(req.seq, HRESULT_E_ABORT);
        }
        let staged_barriers = std::mem::take(&mut self.staged_barriers);
        for barrier in staged_barriers {
            barrier
                .status_array
                .mark_complete(barrier.slot_index, HRESULT_E_ABORT);
        }
        for entry in &self.active_cancellations {
            entry.cancelled.store(true, Ordering::Release);
        }
        self.active_cancellations
            .retain(|entry| Arc::strong_count(&entry.cancelled) > 1);
    }

    #[must_use]
    pub fn query_info(&self) -> DStorageQueueInfo {
        let staged_u16 = u16::try_from(self.staged.len()).unwrap_or(u16::MAX);
        let empty = self.desc.capacity.saturating_sub(staged_u16);
        DStorageQueueInfo {
            desc: self.desc,
            empty_slot_count: empty,
            request_count_until_auto_submit: empty,
            reserved: 0,
        }
    }
}

pub fn resolve_com_proxy_handle(proxy_ptr: u64, expected: ComInterfaceId) -> Option<u64> {
    let expected_vtbl = registered_com_vtbl(expected)?;
    if expected_vtbl == 0 {
        return None;
    }
    // SAFETY: Caller passed a PE COM interface pointer; `read_com_proxy_handle` validates non-null, alignment, exact vtable match, positive atomic `refs`, interface ID, and non-zero handle.
    unsafe { read_com_proxy_handle(proxy_ptr, expected) }.ok()
}

fn try_stage_status(
    queue: &mut QueueState,
    status_proxy_ptr: u64,
    index: usize,
    status_arrays: &HashMap<u64, Arc<StatusArrayState>>,
) -> Result<(), u64> {
    let status_handle =
        resolve_com_proxy_handle(status_proxy_ptr, ComInterfaceId::DStorageStatusArray)
            .ok_or(HRESULT_E_INVALIDARG)?;
    let status_array = status_arrays
        .get(&status_handle)
        .ok_or(HRESULT_E_INVALIDARG)?;
    queue
        .staged_barriers
        .try_reserve(1)
        .map_err(|_| HRESULT_E_OUTOFMEMORY)?;
    status_array
        .reset_slot(index)
        .map_err(|_| HRESULT_E_INVALIDARG)?;
    let start_seq = queue.last_status_seq;
    let end_seq = queue.enqueued_seq;
    queue.last_status_seq = end_seq;
    queue.staged_barriers.push(StagedBarrier {
        start_seq,
        end_seq,
        status_array: Arc::clone(status_array),
        slot_index: index,
    });
    Ok(())
}

pub fn stage_status(
    queue: &mut QueueState,
    status_proxy_ptr: u64,
    index: usize,
    status_arrays: &HashMap<u64, Arc<StatusArrayState>>,
) {
    if queue.closed {
        return;
    }
    if let Err(hr) = try_stage_status(queue, status_proxy_ptr, index, status_arrays) {
        queue
            .errors
            .record_failure(hr, DSTORAGE_COMMAND_TYPE_STATUS);
    }
}

pub fn write_error_record(queue: &QueueState, record_ptr: u64) {
    let record = queue.errors.take_record();
    // SAFETY: Caller passes a writable `DSTORAGE_ERROR_RECORD *` pointer; `write_aligned` verifies non-null and alignment.
    if unsafe { write_aligned(record_ptr, record) }.is_err() {
        queue
            .errors
            .record_failure(HRESULT_E_INVALIDARG, DSTORAGE_COMMAND_TYPE_REQUEST);
    }
}

pub fn write_queue_info(queue: &QueueState, info_ptr: u64) {
    let info = queue.query_info();
    // SAFETY: Caller passes a writable `DSTORAGE_QUEUE_INFO *` pointer; `write_aligned` verifies non-null and alignment.
    if unsafe { write_aligned(info_ptr, info) }.is_err() {
        queue
            .errors
            .record_failure(HRESULT_E_INVALIDARG, DSTORAGE_COMMAND_TYPE_REQUEST);
    }
}

#[must_use]
pub fn queue_compression_support(raw_format: u64) -> u64 {
    let [fmt_byte, ..] = raw_format.to_le_bytes();
    u64::from(compression_support_flags(fmt_byte))
}

pub fn read_memory_source(addr: u64, len: usize) -> Result<Box<[u8]>, XcrdError> {
    // SAFETY: Caller passes a readable source buffer of `len` bytes for `IoStreamer::submit`.
    let bytes = unsafe { read_slice(addr, len) }.map_err(|err| match err {
        GuestMemError::AllocationFailed => XcrdError::OutOfMemory,
        _ => XcrdError::InvalidArgument,
    })?;
    Ok(bytes.into_boxed_slice())
}

impl XcrdModule {
    fn record_unimplemented_command(&self, handle: u64, command_type: u32) {
        if let Ok(tables) = self.inner.lock_tables()
            && let Some(queue) = tables.queues.get(&handle)
        {
            queue.errors.record_failure(HRESULT_E_NOTIMPL, command_type);
        }
    }

    pub(crate) fn invoke_queue(&self, handle: u64, slot: u16, args: &[u64]) -> ComCallOutcome {
        match slot {
            0 => handle_query_interface(
                ComInterfaceId::DStorageQueue,
                handle,
                args,
                &[
                    IID_IUNKNOWN,
                    IID_IDSTORAGE_QUEUE,
                    IID_IDSTORAGE_QUEUE1,
                    IID_IDSTORAGE_QUEUE2,
                    IID_IDSTORAGE_QUEUE_X2,
                ],
                &self.inner.telemetry,
            ),
            3 => {
                let should_submit = if let Some(&req_ptr) = args.first()
                    && let Ok(mut tables) = self.inner.lock_tables()
                {
                    let ObjectTables { queues, files, .. } = &mut *tables;
                    queues.get_mut(&handle).is_some_and(|queue| {
                        stage_request(queue, req_ptr, files, &self.inner.page_store)
                    })
                } else {
                    false
                };
                if should_submit {
                    return self.queue_submit(handle);
                }
                com_hresult(HRESULT_S_OK)
            }
            4 => {
                let should_submit = if let (Some(&status_ptr), Some(idx_u32)) =
                    (args.first(), arg_u32_at(args, 1))
                    && let Ok(index) = usize::try_from(idx_u32)
                    && let Ok(mut tables) = self.inner.lock_tables()
                {
                    let ObjectTables {
                        queues,
                        status_arrays,
                        ..
                    } = &mut *tables;
                    if let Some(queue) = queues.get_mut(&handle) {
                        stage_status(queue, status_ptr, index, status_arrays);
                        queue.auto_submit
                    } else {
                        false
                    }
                } else {
                    false
                };
                if should_submit {
                    return self.queue_submit(handle);
                }
                com_hresult(HRESULT_S_OK)
            }
            5 => {
                self.record_unimplemented_command(handle, DSTORAGE_COMMAND_TYPE_SIGNAL);
                com_not_impl()
            }
            6 => self.queue_submit(handle),
            7 => {
                if let (Some(&mask), Some(&value)) = (args.first(), args.get(1))
                    && let Ok(mut tables) = self.inner.lock_tables()
                    && let Some(queue) = tables.queues.get_mut(&handle)
                {
                    queue.cancel_with_tag(mask, value);
                }
                com_hresult(HRESULT_S_OK)
            }
            8 => self.queue_close(handle),
            10 => {
                if let Some(&record_ptr) = args.first()
                    && let Ok(tables) = self.inner.lock_tables()
                    && let Some(queue) = tables.queues.get(&handle)
                {
                    write_error_record(queue, record_ptr);
                }
                com_hresult(HRESULT_S_OK)
            }
            11 => {
                if let Some(&info_ptr) = args.first()
                    && let Ok(tables) = self.inner.lock_tables()
                    && let Some(queue) = tables.queues.get(&handle)
                {
                    write_queue_info(queue, info_ptr);
                }
                com_hresult(HRESULT_S_OK)
            }
            12 => {
                self.record_unimplemented_command(handle, DSTORAGE_COMMAND_TYPE_EVENT);
                com_not_impl()
            }
            13 => {
                let raw_format = args.first().copied().unwrap_or(0);
                com_hresult(queue_compression_support(raw_format))
            }
            _ => com_not_impl(),
        }
    }

    fn queue_submit(&self, handle: u64) -> ComCallOutcome {
        let drained = {
            let Ok(mut tables) = self.inner.lock_tables() else {
                return com_hresult(HRESULT_S_OK);
            };
            tables.queues.get_mut(&handle).map(|queue| {
                queue.drain_for_submit(|| self.inner.alloc_request_id(), &self.inner.telemetry)
            })
        };
        if let Some((jobs, barriers, staged_barriers)) = drained {
            barriers.activate_barriers(staged_barriers);
            if let Err(err) = self.inner.submit_jobs(jobs) {
                log_xcrd_error(&err);
            }
        }
        com_hresult(HRESULT_S_OK)
    }

    fn queue_close(&self, handle: u64) -> ComCallOutcome {
        let gate = {
            let Ok(mut tables) = self.inner.lock_tables() else {
                return com_hresult(HRESULT_S_OK);
            };
            tables.queues.get_mut(&handle).map(|queue| {
                queue.closed = true;
                queue.cancel_all();
                Arc::clone(&queue.in_flight_gate)
            })
        };
        if let Some(gate) = gate {
            gate.wait_drained();
        }
        com_hresult(HRESULT_S_OK)
    }
}
