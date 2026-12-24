// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use uvr_actor::{ReplySender, WeakActorHandle};
use uvr_bridge_abi::{ComInterfaceId, registered_com_vtbl};
use uvr_guest_mem::{
    GuestMemError, arg_u32_at, read_com_proxy_handle, read_slice, validate_ptr_alignment,
    write_aligned,
};
use uvr_profile_core::ProfileObserver;
use uvr_runtime_core::{ComCallOutcome, DecompressionCodec, PhysicalPageStore, TelemetrySink};

use crate::abi::{
    DSTORAGE_COMMAND_TYPE_REQUEST, DStorageErrorRecord, DStorageQueueDesc, DStorageQueueInfo,
    IID_IDSTORAGE_QUEUE, IID_IDSTORAGE_QUEUE_X2, IID_IDSTORAGE_QUEUE1, IID_IDSTORAGE_QUEUE2,
    IID_IUNKNOWN, compression_support_flags,
};
use crate::com::{XcrdModule, com_hresult, com_not_impl};
use crate::com_iid::handle_query_interface;
use crate::coordinator::{CoordinatorCommand, QueueCommand};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, HRESULT_S_OK, XcrdError};
use crate::queue_priority::QueuePriority;
use crate::queue_request::{QueueAbiKind, RejectionLog};
use crate::staged_transfer::{StagedDestination, StagedSource};
use crate::status::{LateSlot, QueueBarrierTracker, QueueErrorTracker, StagedBarrier};
use crate::uring_actor::{ActorJob, JobCompletionMeta, QueueJobTarget};

pub struct StagedRequest {
    pub seq: u64,
    pub source: StagedSource,
    pub uncompressed_len: usize,
    pub codec: DecompressionCodec,
    pub destination: StagedDestination,
    pub cancellation_tag: u64,
    pub cancelled: Arc<AtomicBool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedFailure {
    pub seq: u64,
    pub hresult: u64,
}

pub struct ActiveCancellation {
    pub cancellation_tag: u64,
    pub cancelled: Arc<AtomicBool>,
}

pub struct QueueState {
    pub desc: DStorageQueueDesc,
    pub priority: QueuePriority,
    pub abi: QueueAbiKind,
    pub closed: bool,
    pub enqueued_seq: u64,
    pub last_status_seq: u64,
    pub staged: Vec<StagedRequest>,
    pub staged_failures: Vec<StagedFailure>,
    pub staged_barriers: Vec<StagedBarrier>,
    pub active_cancellations: Vec<ActiveCancellation>,
    pub barriers: QueueBarrierTracker,
    pub errors: QueueErrorTracker,
    pub in_flight: usize,
    pub logged_rejections: u32,
    pub drain_waiters: Vec<ReplySender<()>>,
}

impl QueueState {
    #[must_use]
    pub fn new(desc: DStorageQueueDesc, priority: QueuePriority, abi: QueueAbiKind) -> Self {
        Self {
            desc,
            priority,
            abi,
            closed: false,
            enqueued_seq: 0,
            last_status_seq: 0,
            staged: Vec::new(),
            staged_failures: Vec::new(),
            staged_barriers: Vec::new(),
            active_cancellations: Vec::new(),
            barriers: QueueBarrierTracker::new(),
            errors: QueueErrorTracker::new(),
            in_flight: 0,
            logged_rejections: 0,
            drain_waiters: Vec::new(),
        }
    }

    pub fn cancel_with_tag(&mut self, mask: u64, value: u64) -> Vec<u64> {
        let mut cancelled_seqs = Vec::new();
        self.staged.retain(|req| {
            if (req.cancellation_tag & mask) == value {
                req.cancelled.store(true, Ordering::Release);
                if cancelled_seqs.try_reserve(1).is_ok() {
                    cancelled_seqs.push(req.seq);
                }
                false
            } else {
                true
            }
        });
        self.active_cancellations
            .retain(|entry| Arc::strong_count(&entry.cancelled) > 1);
        for entry in &self.active_cancellations {
            if (entry.cancellation_tag & mask) == value {
                entry.cancelled.store(true, Ordering::Release);
            }
        }
        cancelled_seqs
    }

    #[must_use]
    pub fn staged_request_count(&self) -> usize {
        self.staged.len().saturating_add(self.staged_failures.len())
    }

    fn fail_request(&mut self, seq: u64, hresult: u64) {
        self.errors
            .record_failure(hresult, DSTORAGE_COMMAND_TYPE_REQUEST);
        self.barriers.complete_seq(seq, hresult);
    }

    pub fn drain_for_submit<F>(
        &mut self,
        queue_handle: u64,
        coordinator: Option<&WeakActorHandle<CoordinatorCommand>>,
        mut alloc_request_id: F,
        page_store: &LateSlot<dyn PhysicalPageStore>,
        telemetry: &LateSlot<dyn TelemetrySink>,
        profile_observer: &LateSlot<dyn ProfileObserver>,
    ) -> (Vec<ActorJob>, Vec<StagedBarrier>)
    where
        F: FnMut() -> u64,
    {
        let staged = std::mem::take(&mut self.staged);
        let staged_failures = std::mem::take(&mut self.staged_failures);
        let staged_barriers = std::mem::take(&mut self.staged_barriers);
        self.active_cancellations
            .retain(|entry| Arc::strong_count(&entry.cancelled) > 1);

        let mut jobs = Vec::new();
        let reserved = jobs
            .try_reserve_exact(staged.len())
            .and_then(|()| self.active_cancellations.try_reserve(staged.len()));
        if reserved.is_err() {
            for failure in staged_failures {
                self.barriers.complete_seq(failure.seq, failure.hresult);
            }
            for req in staged {
                self.fail_request(req.seq, HRESULT_E_OUTOFMEMORY);
            }
            return (Vec::new(), staged_barriers);
        }

        for req in staged {
            let resolved = req.destination.resolve().and_then(|destination| {
                req.source
                    .resolve(page_store)
                    .map(|source| (source, destination))
            });
            let (source, destination) = match resolved {
                Ok(transfer) => transfer,
                Err(err) => {
                    RejectionLog::new(&mut self.logged_rejections).log_xcrd(&err);
                    self.fail_request(req.seq, err.to_hresult());
                    continue;
                }
            };
            self.active_cancellations.push(ActiveCancellation {
                cancellation_tag: req.cancellation_tag,
                cancelled: Arc::clone(&req.cancelled),
            });
            let queue_target = coordinator.map(|coord| QueueJobTarget {
                queue_handle,
                coordinator: coord.clone(),
            });
            jobs.push(ActorJob {
                source,
                meta: JobCompletionMeta {
                    request_id: alloc_request_id(),
                    seq: req.seq,
                    uncompressed_len: req.uncompressed_len,
                    codec: req.codec,
                    destination,
                    cancelled: req.cancelled,
                    priority: self.priority,
                    queue_target,
                    notify_hub: false,
                    inflight_recorded: false,
                    telemetry: telemetry.clone(),
                    profile_observer: profile_observer.clone(),
                },
            });
        }
        for failure in staged_failures {
            self.barriers.complete_seq(failure.seq, failure.hresult);
        }
        self.in_flight = self.in_flight.saturating_add(jobs.len());
        (jobs, staged_barriers)
    }

    pub fn cancel_all(&mut self) -> Vec<u64> {
        let staged = std::mem::take(&mut self.staged);
        let staged_failures = std::mem::take(&mut self.staged_failures);
        let mut cancelled_seqs = Vec::with_capacity(staged.len());
        for req in staged {
            req.cancelled.store(true, Ordering::Release);
            cancelled_seqs.push(req.seq);
        }
        let staged_barriers = std::mem::take(&mut self.staged_barriers);
        self.barriers.activate_barriers(staged_barriers);
        for failure in staged_failures {
            self.barriers.complete_seq(failure.seq, failure.hresult);
        }
        for entry in &self.active_cancellations {
            entry.cancelled.store(true, Ordering::Release);
        }
        self.active_cancellations
            .retain(|entry| Arc::strong_count(&entry.cancelled) > 1);
        cancelled_seqs
    }

    pub fn finish_job(&mut self, seq: u64, hresult: u64, is_cancelled: bool) {
        if hresult != HRESULT_S_OK && !is_cancelled {
            self.errors
                .record_failure(hresult, DSTORAGE_COMMAND_TYPE_REQUEST);
        }
        self.barriers.complete_seq(seq, hresult);
        self.in_flight = self.in_flight.saturating_sub(1);
        if self.in_flight == 0 {
            self.notify_drain_waiters();
        }
    }

    pub fn notify_drain_waiters(&mut self) {
        for waiter in self.drain_waiters.drain(..) {
            waiter.send(());
        }
    }

    #[must_use]
    pub fn query_info(&self) -> DStorageQueueInfo {
        if self.closed {
            return DStorageQueueInfo {
                desc: self.desc,
                empty_slot_count: 0,
                request_count_until_auto_submit: 0,
                reserved: 0,
            };
        }
        let staged_requests = self.staged_request_count();
        let occupied = staged_requests
            .saturating_add(self.staged_barriers.len())
            .saturating_add(self.in_flight);
        let empty = self
            .desc
            .capacity
            .saturating_sub(u16::try_from(occupied).unwrap_or(u16::MAX));
        let staged_u16 = u16::try_from(staged_requests).unwrap_or(u16::MAX);
        DStorageQueueInfo {
            desc: self.desc,
            empty_slot_count: empty,
            request_count_until_auto_submit: self.desc.capacity.saturating_sub(staged_u16),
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
    fn queue_write_error_record(&self, handle: u64, record_ptr: u64) {
        if validate_ptr_alignment::<DStorageErrorRecord>(record_ptr).is_err() {
            return;
        }
        let Ok(Some(record)) = self.inner.ask(|reply| {
            CoordinatorCommand::Queue(QueueCommand::TakeErrorRecord { handle, reply })
        }) else {
            return;
        };
        // SAFETY: Caller passes a writable `DSTORAGE_ERROR_RECORD *` pointer; `write_aligned` verifies non-null and alignment.
        if unsafe { write_aligned(record_ptr, record) }.is_err()
            && self
                .inner
                .tell(CoordinatorCommand::Queue(
                    QueueCommand::RestoreErrorRecord { handle, record },
                ))
                .is_err()
        {
            eprintln!("uvr-hle-xcrdapi: coordinator stopped before restoring error record");
        }
    }

    fn queue_write_info(&self, handle: u64, info_ptr: u64) {
        if validate_ptr_alignment::<DStorageQueueInfo>(info_ptr).is_err() {
            return;
        }
        let Ok(Some(info)) = self
            .inner
            .ask(|reply| CoordinatorCommand::Queue(QueueCommand::QueryQueueInfo { handle, reply }))
        else {
            return;
        };
        // SAFETY: Caller passes a writable `DSTORAGE_QUEUE_INFO *` pointer; `write_aligned` verifies non-null and alignment.
        if unsafe { write_aligned(info_ptr, info) }.is_err()
            && self
                .inner
                .tell(CoordinatorCommand::Queue(QueueCommand::RecordQueueError {
                    handle,
                    hresult: HRESULT_E_INVALIDARG,
                    command_type: DSTORAGE_COMMAND_TYPE_REQUEST,
                }))
                .is_err()
        {
            eprintln!("uvr-hle-xcrdapi: coordinator stopped before recording queue info error");
        }
    }

    fn ask_queue_unit(
        &self,
        op: &str,
        build: impl FnOnce(ReplySender<()>) -> QueueCommand,
    ) -> ComCallOutcome {
        if self
            .inner
            .ask(|reply| CoordinatorCommand::Queue(build(reply)))
            .is_err()
        {
            eprintln!("uvr-hle-xcrdapi: coordinator stopped during {op}");
        }
        com_hresult(HRESULT_S_OK)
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
            3 => match args.first() {
                Some(&req_ptr) => {
                    self.ask_queue_unit("EnqueueRequest", |reply| QueueCommand::EnqueueRequest {
                        handle,
                        req_ptr,
                        reply,
                    })
                }
                None => com_hresult(HRESULT_S_OK),
            },
            4 => match (
                args.first(),
                arg_u32_at(args, 1).and_then(|v| usize::try_from(v).ok()),
            ) {
                (Some(&status_ptr), Some(index)) => {
                    self.ask_queue_unit("EnqueueStatus", |reply| QueueCommand::EnqueueStatus {
                        handle,
                        status_ptr,
                        index,
                        reply,
                    })
                }
                _ => com_hresult(HRESULT_S_OK),
            },
            5 => match (args.first(), args.get(1)) {
                (Some(&fence_ptr), Some(&value)) => {
                    self.ask_queue_unit("EnqueueSignal", |reply| QueueCommand::EnqueueSignal {
                        handle,
                        fence_ptr,
                        value,
                        reply,
                    })
                }
                _ => com_hresult(HRESULT_S_OK),
            },
            6 => self.ask_queue_unit("Submit", |reply| QueueCommand::SubmitQueue {
                handle,
                reply,
            }),
            7 => match (args.first(), args.get(1)) {
                (Some(&mask), Some(&value)) => {
                    self.ask_queue_unit("CancelRequestsWithTag", |reply| {
                        QueueCommand::CancelRequestsWithTag {
                            handle,
                            mask,
                            value,
                            reply,
                        }
                    })
                }
                _ => com_hresult(HRESULT_S_OK),
            },
            8 => self.ask_queue_unit("Close", |reply| QueueCommand::CloseQueue { handle, reply }),
            10 => {
                if let Some(&record_ptr) = args.first() {
                    self.queue_write_error_record(handle, record_ptr);
                }
                com_hresult(HRESULT_S_OK)
            }
            11 => {
                if let Some(&info_ptr) = args.first() {
                    self.queue_write_info(handle, info_ptr);
                }
                com_hresult(HRESULT_S_OK)
            }
            12 => match args.first().copied().and_then(NonZeroU64::new) {
                Some(event_handle) => {
                    self.ask_queue_unit("EnqueueSetEvent", |reply| QueueCommand::EnqueueEvent {
                        handle,
                        event_handle,
                        reply,
                    })
                }
                None => com_hresult(HRESULT_S_OK),
            },
            13 => com_hresult(queue_compression_support(
                args.first().copied().unwrap_or(0),
            )),
            _ => com_not_impl(),
        }
    }
}
