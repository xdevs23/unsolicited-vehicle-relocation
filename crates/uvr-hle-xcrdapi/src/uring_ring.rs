// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use io_uring::{IoUring, opcode, types};
use rustix::event::PollFlags;
use rustix::io::{Errno, write};
use uvr_actor::{ReactorWaker, WeakActorHandle, default_parallelism};
use uvr_profile_core::ProfileObserver;
use uvr_runtime_core::{ApiStatus, DecompressionCodec, TelemetrySink};

use crate::abi::DSTORAGE_MIN_QUEUE_CAPACITY;
use crate::coordinator::CoordinatorCommand;
use crate::error::XcrdError;
use crate::finalize::complete_job_outcome;
use crate::queue_priority::QueuePriority;
use crate::status::{CompletionHub, LateSlot};

pub enum JobSource {
    File {
        file: Arc<File>,
        path: Arc<str>,
        rel_path: Option<Arc<str>>,
        offset: u64,
        len: usize,
    },
    Memory {
        bytes: Box<[u8]>,
    },
}

pub enum JobDestination {
    VirtualAddress(u64),
    PhysicalPages {
        pfns: Box<[u64]>,
        first_page_offset: usize,
    },
}

pub struct QueueJobTarget {
    pub queue_handle: u64,
    pub coordinator: WeakActorHandle<CoordinatorCommand>,
}

pub struct JobCompletionMeta {
    pub request_id: u64,
    pub seq: u64,
    pub uncompressed_len: usize,
    pub codec: DecompressionCodec,
    pub destination: JobDestination,
    pub cancelled: Arc<AtomicBool>,
    pub priority: QueuePriority,
    pub queue_target: Option<QueueJobTarget>,
    pub notify_hub: bool,
    pub inflight_recorded: bool,
    pub telemetry: LateSlot<dyn TelemetrySink>,
    pub profile_observer: LateSlot<dyn ProfileObserver>,
}

pub struct ActorJob {
    pub source: JobSource,
    pub meta: JobCompletionMeta,
}

pub(crate) const CANCEL_CQE_TOKEN: u64 = 0;
pub(crate) const WAKE_CQE_TOKEN: u64 = 1;
pub(crate) const FIRST_READ_TOKEN: u64 = 2;

fn increment_atomic_counter(counter: &AtomicU64) {
    if counter.fetch_add(1, Ordering::Relaxed) == u64::MAX {
        counter.store(u64::MAX, Ordering::Relaxed);
    }
}

#[derive(Clone)]
pub(crate) struct EventFdWaker {
    fd: Arc<OwnedFd>,
    wake_errors: Arc<AtomicU64>,
}

impl EventFdWaker {
    pub(crate) fn new(fd: Arc<OwnedFd>, wake_errors: Arc<AtomicU64>) -> Self {
        Self { fd, wake_errors }
    }
}

impl ReactorWaker for EventFdWaker {
    fn wake(&self) {
        let one = 1u64.to_ne_bytes();
        match write(&self.fd, &one) {
            Ok(written) => {
                if written != one.len() {
                    increment_atomic_counter(&self.wake_errors);
                }
            }
            Err(Errno::AGAIN) => {}
            Err(_) => {
                increment_atomic_counter(&self.wake_errors);
            }
        }
    }
}

pub(crate) fn derive_ring_entries() -> u32 {
    let parallelism = default_parallelism().get();
    let scaled = parallelism.saturating_mul(16).next_power_of_two();
    let min_entries = usize::from(DSTORAGE_MIN_QUEUE_CAPACITY);
    let chosen = scaled.max(min_entries);
    u32::try_from(chosen).unwrap_or(u32::from(DSTORAGE_MIN_QUEUE_CAPACITY))
}

pub(crate) struct InFlightRead {
    pub(crate) file: Arc<File>,
    pub(crate) path: Arc<str>,
    pub(crate) rel_path: Option<Arc<str>>,
    pub(crate) offset: u64,
    pub(crate) len: usize,
    pub(crate) bytes_read: usize,
    pub(crate) read_buf: Box<[u8]>,
    pub(crate) submitted_at: Option<Instant>,
    pub(crate) meta: JobCompletionMeta,
}

impl InFlightRead {
    pub(crate) fn new(
        file: Arc<File>,
        path: Arc<str>,
        rel_path: Option<Arc<str>>,
        offset: u64,
        len: usize,
        read_buf: Box<[u8]>,
        meta: JobCompletionMeta,
    ) -> Self {
        let submitted_at = meta.profile_observer.is_attached().then(Instant::now);
        Self {
            file,
            path,
            rel_path,
            offset,
            len,
            bytes_read: 0,
            read_buf,
            submitted_at,
            meta,
        }
    }
}

pub(crate) struct ActorRingState {
    pub(crate) ring: Option<IoUring>,
    pub(crate) in_flight: HashMap<u64, InFlightRead>,
}

pub(crate) fn alloc_token(next_token: &mut u64, in_flight: &HashMap<u64, InFlightRead>) -> u64 {
    loop {
        let candidate = *next_token;
        *next_token = next_token.wrapping_add(1).max(FIRST_READ_TOKEN);
        if candidate >= FIRST_READ_TOKEN && !in_flight.contains_key(&candidate) {
            return candidate;
        }
    }
}

pub(crate) fn allocate_read_buffer(len: usize) -> Result<Box<[u8]>, XcrdError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|source| XcrdError::AllocationCapacity { source })?;
    vec.resize(len, 0u8);
    Ok(vec.into_boxed_slice())
}

fn ensure_sq_space(ring: &mut IoUring) -> Result<(), XcrdError> {
    if ring.submission().is_full() {
        let submitted = ring
            .submit()
            .map_err(|source| XcrdError::RingSubmit { source })?;
        if submitted == 0 && ring.submission().is_full() {
            return Err(XcrdError::RingSubmit {
                source: io::Error::new(io::ErrorKind::WouldBlock, "submission queue full"),
            });
        }
    }
    Ok(())
}

pub(crate) fn push_wake_poll_sqe(ring: &mut IoUring, wake_fd: RawFd) -> Result<(), XcrdError> {
    ensure_sq_space(ring)?;
    let sqe = opcode::PollAdd::new(types::Fd(wake_fd), u32::from(PollFlags::IN.bits()))
        .build()
        .user_data(WAKE_CQE_TOKEN);
    // SAFETY: `PollAdd` references no user memory buffers and `wake_fd` remains open for the
    // lifetime of `UringReactor`, which drops `ring` before `wake_fd`.
    unsafe { ring.submission().push(&sqe) }.map_err(|_| XcrdError::RingSubmit {
        source: io::Error::new(io::ErrorKind::WouldBlock, "wake poll submission failed"),
    })
}

pub(crate) fn push_read_sqe(
    ring: &mut IoUring,
    token: u64,
    entry: &mut InFlightRead,
) -> Result<(), XcrdError> {
    let remaining = entry.len - entry.bytes_read;
    let chunk_len = u32::try_from(remaining).unwrap_or(u32::MAX);
    let read_offset = entry
        .offset
        .checked_add(u64::try_from(entry.bytes_read).unwrap_or(u64::MAX))
        .ok_or(XcrdError::InvalidArgument)?;
    let buf_ptr = entry.read_buf[entry.bytes_read..].as_mut_ptr();
    let sqe = opcode::Read::new(types::Fd(entry.file.as_raw_fd()), buf_ptr, chunk_len)
        .offset(read_offset)
        .build()
        .user_data(token);

    ensure_sq_space(ring)?;

    // SAFETY: `io_uring::squeue::SubmissionQueue::push` requires `entry.read_buf` and `entry.file` to remain alive at stable addresses until the matching CQE is reaped; `entry` stays owned inside `in_flight` (heap-boxed buffer + `Arc<File>`) and `ring` is torn down before `in_flight` drops.
    unsafe { ring.submission().push(&sqe) }.map_err(|_| XcrdError::RingSubmit {
        source: io::Error::new(io::ErrorKind::WouldBlock, "submission queue push failed"),
    })
}

pub(crate) fn cancel_and_drain_in_flight(
    state: &mut ActorRingState,
    fail_hresult: u64,
    fail_status: ApiStatus,
    is_cancelled: bool,
    completions: &CompletionHub,
) {
    let mut cancel_issued: HashSet<u64> = HashSet::new();
    let mut cqe_buf: Vec<(u64, i32)> = Vec::new();

    if let Some(ring) = state.ring.as_mut() {
        while !state.in_flight.is_empty() {
            cqe_buf.clear();
            for cqe in ring.completion() {
                cqe_buf.push((cqe.user_data(), cqe.result()));
            }
            for (token, _) in cqe_buf.drain(..) {
                if token >= FIRST_READ_TOKEN
                    && let Some(entry) = state.in_flight.remove(&token)
                {
                    let cancelled = is_cancelled || entry.meta.cancelled.load(Ordering::Acquire);
                    complete_job_outcome(
                        &entry.meta,
                        Err((fail_hresult, fail_status)),
                        cancelled,
                        completions,
                    );
                }
            }
            if state.in_flight.is_empty() {
                break;
            }

            let tokens_to_cancel: Vec<u64> = state
                .in_flight
                .keys()
                .copied()
                .filter(|token| !cancel_issued.contains(token))
                .collect();
            for token in tokens_to_cancel {
                if ring.submission().is_full() {
                    break;
                }
                let sqe = opcode::AsyncCancel::new(token)
                    .build()
                    .user_data(CANCEL_CQE_TOKEN);
                // SAFETY: `AsyncCancel` references no user memory buffers; it only passes `token` by value to cancel an active SQE.
                if unsafe { ring.submission().push(&sqe) }.is_ok() {
                    cancel_issued.extend([token]);
                } else {
                    break;
                }
            }

            match ring.submit_and_wait(1) {
                Ok(submitted) => {
                    if submitted == 0 && ring.completion().is_empty() && state.in_flight.is_empty()
                    {
                        break;
                    }
                }
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::Interrupted
                            | io::ErrorKind::WouldBlock
                            | io::ErrorKind::ResourceBusy
                    ) => {}
                Err(_) => break,
            }
        }
    }

    if !state.in_flight.is_empty() {
        drop(state.ring.take());
        for (_, entry) in state.in_flight.drain() {
            let cancelled = is_cancelled || entry.meta.cancelled.load(Ordering::Acquire);
            complete_job_outcome(
                &entry.meta,
                Err((fail_hresult, fail_status)),
                cancelled,
                completions,
            );
        }
    }
}
