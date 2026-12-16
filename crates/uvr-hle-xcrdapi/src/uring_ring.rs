// SPDX-License-Identifier: MIT

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::sync::Arc;

use io_uring::{IoUring, opcode, types};
use uvr_runtime_core::ApiStatus;

use crate::error::XcrdError;
use crate::finalize::complete_job_outcome;
use crate::status::CompletionHub;
use crate::uring_actor::JobCompletionMeta;

pub(crate) const CANCEL_CQE_TOKEN: u64 = 0;

pub(crate) struct InFlightRead {
    pub(crate) file: Arc<File>,
    pub(crate) path: Arc<str>,
    pub(crate) offset: u64,
    pub(crate) len: usize,
    pub(crate) bytes_read: usize,
    pub(crate) read_buf: Box<[u8]>,
    pub(crate) meta: JobCompletionMeta,
}

pub(crate) struct ActorRingState {
    pub(crate) ring: Option<IoUring>,
    pub(crate) in_flight: HashMap<u64, InFlightRead>,
}

pub(crate) fn alloc_token(next_token: &mut u64, in_flight: &HashMap<u64, InFlightRead>) -> u64 {
    loop {
        let candidate = *next_token;
        *next_token = next_token.wrapping_add(1).max(1);
        if candidate != CANCEL_CQE_TOKEN && !in_flight.contains_key(&candidate) {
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

    // SAFETY: `io_uring::squeue::SubmissionQueue::push` requires `entry.read_buf` and `entry.file` to remain alive at stable addresses until the matching CQE is reaped; `entry` stays owned inside `in_flight` (heap-boxed buffer + `Arc<File>`) and `ring` is torn down before `in_flight` drops.
    unsafe { ring.submission().push(&sqe) }.map_err(|_| XcrdError::RingSubmit {
        source: io::Error::new(io::ErrorKind::WouldBlock, "submission queue push failed"),
    })
}

pub(crate) fn cancel_and_drain_in_flight(
    state: &mut ActorRingState,
    fail_hresult: u64,
    fail_status: ApiStatus,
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
                if token != CANCEL_CQE_TOKEN
                    && let Some(entry) = state.in_flight.remove(&token)
                {
                    complete_job_outcome(
                        &entry.meta,
                        Err((fail_hresult, fail_status)),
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
                Ok(_) => {}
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
            complete_job_outcome(&entry.meta, Err((fail_hresult, fail_status)), completions);
        }
    }
}
