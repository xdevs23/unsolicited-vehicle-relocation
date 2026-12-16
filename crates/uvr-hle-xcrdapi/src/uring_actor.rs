// SPDX-License-Identifier: MIT

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SendError, SyncSender, TryRecvError};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};

use io_uring::IoUring;
use uvr_runtime_core::{
    ApiStatus, DecompressionCodec, IoMetricKind, PhysicalPageStore, TelemetrySink,
};

use crate::abi::DSTORAGE_MIN_QUEUE_CAPACITY;
use crate::error::XcrdError;
use crate::finalize::{FinalizePool, complete_job, complete_job_outcome};
use crate::status::{CompletionHub, QueueBarrierTracker, QueueErrorTracker, QueueInFlightGate};
use crate::uring_ring::{
    ActorRingState, CANCEL_CQE_TOKEN, InFlightRead, alloc_token, allocate_read_buffer,
    cancel_and_drain_in_flight, push_read_sqe,
};

pub enum JobSource {
    File {
        file: Arc<File>,
        path: Arc<str>,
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

pub struct JobCompletionMeta {
    pub request_id: u64,
    pub seq: u64,
    pub uncompressed_len: usize,
    pub codec: DecompressionCodec,
    pub destination: JobDestination,
    pub cancelled: Arc<AtomicBool>,
    pub queue_barriers: Option<Arc<QueueBarrierTracker>>,
    pub queue_errors: Option<Arc<QueueErrorTracker>>,
    pub queue_in_flight: Option<Arc<QueueInFlightGate>>,
    pub notify_hub: bool,
    pub inflight_recorded: bool,
    pub telemetry: Arc<OnceLock<Arc<dyn TelemetrySink>>>,
}

pub struct ActorJob {
    pub source: JobSource,
    pub meta: JobCompletionMeta,
}

enum ActorCommand {
    Submit(ActorJob),
    Shutdown,
}

pub struct UringActor {
    cmd_tx: Option<SyncSender<ActorCommand>>,
    worker: Option<JoinHandle<()>>,
}

fn derive_ring_entries() -> u32 {
    let parallelism = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let scaled = parallelism.saturating_mul(16).next_power_of_two();
    let min_entries = usize::from(DSTORAGE_MIN_QUEUE_CAPACITY);
    let chosen = scaled.max(min_entries);
    u32::try_from(chosen).unwrap_or(u32::from(DSTORAGE_MIN_QUEUE_CAPACITY))
}

impl UringActor {
    pub fn spawn(
        completions: Arc<CompletionHub>,
        page_store: &Arc<OnceLock<Arc<dyn PhysicalPageStore>>>,
    ) -> Result<Self, XcrdError> {
        let ring = IoUring::new(derive_ring_entries())
            .map_err(|source| XcrdError::RingSetup { source })?;
        let sq_entries = usize::try_from(ring.params().sq_entries())
            .unwrap_or(usize::from(DSTORAGE_MIN_QUEUE_CAPACITY))
            .max(1);
        let cq_entries = usize::try_from(ring.params().cq_entries())
            .unwrap_or(sq_entries)
            .max(1);
        let max_in_flight = sq_entries.min(cq_entries.saturating_sub(1).max(1));
        let finalize_pool = FinalizePool::spawn(cq_entries, &completions, page_store)?;
        let (cmd_tx, cmd_rx) = mpsc::sync_channel(sq_entries);
        let worker = thread::Builder::new()
            .name(String::from("uvr-xcrd-uring"))
            .spawn(move || {
                run_actor_loop(
                    ring,
                    sq_entries,
                    max_in_flight,
                    finalize_pool,
                    &cmd_rx,
                    &completions,
                );
            })
            .map_err(|source| XcrdError::Io {
                operation: "spawn io_uring worker",
                source,
            })?;
        Ok(Self {
            cmd_tx: Some(cmd_tx),
            worker: Some(worker),
        })
    }

    pub fn submit(&self, job: ActorJob) -> Result<(), Box<(ActorJob, XcrdError)>> {
        let Some(tx) = self.cmd_tx.as_ref() else {
            return Err(Box::new((job, XcrdError::WorkerExited)));
        };
        match tx.send(ActorCommand::Submit(job)) {
            Ok(()) => Ok(()),
            Err(SendError(ActorCommand::Submit(returned))) => {
                Err(Box::new((returned, XcrdError::WorkerExited)))
            }
            Err(SendError(ActorCommand::Shutdown)) => unreachable!(),
        }
    }
}

impl Drop for UringActor {
    fn drop(&mut self) {
        if let Some(tx) = self.cmd_tx.take() {
            if tx.send(ActorCommand::Shutdown).is_err() {
                eprintln!("uvr-hle-xcrdapi: io_uring worker exited before shutdown");
            }
            drop(tx);
        }
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            eprintln!("uvr-hle-xcrdapi: io_uring worker panicked during shutdown");
        }
    }
}

fn submit_pending_jobs(
    state: &mut ActorRingState,
    max_in_flight: usize,
    pending: &mut VecDeque<ActorJob>,
    next_token: &mut u64,
    finalize_pool: &FinalizePool,
    completions: &CompletionHub,
) {
    let Some(ring) = state.ring.as_mut() else {
        return;
    };
    while let Some(job) = pending.pop_front() {
        if job.meta.cancelled.load(Ordering::Acquire) {
            complete_job(&job.meta, Err(XcrdError::Cancelled), completions);
            continue;
        }
        match job.source {
            JobSource::Memory { bytes } => {
                finalize_pool.submit(job.meta, bytes);
            }
            JobSource::File {
                file,
                path,
                offset,
                len,
            } => {
                if len == 0 {
                    finalize_pool.submit(job.meta, Box::new([]));
                    continue;
                }
                if state.in_flight.len() >= max_in_flight || ring.submission().is_full() {
                    pending.push_front(ActorJob {
                        source: JobSource::File {
                            file,
                            path,
                            offset,
                            len,
                        },
                        meta: job.meta,
                    });
                    break;
                }
                let read_buf = match allocate_read_buffer(len) {
                    Ok(buf) => buf,
                    Err(err) => {
                        complete_job(&job.meta, Err(err), completions);
                        continue;
                    }
                };
                let token = alloc_token(next_token, &state.in_flight);
                let entry = InFlightRead {
                    file,
                    path,
                    offset,
                    len,
                    bytes_read: 0,
                    read_buf,
                    meta: job.meta,
                };
                state.in_flight.extend([(token, entry)]);
                let push_result = if let Some(stored) = state.in_flight.get_mut(&token) {
                    push_read_sqe(ring, token, stored)
                } else {
                    Err(XcrdError::StatePoisoned)
                };
                if let Err(err) = push_result
                    && let Some(failed) = state.in_flight.remove(&token)
                {
                    complete_job(&failed.meta, Err(err), completions);
                }
            }
        }
    }
}

fn resubmit_entry(
    state: &mut ActorRingState,
    next_token: &mut u64,
    preferred_token: u64,
    entry: InFlightRead,
    completions: &CompletionHub,
) {
    let Some(ring) = state.ring.as_mut() else {
        complete_job(&entry.meta, Err(XcrdError::WorkerExited), completions);
        return;
    };
    let token =
        if preferred_token != CANCEL_CQE_TOKEN && !state.in_flight.contains_key(&preferred_token) {
            preferred_token
        } else {
            alloc_token(next_token, &state.in_flight)
        };
    state.in_flight.extend([(token, entry)]);
    let push_result = if let Some(stored) = state.in_flight.get_mut(&token) {
        push_read_sqe(ring, token, stored)
    } else {
        Err(XcrdError::StatePoisoned)
    };
    if let Err(err) = push_result
        && let Some(failed) = state.in_flight.remove(&token)
    {
        complete_job(&failed.meta, Err(err), completions);
    }
}

fn process_cqe(
    state: &mut ActorRingState,
    next_token: &mut u64,
    token: u64,
    result_code: i32,
    finalize_pool: &FinalizePool,
    completions: &CompletionHub,
) {
    if token == CANCEL_CQE_TOKEN {
        return;
    }
    let Some(mut entry) = state.in_flight.remove(&token) else {
        return;
    };
    if result_code < 0 {
        let errno = result_code.checked_neg().unwrap_or(i32::MAX);
        let io_err = io::Error::from_raw_os_error(errno);
        if io_err.kind() == io::ErrorKind::Interrupted {
            resubmit_entry(state, next_token, token, entry, completions);
            return;
        }
        complete_job(
            &entry.meta,
            Err(XcrdError::Io {
                operation: "io_uring read",
                source: io_err,
            }),
            completions,
        );
        return;
    }

    let Ok(got) = usize::try_from(result_code) else {
        complete_job(&entry.meta, Err(XcrdError::InvalidArgument), completions);
        return;
    };
    if got == 0 {
        complete_job(
            &entry.meta,
            Err(XcrdError::OutOfBounds {
                expected: entry.len,
                actual: entry.bytes_read,
            }),
            completions,
        );
        return;
    }

    entry.bytes_read = entry.bytes_read.saturating_add(got);
    if entry.bytes_read < entry.len {
        if entry.meta.cancelled.load(Ordering::Acquire) {
            complete_job(&entry.meta, Err(XcrdError::Cancelled), completions);
            return;
        }
        resubmit_entry(state, next_token, token, entry, completions);
        return;
    }

    if let Some(sink) = entry.meta.telemetry.get()
        && sink.metrics_enabled()
    {
        let total_u64 = u64::try_from(entry.bytes_read).unwrap_or(u64::MAX);
        sink.record_io(IoMetricKind::Read, 1, total_u64);
        sink.record_io_file(&entry.path, total_u64);
    }
    finalize_pool.submit(entry.meta, entry.read_buf);
}

fn fail_pending_jobs(
    pending: &mut VecDeque<ActorJob>,
    hresult: u64,
    status: ApiStatus,
    completions: &CompletionHub,
) {
    while let Some(job) = pending.pop_front() {
        complete_job_outcome(&job.meta, Err((hresult, status)), completions);
    }
}

fn reap_ready_cqes(
    state: &mut ActorRingState,
    cqe_buf: &mut Vec<(u64, i32)>,
    next_token: &mut u64,
    finalize_pool: &FinalizePool,
    completions: &CompletionHub,
) {
    cqe_buf.clear();
    if let Some(ring_ref) = state.ring.as_mut() {
        for cqe in ring_ref.completion() {
            cqe_buf.push((cqe.user_data(), cqe.result()));
        }
    }
    for (token, result_code) in cqe_buf.drain(..) {
        process_cqe(
            state,
            next_token,
            token,
            result_code,
            finalize_pool,
            completions,
        );
    }
}

fn abort_actor_loop(
    state: &mut ActorRingState,
    pending: &mut VecDeque<ActorJob>,
    pending_err: &XcrdError,
    in_flight_err: &XcrdError,
    completions: &CompletionHub,
) {
    fail_pending_jobs(
        pending,
        pending_err.to_hresult(),
        pending_err.to_api_status(),
        completions,
    );
    cancel_and_drain_in_flight(
        state,
        in_flight_err.to_hresult(),
        in_flight_err.to_api_status(),
        completions,
    );
}

fn run_actor_loop(
    ring: IoUring,
    sq_entries: usize,
    max_in_flight: usize,
    finalize_pool: FinalizePool,
    cmd_rx: &Receiver<ActorCommand>,
    completions: &CompletionHub,
) {
    let mut state = ActorRingState {
        ring: Some(ring),
        in_flight: HashMap::new(),
    };
    let mut pending: VecDeque<ActorJob> = VecDeque::new();
    let mut cqe_buf: Vec<(u64, i32)> = Vec::new();
    let mut next_token: u64 = 1;
    let mut shutting_down = false;

    loop {
        if state.in_flight.is_empty() && pending.is_empty() {
            if shutting_down {
                break;
            }
            match cmd_rx.recv() {
                Ok(ActorCommand::Submit(job)) => pending.push_back(job),
                Ok(ActorCommand::Shutdown) | Err(_) => break,
            }
        }

        while !shutting_down && pending.len() < sq_entries {
            match cmd_rx.try_recv() {
                Ok(ActorCommand::Submit(job)) => pending.push_back(job),
                Ok(ActorCommand::Shutdown) | Err(TryRecvError::Disconnected) => {
                    shutting_down = true;
                    break;
                }
                Err(TryRecvError::Empty) => break,
            }
        }

        if shutting_down {
            abort_actor_loop(
                &mut state,
                &mut pending,
                &XcrdError::Cancelled,
                &XcrdError::Cancelled,
                completions,
            );
            break;
        }

        submit_pending_jobs(
            &mut state,
            max_in_flight,
            &mut pending,
            &mut next_token,
            &finalize_pool,
            completions,
        );

        if state.in_flight.is_empty() {
            continue;
        }

        let Some(ring_ref) = state.ring.as_mut() else {
            break;
        };
        match ring_ref.submit_and_wait(1) {
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                let ring_err = XcrdError::RingSubmit {
                    source: io::Error::new(err.kind(), "io_uring submit_and_wait failed"),
                };
                abort_actor_loop(
                    &mut state,
                    &mut pending,
                    &XcrdError::WorkerExited,
                    &ring_err,
                    completions,
                );
                break;
            }
        }

        reap_ready_cqes(
            &mut state,
            &mut cqe_buf,
            &mut next_token,
            &finalize_pool,
            completions,
        );
    }

    drop(state.ring.take());
    finalize_pool.shutdown();
    completions.close();
}
