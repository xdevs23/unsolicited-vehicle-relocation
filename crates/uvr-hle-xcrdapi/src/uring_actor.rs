// SPDX-License-Identifier: MIT

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

use io_uring::IoUring;
use rustix::event::{EventfdFlags, eventfd};
use rustix::io::{Errno, read};
use uvr_actor::{
    Flow, Intake, ReactorBackend, ReactorHandle, SendError, SpawnError, WeakActorHandle,
    spawn_reactor,
};
use uvr_runtime_core::{
    ApiStatus, DecompressionCodec, IoMetricKind, PhysicalPageStore, TelemetrySink,
};

use crate::abi::DSTORAGE_MIN_QUEUE_CAPACITY;
use crate::coordinator::CoordinatorCommand;
use crate::error::XcrdError;
use crate::finalize::{FinalizePool, complete_job, complete_job_outcome};
use crate::status::{CompletionHub, LateSlot};
use crate::uring_ring::{
    ActorRingState, EventFdWaker, FIRST_READ_TOKEN, InFlightRead, WAKE_CQE_TOKEN, alloc_token,
    allocate_read_buffer, cancel_and_drain_in_flight, derive_ring_entries, push_read_sqe,
    push_wake_poll_sqe,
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
    pub queue_target: Option<QueueJobTarget>,
    pub notify_hub: bool,
    pub inflight_recorded: bool,
    pub telemetry: LateSlot<dyn TelemetrySink>,
}

pub struct ActorJob {
    pub source: JobSource,
    pub meta: JobCompletionMeta,
}

pub struct UringActor {
    handle: Option<ReactorHandle<ActorJob>>,
}

impl UringActor {
    pub fn spawn(
        completions: CompletionHub,
        page_store: LateSlot<dyn PhysicalPageStore>,
    ) -> Result<Self, XcrdError> {
        let ring = IoUring::new(derive_ring_entries())
            .map_err(|source| XcrdError::RingSetup { source })?;
        let sq_entries = usize::try_from(ring.params().sq_entries())
            .unwrap_or(usize::from(DSTORAGE_MIN_QUEUE_CAPACITY))
            .max(2);
        let cq_entries = usize::try_from(ring.params().cq_entries())
            .unwrap_or(sq_entries)
            .max(2);
        let max_in_flight = sq_entries
            .saturating_sub(1)
            .min(cq_entries.saturating_sub(2))
            .max(1);
        let wake_fd = Arc::new(
            eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK).map_err(|err| {
                XcrdError::Io {
                    operation: "create io_uring wake eventfd",
                    source: io::Error::from(err),
                }
            })?,
        );
        let wake_errors = Arc::new(AtomicU64::new(0));
        let finalize_wake_armed = Arc::new(AtomicBool::new(false));
        let finalize_pool = FinalizePool::spawn(
            completions.clone(),
            page_store,
            Arc::clone(&finalize_wake_armed),
            EventFdWaker::new(Arc::clone(&wake_fd), Arc::clone(&wake_errors)),
        )?;
        let backend = UringReactor {
            state: ActorRingState {
                ring: Some(ring),
                in_flight: HashMap::new(),
            },
            wake_fd,
            wake_errors,
            wake_armed: false,
            finalize_wake_armed,
            pending: VecDeque::new(),
            max_in_flight,
            next_token: FIRST_READ_TOKEN,
            finalize_pool: Some(finalize_pool),
            completions,
        };
        let handle = spawn_reactor("uvr-xcrd-uring", Intake::unbounded(), backend).map_err(
            |err| match err {
                SpawnError::InvalidName => XcrdError::InvalidArgument,
                SpawnError::ThreadSpawn { source } => XcrdError::Io {
                    operation: "spawn io_uring worker",
                    source,
                },
            },
        )?;
        Ok(Self {
            handle: Some(handle),
        })
    }

    pub fn submit(&self, job: ActorJob) -> Result<(), Box<(ActorJob, XcrdError)>> {
        let Some(handle) = self.handle.as_ref() else {
            return Err(Box::new((job, XcrdError::WorkerExited)));
        };
        match handle.tell(job) {
            Ok(()) => Ok(()),
            Err(
                SendError::ActorStopped(returned)
                | SendError::Full(returned)
                | SendError::SelfCall(returned),
            ) => Err(Box::new((returned, XcrdError::WorkerExited))),
        }
    }
}

impl Drop for UringActor {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take()
            && let Err(err) = handle.stop_and_wait()
        {
            eprintln!("uvr-hle-xcrdapi: failed waiting for io_uring reactor shutdown: {err}");
        }
    }
}

struct UringReactor {
    state: ActorRingState,
    wake_fd: Arc<OwnedFd>,
    wake_errors: Arc<AtomicU64>,
    wake_armed: bool,
    finalize_wake_armed: Arc<AtomicBool>,
    pending: VecDeque<ActorJob>,
    max_in_flight: usize,
    next_token: u64,
    finalize_pool: Option<FinalizePool>,
    completions: CompletionHub,
}

impl UringReactor {
    fn drain_wake_fd(&self) -> Result<(), io::Error> {
        let mut counter = [0u8; 8];
        loop {
            match read(&self.wake_fd, &mut counter) {
                Ok(bytes) if bytes > 0 => {}
                Ok(_) | Err(Errno::AGAIN) => return Ok(()),
                Err(Errno::INTR) => {}
                Err(err) => return Err(io::Error::from(err)),
            }
        }
    }

    fn can_submit_more(&mut self) -> bool {
        let Some(ring) = self.state.ring.as_mut() else {
            return false;
        };
        if ring.submission().is_full() {
            return false;
        }
        let finalize_in_flight = self
            .finalize_pool
            .as_ref()
            .map_or(0, FinalizePool::in_flight_count);
        self.state
            .in_flight
            .len()
            .saturating_add(finalize_in_flight)
            < self.max_in_flight
    }

    fn submit_pending_jobs(&mut self) {
        let Some(ring) = self.state.ring.as_mut() else {
            return;
        };
        let Some(finalize_pool) = self.finalize_pool.as_ref() else {
            return;
        };
        while let Some(job) = self.pending.pop_front() {
            if job.meta.cancelled.load(Ordering::Acquire) {
                complete_job(&job.meta, Err(XcrdError::Cancelled), &self.completions);
                continue;
            }
            let total_in_flight = self
                .state
                .in_flight
                .len()
                .saturating_add(finalize_pool.in_flight_count());
            if total_in_flight >= self.max_in_flight {
                self.pending.push_front(job);
                break;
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
                    if ring.submission().is_full() {
                        self.pending.push_front(ActorJob {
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
                            complete_job(&job.meta, Err(err), &self.completions);
                            continue;
                        }
                    };
                    let token = alloc_token(&mut self.next_token, &self.state.in_flight);
                    let entry = InFlightRead {
                        file,
                        path,
                        offset,
                        len,
                        bytes_read: 0,
                        read_buf,
                        meta: job.meta,
                    };
                    let mut occupied = self.state.in_flight.entry(token).insert_entry(entry);
                    if let Err(err) = push_read_sqe(ring, token, occupied.get_mut()) {
                        let failed = occupied.remove();
                        complete_job(&failed.meta, Err(err), &self.completions);
                    }
                }
            }
        }
    }

    fn resubmit_entry(&mut self, preferred_token: u64, entry: InFlightRead) {
        let Some(ring) = self.state.ring.as_mut() else {
            complete_job(&entry.meta, Err(XcrdError::WorkerExited), &self.completions);
            return;
        };
        let token = if preferred_token >= FIRST_READ_TOKEN
            && !self.state.in_flight.contains_key(&preferred_token)
        {
            preferred_token
        } else {
            alloc_token(&mut self.next_token, &self.state.in_flight)
        };
        let mut occupied = self.state.in_flight.entry(token).insert_entry(entry);
        if let Err(err) = push_read_sqe(ring, token, occupied.get_mut()) {
            let failed = occupied.remove();
            complete_job(&failed.meta, Err(err), &self.completions);
        }
    }

    fn process_cqe(&mut self, token: u64, result_code: i32) -> Result<(), io::Error> {
        if token == WAKE_CQE_TOKEN {
            self.wake_armed = false;
            return self.drain_wake_fd();
        }
        if token < FIRST_READ_TOKEN {
            return Ok(());
        }
        let Some(mut entry) = self.state.in_flight.remove(&token) else {
            return Ok(());
        };
        if result_code < 0 {
            let errno = result_code.checked_neg().unwrap_or(i32::MAX);
            let io_err = io::Error::from_raw_os_error(errno);
            if io_err.kind() == io::ErrorKind::Interrupted {
                self.resubmit_entry(token, entry);
                return Ok(());
            }
            complete_job(
                &entry.meta,
                Err(XcrdError::Io {
                    operation: "io_uring read",
                    source: io_err,
                }),
                &self.completions,
            );
            return Ok(());
        }

        let Ok(got) = usize::try_from(result_code) else {
            complete_job(
                &entry.meta,
                Err(XcrdError::InvalidArgument),
                &self.completions,
            );
            return Ok(());
        };
        if got == 0 {
            complete_job(
                &entry.meta,
                Err(XcrdError::OutOfBounds {
                    expected: entry.len,
                    actual: entry.bytes_read,
                }),
                &self.completions,
            );
            return Ok(());
        }

        entry.bytes_read = entry.bytes_read.saturating_add(got);
        if entry.bytes_read < entry.len {
            if entry.meta.cancelled.load(Ordering::Acquire) {
                complete_job(&entry.meta, Err(XcrdError::Cancelled), &self.completions);
                return Ok(());
            }
            self.resubmit_entry(token, entry);
            return Ok(());
        }

        if let Some(sink) = entry.meta.telemetry.get()
            && sink.metrics_enabled()
        {
            let total_u64 = u64::try_from(entry.bytes_read).unwrap_or(u64::MAX);
            sink.record_io(IoMetricKind::Read, 1, total_u64);
            sink.record_io_file(&entry.path, total_u64);
        }
        if let Some(finalize_pool) = self.finalize_pool.as_ref() {
            finalize_pool.submit(entry.meta, entry.read_buf);
        } else {
            complete_job(&entry.meta, Err(XcrdError::WorkerExited), &self.completions);
        }
        Ok(())
    }

    fn fail_pending_jobs(&mut self, hresult: u64, status: ApiStatus, is_cancelled: bool) {
        while let Some(job) = self.pending.pop_front() {
            let cancelled = is_cancelled || job.meta.cancelled.load(Ordering::Acquire);
            complete_job_outcome(
                &job.meta,
                Err((hresult, status)),
                cancelled,
                &self.completions,
            );
        }
    }

    fn abort_loop(&mut self, pending_err: &XcrdError, in_flight_err: &XcrdError) {
        let pending_cancelled = matches!(pending_err, XcrdError::Cancelled);
        let in_flight_cancelled = matches!(in_flight_err, XcrdError::Cancelled);
        self.fail_pending_jobs(
            pending_err.to_hresult(),
            pending_err.to_api_status(),
            pending_cancelled,
        );
        cancel_and_drain_in_flight(
            &mut self.state,
            in_flight_err.to_hresult(),
            in_flight_err.to_api_status(),
            in_flight_cancelled,
            &self.completions,
        );
    }
}

impl ReactorBackend for UringReactor {
    type Command = ActorJob;
    type Event = (u64, i32);
    type Error = io::Error;
    type Waker = EventFdWaker;

    fn waker(&self) -> Self::Waker {
        EventFdWaker::new(Arc::clone(&self.wake_fd), Arc::clone(&self.wake_errors))
    }

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        self.pending.push_back(command);
        Flow::Continue
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        loop {
            self.submit_pending_jobs();
            if self.pending.is_empty() {
                self.finalize_wake_armed.store(false, Ordering::Release);
                break;
            }
            self.finalize_wake_armed.store(true, Ordering::Relaxed);
            fence(Ordering::SeqCst);
            if self.can_submit_more() {
                self.finalize_wake_armed.store(false, Ordering::Release);
                continue;
            }
            break;
        }
        let Some(ring) = self.state.ring.as_mut() else {
            return Err(io::Error::other("io_uring unavailable"));
        };
        if !self.wake_armed {
            push_wake_poll_sqe(ring, self.wake_fd.as_raw_fd()).map_err(|err| match err {
                XcrdError::RingSubmit { source } => source,
                _ => io::Error::other("io_uring wake poll push failed"),
            })?;
            self.wake_armed = true;
        }
        let submitted = ring.submit_and_wait(1)?;
        for cqe in ring.completion() {
            events.push((cqe.user_data(), cqe.result()));
        }
        if submitted == 0 && events.is_empty() && !ring.submission().is_empty() {
            return Err(io::Error::from(io::ErrorKind::Interrupted));
        }
        Ok(())
    }

    fn handle_event(&mut self, event: Self::Event) -> Flow {
        match self.process_cqe(event.0, event.1) {
            Ok(()) => Flow::Continue,
            Err(err) => self.handle_error(err),
        }
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        if error.kind() == io::ErrorKind::Interrupted {
            return Flow::Continue;
        }
        let ring_err = XcrdError::RingSubmit {
            source: io::Error::new(error.kind(), "io_uring submit_and_wait failed"),
        };
        self.abort_loop(&XcrdError::WorkerExited, &ring_err);
        Flow::Stop
    }

    fn on_shutdown(&mut self) -> Flow {
        self.abort_loop(&XcrdError::Cancelled, &XcrdError::Cancelled);
        Flow::Stop
    }

    fn on_stop(&mut self) {
        self.finalize_wake_armed.store(false, Ordering::Release);
        drop(self.state.ring.take());
        if let Some(pool) = self.finalize_pool.take() {
            pool.shutdown();
        }
        self.completions.close();
    }
}
