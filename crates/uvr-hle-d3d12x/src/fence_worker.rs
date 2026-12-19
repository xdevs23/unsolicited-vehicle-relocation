// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};

use uvr_gfx_core::{GfxError, GraphicsDevice, SubmissionTicket};

use crate::fence_com::apply_completed_gpu_signal;
use crate::queue_write_value::{PendingValueWrite, apply_value_writes};
use crate::state::D3D12XInner;

enum GpuCompletionAction {
    SignalFence {
        fence_handle: u64,
        sig_val: u64,
    },
    WriteValues {
        seq: u64,
        writes: Vec<PendingValueWrite>,
    },
}

struct GpuCompletionJob {
    gpu_dev: Option<Arc<dyn GraphicsDevice>>,
    tickets: Vec<SubmissionTicket>,
    action: GpuCompletionAction,
}

struct FenceWorkerQueue {
    jobs: VecDeque<GpuCompletionJob>,
    shutdown: bool,
}

enum EnqueueOutcome {
    Enqueued(Option<u64>),
    Shutdown,
    Fallback(GpuCompletionJob),
}

pub(crate) struct GpuFenceCompletionWorker {
    queue: Arc<(Mutex<FenceWorkerQueue>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
    next_write_seq: AtomicU64,
    completed_write_seq: AtomicU64,
    shut_down: AtomicBool,
}

impl GpuFenceCompletionWorker {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            queue: Arc::new((
                Mutex::new(FenceWorkerQueue {
                    jobs: VecDeque::new(),
                    shutdown: false,
                }),
                Condvar::new(),
            )),
            worker: Mutex::new(None),
            next_write_seq: AtomicU64::new(0),
            completed_write_seq: AtomicU64::new(0),
            shut_down: AtomicBool::new(false),
        }
    }

    #[must_use]
    pub(crate) fn is_shut_down(&self) -> bool {
        self.shut_down.load(Ordering::Acquire)
    }

    #[must_use]
    pub(crate) fn completed_write_seq(&self) -> u64 {
        self.completed_write_seq.load(Ordering::Acquire)
    }

    #[must_use]
    pub(crate) fn has_pending_write_values(&self, required_seq: u64) -> bool {
        self.completed_write_seq.load(Ordering::Acquire) < required_seq
    }

    pub(crate) fn mark_write_values_completed(&self, seq: u64) -> bool {
        self.completed_write_seq.fetch_max(seq, Ordering::Release) < seq
    }

    pub(crate) fn enqueue_fence_signal(
        &self,
        inner: &Arc<D3D12XInner>,
        fence_handle: u64,
        gpu_dev: Option<Arc<dyn GraphicsDevice>>,
        sig_val: u64,
        tickets: Vec<SubmissionTicket>,
    ) {
        if let EnqueueOutcome::Fallback(fallback) = self.try_enqueue(
            inner,
            GpuCompletionJob {
                gpu_dev,
                tickets,
                action: GpuCompletionAction::SignalFence {
                    fence_handle,
                    sig_val,
                },
            },
        ) {
            run_fallback(inner, fallback);
        }
    }

    #[must_use]
    pub(crate) fn enqueue_value_writes(
        &self,
        inner: &Arc<D3D12XInner>,
        gpu_dev: Option<Arc<dyn GraphicsDevice>>,
        tickets: Vec<SubmissionTicket>,
        writes: Vec<PendingValueWrite>,
    ) -> Option<u64> {
        match self.try_enqueue(
            inner,
            GpuCompletionJob {
                gpu_dev,
                tickets,
                action: GpuCompletionAction::WriteValues { seq: 0, writes },
            },
        ) {
            EnqueueOutcome::Enqueued(seq) => seq,
            EnqueueOutcome::Shutdown => None,
            EnqueueOutcome::Fallback(fallback) => {
                run_fallback(inner, fallback);
                None
            }
        }
    }

    fn try_enqueue(&self, inner: &Arc<D3D12XInner>, mut job: GpuCompletionJob) -> EnqueueOutcome {
        if self.is_shut_down() {
            return EnqueueOutcome::Shutdown;
        }
        let Ok(mut worker) = self.worker.lock() else {
            return EnqueueOutcome::Fallback(job);
        };
        let Ok(mut state) = self.queue.0.lock() else {
            return EnqueueOutcome::Fallback(job);
        };
        if state.shutdown {
            return EnqueueOutcome::Shutdown;
        }
        if worker.is_none() {
            let weak_inner = Arc::downgrade(inner);
            let queue = Arc::clone(&self.queue);
            match thread::Builder::new()
                .name(String::from("uvr-d3d12-fence"))
                .spawn(move || fence_worker_loop(&weak_inner, &queue))
            {
                Ok(handle) => *worker = Some(handle),
                Err(err) => {
                    eprintln!(
                        "uvr-hle-d3d12x: failed to spawn fence worker thread ({err}); waiting inline"
                    );
                    return EnqueueOutcome::Fallback(job);
                }
            }
        }
        let write_seq = match job.action {
            GpuCompletionAction::WriteValues { ref mut seq, .. } => {
                let assigned = self.next_write_seq.fetch_add(1, Ordering::AcqRel) + 1;
                *seq = assigned;
                Some(assigned)
            }
            GpuCompletionAction::SignalFence { .. } => None,
        };
        state.jobs.push_back(job);
        self.queue.1.notify_one();
        EnqueueOutcome::Enqueued(write_seq)
    }

    pub(crate) fn begin_shutdown(&self) -> (bool, Option<JoinHandle<()>>) {
        let handle = {
            let Ok(mut worker) = self.worker.lock() else {
                if let Ok(mut state) = self.queue.0.lock() {
                    state.shutdown = true;
                    self.queue.1.notify_all();
                }
                return (!self.shut_down.swap(true, Ordering::AcqRel), None);
            };
            if let Ok(mut state) = self.queue.0.lock() {
                state.shutdown = true;
                self.queue.1.notify_all();
            }
            worker.take()
        };
        (!self.shut_down.swap(true, Ordering::AcqRel), handle)
    }

    pub(crate) fn finish_shutdown(handle: Option<JoinHandle<()>>) {
        if let Some(handle) = handle
            && handle.thread().id() != thread::current().id()
            && let Err(err) = handle.join()
        {
            eprintln!("uvr-hle-d3d12x: fence completion worker thread panicked: {err:?}");
        }
    }
}

fn run_fallback(inner: &Arc<D3D12XInner>, fallback: GpuCompletionJob) {
    let completed = wait_for_gpu_tickets(
        fallback.gpu_dev.as_ref(),
        &fallback.tickets,
        &fallback.action,
    );
    apply_gpu_completion(inner, fallback.action, completed);
}

fn log_ticket_wait_failure(action: &GpuCompletionAction, phase: &str, err: &GfxError) {
    match action {
        GpuCompletionAction::SignalFence { fence_handle, .. } => {
            eprintln!("uvr-hle-d3d12x: fence 0x{fence_handle:x} GPU ticket {phase} failed: {err}");
        }
        GpuCompletionAction::WriteValues { writes, .. } => {
            eprintln!(
                "uvr-hle-d3d12x: WriteValue ({} pending) GPU ticket {phase} failed: {err}",
                writes.len()
            );
        }
    }
}

fn wait_for_gpu_tickets(
    gpu_dev: Option<&Arc<dyn GraphicsDevice>>,
    tickets: &[SubmissionTicket],
    action: &GpuCompletionAction,
) -> bool {
    let Some(gpu_dev) = gpu_dev else {
        return true;
    };
    for &ticket in tickets {
        match gpu_dev.is_ticket_completed(ticket) {
            Ok(true) => {}
            Ok(false) => {
                if let Err(err) = gpu_dev.wait_ticket(ticket) {
                    log_ticket_wait_failure(action, "wait", &err);
                    return false;
                }
            }
            Err(err) => {
                log_ticket_wait_failure(action, "status check", &err);
                return false;
            }
        }
    }
    true
}

fn apply_gpu_completion(inner: &Arc<D3D12XInner>, action: GpuCompletionAction, completed: bool) {
    match action {
        GpuCompletionAction::SignalFence {
            fence_handle,
            sig_val,
        } => {
            if completed {
                apply_completed_gpu_signal(inner, fence_handle, sig_val);
            } else {
                inner.notify_fences();
            }
        }
        GpuCompletionAction::WriteValues { seq, writes } => {
            if completed {
                apply_value_writes(&writes);
            }
            if inner.mark_write_values_completed(seq) {
                inner.sync_and_notify_fences();
            }
        }
    }
}

fn fence_worker_loop(
    weak_inner: &Weak<D3D12XInner>,
    queue: &Arc<(Mutex<FenceWorkerQueue>, Condvar)>,
) {
    loop {
        let job = {
            let Ok(mut state) = queue.0.lock() else {
                return;
            };
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(job) = state.jobs.pop_front() {
                    break job;
                }
                let Ok(next) = queue.1.wait(state) else {
                    return;
                };
                state = next;
            }
        };

        let completed = wait_for_gpu_tickets(job.gpu_dev.as_ref(), &job.tickets, &job.action);
        if queue.0.lock().is_ok_and(|state| state.shutdown) {
            return;
        }
        let Some(inner) = weak_inner.upgrade() else {
            return;
        };
        apply_gpu_completion(&inner, job.action, completed);
    }
}
