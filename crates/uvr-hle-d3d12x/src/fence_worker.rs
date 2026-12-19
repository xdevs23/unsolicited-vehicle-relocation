// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};

use uvr_gfx_core::{GfxError, GraphicsDevice, SubmissionTicket};

use crate::fence_com::apply_completed_gpu_signal;
use crate::queue_write_value::{PendingValueWrite, apply_value_writes};
use crate::state::D3D12XInner;

enum GpuCompletionAction {
    SignalFence { fence_handle: u64, sig_val: u64 },
    WriteValues(Vec<PendingValueWrite>),
}

struct GpuCompletionJob {
    gpu_dev: Arc<dyn GraphicsDevice>,
    tickets: Vec<SubmissionTicket>,
    action: GpuCompletionAction,
}

struct FenceWorkerQueue {
    jobs: VecDeque<GpuCompletionJob>,
    shutdown: bool,
}

pub(crate) struct GpuFenceCompletionWorker {
    queue: Arc<(Mutex<FenceWorkerQueue>, Condvar)>,
    worker: Mutex<Option<JoinHandle<()>>>,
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
        }
    }

    pub(crate) fn enqueue_fence_signal(
        &self,
        inner: &Arc<D3D12XInner>,
        fence_handle: u64,
        gpu_dev: Arc<dyn GraphicsDevice>,
        sig_val: u64,
        tickets: Vec<SubmissionTicket>,
    ) {
        self.enqueue_job(
            inner,
            GpuCompletionJob {
                gpu_dev,
                tickets,
                action: GpuCompletionAction::SignalFence {
                    fence_handle,
                    sig_val,
                },
            },
        );
    }

    pub(crate) fn enqueue_value_writes(
        &self,
        inner: &Arc<D3D12XInner>,
        gpu_dev: Arc<dyn GraphicsDevice>,
        ticket: SubmissionTicket,
        writes: Vec<PendingValueWrite>,
    ) {
        self.enqueue_job(
            inner,
            GpuCompletionJob {
                gpu_dev,
                tickets: vec![ticket],
                action: GpuCompletionAction::WriteValues(writes),
            },
        );
    }

    fn enqueue_job(&self, inner: &Arc<D3D12XInner>, job: GpuCompletionJob) {
        if let Some(fallback) = self.try_enqueue(inner, job) {
            let completed =
                wait_for_gpu_tickets(&fallback.gpu_dev, &fallback.tickets, &fallback.action);
            apply_gpu_completion(inner, fallback.action, completed);
        }
    }

    fn try_enqueue(
        &self,
        inner: &Arc<D3D12XInner>,
        job: GpuCompletionJob,
    ) -> Option<GpuCompletionJob> {
        let Ok(mut worker) = self.worker.lock() else {
            return Some(job);
        };
        let Ok(mut state) = self.queue.0.lock() else {
            return Some(job);
        };
        if state.shutdown {
            return None;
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
                    return Some(job);
                }
            }
        }
        state.jobs.push_back(job);
        self.queue.1.notify_one();
        None
    }

    pub(crate) fn shutdown(&self) {
        let handle = {
            let Ok(mut worker) = self.worker.lock() else {
                if let Ok(mut state) = self.queue.0.lock() {
                    state.shutdown = true;
                    self.queue.1.notify_all();
                }
                return;
            };
            if let Ok(mut state) = self.queue.0.lock() {
                state.shutdown = true;
                self.queue.1.notify_all();
            }
            worker.take()
        };
        if let Some(handle) = handle
            && handle.thread().id() != thread::current().id()
            && let Err(err) = handle.join()
        {
            eprintln!("uvr-hle-d3d12x: fence completion worker thread panicked: {err:?}");
        }
    }
}

fn log_ticket_wait_failure(action: &GpuCompletionAction, phase: &str, err: &GfxError) {
    match action {
        GpuCompletionAction::SignalFence { fence_handle, .. } => {
            eprintln!("uvr-hle-d3d12x: fence 0x{fence_handle:x} GPU ticket {phase} failed: {err}");
        }
        GpuCompletionAction::WriteValues(writes) => {
            eprintln!(
                "uvr-hle-d3d12x: WriteValue ({} pending) GPU ticket {phase} failed: {err}",
                writes.len()
            );
        }
    }
}

fn wait_for_gpu_tickets(
    gpu_dev: &Arc<dyn GraphicsDevice>,
    tickets: &[SubmissionTicket],
    action: &GpuCompletionAction,
) -> bool {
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
        GpuCompletionAction::WriteValues(writes) => {
            if completed {
                apply_value_writes(&writes);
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

        let completed = wait_for_gpu_tickets(&job.gpu_dev, &job.tickets, &job.action);
        if queue.0.lock().is_ok_and(|state| state.shutdown) {
            return;
        }
        let Some(inner) = weak_inner.upgrade() else {
            return;
        };
        apply_gpu_completion(&inner, job.action, completed);
    }
}
