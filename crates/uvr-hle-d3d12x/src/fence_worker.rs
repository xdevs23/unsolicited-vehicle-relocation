// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};

use uvr_gfx_core::{GraphicsDevice, SubmissionTicket};

use crate::fence_com::{
    apply_completed_gpu_signal, complete_gpu_signal_and_notify, wait_for_gpu_ticket,
};
use crate::state::D3D12XInner;

struct GpuFenceJob {
    fence_handle: u64,
    gpu_dev: Arc<dyn GraphicsDevice>,
    sig_val: u64,
    ticket: SubmissionTicket,
}

struct FenceWorkerQueue {
    jobs: VecDeque<GpuFenceJob>,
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

    pub(crate) fn enqueue(
        &self,
        inner: &Arc<D3D12XInner>,
        fence_handle: u64,
        gpu_dev: Arc<dyn GraphicsDevice>,
        sig_val: u64,
        ticket: SubmissionTicket,
    ) {
        let job = GpuFenceJob {
            fence_handle,
            gpu_dev,
            sig_val,
            ticket,
        };
        if let Some(fallback) = self.try_enqueue(inner, job) {
            complete_gpu_signal_and_notify(
                inner,
                fallback.fence_handle,
                &fallback.gpu_dev,
                fallback.sig_val,
                fallback.ticket,
            );
        }
    }

    fn try_enqueue(&self, inner: &Arc<D3D12XInner>, job: GpuFenceJob) -> Option<GpuFenceJob> {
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

        let completed = wait_for_gpu_ticket(job.fence_handle, &job.gpu_dev, job.ticket);
        let Some(inner) = weak_inner.upgrade() else {
            return;
        };
        if completed {
            apply_completed_gpu_signal(&inner, job.fence_handle, job.sig_val);
        } else {
            inner.notify_fences();
        }
    }
}
