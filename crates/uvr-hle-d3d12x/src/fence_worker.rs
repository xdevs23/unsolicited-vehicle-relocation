// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use uvr_actor::{Actor, ActorHandle, Flow, Intake, OnceInit, SendError, WaitError, spawn};
use uvr_gfx_core::{GfxError, GraphicsDevice, SubmissionTicket};

use crate::fence_com::apply_completed_gpu_signal;
use crate::queue_write_value::{PendingValueWrite, apply_value_writes};
use crate::state::D3D12XInner;
use crate::state_services::FenceSyncFlags;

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

enum EnqueueOutcome {
    Enqueued(Option<u64>),
    Shutdown,
    ShutdownAdvanced,
    Fallback(GpuCompletionJob),
}

struct FenceWorkerActor {
    weak_inner: Weak<D3D12XInner>,
    fence_sync: FenceSyncFlags,
}

impl Actor for FenceWorkerActor {
    type Message = GpuCompletionJob;

    fn handle(&mut self, job: Self::Message) -> Flow {
        if self.fence_sync.is_shut_down() {
            return Flow::Stop;
        }
        let completed = wait_for_gpu_tickets(job.gpu_dev.as_ref(), &job.tickets, &job.action);
        if self.fence_sync.is_shut_down() {
            return Flow::Stop;
        }
        let Some(inner) = self.weak_inner.upgrade() else {
            return Flow::Stop;
        };
        apply_gpu_completion(&inner, job.action, completed);
        Flow::Continue
    }
}

pub(crate) struct GpuFenceCompletionWorker {
    actor: OnceInit<ActorHandle<GpuCompletionJob>>,
    next_write_seq: AtomicU64,
    fence_sync: FenceSyncFlags,
}

impl GpuFenceCompletionWorker {
    #[must_use]
    pub(crate) fn new(fence_sync: FenceSyncFlags) -> Self {
        Self {
            actor: OnceInit::new(),
            next_write_seq: AtomicU64::new(0),
            fence_sync,
        }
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
            EnqueueOutcome::ShutdownAdvanced => {
                inner.notify_fences();
                None
            }
            EnqueueOutcome::Fallback(fallback) => {
                run_fallback(inner, fallback);
                None
            }
        }
    }

    fn enqueue_on_handle(
        &self,
        handle: &ActorHandle<GpuCompletionJob>,
        mut job: GpuCompletionJob,
    ) -> EnqueueOutcome {
        let write_seq = match job.action {
            GpuCompletionAction::WriteValues { ref mut seq, .. } => {
                let assigned = self.next_write_seq.fetch_add(1, Ordering::AcqRel) + 1;
                *seq = assigned;
                Some(assigned)
            }
            GpuCompletionAction::SignalFence { .. } => None,
        };
        match handle.tell(job) {
            Ok(()) => EnqueueOutcome::Enqueued(write_seq),
            Err(SendError::ActorStopped(_)) => {
                if let Some(assigned) = write_seq
                    && self.fence_sync.mark_write_values_completed(assigned)
                {
                    return EnqueueOutcome::ShutdownAdvanced;
                }
                EnqueueOutcome::Shutdown
            }
            Err(SendError::Full(returned) | SendError::SelfCall(returned)) => {
                EnqueueOutcome::Fallback(returned)
            }
        }
    }

    fn try_enqueue(&self, inner: &Arc<D3D12XInner>, job: GpuCompletionJob) -> EnqueueOutcome {
        if self.fence_sync.is_shut_down() {
            return EnqueueOutcome::Shutdown;
        }
        let handle = match self.actor.get_or_try_init(|| {
            let actor = FenceWorkerActor {
                weak_inner: Arc::downgrade(inner),
                fence_sync: self.fence_sync.clone(),
            };
            spawn("uvr-d3d12-fence", Intake::unbounded(), actor)
        }) {
            Ok(handle) => handle,
            Err(err) => {
                eprintln!(
                    "uvr-hle-d3d12x: failed to spawn fence worker actor ({err}); waiting inline"
                );
                return EnqueueOutcome::Fallback(job);
            }
        };
        if self.fence_sync.is_shut_down() {
            handle.stop();
            if let Err(err) = handle.wait_stopped()
                && !matches!(err, WaitError::SelfCall)
            {
                eprintln!("uvr-hle-d3d12x: fence worker actor shutdown wait failed: {err}");
            }
            return EnqueueOutcome::Shutdown;
        }
        self.enqueue_on_handle(handle, job)
    }

    pub(crate) fn shutdown(&self, on_first_shutdown: impl FnOnce()) {
        let first_shutdown = self.fence_sync.mark_shut_down();
        if let Some(handle) = self.actor.get() {
            handle.stop();
        }
        if first_shutdown {
            on_first_shutdown();
        }
        if let Some(handle) = self.actor.get()
            && let Err(err) = handle.wait_stopped()
            && !matches!(err, WaitError::SelfCall)
        {
            eprintln!("uvr-hle-d3d12x: fence worker actor shutdown wait failed: {err}");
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
                apply_value_writes(inner, &writes);
            }
            if inner.mark_write_values_completed(seq) {
                inner.notify_fences();
            }
        }
    }
}
