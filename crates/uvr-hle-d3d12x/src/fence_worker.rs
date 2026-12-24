// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use uvr_actor::{
    Actor, ActorHandle, AskError, Flow, Intake, OnceInit, ReplyReceiver, ReplySender, SendError,
    WaitError, reply_channel, spawn,
};
use uvr_gfx_core::{GfxError, GraphicsDevice, SubmissionTicket};

use crate::fence_com::apply_completed_gpu_signal;
use crate::queue_write_value::ValueWriteBatch;
use crate::state::D3D12XInner;
use crate::state_services::FenceSyncFlags;

enum GpuCompletionAction {
    SignalFence { fence_handle: u64, sig_val: u64 },
    WriteValues { seq: u64, batch: ValueWriteBatch },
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

enum WriteSeqWaiterMsg {
    Register {
        target_seq: u64,
        reply: ReplySender<Option<ReplyReceiver<()>>>,
    },
    Notify,
}

struct WriteSeqWaiterActor {
    fence_sync: FenceSyncFlags,
    waiters: Vec<(u64, ReplySender<()>)>,
}

impl WriteSeqWaiterActor {
    fn flush_ready(&mut self) {
        if self.waiters.is_empty() {
            return;
        }
        let shut_down = self.fence_sync.is_shut_down();
        let completed = self.fence_sync.completed_write_seq();
        let existing = std::mem::take(&mut self.waiters);
        for (target_seq, reply) in existing {
            if shut_down || completed >= target_seq {
                reply.send(());
            } else {
                self.waiters.push((target_seq, reply));
            }
        }
    }
}

impl Actor for WriteSeqWaiterActor {
    type Message = WriteSeqWaiterMsg;

    fn handle(&mut self, msg: Self::Message) -> Flow {
        match msg {
            WriteSeqWaiterMsg::Register { target_seq, reply } => {
                if self.fence_sync.is_shut_down()
                    || !self.fence_sync.has_pending_write_values(target_seq)
                {
                    reply.send(None);
                } else {
                    let (tx, rx) = reply_channel();
                    self.waiters.push((target_seq, tx));
                    reply.send(Some(rx));
                }
            }
            WriteSeqWaiterMsg::Notify => {
                self.flush_ready();
                if self.fence_sync.is_shut_down() {
                    return Flow::Stop;
                }
            }
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        self.waiters.clear();
    }
}

fn wait_actor_stopped<M: Send + 'static>(handle: &ActorHandle<M>, label: &str) {
    if let Err(err) = handle.wait_stopped()
        && !matches!(err, WaitError::SelfCall)
    {
        eprintln!("uvr-hle-d3d12x: {label} actor shutdown wait failed: {err}");
    }
}

pub(crate) struct GpuFenceCompletionWorker {
    actor: OnceInit<ActorHandle<GpuCompletionJob>>,
    write_waiter: OnceInit<ActorHandle<WriteSeqWaiterMsg>>,
    next_write_seq: AtomicU64,
    fence_sync: FenceSyncFlags,
}

impl GpuFenceCompletionWorker {
    #[must_use]
    pub(crate) fn new(fence_sync: FenceSyncFlags) -> Self {
        Self {
            actor: OnceInit::new(),
            write_waiter: OnceInit::new(),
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
        batch: ValueWriteBatch,
    ) -> Option<u64> {
        match self.try_enqueue(
            inner,
            GpuCompletionJob {
                gpu_dev,
                tickets,
                action: GpuCompletionAction::WriteValues { seq: 0, batch },
            },
        ) {
            EnqueueOutcome::Enqueued(seq) => seq,
            EnqueueOutcome::Shutdown => None,
            EnqueueOutcome::ShutdownAdvanced => {
                self.notify_write_seq_waiters();
                inner.notify_fences();
                None
            }
            EnqueueOutcome::Fallback(fallback) => {
                run_fallback(inner, fallback);
                None
            }
        }
    }

    pub(crate) fn notify_write_seq_waiters(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if let Some(handle) = self.write_waiter.get()
            && let Err(err) = handle.tell(WriteSeqWaiterMsg::Notify)
            && !matches!(err, SendError::ActorStopped(_))
        {
            eprintln!("uvr-hle-d3d12x: failed notifying WriteValue waiters: {err}");
        }
    }

    #[must_use]
    pub(crate) fn register_write_seq_wait(&self, target_seq: u64) -> Option<ReplyReceiver<()>> {
        if target_seq == 0 || !self.fence_sync.has_pending_write_values(target_seq) {
            return None;
        }
        if self.fence_sync.is_shut_down() {
            return None;
        }
        let handle = match self.write_waiter.get_or_try_init(|| {
            let actor = WriteSeqWaiterActor {
                fence_sync: self.fence_sync.clone(),
                waiters: Vec::new(),
            };
            spawn("uvr-d3d12-write-wait", Intake::unbounded(), actor)
        }) {
            Ok(handle) => handle,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: failed to spawn WriteValue waiter actor: {err}");
                return None;
            }
        };
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.fence_sync.is_shut_down() {
            handle.stop();
            wait_actor_stopped(handle, "WriteValue waiter");
            return None;
        }
        if !self.fence_sync.has_pending_write_values(target_seq) {
            return None;
        }
        match handle.ask(|reply| WriteSeqWaiterMsg::Register { target_seq, reply }) {
            Ok(waiter) => waiter,
            Err(AskError::ActorStopped) => None,
            Err(err) => {
                eprintln!(
                    "uvr-hle-d3d12x: failed registering WriteValue wait for seq {target_seq}: {err}"
                );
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
            wait_actor_stopped(handle, "fence worker");
            return EnqueueOutcome::Shutdown;
        }
        self.enqueue_on_handle(handle, job)
    }

    pub(crate) fn shutdown(&self, on_first_shutdown: impl FnOnce()) {
        let first_shutdown = self.fence_sync.mark_shut_down();
        std::sync::atomic::fence(Ordering::SeqCst);
        if let Some(handle) = self.actor.get() {
            handle.stop();
        }
        if let Some(handle) = self.write_waiter.get() {
            handle.stop();
        }
        if first_shutdown {
            on_first_shutdown();
        }
        if let Some(handle) = self.actor.get() {
            wait_actor_stopped(handle, "fence worker");
        }
        if let Some(handle) = self.write_waiter.get() {
            wait_actor_stopped(handle, "WriteValue waiter");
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
        GpuCompletionAction::WriteValues { batch, .. } => {
            eprintln!(
                "uvr-hle-d3d12x: WriteValue ({} pending) GPU ticket {phase} failed: {err}",
                batch.writes.len()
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
        GpuCompletionAction::WriteValues { seq, batch } => {
            if completed {
                inner.land_value_writes(&batch);
            } else {
                inner.queue_waits.retire_writes(batch.publication);
            }
            if inner.mark_write_values_completed(seq) {
                inner.notify_fences();
            }
        }
    }
}
