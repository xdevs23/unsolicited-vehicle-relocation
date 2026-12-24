// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};

use uvr_actor::{
    ActorHandle, AskError, Intake, OnceInit, ReactorHandle, SendError, SpawnError, WaitError,
    spawn_reactor_with_weak,
};
use uvr_gfx_core::SubmissionTicket;

use crate::error::D3D12XError;
use crate::in_flight_writes::{WriteLanding, WritePublication, WritePublicationId};
use crate::queue_batch::CommandBatch;
use crate::queue_op::{FencePoint, QueueOp};
use crate::queue_scheduler_actor::QueueSchedulerActor;
use crate::queue_scheduler_lane::{SchedulerMsg, WeakSchedulerHandle};
use crate::queue_scheduler_wake::EventFdWaker;
use crate::queue_write_value::PendingValueWrite;
use crate::state::{D3D12XInner, RecordedCmdOp};

#[derive(Clone, Default)]
pub(crate) struct ExternalWaitFlag {
    armed: Arc<AtomicBool>,
    recheck_queued: Arc<AtomicBool>,
}

impl ExternalWaitFlag {
    pub(crate) fn arm(&self) {
        self.armed.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
    }

    pub(crate) fn disarm(&self) {
        self.armed.store(false, Ordering::Release);
    }

    pub(crate) fn clear_recheck_queued(&self) {
        self.recheck_queued.store(false, Ordering::SeqCst);
    }

    fn take_recheck_if_armed(&self) -> bool {
        fence(Ordering::SeqCst);
        self.armed.load(Ordering::Acquire) && !self.recheck_queued.swap(true, Ordering::SeqCst)
    }
}

pub(crate) struct QueueTurn {
    scheduler: Option<WeakSchedulerHandle>,
    queue: u64,
}

impl QueueTurn {
    pub(crate) const fn new(scheduler: WeakSchedulerHandle, queue: u64) -> Self {
        Self {
            scheduler: Some(scheduler),
            queue,
        }
    }

    pub(crate) fn resume(mut self, batch: Box<CommandBatch>) -> Option<(Self, Box<CommandBatch>)> {
        let scheduler = self.scheduler.take()?;
        let queue = self.queue;
        let next = scheduler.upgrade()?.ask(|reply| SchedulerMsg::Resume {
            queue,
            batch,
            reply,
        });
        match next {
            Ok(Some(batch)) => Some((Self::new(scheduler, queue), batch)),
            Ok(None) | Err(AskError::ActorStopped) => None,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: failed resuming queue 0x{queue:x}: {err}");
                None
            }
        }
    }

    pub(crate) fn requeue(mut self, batch: Box<CommandBatch>) {
        if let Some(scheduler) = self.scheduler.take() {
            tell_scheduler(
                &scheduler,
                SchedulerMsg::Requeue {
                    queue: self.queue,
                    batch,
                },
            );
        }
    }
}

impl Drop for QueueTurn {
    fn drop(&mut self) {
        if let Some(scheduler) = self.scheduler.take() {
            tell_scheduler(&scheduler, SchedulerMsg::Complete { queue: self.queue });
        }
    }
}

fn tell_scheduler(scheduler: &WeakSchedulerHandle, msg: SchedulerMsg) {
    if let Err(err) = scheduler.tell(msg)
        && !matches!(err, SendError::ActorStopped(_))
    {
        eprintln!("uvr-hle-d3d12x: failed notifying queue scheduler: {err}");
    }
}

pub(crate) struct StoppingQueueWorkers(Vec<ActorHandle<QueueOp>>);

impl StoppingQueueWorkers {
    pub(crate) fn wait(self) {
        for worker in self.0 {
            worker.stop();
            if let Err(err) = worker.wait_stopped()
                && !matches!(err, WaitError::SelfCall)
            {
                eprintln!("uvr-hle-d3d12x: queue worker shutdown wait failed: {err}");
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct QueueWaitScheduler {
    actor: OnceInit<ReactorHandle<SchedulerMsg>>,
    external_waits: ExternalWaitFlag,
    active_lanes: Arc<AtomicUsize>,
    next_publication: AtomicU64,
}

impl QueueWaitScheduler {
    fn started(
        &self,
        inner: &Arc<D3D12XInner>,
    ) -> Result<&ReactorHandle<SchedulerMsg>, D3D12XError> {
        self.actor
            .get_or_try_init(|| {
                let waker =
                    EventFdWaker::new().map_err(|source| SpawnError::ThreadSpawn { source })?;
                let weak_inner = Arc::downgrade(inner);
                let fast_views = inner.tables.fast_views().clone();
                let external_waits = self.external_waits.clone();
                let active_lanes = Arc::clone(&self.active_lanes);
                spawn_reactor_with_weak("uvr-d3d12-sched", Intake::unbounded(), move |weak_self| {
                    QueueSchedulerActor::new(
                        waker,
                        weak_inner,
                        weak_self,
                        fast_views,
                        external_waits,
                        active_lanes,
                    )
                })
            })
            .map_err(D3D12XError::ActorSpawn)
    }

    fn tell_if_started(&self, msg: SchedulerMsg) {
        if let Some(handle) = self.actor.get() {
            tell_scheduler(&handle.downgrade(), msg);
        }
    }

    #[must_use]
    pub(crate) fn active_lane_count(&self) -> usize {
        self.active_lanes.load(Ordering::Acquire)
    }

    #[must_use]
    pub(crate) fn can_run_inline(&self, op: &QueueOp) -> bool {
        self.active_lane_count() == 0 && !op.needs_scheduler()
    }

    pub(crate) fn admit(
        &self,
        inner: &Arc<D3D12XInner>,
        queue: u64,
        op: QueueOp,
    ) -> Result<Option<(QueueTurn, QueueOp)>, D3D12XError> {
        let handle = self.started(inner)?;
        let admitted = handle.ask(|reply| SchedulerMsg::Admit { queue, op, reply })?;
        Ok(admitted.map(|op| (QueueTurn::new(handle.downgrade(), queue), op)))
    }

    pub(crate) fn publish_pending_writes(
        &self,
        inner: &Arc<D3D12XInner>,
        queue: u64,
        pending: &[PendingValueWrite],
        ticket: Option<SubmissionTicket>,
    ) -> Option<WritePublicationId> {
        let writes = WritePublication::collect_pending(pending);
        if writes.is_empty() {
            return None;
        }
        let handle = match self.started(inner) {
            Ok(handle) => handle,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: failed publishing GPU memory writes: {err}");
                return None;
            }
        };
        let id = WritePublicationId(self.next_publication.fetch_add(1, Ordering::Relaxed));
        tell_scheduler(
            &handle.downgrade(),
            SchedulerMsg::Publish(WritePublication {
                queue,
                ticket,
                landing: WriteLanding::GuestMemory(id),
                writes,
            }),
        );
        Some(id)
    }

    pub(crate) fn publish_tracked_writes(
        &self,
        inner: &Arc<D3D12XInner>,
        queue: u64,
        recorded_ops: &[RecordedCmdOp],
        ticket: Option<SubmissionTicket>,
    ) {
        let writes = WritePublication::collect_tracked(recorded_ops);
        if writes.is_empty() {
            return;
        }
        let handle = match self.started(inner) {
            Ok(handle) => handle,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: failed publishing GPU memory writes: {err}");
                return;
            }
        };
        tell_scheduler(
            &handle.downgrade(),
            SchedulerMsg::Publish(WritePublication {
                queue,
                ticket,
                landing: WriteLanding::TrackedOnly,
                writes,
            }),
        );
    }

    pub(crate) fn begin_landing_writes(&self, publication: Option<WritePublicationId>) {
        let Some(id) = publication else {
            return;
        };
        let Some(handle) = self.actor.get() else {
            return;
        };
        if let Err(err) = handle.ask(|reply| SchedulerMsg::BeginLanding { id, reply })
            && !matches!(err, AskError::ActorStopped | AskError::SelfCall)
        {
            eprintln!("uvr-hle-d3d12x: failed beginning GPU write landing: {err}");
        }
    }

    pub(crate) fn retire_writes(&self, publication: Option<WritePublicationId>) {
        if let Some(id) = publication {
            self.tell_if_started(SchedulerMsg::Retire(id));
        }
    }

    pub(crate) fn note_unresolved_fence_wait(
        &self,
        inner: &Arc<D3D12XInner>,
        queue: u64,
        point: FencePoint,
    ) {
        let handle = match self.started(inner) {
            Ok(handle) => handle,
            Err(err) => {
                eprintln!("uvr-hle-d3d12x: failed noting unresolved fence wait: {err}");
                return;
            }
        };
        tell_scheduler(
            &handle.downgrade(),
            SchedulerMsg::NoteUnresolvedFenceWait { queue, point },
        );
    }

    pub(crate) fn recheck_external_waits(&self) {
        if self.external_waits.take_recheck_if_armed() {
            self.tell_if_started(SchedulerMsg::Recheck);
        }
    }

    pub(crate) fn release_queue(&self, queue: u64) {
        self.stop_workers(|reply| SchedulerMsg::ReleaseQueue { queue, reply })
            .wait();
    }

    pub(crate) fn begin_shutdown(&self) -> StoppingQueueWorkers {
        let workers = self.stop_workers(|reply| SchedulerMsg::Shutdown { reply });
        if let Some(handle) = self.actor.get()
            && let Err(err) = handle.stop_and_wait()
            && !matches!(err, WaitError::SelfCall)
        {
            eprintln!("uvr-hle-d3d12x: queue scheduler shutdown wait failed: {err}");
        }
        workers
    }

    fn stop_workers(
        &self,
        build: impl FnOnce(uvr_actor::ReplySender<Vec<ActorHandle<QueueOp>>>) -> SchedulerMsg,
    ) -> StoppingQueueWorkers {
        let Some(handle) = self.actor.get() else {
            return StoppingQueueWorkers(Vec::new());
        };
        StoppingQueueWorkers(handle.ask(build).unwrap_or_else(|err| {
            if !matches!(err, AskError::ActorStopped) {
                eprintln!("uvr-hle-d3d12x: failed stopping queue workers: {err}");
            }
            Vec::new()
        }))
    }
}
