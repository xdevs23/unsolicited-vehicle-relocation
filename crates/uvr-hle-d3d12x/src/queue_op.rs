// SPDX-License-Identifier: MIT

use std::sync::{Arc, Weak};

use uvr_actor::{Actor, Flow};
use uvr_runtime_core::ComCallOutcome;

use crate::error::HRESULT_S_OK;
use crate::fence_cascade::dispatch_fence_effects;
use crate::object_com::{com_err, com_ok};
use crate::queue_batch::CommandBatch;
use crate::queue_page_mappings::PageMappingCopy;
use crate::queue_present::{PresentRequest, queue_present_x};
use crate::queue_scheduler::QueueTurn;
use crate::queue_scheduler_lane::WeakSchedulerHandle;
use crate::queue_submit_stages::GpuWorkInflightGuard;
use crate::state::D3D12XInner;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FencePoint {
    pub(crate) fence: u64,
    pub(crate) value: u64,
}

pub(crate) enum QueueOp {
    Execute(Box<CommandBatch>),
    Signal(FencePoint),
    Wait(FencePoint),
    Present(PresentRequest),
    CopyPageMappings(Box<PageMappingCopy>),
}

enum QueueOpProgress {
    Finished(ComCallOutcome),
    SegmentDone(Box<CommandBatch>),
}

impl QueueOp {
    const fn api_name(&self) -> &'static str {
        match self {
            Self::Execute(_) => "ExecuteCommandLists",
            Self::Signal(_) => "Signal",
            Self::Wait(_) => "Wait",
            Self::Present(_) => "PresentX",
            Self::CopyPageMappings(_) => "CopyPageMappingsBatchX",
        }
    }

    pub(crate) fn needs_scheduler(&self) -> bool {
        match self {
            Self::Execute(batch) => batch.has_any_memory_wait(),
            Self::Signal(_) | Self::Wait(_) | Self::Present(_) | Self::CopyPageMappings(_) => false,
        }
    }

    fn advance(self, inner: &Arc<D3D12XInner>, queue: u64) -> QueueOpProgress {
        let outcome = match self {
            Self::Execute(mut batch) => {
                batch.run_next_segment(inner, queue);
                if !batch.is_finished() {
                    return QueueOpProgress::SegmentDone(batch);
                }
                batch.finish(inner, queue)
            }
            Self::Signal(point) => {
                match inner.tables.queue_signal(queue, point.fence, point.value) {
                    Ok(Ok(effects)) => {
                        dispatch_fence_effects(inner, effects);
                        com_ok(HRESULT_S_OK)
                    }
                    Ok(Err(outcome)) => outcome,
                    Err(err) => com_err(&err),
                }
            }
            Self::Wait(point) => inner
                .tables
                .queue_wait(queue, point.fence, point.value)
                .unwrap_or_else(|err| com_err(&err)),
            Self::Present(request) => queue_present_x(inner, queue, request),
            Self::CopyPageMappings(copy) => copy.run(inner),
        };
        QueueOpProgress::Finished(outcome)
    }
}

fn submit_scheduled_op(inner: &Arc<D3D12XInner>, queue: u64, op: QueueOp) -> ComCallOutcome {
    let (mut turn, mut op) = match inner.queue_waits.admit(inner, queue, op) {
        Ok(Some(admitted)) => admitted,
        Ok(None) => return com_ok(HRESULT_S_OK),
        Err(err) => return com_err(&err),
    };
    loop {
        match op.advance(inner, queue) {
            QueueOpProgress::Finished(outcome) => {
                drop(turn);
                return outcome;
            }
            QueueOpProgress::SegmentDone(batch) => match turn.resume(batch) {
                Some((next_turn, next_batch)) => {
                    turn = next_turn;
                    op = QueueOp::Execute(next_batch);
                }
                None => return com_ok(HRESULT_S_OK),
            },
        }
    }
}

pub(crate) fn submit_queue_op(inner: &Arc<D3D12XInner>, queue: u64, op: QueueOp) -> ComCallOutcome {
    if inner.queue_waits.can_run_inline(&op) {
        if let QueueOp::Wait(point) = op
            && inner
                .tables
                .fast_views()
                .fence(point.fence)
                .is_some_and(|fence| !fence.has_registered(point.value))
        {
            inner
                .queue_waits
                .note_unresolved_fence_wait(inner, queue, point);
        }
        return match op.advance(inner, queue) {
            QueueOpProgress::Finished(outcome) => outcome,
            QueueOpProgress::SegmentDone(batch) => {
                submit_scheduled_op(inner, queue, QueueOp::Execute(batch))
            }
        };
    }
    submit_scheduled_op(inner, queue, op)
}

pub(crate) struct QueueWorker {
    queue: u64,
    weak_inner: Weak<D3D12XInner>,
    scheduler: WeakSchedulerHandle,
}

impl QueueWorker {
    pub(crate) const fn new(
        queue: u64,
        weak_inner: Weak<D3D12XInner>,
        scheduler: WeakSchedulerHandle,
    ) -> Self {
        Self {
            queue,
            weak_inner,
            scheduler,
        }
    }

    pub(crate) fn run(&self, op: QueueOp) {
        let turn = QueueTurn::new(self.scheduler.clone(), self.queue);
        let Some(inner) = self.weak_inner.upgrade() else {
            return;
        };
        let api_name = op.api_name();
        let gpu_work =
            matches!(op, QueueOp::Execute(_)).then(|| GpuWorkInflightGuard::enter(&inner));
        let progress = op.advance(&inner, self.queue);
        drop(gpu_work);
        match progress {
            QueueOpProgress::Finished(outcome) => {
                if outcome.return_value != HRESULT_S_OK {
                    eprintln!(
                        "uvr-hle-d3d12x: deferred {api_name} failed on queue 0x{:x}: hr=0x{:x}",
                        self.queue, outcome.return_value
                    );
                }
            }
            QueueOpProgress::SegmentDone(batch) => turn.requeue(batch),
        }
    }
}

impl Actor for QueueWorker {
    type Message = QueueOp;

    fn handle(&mut self, op: Self::Message) -> Flow {
        self.run(op);
        Flow::Continue
    }
}
