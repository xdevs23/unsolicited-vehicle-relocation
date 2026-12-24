// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use uvr_actor::{ActorHandle, ReplySender, WeakReactorHandle};

use crate::in_flight_writes::{WritePublication, WritePublicationId};
use crate::queue_batch::CommandBatch;
use crate::queue_op::{FencePoint, QueueOp};

pub(crate) type WeakSchedulerHandle = WeakReactorHandle<SchedulerMsg>;

pub(crate) enum SchedulerMsg {
    Admit {
        queue: u64,
        op: QueueOp,
        reply: ReplySender<Option<QueueOp>>,
    },
    Complete {
        queue: u64,
    },
    Requeue {
        queue: u64,
        batch: Box<CommandBatch>,
    },
    Resume {
        queue: u64,
        batch: Box<CommandBatch>,
        reply: ReplySender<Option<Box<CommandBatch>>>,
    },
    Publish(WritePublication),
    BeginLanding {
        id: WritePublicationId,
        reply: ReplySender<()>,
    },
    Retire(WritePublicationId),
    NoteUnresolvedFenceWait {
        queue: u64,
        point: FencePoint,
    },
    Recheck,
    ReleaseQueue {
        queue: u64,
        reply: ReplySender<Vec<ActorHandle<QueueOp>>>,
    },
    Shutdown {
        reply: ReplySender<Vec<ActorHandle<QueueOp>>>,
    },
}

pub(crate) enum LaneActivity {
    Idle,
    Running { signals: Option<FencePoint> },
}

pub(crate) struct QueueLane {
    pub(crate) pending: VecDeque<QueueOp>,
    pub(crate) activity: LaneActivity,
    pub(crate) worker: Option<ActorHandle<QueueOp>>,
    pub(crate) closing_reply: Option<ReplySender<Vec<ActorHandle<QueueOp>>>>,
}

impl QueueLane {
    pub(crate) const fn new() -> Self {
        Self {
            pending: VecDeque::new(),
            activity: LaneActivity::Idle,
            worker: None,
            closing_reply: None,
        }
    }

    pub(crate) const fn is_idle(&self) -> bool {
        matches!(self.activity, LaneActivity::Idle)
    }

    pub(crate) fn is_active(&self) -> bool {
        !self.is_idle() || !self.pending.is_empty() || self.closing_reply.is_some()
    }

    pub(crate) fn start(&mut self, op: &QueueOp) {
        let signals = match op {
            QueueOp::Signal(point) => Some(*point),
            _ => None,
        };
        self.activity = LaneActivity::Running { signals };
    }

    pub(crate) fn will_signal(&self, awaited: FencePoint) -> bool {
        let running = match self.activity {
            LaneActivity::Running { signals } => signals,
            LaneActivity::Idle => None,
        };
        self.pending
            .iter()
            .filter_map(|op| match op {
                QueueOp::Signal(point) => Some(*point),
                _ => None,
            })
            .chain(running)
            .any(|point| point.fence == awaited.fence && point.value >= awaited.value)
    }

    pub(crate) fn has_readable_live_memory_wait(&self) -> bool {
        self.is_idle()
            && matches!(
                self.pending.front(),
                Some(QueueOp::Execute(batch)) if batch.has_readable_live_memory_wait()
            )
    }
}
