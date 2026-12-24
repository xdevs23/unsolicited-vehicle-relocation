// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use uvr_actor::{ActorHandle, Flow, Intake, ReactorBackend, SendError, spawn};

use crate::fast_views::FastTableViews;
use crate::in_flight_writes::InFlightWrites;
use crate::queue_batch::CommandBatch;
use crate::queue_op::{FencePoint, QueueOp, QueueWorker};
use crate::queue_scheduler::ExternalWaitFlag;
use crate::queue_scheduler_lane::{LaneActivity, QueueLane, SchedulerMsg, WeakSchedulerHandle};
use crate::queue_scheduler_wake::EventFdWaker;
use crate::state::D3D12XInner;

const LIVE_MEMORY_POLL_INTERVAL: Duration = Duration::from_millis(1);

pub(crate) struct QueueSchedulerActor {
    waker: EventFdWaker,
    weak_inner: Weak<D3D12XInner>,
    weak_self: WeakSchedulerHandle,
    fast_views: FastTableViews,
    external_waits: ExternalWaitFlag,
    active_lanes: Arc<AtomicUsize>,
    lanes: BTreeMap<u64, QueueLane>,
    unresolved_fence_waits: BTreeMap<u64, Vec<FencePoint>>,
    pump_queues: Vec<u64>,
    writes: InFlightWrites,
}

impl QueueSchedulerActor {
    pub(crate) fn new(
        waker: EventFdWaker,
        weak_inner: Weak<D3D12XInner>,
        weak_self: WeakSchedulerHandle,
        fast_views: FastTableViews,
        external_waits: ExternalWaitFlag,
        active_lanes: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            waker,
            weak_inner,
            weak_self,
            fast_views,
            external_waits,
            active_lanes,
            lanes: BTreeMap::new(),
            unresolved_fence_waits: BTreeMap::new(),
            pump_queues: Vec::new(),
            writes: InFlightWrites::default(),
        }
    }

    fn sync_active_lanes(&self) {
        let count = self.lanes.values().filter(|lane| lane.is_active()).count();
        self.active_lanes.store(count, Ordering::Release);
    }

    fn has_readable_live_memory_wait(&self) -> bool {
        self.lanes
            .values()
            .any(QueueLane::has_readable_live_memory_wait)
    }

    fn is_fence_registered(&self, point: FencePoint) -> bool {
        self.fast_views
            .fence(point.fence)
            .is_none_or(|fence| fence.has_registered(point.value))
    }

    fn has_deferred_signal_elsewhere(&self, queue: u64, point: FencePoint) -> bool {
        self.lanes
            .iter()
            .any(|(&other, lane)| other != queue && lane.will_signal(point))
    }

    fn record_unresolved_fence_wait(&mut self, queue: u64, point: FencePoint) {
        if self.is_fence_registered(point) {
            return;
        }
        let fast_views = &self.fast_views;
        let waits = self.unresolved_fence_waits.entry(queue).or_default();
        waits.retain(|&existing| {
            fast_views
                .fence(existing.fence)
                .is_some_and(|fence| !fence.has_registered(existing.value))
        });
        if !waits.contains(&point) {
            waits.push(point);
        }
    }

    fn has_deferred_unresolved_fence_wait(&mut self, queue: u64) -> bool {
        let fast_views = &self.fast_views;
        let Some(waits) = self.unresolved_fence_waits.get_mut(&queue) else {
            return false;
        };
        waits.retain(|&point| {
            fast_views
                .fence(point.fence)
                .is_some_and(|fence| !fence.has_registered(point.value))
        });
        if waits.is_empty() {
            drop(self.unresolved_fence_waits.remove(&queue));
            return false;
        }
        let lanes = &self.lanes;
        waits.iter().any(|&point| {
            lanes
                .iter()
                .any(|(&other, lane)| other != queue && lane.will_signal(point))
        })
    }

    fn any_signaler_can_progress(
        &self,
        queue: u64,
        point: FencePoint,
        visited: &mut Vec<u64>,
    ) -> bool {
        self.lanes.iter().any(|(&other, lane)| {
            other != queue && lane.will_signal(point) && self.lane_can_progress(other, visited)
        })
    }

    fn lane_can_progress(&self, queue: u64, visited: &mut Vec<u64>) -> bool {
        if visited.contains(&queue) {
            return false;
        }
        visited.push(queue);
        let Some(lane) = self.lanes.get(&queue) else {
            return false;
        };
        if !lane.is_idle() {
            return true;
        }
        let Some(head) = lane.pending.front() else {
            return false;
        };
        if let Some(waits) = self.unresolved_fence_waits.get(&queue) {
            let mut blocked_by_unresolved = false;
            let mut signaler_progressing = false;
            for &point in waits {
                if !self.is_fence_registered(point)
                    && self.has_deferred_signal_elsewhere(queue, point)
                {
                    blocked_by_unresolved = true;
                    if self.any_signaler_can_progress(queue, point, visited) {
                        signaler_progressing = true;
                    }
                }
            }
            if blocked_by_unresolved {
                return signaler_progressing;
            }
        }
        match head {
            QueueOp::Execute(batch) => batch
                .front_memory_wait()
                .is_none_or(|wait| self.writes.has_pending_landing_for(wait)),
            QueueOp::Wait(point) => {
                self.is_fence_registered(*point)
                    || self.any_signaler_can_progress(queue, *point, visited)
            }
            QueueOp::Signal(_) | QueueOp::Present(_) | QueueOp::CopyPageMappings(_) => false,
        }
    }

    fn closing_lane_can_progress(&self, queue: u64) -> bool {
        let mut visited = Vec::new();
        self.lane_can_progress(queue, &mut visited)
    }

    fn is_ready(&mut self, queue: u64, op: &mut QueueOp) -> bool {
        if self.has_deferred_unresolved_fence_wait(queue) {
            self.external_waits.arm();
            return false;
        }
        match op {
            QueueOp::Execute(batch) => {
                if !batch.awaits_memory() {
                    return true;
                }
                self.external_waits.arm();
                batch.resolve_memory_waits(|wait, guest_value| {
                    self.writes.resolve(queue, wait, guest_value)
                })
            }
            QueueOp::Wait(point) => {
                if !self.has_deferred_signal_elsewhere(queue, *point) {
                    return true;
                }
                self.external_waits.arm();
                self.is_fence_registered(*point)
            }
            QueueOp::Signal(_) | QueueOp::Present(_) | QueueOp::CopyPageMappings(_) => true,
        }
    }

    fn take_ready(&mut self, queue: u64) -> Option<QueueOp> {
        let lane = self.lanes.get_mut(&queue).filter(|lane| lane.is_idle())?;
        let mut op = lane.pending.pop_front()?;
        let ready = self.is_ready(queue, &mut op);
        let lane = self.lanes.get_mut(&queue)?;
        if !ready {
            lane.pending.push_front(op);
            return None;
        }
        lane.start(&op);
        if let QueueOp::Wait(point) = op {
            self.record_unresolved_fence_wait(queue, point);
        }
        Some(op)
    }

    fn defer_to_worker(&mut self, queue: u64, op: QueueOp) {
        let Some(lane) = self.lanes.get_mut(&queue) else {
            return;
        };
        let new_worker =
            || QueueWorker::new(queue, self.weak_inner.clone(), self.weak_self.clone());
        if lane.worker.as_ref().is_none_or(ActorHandle::is_closed) {
            lane.worker = match spawn("uvr-d3d12-queue", Intake::unbounded(), new_worker()) {
                Ok(handle) => Some(handle),
                Err(err) => {
                    eprintln!(
                        "uvr-hle-d3d12x: failed to spawn queue worker ({err}); running inline"
                    );
                    None
                }
            };
        }
        let Some(worker) = &lane.worker else {
            new_worker().run(op);
            return;
        };
        if let Err(SendError::ActorStopped(op) | SendError::Full(op) | SendError::SelfCall(op)) =
            worker.tell(op)
        {
            new_worker().run(op);
        }
    }

    fn pump(&mut self) {
        if self.lanes.is_empty() {
            self.external_waits.disarm();
            return;
        }
        let mut queues = std::mem::take(&mut self.pump_queues);
        queues.clear();
        queues.extend(self.lanes.keys().copied());
        for &queue in &queues {
            if let Some(op) = self.take_ready(queue) {
                self.defer_to_worker(queue, op);
            }
        }
        self.pump_queues = queues;
        self.lanes
            .retain(|_, lane| lane.is_active() || lane.worker.is_some());
        if !self
            .lanes
            .values()
            .any(|lane| lane.is_idle() && !lane.pending.is_empty())
        {
            self.external_waits.disarm();
        }
    }

    fn finish_closing_lanes(&mut self) -> bool {
        let closing_queues: Vec<u64> = self
            .lanes
            .iter()
            .filter_map(|(&queue, lane)| {
                (lane.closing_reply.is_some() && !self.closing_lane_can_progress(queue))
                    .then_some(queue)
            })
            .collect();
        if closing_queues.is_empty() {
            return false;
        }
        let mut replies = Vec::with_capacity(closing_queues.len());
        for queue in closing_queues {
            drop(self.unresolved_fence_waits.remove(&queue));
            if let Some(mut lane) = self.lanes.remove(&queue) {
                if !lane.pending.is_empty() {
                    eprintln!(
                        "uvr-hle-d3d12x: releasing queue 0x{queue:x} with {} blocked op(s)",
                        lane.pending.len()
                    );
                }
                if let Some(reply) = lane.closing_reply.take() {
                    replies.push((reply, lane.worker.into_iter().collect::<Vec<_>>()));
                }
            }
        }
        self.sync_active_lanes();
        if !self
            .lanes
            .values()
            .any(|lane| lane.is_idle() && !lane.pending.is_empty())
        {
            self.external_waits.disarm();
        }
        for (reply, workers) in replies {
            reply.send(workers);
        }
        true
    }

    fn admit(&mut self, queue: u64, op: QueueOp) -> Option<QueueOp> {
        let lane = self.lanes.entry(queue).or_insert_with(QueueLane::new);
        let is_next = lane.pending.is_empty();
        lane.pending.push_back(op);
        if !is_next {
            return None;
        }
        self.take_ready(queue)
    }

    fn return_batch(&mut self, queue: u64, batch: Box<CommandBatch>) {
        if let Some(lane) = self.lanes.get_mut(&queue) {
            lane.activity = LaneActivity::Idle;
            lane.pending.push_front(QueueOp::Execute(batch));
        }
    }

    fn resume(&mut self, queue: u64, batch: Box<CommandBatch>) -> Option<Box<CommandBatch>> {
        self.return_batch(queue, batch);
        match self.take_ready(queue)? {
            QueueOp::Execute(batch) => Some(batch),
            other => {
                self.defer_to_worker(queue, other);
                None
            }
        }
    }

    fn drain_all_lanes(&mut self) -> Vec<ActorHandle<QueueOp>> {
        let lanes = std::mem::take(&mut self.lanes);
        self.unresolved_fence_waits.clear();
        self.external_waits.disarm();
        self.active_lanes.store(0, Ordering::Release);
        let mut workers = Vec::new();
        for lane in lanes.into_values() {
            if let Some(closing) = lane.closing_reply {
                closing.send(Vec::new());
            }
            if let Some(worker) = lane.worker {
                workers.push(worker);
            }
        }
        workers
    }

    fn advance_scheduler(&mut self) {
        self.pump();
        while self.finish_closing_lanes() {
            self.pump();
        }
        self.sync_active_lanes();
    }
}

impl ReactorBackend for QueueSchedulerActor {
    type Command = SchedulerMsg;
    type Event = ();
    type Error = io::Error;
    type Waker = EventFdWaker;

    fn waker(&self) -> Self::Waker {
        self.waker.clone()
    }

    fn handle_command(&mut self, msg: Self::Command) -> Flow {
        match msg {
            SchedulerMsg::Admit { queue, op, reply } => {
                let admitted = self.admit(queue, op);
                self.sync_active_lanes();
                reply.send(admitted);
            }
            SchedulerMsg::Complete { queue } => {
                if let Some(lane) = self.lanes.get_mut(&queue) {
                    lane.activity = LaneActivity::Idle;
                }
            }
            SchedulerMsg::Requeue { queue, batch } => self.return_batch(queue, batch),
            SchedulerMsg::Resume {
                queue,
                batch,
                reply,
            } => {
                let next = self.resume(queue, batch);
                self.sync_active_lanes();
                reply.send(next);
            }
            SchedulerMsg::Publish(publication) => self.writes.publish(publication),
            SchedulerMsg::BeginLanding { id, reply } => {
                self.writes.begin_landing(id);
                reply.send(());
                return Flow::Continue;
            }
            SchedulerMsg::Retire(id) => self.writes.retire(id),
            SchedulerMsg::NoteUnresolvedFenceWait { queue, point } => {
                self.record_unresolved_fence_wait(queue, point);
                return Flow::Continue;
            }
            SchedulerMsg::Recheck => self.external_waits.clear_recheck_queued(),
            SchedulerMsg::ReleaseQueue { queue, reply } => {
                if let Some(lane) = self.lanes.get_mut(&queue) {
                    if let Some(prev) = lane.closing_reply.replace(reply) {
                        prev.send(Vec::new());
                    }
                } else {
                    drop(self.unresolved_fence_waits.remove(&queue));
                    reply.send(Vec::new());
                }
            }
            SchedulerMsg::Shutdown { reply } => {
                let workers = self.drain_all_lanes();
                reply.send(workers);
                return Flow::Stop;
            }
        }
        self.advance_scheduler();
        Flow::Continue
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        let deadline = self
            .has_readable_live_memory_wait()
            .then(|| Instant::now() + LIVE_MEMORY_POLL_INTERVAL);
        if !self.waker.wait_until(deadline)? {
            events.push(());
        }
        Ok(())
    }

    fn handle_event(&mut self, _event: Self::Event) -> Flow {
        self.advance_scheduler();
        Flow::Continue
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        eprintln!("uvr-hle-d3d12x: queue scheduler reactor poll error: {error}");
        drop(self.drain_all_lanes());
        Flow::Stop
    }

    fn on_stop(&mut self) {
        drop(self.drain_all_lanes());
    }
}
