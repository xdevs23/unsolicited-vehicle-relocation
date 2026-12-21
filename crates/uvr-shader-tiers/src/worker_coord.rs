// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::mem;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_actor::{Actor, ActorHandle, Flow, ReplySender, WeakActorHandle};
use uvr_gfx_core::{ContentDigest, GraphicsDevice};

use crate::worker_types::{
    CompileJob, CompileKey, CompilePriority, CompletedTier2, HeadroomRegime, WorkerDrain,
};

type PriorityOrderKey = (Reverse<u64>, Reverse<u64>, CompileKey);

pub(crate) enum JobOutcome {
    Tier2Built(CompletedTier2),
    Tier2Failed(ContentDigest),
    TaskDone,
    Panicked,
}

pub(crate) enum CoordMessage {
    Enqueue(Box<CompileJob>),
    EnqueueBatch(Vec<CompileJob>),
    CancelKey(CompileKey),
    SetRegimeAndDrain {
        regime: HeadroomRegime,
        reply: ReplySender<WorkerDrain>,
    },
    FlushAndDrain {
        reply: ReplySender<WorkerDrain>,
    },
    CancelPendingAndWait {
        reply: ReplySender<WorkerDrain>,
    },
    JobFinished {
        worker_idx: usize,
        key: CompileKey,
        tier2_key: Option<ContentDigest>,
        outcome: JobOutcome,
    },
    Shutdown {
        reply: ReplySender<Vec<CompletedTier2>>,
    },
}

pub(crate) struct WorkerBuildMsg {
    pub(crate) worker_idx: usize,
    pub(crate) job: Box<CompileJob>,
    pub(crate) weak_coord: WeakActorHandle<CoordMessage>,
}

struct InFlightEntry {
    priority: CompilePriority,
    has_tier2: bool,
}

#[derive(Clone, Default)]
pub(crate) struct CoordCounters {
    pub(crate) prewarm_queued: Arc<AtomicU64>,
    pub(crate) async_graphics_queued: Arc<AtomicU64>,
    pub(crate) async_graphics_failed: Arc<AtomicU64>,
    pub(crate) async_graphics_cancelled: Arc<AtomicU64>,
    pub(crate) enqueue_epoch: Arc<AtomicU64>,
    pub(crate) idle_epoch: Arc<AtomicU64>,
}

pub(crate) struct CompileCoordinatorActor {
    device: Arc<dyn GraphicsDevice>,
    workers: Vec<ActorHandle<WorkerBuildMsg>>,
    idle_workers: VecDeque<usize>,
    weak_self: WeakActorHandle<CoordMessage>,
    pending: BTreeMap<CompileKey, CompileJob>,
    priority_queues: [BTreeSet<PriorityOrderKey>; CompilePriority::COUNT],
    in_flight: BTreeMap<CompileKey, InFlightEntry>,
    counters: CoordCounters,
    processed_enqueues: u64,
    ready_swaps: Vec<CompletedTier2>,
    failed_keys: Vec<ContentDigest>,
    regime: HeadroomRegime,
    flush_waiters: Vec<ReplySender<WorkerDrain>>,
    cancel_waiters: Vec<(Vec<ContentDigest>, ReplySender<WorkerDrain>)>,
    shutting_down: bool,
    shutdown_waiters: Vec<ReplySender<Vec<CompletedTier2>>>,
}

impl CompileCoordinatorActor {
    pub(crate) fn new(
        device: Arc<dyn GraphicsDevice>,
        workers: Vec<ActorHandle<WorkerBuildMsg>>,
        idle_workers: VecDeque<usize>,
        weak_self: WeakActorHandle<CoordMessage>,
        counters: CoordCounters,
    ) -> Self {
        Self {
            device,
            workers,
            idle_workers,
            weak_self,
            pending: BTreeMap::new(),
            priority_queues: std::array::from_fn(|_| BTreeSet::new()),
            in_flight: BTreeMap::new(),
            counters,
            processed_enqueues: 0,
            ready_swaps: Vec::new(),
            failed_keys: Vec::new(),
            regime: HeadroomRegime::Boot,
            flush_waiters: Vec::new(),
            cancel_waiters: Vec::new(),
            shutting_down: false,
            shutdown_waiters: Vec::new(),
        }
    }

    const fn order_key(job: &CompileJob) -> PriorityOrderKey {
        (
            Reverse(job.secondary_rank),
            Reverse(job.tertiary_rank),
            job.key,
        )
    }

    fn insert_pending(&mut self, job: CompileJob) {
        let ord = Self::order_key(&job);
        let lane = job.priority.dispatch_index();
        self.priority_queues[lane].extend([ord]);
        self.pending.extend([(job.key, job)]);
    }

    fn remove_pending(&mut self, key: CompileKey) -> Option<CompileJob> {
        let job = self.pending.remove(&key)?;
        let ord = Self::order_key(&job);
        if !self.priority_queues[job.priority.dispatch_index()].remove(&ord) {
            eprintln!(
                "uvr-shader-tiers: compile job {} missing from priority queue",
                key.digest()
            );
        }
        Some(job)
    }

    fn clear_pending(&mut self) {
        let cleared = mem::take(&mut self.pending);
        for queue in &mut self.priority_queues {
            queue.clear();
        }
        for (_, job) in cleared {
            if job.priority == CompilePriority::UrgentAsyncDraw {
                self.record_async_graphics_cancelled();
            }
        }
    }

    fn take_drain(&mut self) -> WorkerDrain {
        WorkerDrain {
            completed: mem::take(&mut self.ready_swaps),
            failed: mem::take(&mut self.failed_keys),
            cancelled: Vec::new(),
        }
    }

    fn record_job_queued(&self, job: &CompileJob) {
        if job.counts_as_prewarm_pipeline
            && self.counters.prewarm_queued.fetch_add(1, Ordering::Release) == u64::MAX
        {
            eprintln!("uvr-shader-tiers: prewarm queued counter wrapped");
        }
        if job.priority == CompilePriority::UrgentAsyncDraw
            && self
                .counters
                .async_graphics_queued
                .fetch_add(1, Ordering::Release)
                == u64::MAX
        {
            eprintln!("uvr-shader-tiers: async graphics queued counter wrapped");
        }
    }

    fn decrement_prewarm_queued(&self, job: &CompileJob) {
        if job.counts_as_prewarm_pipeline
            && self
                .counters
                .prewarm_queued
                .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    cur.checked_sub(1)
                })
                .is_err()
        {
            eprintln!("uvr-shader-tiers: prewarm queued counter underflowed");
        }
    }

    fn record_async_graphics_failed(&self) {
        if self
            .counters
            .async_graphics_failed
            .fetch_add(1, Ordering::Release)
            == u64::MAX
        {
            eprintln!("uvr-shader-tiers: async graphics failed counter wrapped");
        }
    }

    fn record_async_graphics_cancelled(&self) {
        if self
            .counters
            .async_graphics_cancelled
            .fetch_add(1, Ordering::Release)
            == u64::MAX
        {
            eprintln!("uvr-shader-tiers: async graphics cancelled counter wrapped");
        }
    }

    fn enqueue_job(&mut self, job: CompileJob) {
        if self.shutting_down {
            if let Some(t2_key) = job.tier2_key {
                self.failed_keys.push(t2_key);
            }
            return;
        }
        if let Some(existing) = self.pending.get(&job.key) {
            if existing.tier2_key.is_some() && job.tier2_key.is_none() {
                return;
            }
            let Some(mut prev) = self.remove_pending(job.key) else {
                return;
            };
            if job.tier2_key.is_some() && prev.tier2_key.is_none() {
                self.decrement_prewarm_queued(&prev);
                if prev.priority == CompilePriority::UrgentAsyncDraw {
                    self.record_async_graphics_cancelled();
                }
                self.insert_pending(job);
            } else if job.priority == CompilePriority::UrgentAsyncDraw
                && prev.priority != CompilePriority::UrgentAsyncDraw
            {
                self.decrement_prewarm_queued(&prev);
                let mut promoted = job;
                promoted.secondary_rank = prev.secondary_rank.max(promoted.secondary_rank);
                promoted.tertiary_rank = prev.tertiary_rank.max(promoted.tertiary_rank);
                self.record_job_queued(&promoted);
                self.insert_pending(promoted);
            } else {
                if job.priority > prev.priority {
                    prev.priority = job.priority;
                }
                prev.secondary_rank = prev.secondary_rank.max(job.secondary_rank);
                prev.tertiary_rank = prev.tertiary_rank.max(job.tertiary_rank);
                self.insert_pending(prev);
            }
            return;
        }
        if let Some(active) = self.in_flight.get(&job.key) {
            let allow_followup = (job.tier2_key.is_some() && !active.has_tier2)
                || (job.priority == CompilePriority::UrgentAsyncDraw
                    && active.priority != CompilePriority::UrgentAsyncDraw);
            if !allow_followup {
                return;
            }
        }
        self.record_job_queued(&job);
        self.insert_pending(job);
    }

    fn pop_next_eligible(&mut self) -> Option<CompileJob> {
        let active = self.in_flight.len();
        let flushing = !self.flush_waiters.is_empty();
        let worker_count = self.workers.len();
        for priority in CompilePriority::DISPATCH_ORDER {
            let limit = priority.concurrency_limit(self.regime, worker_count, flushing);
            if active >= limit {
                continue;
            }
            let lane = priority.dispatch_index();
            let eligible_key = self.priority_queues[lane]
                .iter()
                .find(|(_, _, key)| !self.in_flight.contains_key(key))
                .map(|(_, _, key)| *key);
            if let Some(key) = eligible_key {
                return self.remove_pending(key);
            }
        }
        None
    }

    fn maybe_dispatch_next(&mut self) {
        while !self.idle_workers.is_empty() && !self.shutting_down && self.cancel_waiters.is_empty()
        {
            let Some(job) = self.pop_next_eligible() else {
                break;
            };
            let Some(worker_idx) = self.idle_workers.pop_front() else {
                self.insert_pending(job);
                break;
            };
            let key = job.key;
            let priority = job.priority;
            let tier2_key = job.tier2_key;
            self.in_flight.extend([(
                key,
                InFlightEntry {
                    priority,
                    has_tier2: tier2_key.is_some(),
                },
            )]);
            if let Err(err) = self.workers[worker_idx].tell(WorkerBuildMsg {
                worker_idx,
                job: Box::new(job),
                weak_coord: self.weak_self.clone(),
            }) {
                eprintln!(
                    "uvr-shader-tiers: failed dispatching compile job {} to worker {worker_idx}: {err}",
                    key.digest()
                );
                if self.in_flight.remove(&key).is_none() {
                    eprintln!(
                        "uvr-shader-tiers: compile job {} missing on dispatch error",
                        key.digest()
                    );
                }
                self.idle_workers.push_back(worker_idx);
                if let Some(t2_key) = tier2_key {
                    self.failed_keys.push(t2_key);
                }
                if priority == CompilePriority::UrgentAsyncDraw {
                    self.record_async_graphics_failed();
                }
            }
        }
    }

    fn drain_pending_tier2_keys(&mut self) -> Vec<ContentDigest> {
        let keys: Vec<ContentDigest> = self
            .pending
            .values()
            .filter_map(|job| job.tier2_key)
            .collect();
        self.clear_pending();
        keys
    }

    fn resolve_waiters(&mut self) -> Flow {
        if self.shutting_down && self.in_flight.is_empty() {
            for (cancelled, reply) in self.cancel_waiters.drain(..) {
                reply.send(WorkerDrain {
                    completed: Vec::new(),
                    failed: Vec::new(),
                    cancelled,
                });
            }
            for reply in self.flush_waiters.drain(..) {
                reply.send(WorkerDrain::default());
            }
            let mut first = Some(mem::take(&mut self.ready_swaps));
            for reply in self.shutdown_waiters.drain(..) {
                reply.send(first.take().unwrap_or_default());
            }
            return Flow::Stop;
        }

        if self.in_flight.is_empty() && !self.cancel_waiters.is_empty() {
            let mut extra_cancelled = self.drain_pending_tier2_keys();
            let waiters = mem::take(&mut self.cancel_waiters);
            let mut first_drain = Some(self.take_drain());
            for (mut cancelled, reply) in waiters {
                let mut drain = first_drain.take().unwrap_or_default();
                if !extra_cancelled.is_empty() {
                    cancelled.append(&mut extra_cancelled);
                }
                drain.cancelled.extend(cancelled);
                reply.send(drain);
            }
        }

        self.maybe_dispatch_next();

        if self.in_flight.is_empty() && self.pending.is_empty() && !self.flush_waiters.is_empty() {
            let waiters = mem::take(&mut self.flush_waiters);
            let mut first_drain = Some(self.take_drain());
            for reply in waiters {
                reply.send(first_drain.take().unwrap_or_default());
            }
        }
        let idle_epoch = if self.pending.is_empty()
            && self.in_flight.is_empty()
            && self.ready_swaps.is_empty()
            && self.failed_keys.is_empty()
        {
            self.processed_enqueues
        } else {
            u64::MAX
        };
        self.counters
            .idle_epoch
            .store(idle_epoch, Ordering::Release);
        Flow::Continue
    }
}

impl Actor for CompileCoordinatorActor {
    type Message = CoordMessage;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            CoordMessage::Enqueue(job) => {
                self.processed_enqueues = self.processed_enqueues.wrapping_add(1);
                self.enqueue_job(*job);
            }
            CoordMessage::EnqueueBatch(jobs) => {
                self.processed_enqueues = self.processed_enqueues.wrapping_add(1);
                for job in jobs {
                    self.enqueue_job(job);
                }
            }
            CoordMessage::CancelKey(key) => {
                if self.pending.get(&key).is_some_and(|job| {
                    job.tier2_key.is_none() && job.priority != CompilePriority::UrgentAsyncDraw
                }) {
                    let removed = self.remove_pending(key);
                    drop(removed);
                }
            }
            CoordMessage::SetRegimeAndDrain { regime, reply } => {
                self.regime = regime;
                let drain = self.take_drain();
                reply.send(drain);
            }
            CoordMessage::FlushAndDrain { reply } => {
                self.flush_waiters.push(reply);
            }
            CoordMessage::CancelPendingAndWait { reply } => {
                self.regime = HeadroomRegime::Tight;
                let cancelled = self.drain_pending_tier2_keys();
                self.cancel_waiters.push((cancelled, reply));
            }
            CoordMessage::JobFinished {
                worker_idx,
                key,
                tier2_key,
                outcome,
            } => {
                let finished = self.in_flight.remove(&key);
                if finished.is_none() {
                    eprintln!(
                        "uvr-shader-tiers: finished compile job {} not tracked",
                        key.digest()
                    );
                }
                self.idle_workers.push_back(worker_idx);
                match outcome {
                    JobOutcome::Tier2Built(completed) => self.ready_swaps.push(completed),
                    JobOutcome::Tier2Failed(failed_key) => self.failed_keys.push(failed_key),
                    JobOutcome::TaskDone => {}
                    JobOutcome::Panicked => {
                        if let Some(t2_key) = tier2_key {
                            self.failed_keys.push(t2_key);
                        }
                        if finished
                            .is_some_and(|entry| entry.priority == CompilePriority::UrgentAsyncDraw)
                        {
                            self.record_async_graphics_failed();
                        }
                    }
                }
            }
            CoordMessage::Shutdown { reply } => {
                self.shutting_down = true;
                self.clear_pending();
                self.shutdown_waiters.push(reply);
            }
        }
        self.resolve_waiters()
    }

    fn on_stop(&mut self) {
        for item in self.ready_swaps.drain(..) {
            if let Err(err) = self.device.destroy_pipeline(item.handle) {
                eprintln!(
                    "uvr-shader-tiers: failed destroying uncollected tier2 pipeline {}: {err}",
                    item.handle
                );
            }
        }
    }
}
