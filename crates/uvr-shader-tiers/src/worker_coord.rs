// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::mem;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_actor::{Actor, ActorHandle, Flow, ReplySender, WeakActorHandle};
use uvr_gfx_core::GraphicsDevice;

use crate::cost_model::Tier2Key;
use crate::prewarm::{PrewarmContext, build_registration_compile_job};
use crate::registration_backlog::{RegistrationBacklog, RegistrationEntry};
use crate::worker_types::{
    CompileJob, CompileKey, CompilePriority, CompletedTier2, CoordCounters, CoordMessage,
    HeadroomRegime, JobOutcome, PendingCompileQueue, WorkerBuildMsg, WorkerDrain, WorkerIdlePool,
    send_first_or_default,
};

struct InFlightEntry {
    priority: CompilePriority,
    has_tier2: bool,
}

pub(crate) struct CompileCoordinatorActor {
    device: Arc<dyn GraphicsDevice>,
    workers: Vec<ActorHandle<WorkerBuildMsg>>,
    idle_workers: WorkerIdlePool,
    weak_self: WeakActorHandle<CoordMessage>,
    pending: PendingCompileQueue,
    backlog: RegistrationBacklog,
    prewarm_ctx: Option<PrewarmContext>,
    in_flight: BTreeMap<CompileKey, InFlightEntry>,
    counters: CoordCounters,
    processed_enqueues: u64,
    ready_swaps: Vec<CompletedTier2>,
    failed_keys: Vec<Tier2Key>,
    regime: HeadroomRegime,
    flush_waiters: Vec<ReplySender<WorkerDrain>>,
    cancel_waiters: Vec<(Vec<Tier2Key>, ReplySender<WorkerDrain>)>,
    shutting_down: bool,
    shutdown_waiters: Vec<ReplySender<Vec<CompletedTier2>>>,
}

impl CompileCoordinatorActor {
    pub(crate) fn new(
        device: Arc<dyn GraphicsDevice>,
        workers: Vec<ActorHandle<WorkerBuildMsg>>,
        idle_workers: WorkerIdlePool,
        weak_self: WeakActorHandle<CoordMessage>,
        counters: CoordCounters,
    ) -> Self {
        Self {
            device,
            workers,
            idle_workers,
            weak_self,
            pending: PendingCompileQueue::new(),
            backlog: RegistrationBacklog::default(),
            prewarm_ctx: None,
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

    fn clear_pending(&mut self) {
        for (_, job) in self.pending.clear() {
            if job.priority == CompilePriority::UrgentAsyncDraw {
                self.counters.record_async_graphics_cancelled();
            }
        }
    }

    fn clear_backlog(&mut self) {
        let dropped_compute = self.backlog.clear();
        self.counters.decrement_prewarm_queued_by(dropped_compute);
    }

    fn cancel_backlog_key(&mut self, key: CompileKey) {
        if let Some(tier) = self.backlog.cancel(key)
            && tier.counts_as_prewarm_pipeline()
        {
            self.counters.decrement_prewarm_queued_by(1);
        }
    }

    fn take_drain(&mut self) -> WorkerDrain {
        WorkerDrain {
            completed: mem::take(&mut self.ready_swaps),
            failed: mem::take(&mut self.failed_keys),
            cancelled: Vec::new(),
        }
    }

    fn drop_pending_speculative_graphics(&mut self) {
        for job in self
            .pending
            .drain_lane(CompilePriority::SpeculativeGraphicsStageWarm)
        {
            if job.counts_as_prewarm_pipeline {
                self.counters.decrement_prewarm_queued_by(1);
            }
            drop(job);
        }
        self.backlog.drop_speculative();
    }

    fn record_job_queued(&self, job: &CompileJob) {
        if job.counts_as_prewarm_pipeline {
            self.counters.record_prewarm_queued();
        }
        if job.priority == CompilePriority::UrgentAsyncDraw {
            self.counters.record_async_graphics_queued();
        }
    }

    fn register_pso_hint(&mut self, entry: RegistrationEntry) {
        if self.shutting_down
            || (!self.flush_waiters.is_empty()
                && entry.priority() == CompilePriority::SpeculativeGraphicsStageWarm)
            || self.pending.contains_key(&entry.key)
            || self.in_flight.contains_key(&entry.key)
        {
            return;
        }
        let counts_as_prewarm = entry.tier.counts_as_prewarm_pipeline();
        if self.backlog.push(entry) && counts_as_prewarm {
            self.counters.record_prewarm_queued();
        }
    }

    fn merge_existing_pending(&mut self, mut prev: CompileJob, job: CompileJob) {
        if job.tier2_key.is_some() && prev.tier2_key.is_none() {
            if prev.counts_as_prewarm_pipeline {
                self.counters.decrement_prewarm_queued_by(1);
            }
            if prev.priority == CompilePriority::UrgentAsyncDraw {
                self.counters.record_async_graphics_cancelled();
            }
            self.pending.insert(job);
        } else if job.priority == CompilePriority::UrgentAsyncDraw
            && prev.priority != CompilePriority::UrgentAsyncDraw
        {
            if prev.counts_as_prewarm_pipeline {
                self.counters.decrement_prewarm_queued_by(1);
            }
            let mut promoted = job;
            promoted.secondary_rank = prev.secondary_rank.max(promoted.secondary_rank);
            promoted.tertiary_rank = prev.tertiary_rank.max(promoted.tertiary_rank);
            self.record_job_queued(&promoted);
            self.pending.insert(promoted);
        } else {
            if job.priority > prev.priority {
                prev.priority = job.priority;
            }
            prev.secondary_rank = prev.secondary_rank.max(job.secondary_rank);
            prev.tertiary_rank = prev.tertiary_rank.max(job.tertiary_rank);
            self.pending.insert(prev);
        }
    }

    fn enqueue_job(&mut self, job: CompileJob) {
        if self.shutting_down {
            if let Some(t2_key) = job.tier2_key {
                self.failed_keys.push(t2_key);
            }
            return;
        }
        if !self.flush_waiters.is_empty()
            && job.priority == CompilePriority::SpeculativeGraphicsStageWarm
        {
            return;
        }
        self.cancel_backlog_key(job.key);
        if let Some(existing) = self.pending.get(&job.key) {
            if existing.tier2_key.is_some() && job.tier2_key.is_none() {
                return;
            }
            if let Some(prev) = self.pending.remove(job.key) {
                self.merge_existing_pending(prev, job);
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
        self.pending.insert(job);
    }

    fn pop_backlog_job(&mut self, priority: CompilePriority) -> Option<CompileJob> {
        let ctx = self.prewarm_ctx.as_ref()?;
        while let Some(entry) = self.backlog.pop_for_priority(priority) {
            let counts_as_prewarm = entry.tier.counts_as_prewarm_pipeline();
            if !self.in_flight.contains_key(&entry.key)
                && let Some(job) = build_registration_compile_job(ctx, entry)
            {
                return Some(job);
            }
            if counts_as_prewarm {
                self.counters.decrement_prewarm_queued_by(1);
            }
        }
        None
    }

    fn sync_active_background(&self) {
        let count = self
            .in_flight
            .values()
            .filter(|entry| entry.priority.is_background())
            .count();
        self.counters
            .active_background
            .store(count, Ordering::Relaxed);
    }

    fn pop_next_eligible(&mut self) -> Option<CompileJob> {
        let active = self.in_flight.len();
        let urgent_active = self
            .in_flight
            .values()
            .filter(|entry| entry.priority == CompilePriority::UrgentAsyncDraw)
            .count();
        let flushing = !self.flush_waiters.is_empty();
        let worker_count = self.workers.len();
        for priority in CompilePriority::DISPATCH_ORDER {
            if !self.idle_workers.has_worker_for(priority) {
                continue;
            }
            let limit = priority.concurrency_limit(self.regime, worker_count, flushing);
            let lane_active = if priority == CompilePriority::UrgentAsyncDraw {
                urgent_active
            } else {
                active
            };
            if lane_active >= limit {
                continue;
            }
            if let Some(job) = self
                .pending
                .pop_eligible(priority, |key| self.in_flight.contains_key(&key))
            {
                return Some(job);
            }
            if let Some(job) = self.pop_backlog_job(priority) {
                return Some(job);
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
            let Some(worker_idx) = self.idle_workers.take(job.priority) else {
                self.pending.insert(job);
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
            self.sync_active_background();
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
                self.sync_active_background();
                self.idle_workers.return_worker(worker_idx);
                if let Some(t2_key) = tier2_key {
                    self.failed_keys.push(t2_key);
                }
                if priority == CompilePriority::UrgentAsyncDraw {
                    self.counters.record_async_graphics_failed();
                }
            }
        }
    }

    fn drain_pending_tier2_keys(&mut self) -> Vec<Tier2Key> {
        let keys = self.pending.tier2_keys();
        self.clear_pending();
        keys
    }

    fn handle_job_finished(
        &mut self,
        worker_idx: usize,
        key: CompileKey,
        tier2_key: Option<Tier2Key>,
        outcome: JobOutcome,
    ) {
        let finished = self.in_flight.remove(&key);
        if finished.is_none() {
            eprintln!(
                "uvr-shader-tiers: finished compile job {} not tracked",
                key.digest()
            );
        }
        self.sync_active_background();
        self.idle_workers.return_worker(worker_idx);
        match outcome {
            JobOutcome::Tier2Built(completed) => self.ready_swaps.push(*completed),
            JobOutcome::Tier2Failed(failed_key) => self.failed_keys.push(failed_key),
            JobOutcome::TaskDone => {}
            JobOutcome::Panicked => {
                if let Some(t2_key) = tier2_key {
                    self.failed_keys.push(t2_key);
                }
                if finished.is_some_and(|entry| entry.priority == CompilePriority::UrgentAsyncDraw)
                {
                    self.counters.record_async_graphics_failed();
                }
            }
        }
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
            let ready = mem::take(&mut self.ready_swaps);
            send_first_or_default(self.shutdown_waiters.drain(..), ready);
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
        if self.in_flight.is_empty()
            && self.pending.is_empty()
            && self.backlog.is_empty()
            && !self.flush_waiters.is_empty()
        {
            let waiters = mem::take(&mut self.flush_waiters);
            let drain = self.take_drain();
            send_first_or_default(waiters, drain);
        }
        let idle_epoch = if self.pending.is_empty()
            && self.backlog.is_empty()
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
            CoordMessage::SetPrewarmContext(ctx) => self.prewarm_ctx = Some(*ctx),
            CoordMessage::RegisterPsoHint { entry } => {
                self.processed_enqueues = self.processed_enqueues.wrapping_add(1);
                self.register_pso_hint(*entry);
            }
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
                    drop(self.pending.remove(key));
                }
                self.cancel_backlog_key(key);
            }
            CoordMessage::SetRegime(regime) => self.regime = regime,
            CoordMessage::SetRegimeAndDrain { regime, reply } => {
                self.regime = regime;
                reply.send(self.take_drain());
            }
            CoordMessage::FlushAndDrain { reply } => {
                self.drop_pending_speculative_graphics();
                if self.prewarm_ctx.is_none() {
                    self.clear_backlog();
                }
                self.flush_waiters.push(reply);
            }
            CoordMessage::CancelPendingAndWait { reply } => {
                self.regime = HeadroomRegime::Tight;
                self.clear_backlog();
                let cancelled = self.drain_pending_tier2_keys();
                self.cancel_waiters.push((cancelled, reply));
            }
            CoordMessage::JobFinished {
                worker_idx,
                key,
                tier2_key,
                outcome,
            } => self.handle_job_finished(worker_idx, key, tier2_key, outcome),
            CoordMessage::Shutdown { reply } => {
                self.shutting_down = true;
                self.clear_pending();
                self.clear_backlog();
                self.prewarm_ctx = None;
                self.shutdown_waiters.push(reply);
            }
        }
        self.resolve_waiters()
    }

    fn on_stop(&mut self) {
        self.clear_backlog();
        self.prewarm_ctx = None;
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
