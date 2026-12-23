// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};
use std::mem;
use std::sync::Arc;

use uvr_actor::{Actor, ActorHandle, Flow, ReplySender, WeakActorHandle};
use uvr_gfx_core::{ContentDigest, GraphicsDevice};

use crate::cost_model::Tier2Key;
use crate::lane_budget::{AdaptiveLaneBudget, CompileMemorySample};
use crate::pending_queue::PendingCompileQueue;
use crate::prewarm::PrewarmContext;
use crate::registration_backlog::{RegistrationBacklog, RegistrationEntry};
use crate::worker_coord_leases::{InFlightCompile, LeaseQueue};
use crate::worker_types::{
    CompileJob, CompileKey, CompilePriority, CompletedTier2, CoordCounters, CoordMessage,
    HeadroomRegime, WorkerBuildMsg, WorkerDrain, WorkerIdlePool,
};

pub(crate) struct CompileCoordinatorActor {
    device: Arc<dyn GraphicsDevice>,
    pub(super) workers: Vec<ActorHandle<WorkerBuildMsg>>,
    pub(super) idle_workers: WorkerIdlePool,
    pub(super) weak_self: WeakActorHandle<CoordMessage>,
    pub(super) pending: PendingCompileQueue,
    pub(super) backlog: RegistrationBacklog,
    pub(super) prewarm_ctx: Option<PrewarmContext>,
    pub(super) in_flight: BTreeMap<CompileKey, InFlightCompile>,
    pub(super) superseded_background: BTreeSet<(usize, CompileKey)>,
    pub(super) leases: LeaseQueue,
    pub(super) lanes: AdaptiveLaneBudget,
    pub(super) memory_sample: Option<CompileMemorySample>,
    pub(super) raise_priority_denied: bool,
    pub(super) prefer_urgent_next: bool,
    pub(super) counters: CoordCounters,
    pub(super) processed_enqueues: u64,
    pub(super) ready_swaps: Vec<CompletedTier2>,
    pub(super) failed_keys: Vec<Tier2Key>,
    pub(super) regime: HeadroomRegime,
    pub(super) flush_waiters: Vec<ReplySender<WorkerDrain>>,
    pub(super) cancel_waiters: Vec<(Vec<Tier2Key>, ReplySender<WorkerDrain>)>,
    pub(super) shutting_down: bool,
    pub(super) shutdown_waiters: Vec<ReplySender<Vec<CompletedTier2>>>,
}

impl CompileCoordinatorActor {
    pub(crate) fn new(
        device: Arc<dyn GraphicsDevice>,
        workers: Vec<ActorHandle<WorkerBuildMsg>>,
        idle_workers: WorkerIdlePool,
        weak_self: WeakActorHandle<CoordMessage>,
        counters: CoordCounters,
        lanes: AdaptiveLaneBudget,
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
            superseded_background: BTreeSet::new(),
            leases: LeaseQueue::default(),
            lanes,
            memory_sample: None,
            raise_priority_denied: false,
            prefer_urgent_next: true,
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

    fn boost_pending_key(&mut self, key: CompileKey, rank: u64) {
        if self
            .pending
            .get(&key)
            .is_some_and(|job| rank > job.secondary_rank)
            && let Some(mut job) = self.pending.remove(key)
        {
            job.secondary_rank = job.secondary_rank.max(rank);
            self.pending.insert(job);
        }
    }

    fn boost_ranks(&mut self, boosts: Vec<(CompileKey, u64)>) {
        if boosts.is_empty() || self.shutting_down {
            return;
        }
        let mut backlog_keys = Vec::with_capacity(boosts.len());
        for (key, rank) in boosts {
            self.boost_pending_key(key, rank);
            backlog_keys.push(key);
        }
        self.backlog.promote_keys(&backlog_keys);
    }

    fn boost_pipeline_digests(&mut self, digests: Vec<(ContentDigest, u64)>) {
        if digests.is_empty() || self.shutting_down {
            return;
        }
        let mut ordered_digests = Vec::with_capacity(digests.len());
        for (digest, rank) in digests {
            for pending_key in self.pending.keys_for_pipeline_digest(digest) {
                self.boost_pending_key(pending_key, rank);
            }
            ordered_digests.push(digest);
        }
        self.backlog.promote_pipeline_digests(&ordered_digests);
    }

    fn cancel_backlog_key(&mut self, key: CompileKey) {
        if let Some(tier) = self.backlog.cancel(key)
            && tier.counts_as_prewarm_pipeline()
        {
            self.counters.decrement_prewarm_queued_by(1);
        }
    }

    pub(super) fn cancel_queued_prewarm(&mut self, key: CompileKey) {
        if self.pending.get(&key).is_some_and(|job| {
            job.tier2_key.is_none() && job.priority != CompilePriority::UrgentAsyncDraw
        }) {
            drop(self.pending.remove(key));
        }
        self.cancel_backlog_key(key);
    }

    pub(super) fn take_drain(&mut self) -> WorkerDrain {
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
            let mut replacement = job;
            replacement.estimated_cost = replacement.estimated_cost.max(prev.estimated_cost);
            self.pending.insert(replacement);
        } else if job.priority == CompilePriority::UrgentAsyncDraw
            && prev.priority != CompilePriority::UrgentAsyncDraw
        {
            if prev.counts_as_prewarm_pipeline {
                self.counters.decrement_prewarm_queued_by(1);
            }
            let mut promoted = job;
            promoted.pipeline_digest = promoted.pipeline_digest.or(prev.pipeline_digest);
            promoted.secondary_rank = prev.secondary_rank.max(promoted.secondary_rank);
            promoted.tertiary_rank = prev.tertiary_rank.max(promoted.tertiary_rank);
            promoted.estimated_cost = prev.estimated_cost.max(promoted.estimated_cost);
            self.record_job_queued(&promoted);
            self.pending.insert(promoted);
        } else {
            if job.priority > prev.priority {
                prev.priority = job.priority;
            }
            prev.pipeline_digest = prev.pipeline_digest.or(job.pipeline_digest);
            prev.secondary_rank = prev.secondary_rank.max(job.secondary_rank);
            prev.tertiary_rank = prev.tertiary_rank.max(job.tertiary_rank);
            prev.estimated_cost = prev.estimated_cost.max(job.estimated_cost);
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
        let mut promote_background_key = None;
        if let Some(active) = self.in_flight.get_mut(&job.key) {
            let allow_tier2 = job.tier2_key.is_some() && !active.has_tier2;
            let allow_urgent =
                job.priority == CompilePriority::UrgentAsyncDraw && active.holder.is_background();
            if !allow_tier2 && !allow_urgent {
                return;
            }
            if allow_urgent {
                active.urgent_waiting = true;
                promote_background_key = Some(job.key);
            }
        }
        self.record_job_queued(&job);
        self.pending.insert(job);
        if let Some(key) = promote_background_key {
            self.try_promote_or_supersede(key);
        }
    }

    pub(super) fn drain_pending_tier2_keys(&mut self) -> Vec<Tier2Key> {
        let keys = self.pending.tier2_keys();
        self.clear_pending();
        keys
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
            CoordMessage::BoostRanks(boosts) => self.boost_ranks(boosts),
            CoordMessage::BoostPipelineDigests(digests) => self.boost_pipeline_digests(digests),
            CoordMessage::CancelKey(key) => self.cancel_queued_prewarm(key),
            CoordMessage::AcquireLease {
                key,
                estimated_cost,
                reply,
            } => self.request_lease(key, estimated_cost, reply),
            CoordMessage::ReleaseLease { key } => self.release_lease(key),
            CoordMessage::JobStarted {
                key,
                thread,
                raise_priority_denied,
            } => self.record_worker_thread(key, thread, raise_priority_denied),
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
                self.leases.clear();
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
