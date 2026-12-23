// SPDX-License-Identifier: MIT

use std::mem;
use std::sync::atomic::Ordering;

use uvr_actor::Flow;

use crate::cost_model::Tier2Key;
use crate::prewarm::build_registration_compile_job;
use crate::worker_coord::CompileCoordinatorActor;
use crate::worker_coord_leases::LaneHolder;
use crate::worker_types::{
    CompileJob, CompileKey, CompilePriority, JobOutcome, WorkerBuildMsg, WorkerDrain,
    send_first_or_default,
};

impl CompileCoordinatorActor {
    pub(super) fn pop_backlog_job(&mut self, priority: CompilePriority) -> Option<CompileJob> {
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

    pub(super) fn sync_active_background(&self) {
        let count = self
            .in_flight
            .values()
            .filter(|entry| entry.holder.is_background())
            .count()
            .saturating_add(self.superseded_background.len());
        self.counters
            .active_background
            .store(count, Ordering::Relaxed);
    }

    fn urgent_active_count(&self) -> usize {
        self.in_flight
            .values()
            .filter(|entry| entry.holder.is_urgent_async())
            .count()
    }

    fn can_dispatch_urgent(&self) -> bool {
        let priority = CompilePriority::UrgentAsyncDraw;
        if !self.pending.has_priority(priority) || !self.idle_workers.has_worker_for(priority) {
            return false;
        }
        let limit = priority.concurrency_limit(
            self.regime,
            self.workers.len(),
            !self.flush_waiters.is_empty(),
        );
        self.urgent_active_count() < limit
    }

    fn pop_eligible_urgent(&mut self) -> Option<CompileJob> {
        if !self.can_dispatch_urgent() {
            return None;
        }
        self.pending
            .pop_eligible(CompilePriority::UrgentAsyncDraw, |key| {
                self.in_flight.contains_key(&key)
            })
    }

    fn pop_next_eligible_background(&mut self) -> Option<CompileJob> {
        let active = self.in_flight.len();
        let flushing = !self.flush_waiters.is_empty();
        let worker_count = self.workers.len();
        for priority in CompilePriority::DISPATCH_ORDER {
            if !priority.is_background() {
                continue;
            }
            if !self.has_background_lane() || !self.idle_workers.has_worker_for(priority) {
                continue;
            }
            let limit = priority.concurrency_limit(self.regime, worker_count, flushing);
            if active >= limit {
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

    fn dispatch_worker_job(&mut self, job: CompileJob) -> bool {
        let Some(worker_idx) = self.idle_workers.take(job.priority) else {
            self.pending.insert(job);
            return false;
        };
        let (key, priority, tier2_key) = (job.key, job.priority, job.tier2_key);
        self.open_lane(
            key,
            LaneHolder::Worker {
                priority,
                worker_idx,
            },
            tier2_key.is_some(),
            job.estimated_cost,
        );
        if let Err(err) = self.workers[worker_idx].tell(WorkerBuildMsg {
            worker_idx,
            job: Box::new(job),
            weak_coord: self.weak_self.clone(),
        }) {
            eprintln!(
                "uvr-shader-tiers: failed dispatching compile job {} to worker {worker_idx}: {err}",
                key.digest()
            );
            if self.close_lane(key).is_none() {
                eprintln!(
                    "uvr-shader-tiers: compile job {} missing on dispatch error",
                    key.digest()
                );
            }
            self.idle_workers.return_worker(worker_idx);
            if let Some(t2_key) = tier2_key {
                self.failed_keys.push(t2_key);
            }
            if priority == CompilePriority::UrgentAsyncDraw {
                self.counters.record_async_graphics_failed();
            }
            return false;
        }
        true
    }

    fn maybe_dispatch_next(&mut self) {
        if self.shutting_down {
            return;
        }
        while self.has_foreground_lane() {
            let has_lease = !self.leases.is_empty();
            let can_urgent = self.cancel_waiters.is_empty() && self.can_dispatch_urgent();
            match (has_lease, can_urgent) {
                (true, true) => {
                    if self.prefer_urgent_next {
                        self.prefer_urgent_next = false;
                        if let Some(job) = self.pop_eligible_urgent() {
                            if !self.dispatch_worker_job(job) {
                                break;
                            }
                        } else if !self.grant_one_waiting_lease() {
                            break;
                        }
                    } else {
                        self.prefer_urgent_next = true;
                        if !self.grant_one_waiting_lease() {
                            break;
                        }
                    }
                }
                (false, true) => {
                    let Some(job) = self.pop_eligible_urgent() else {
                        break;
                    };
                    if !self.dispatch_worker_job(job) {
                        break;
                    }
                }
                (true, false) => {
                    if !self.grant_one_waiting_lease() {
                        break;
                    }
                }
                (false, false) => break,
            }
        }
        if !self.cancel_waiters.is_empty() {
            return;
        }
        if self.urgent_active_count() == 0
            && let Some(job) = self.pop_eligible_urgent()
            && !self.dispatch_worker_job(job)
        {
            return;
        }
        while !self.idle_workers.is_empty() {
            let Some(job) = self.pop_next_eligible_background() else {
                break;
            };
            if !self.dispatch_worker_job(job) {
                break;
            }
        }
    }

    pub(super) fn handle_job_finished(
        &mut self,
        worker_idx: usize,
        key: CompileKey,
        tier2_key: Option<Tier2Key>,
        outcome: JobOutcome,
    ) {
        let was_superseded = self.superseded_background.remove(&(worker_idx, key));
        let finished = if was_superseded {
            self.sync_active_background();
            None
        } else {
            let holder = self.close_lane(key);
            if holder.is_none() {
                eprintln!(
                    "uvr-shader-tiers: finished compile job {} not tracked",
                    key.digest()
                );
            }
            holder
        };
        self.idle_workers.return_worker(worker_idx);
        match outcome {
            JobOutcome::Tier2Built(completed) => self.ready_swaps.push(*completed),
            JobOutcome::Tier2Failed(failed_key) => self.failed_keys.push(failed_key),
            JobOutcome::TaskDone => {}
            JobOutcome::Panicked => {
                if let Some(t2_key) = tier2_key {
                    self.failed_keys.push(t2_key);
                }
                if finished.is_some_and(LaneHolder::is_urgent_async) {
                    self.counters.record_async_graphics_failed();
                }
            }
        }
    }

    pub(super) fn resolve_waiters(&mut self) -> Flow {
        if self.shutting_down && !self.has_worker_jobs() {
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
        if !self.has_worker_jobs() && !self.cancel_waiters.is_empty() {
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
        if !self.has_worker_jobs()
            && self.pending.is_empty()
            && self.backlog.is_empty()
            && !self.flush_waiters.is_empty()
        {
            let waiters = mem::take(&mut self.flush_waiters);
            let drain = self.take_drain();
            send_first_or_default(waiters, drain);
        }
        let idle = self.pending.is_empty()
            && self.backlog.is_empty()
            && !self.has_worker_jobs()
            && self.ready_swaps.is_empty()
            && self.failed_keys.is_empty();
        self.counters.idle_epoch.store(
            if idle {
                self.processed_enqueues
            } else {
                u64::MAX
            },
            Ordering::Release,
        );
        Flow::Continue
    }
}
