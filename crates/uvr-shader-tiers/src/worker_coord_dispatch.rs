// SPDX-License-Identifier: MIT

use std::mem;
use std::sync::atomic::Ordering;

use uvr_actor::Flow;

use crate::cost_model::Tier2Key;
use crate::prewarm::build_registration_compile_job;
use crate::worker_coord::{CompileCoordinatorActor, InFlightEntry};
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
            let (key, priority, tier2_key) = (job.key, job.priority, job.tier2_key);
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

    pub(super) fn handle_job_finished(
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
                if finished.is_some_and(|e| e.priority == CompilePriority::UrgentAsyncDraw) {
                    self.counters.record_async_graphics_failed();
                }
            }
        }
    }

    pub(super) fn resolve_waiters(&mut self) -> Flow {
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
        let idle = self.pending.is_empty()
            && self.backlog.is_empty()
            && self.in_flight.is_empty()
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
