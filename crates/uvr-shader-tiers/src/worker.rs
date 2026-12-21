// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, VecDeque};
use std::mem;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_actor::{
    Actor, ActorHandle, AskError, Flow, Intake, ReplySender, SpawnError, WeakActorHandle,
    spawn_with_weak,
};
use uvr_gfx_core::{ContentDigest, GraphicsDevice};

use crate::cache_types::{PipelineCacheKind, send_error_to_ask_error};
use crate::worker_exec::{run_tier2_work, spawn_worker_actors};
pub(crate) use crate::worker_types::lower_current_thread_priority;
pub use crate::worker_types::{
    CompileJob, CompileKey, CompilePriority, CompletedTier2, HeadroomRegime, Tier2Job, WorkerDrain,
    derive_pool_worker_count,
};

pub(crate) enum JobOutcome {
    Tier2Built(CompletedTier2),
    Tier2Failed(ContentDigest),
    TaskDone,
    Panicked,
}

pub(crate) enum CoordMessage {
    Enqueue(Box<CompileJob>),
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
    has_tier2: bool,
}

struct CompileCoordinatorActor {
    device: Arc<dyn GraphicsDevice>,
    workers: Vec<ActorHandle<WorkerBuildMsg>>,
    idle_workers: VecDeque<usize>,
    weak_self: WeakActorHandle<CoordMessage>,
    pending: BTreeMap<CompileKey, CompileJob>,
    in_flight: BTreeMap<CompileKey, InFlightEntry>,
    pending_pso_warm: Arc<AtomicUsize>,
    ready_swaps: Vec<CompletedTier2>,
    failed_keys: Vec<ContentDigest>,
    regime: HeadroomRegime,
    flush_waiters: Vec<ReplySender<WorkerDrain>>,
    cancel_waiters: Vec<(Vec<ContentDigest>, ReplySender<WorkerDrain>)>,
    shutting_down: bool,
    shutdown_waiters: Vec<ReplySender<Vec<CompletedTier2>>>,
}

impl CompileCoordinatorActor {
    fn sync_pso_warm_counter(&self) {
        let count = self
            .pending
            .values()
            .filter(|job| job.priority == CompilePriority::PsoRegistrationWarm)
            .count();
        self.pending_pso_warm.store(count, Ordering::Relaxed);
    }

    fn take_drain(&mut self) -> WorkerDrain {
        WorkerDrain {
            completed: mem::take(&mut self.ready_swaps),
            failed: mem::take(&mut self.failed_keys),
            cancelled: Vec::new(),
        }
    }

    fn enqueue_job(&mut self, job: CompileJob) {
        if self.shutting_down {
            if let Some(t2_key) = job.tier2_key {
                self.failed_keys.push(t2_key);
            }
            return;
        }
        if let Some(existing) = self.pending.get_mut(&job.key) {
            if job.tier2_key.is_some() && existing.tier2_key.is_none() {
                *existing = job;
            } else if existing.tier2_key.is_some() && job.tier2_key.is_none() {
                return;
            } else {
                if job.priority > existing.priority {
                    existing.priority = job.priority;
                }
                existing.secondary_rank = existing.secondary_rank.max(job.secondary_rank);
                existing.tertiary_rank = existing.tertiary_rank.max(job.tertiary_rank);
            }
            self.sync_pso_warm_counter();
            return;
        }
        if let Some(active) = self.in_flight.get(&job.key)
            && (job.tier2_key.is_none() || active.has_tier2)
        {
            return;
        }
        self.pending.extend([(job.key, job)]);
        self.sync_pso_warm_counter();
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
            let mut best: Option<(CompileKey, u64, u64)> = None;
            for (&key, job) in &self.pending {
                if job.priority != priority || self.in_flight.contains_key(&key) {
                    continue;
                }
                let is_better = match best {
                    None => true,
                    Some((best_key, best_sec, best_ter)) => {
                        (job.secondary_rank, job.tertiary_rank) > (best_sec, best_ter)
                            || ((job.secondary_rank, job.tertiary_rank) == (best_sec, best_ter)
                                && key < best_key)
                    }
                };
                if is_better {
                    best = Some((key, job.secondary_rank, job.tertiary_rank));
                }
            }
            if let Some((best_key, _, _)) = best {
                let job = self.pending.remove(&best_key);
                self.sync_pso_warm_counter();
                return job;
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
                self.pending.extend([(job.key, job)]);
                break;
            };
            let key = job.key;
            let tier2_key = job.tier2_key;
            self.in_flight.extend([(
                key,
                InFlightEntry {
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
                    key.1
                );
                if self.in_flight.remove(&key).is_none() {
                    eprintln!(
                        "uvr-shader-tiers: compile job {} missing on dispatch error",
                        key.1
                    );
                }
                self.idle_workers.push_back(worker_idx);
                if let Some(t2_key) = tier2_key {
                    self.failed_keys.push(t2_key);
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
        self.pending.clear();
        self.sync_pso_warm_counter();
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
        Flow::Continue
    }
}

impl Actor for CompileCoordinatorActor {
    type Message = CoordMessage;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            CoordMessage::Enqueue(job) => self.enqueue_job(*job),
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
                if self.in_flight.remove(&key).is_none() {
                    eprintln!(
                        "uvr-shader-tiers: finished compile job {} not tracked",
                        key.1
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
                    }
                }
            }
            CoordMessage::Shutdown { reply } => {
                self.shutting_down = true;
                self.pending.clear();
                self.sync_pso_warm_counter();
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

pub struct CompileWorkerPool {
    device: Arc<dyn GraphicsDevice>,
    coord: ActorHandle<CoordMessage>,
    workers: Vec<ActorHandle<WorkerBuildMsg>>,
    pending_pso_warm: Arc<AtomicUsize>,
}

impl CompileWorkerPool {
    pub fn spawn(device: Arc<dyn GraphicsDevice>) -> Result<Self, SpawnError> {
        Self::spawn_with_workers(device, derive_pool_worker_count())
    }

    pub fn spawn_with_workers(
        device: Arc<dyn GraphicsDevice>,
        worker_count: NonZeroUsize,
    ) -> Result<Self, SpawnError> {
        let count = worker_count.get();
        let workers = spawn_worker_actors(&device, count)?;
        let idle_workers: VecDeque<usize> = (0..count).collect();
        let pending_pso_warm = Arc::new(AtomicUsize::new(0));
        let coord_device = Arc::clone(&device);
        let coord_workers = workers.clone();
        let coord_pso_warm = Arc::clone(&pending_pso_warm);
        let coord = match spawn_with_weak(
            "uvr-compile-coord",
            Intake::unbounded(),
            move |weak_self| CompileCoordinatorActor {
                device: coord_device,
                workers: coord_workers,
                idle_workers,
                weak_self,
                pending: BTreeMap::new(),
                in_flight: BTreeMap::new(),
                pending_pso_warm: coord_pso_warm,
                ready_swaps: Vec::new(),
                failed_keys: Vec::new(),
                regime: HeadroomRegime::Boot,
                flush_waiters: Vec::new(),
                cancel_waiters: Vec::new(),
                shutting_down: false,
                shutdown_waiters: Vec::new(),
            },
        ) {
            Ok(coord) => coord,
            Err(err) => {
                for handle in workers {
                    if let Err(wait_err) = handle.stop_and_wait() {
                        eprintln!(
                            "uvr-shader-tiers: failed stopping compile worker after coord spawn error: {wait_err}"
                        );
                    }
                }
                return Err(err);
            }
        };
        Ok(Self {
            device,
            coord,
            workers,
            pending_pso_warm,
        })
    }

    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    #[must_use]
    pub fn pending_pso_warm_count(&self) -> usize {
        self.pending_pso_warm.load(Ordering::Relaxed)
    }

    pub fn enqueue(&self, job: CompileJob) -> Result<(), AskError> {
        self.coord
            .tell(CoordMessage::Enqueue(Box::new(job)))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn enqueue_tier2(&self, job: Tier2Job) -> Result<(), AskError> {
        let key = job.key;
        let touch_count = job.touch_count;
        let device = Arc::clone(&self.device);
        self.enqueue(CompileJob {
            key: (PipelineCacheKind::Graphics, key),
            priority: CompilePriority::Tier2Optimize,
            secondary_rank: touch_count,
            tertiary_rank: 0,
            tier2_key: Some(key),
            work: Box::new(move || Some(run_tier2_work(device.as_ref(), &job))),
        })
    }

    pub fn set_regime_and_drain(&self, regime: HeadroomRegime) -> Result<WorkerDrain, AskError> {
        self.coord
            .ask(|reply| CoordMessage::SetRegimeAndDrain { regime, reply })
    }

    pub fn flush_and_drain(&self) -> Result<WorkerDrain, AskError> {
        self.coord
            .ask(|reply| CoordMessage::FlushAndDrain { reply })
    }

    pub fn cancel_pending_and_wait_in_flight(&self) -> Result<WorkerDrain, AskError> {
        self.coord
            .ask(|reply| CoordMessage::CancelPendingAndWait { reply })
    }

    pub fn shutdown_and_join(&self) -> Vec<CompletedTier2> {
        let unapplied = if self.coord.is_closed() {
            Vec::new()
        } else {
            let unapplied = match self.coord.ask(|reply| CoordMessage::Shutdown { reply }) {
                Ok(unapplied) => unapplied,
                Err(err) => {
                    eprintln!(
                        "uvr-shader-tiers: failed collecting unapplied tier2 pipelines on shutdown: {err}"
                    );
                    Vec::new()
                }
            };
            if let Err(err) = self.coord.wait_stopped() {
                eprintln!(
                    "uvr-shader-tiers: failed waiting for compile coordinator shutdown: {err}"
                );
            }
            unapplied
        };
        for worker in &self.workers {
            if let Err(err) = worker.stop_and_wait() {
                eprintln!("uvr-shader-tiers: failed stopping compile worker: {err}");
            }
        }
        unapplied
    }
}

impl Drop for CompileWorkerPool {
    fn drop(&mut self) {
        let unapplied = self.shutdown_and_join();
        if !unapplied.is_empty() {
            if let Err(err) = self.device.wait_idle() {
                eprintln!(
                    "uvr-shader-tiers: failed waiting for device idle before destroying unapplied tier2 pipelines: {err}"
                );
            }
            for item in unapplied {
                if let Err(err) = self.device.destroy_pipeline(item.handle) {
                    eprintln!(
                        "uvr-shader-tiers: failed destroying unapplied tier2 pipeline {}: {err}",
                        item.handle
                    );
                }
            }
        }
    }
}
