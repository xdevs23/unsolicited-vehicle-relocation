// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_actor::{
    ActorHandle, AskError, ConsistentCell, Intake, SpawnError, WeakActorHandle,
    default_parallelism, spawn_with_weak,
};
use uvr_gfx_core::{ContentDigest, GraphicsDevice};
use uvr_runtime_core::TelemetrySink;

use crate::cache_actor::CacheStore;
use crate::cache_types::send_error_to_ask_error;
use crate::compile_lease::CompileAdmission;
use crate::lane_budget::AdaptiveLaneBudget;
use crate::prewarm::PrewarmContext;
use crate::prewarm_hints::CompileTelemetrySlot;
use crate::registration_backlog::RegistrationEntry;
use crate::stage_costs::estimate_stage_bytes;
use crate::tier2_build::Tier2BuildEnv;
use crate::worker_coord::CompileCoordinatorActor;
pub(crate) use crate::worker_exec::lower_current_thread_priority;
use crate::worker_exec::{run_tier2_work, spawn_worker_actors};
pub use crate::worker_types::{
    CompileJob, CompileKey, CompilePriority, CompletedTier2, HeadroomRegime, Tier2Job, WorkerDrain,
    derive_pool_worker_count,
};
pub(crate) use crate::worker_types::{
    CoordCounters, CoordMessage, JobOutcome, WorkerBuildMsg, WorkerIdlePool,
};

fn build_tier2_compile_job(env: Tier2BuildEnv, job: Tier2Job) -> CompileJob {
    let key = job.key;
    let secondary_rank = job.secondary_rank;
    let tertiary_rank = job.tertiary_rank;
    let estimated_cost = job
        .template
        .stage_sources
        .iter()
        .filter_map(|source| estimate_stage_bytes(&env.tools, &source.bytes))
        .reduce(u64::saturating_add);
    CompileJob {
        key: CompileKey::Pipeline(key.kind, key.digest),
        pipeline_digest: None,
        priority: CompilePriority::Tier2Optimize,
        secondary_rank,
        tertiary_rank,
        tier2_key: Some(key),
        counts_as_prewarm_pipeline: false,
        estimated_cost,
        work: Box::new(move || Some(run_tier2_work(&env, &job))),
    }
}

fn enqueue_optional_tier2_with(
    job: Option<Box<Tier2Job>>,
    cache: &CacheStore,
    enqueue: impl FnOnce(Tier2Job) -> Result<(), AskError>,
) {
    if let Some(job) = job {
        let key = job.key;
        if let Err(err) = enqueue(*job) {
            eprintln!(
                "uvr-shader-tiers: compile worker unavailable while queueing {}: {err}",
                key.digest
            );
            if let Err(cache_err) = cache.mark_tier2_enqueue_failed(key) {
                eprintln!(
                    "uvr-shader-tiers: failed marking tier2 enqueue failure for {}: {cache_err}",
                    key.digest
                );
            }
        }
    }
}

fn bump_enqueue_epoch(epoch: &AtomicU64) {
    if epoch.fetch_add(1, Ordering::AcqRel) == u64::MAX {
        eprintln!("uvr-shader-tiers: compile enqueue epoch wrapped");
    }
}

#[derive(Clone)]
pub(crate) struct Tier2Submitter {
    env: Tier2BuildEnv,
    weak_coord: WeakActorHandle<CoordMessage>,
    enqueue_epoch: Arc<AtomicU64>,
}

impl Tier2Submitter {
    pub(crate) fn enqueue_optional_tier2(&self, job: Option<Box<Tier2Job>>) {
        enqueue_optional_tier2_with(job, &self.env.cache, |tier2_job| {
            let compile_job = build_tier2_compile_job(self.env.clone(), tier2_job);
            bump_enqueue_epoch(&self.enqueue_epoch);
            self.weak_coord
                .tell(CoordMessage::Enqueue(Box::new(compile_job)))
                .map_err(|err| send_error_to_ask_error(&err))
        });
    }
}

pub struct CompileWorkerPool {
    device: Arc<dyn GraphicsDevice>,
    coord: ActorHandle<CoordMessage>,
    workers: Vec<ActorHandle<WorkerBuildMsg>>,
    counters: CoordCounters,
    telemetry: CompileTelemetrySlot,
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
        let telemetry: CompileTelemetrySlot = Arc::new(ConsistentCell::new(None));
        let workers = spawn_worker_actors(&device, count, &telemetry)?;
        let idle_workers = WorkerIdlePool::new(count);
        let counters = CoordCounters::default();
        let coord_device = Arc::clone(&device);
        let coord_workers = workers.clone();
        let coord_counters = counters.clone();
        let lanes = AdaptiveLaneBudget::for_host(worker_count.max(default_parallelism()));
        let coord = match spawn_with_weak(
            "uvr-compile-coord",
            Intake::unbounded(),
            move |weak_self| {
                CompileCoordinatorActor::new(
                    coord_device,
                    coord_workers,
                    idle_workers,
                    weak_self,
                    coord_counters,
                    lanes,
                )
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
            counters,
            telemetry,
        })
    }

    pub(crate) fn attach_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        self.telemetry.modify(|current| match current {
            Some(existing) => (Some(Arc::clone(existing)), ()),
            None => (Some(sink), ()),
        });
    }

    #[must_use]
    pub fn prewarm_queued_count(&self) -> u64 {
        self.counters.prewarm_queued.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn async_graphics_queued_count(&self) -> u64 {
        self.counters.async_graphics_queued.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn async_graphics_failed_count(&self) -> u64 {
        self.counters.async_graphics_failed.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn async_graphics_cancelled_count(&self) -> u64 {
        self.counters
            .async_graphics_cancelled
            .load(Ordering::Acquire)
    }

    #[must_use]
    pub fn active_background_count(&self) -> usize {
        self.counters.active_background.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn has_work_or_drain(&self) -> bool {
        let enqueued = self.counters.enqueue_epoch.load(Ordering::Acquire);
        let idle = self.counters.idle_epoch.load(Ordering::Acquire);
        idle != enqueued
    }

    pub(crate) fn enqueue_optional_tier2(&self, env: &Tier2BuildEnv, job: Option<Box<Tier2Job>>) {
        enqueue_optional_tier2_with(job, &env.cache, |tier2_job| {
            self.enqueue_tier2(env.clone(), tier2_job)
        });
    }

    #[must_use]
    pub(crate) fn tier2_submitter(&self, env: Tier2BuildEnv) -> Tier2Submitter {
        Tier2Submitter {
            env,
            weak_coord: self.coord.downgrade(),
            enqueue_epoch: Arc::clone(&self.counters.enqueue_epoch),
        }
    }

    pub(crate) fn set_prewarm_context(&self, ctx: PrewarmContext) -> Result<(), AskError> {
        self.coord
            .tell(CoordMessage::SetPrewarmContext(Box::new(ctx)))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub(crate) fn register_pso_hint(&self, entry: RegistrationEntry) -> Result<(), AskError> {
        bump_enqueue_epoch(&self.counters.enqueue_epoch);
        self.coord
            .tell(CoordMessage::RegisterPsoHint {
                entry: Box::new(entry),
            })
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn set_regime(&self, regime: HeadroomRegime) -> Result<(), AskError> {
        self.coord
            .tell(CoordMessage::SetRegime(regime))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn enqueue(&self, job: CompileJob) -> Result<(), AskError> {
        bump_enqueue_epoch(&self.counters.enqueue_epoch);
        self.coord
            .tell(CoordMessage::Enqueue(Box::new(job)))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn enqueue_batch(&self, jobs: Vec<CompileJob>) -> Result<(), AskError> {
        if jobs.is_empty() {
            return Ok(());
        }
        bump_enqueue_epoch(&self.counters.enqueue_epoch);
        self.coord
            .tell(CoordMessage::EnqueueBatch(jobs))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn boost_ranks(&self, boosts: Vec<(CompileKey, u64)>) -> Result<(), AskError> {
        if boosts.is_empty() {
            return Ok(());
        }
        self.coord
            .tell(CoordMessage::BoostRanks(boosts))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub(crate) fn boost_pipeline_digests(
        &self,
        digests: Vec<(ContentDigest, u64)>,
    ) -> Result<(), AskError> {
        if digests.is_empty() {
            return Ok(());
        }
        self.coord
            .tell(CoordMessage::BoostPipelineDigests(digests))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn cancel_key(&self, key: CompileKey) -> Result<(), AskError> {
        self.coord
            .tell(CoordMessage::CancelKey(key))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub(crate) fn acquire_compile_lease(
        &self,
        key: CompileKey,
        estimated_cost: u64,
    ) -> Result<CompileAdmission, AskError> {
        self.coord.ask(|reply| CoordMessage::AcquireLease {
            key,
            estimated_cost,
            reply,
        })
    }

    pub fn enqueue_tier2(&self, env: Tier2BuildEnv, job: Tier2Job) -> Result<(), AskError> {
        self.enqueue(build_tier2_compile_job(env, job))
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
