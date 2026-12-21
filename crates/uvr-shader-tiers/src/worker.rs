// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use uvr_actor::{ActorHandle, AskError, Intake, SpawnError, WeakActorHandle, spawn_with_weak};
use uvr_gfx_core::GraphicsDevice;

use crate::cache_actor::CacheStore;
use crate::cache_types::{PipelineCacheKind, send_error_to_ask_error};
use crate::worker_coord::{CompileCoordinatorActor, CoordCounters};
pub(crate) use crate::worker_coord::{CoordMessage, JobOutcome, WorkerBuildMsg};
use crate::worker_exec::{run_tier2_work, spawn_worker_actors};
pub use crate::worker_types::{
    CompileJob, CompileKey, CompilePriority, CompletedTier2, HeadroomRegime, PsoWarmKind, Tier2Job,
    WorkerDrain, derive_pool_worker_count,
};
pub(crate) use crate::worker_types::{PsoWarmPermit, lower_current_thread_priority};

fn build_tier2_compile_job(device: Arc<dyn GraphicsDevice>, job: Tier2Job) -> CompileJob {
    let key = job.key;
    let touch_count = job.touch_count;
    CompileJob {
        key: CompileKey::Pipeline(PipelineCacheKind::Graphics, key),
        priority: CompilePriority::Tier2Optimize,
        secondary_rank: touch_count,
        tertiary_rank: 0,
        tier2_key: Some(key),
        counts_as_prewarm_pipeline: false,
        pso_warm_permit: None,
        work: Box::new(move || Some(run_tier2_work(device.as_ref(), &job))),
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
            eprintln!("uvr-shader-tiers: compile worker unavailable while queueing {key}: {err}");
            if let Err(cache_err) = cache.mark_tier2_enqueue_failed(key) {
                eprintln!(
                    "uvr-shader-tiers: failed marking tier2 enqueue failure for {key}: {cache_err}"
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
    device: Arc<dyn GraphicsDevice>,
    weak_coord: WeakActorHandle<CoordMessage>,
    enqueue_epoch: Arc<AtomicU64>,
}

impl Tier2Submitter {
    pub(crate) fn enqueue_optional_tier2(&self, job: Option<Box<Tier2Job>>, cache: &CacheStore) {
        enqueue_optional_tier2_with(job, cache, |tier2_job| {
            let compile_job = build_tier2_compile_job(Arc::clone(&self.device), tier2_job);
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
    compute_warm_reserved: Arc<AtomicUsize>,
    graphics_stage_warm_reserved: Arc<AtomicUsize>,
    counters: CoordCounters,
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
        let compute_warm_reserved = Arc::new(AtomicUsize::new(0));
        let graphics_stage_warm_reserved = Arc::new(AtomicUsize::new(0));
        let counters = CoordCounters::default();
        let coord_device = Arc::clone(&device);
        let coord_workers = workers.clone();
        let coord_counters = counters.clone();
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
            compute_warm_reserved,
            graphics_stage_warm_reserved,
            counters,
        })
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
    pub fn has_work_or_drain(&self) -> bool {
        let enqueued = self.counters.enqueue_epoch.load(Ordering::Acquire);
        let idle = self.counters.idle_epoch.load(Ordering::Acquire);
        idle != enqueued
    }

    pub(crate) fn enqueue_optional_tier2(&self, job: Option<Box<Tier2Job>>, cache: &CacheStore) {
        enqueue_optional_tier2_with(job, cache, |tier2_job| self.enqueue_tier2(tier2_job));
    }

    #[must_use]
    pub(crate) fn tier2_submitter(&self) -> Tier2Submitter {
        Tier2Submitter {
            device: Arc::clone(&self.device),
            weak_coord: self.coord.downgrade(),
            enqueue_epoch: Arc::clone(&self.counters.enqueue_epoch),
        }
    }

    pub fn try_enqueue_pso_warm(
        &self,
        kind: PsoWarmKind,
        build_job: impl FnOnce() -> CompileJob,
    ) -> Result<bool, AskError> {
        let counter = match kind {
            PsoWarmKind::Compute => &self.compute_warm_reserved,
            PsoWarmKind::SpeculativeGraphicsStages => &self.graphics_stage_warm_reserved,
        };
        let Some(permit) = PsoWarmPermit::try_acquire(counter, self.workers.len()) else {
            return Ok(false);
        };
        let mut job = build_job();
        job.pso_warm_permit = Some(permit);
        self.enqueue(job)?;
        Ok(true)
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

    pub fn cancel_key(&self, key: CompileKey) -> Result<(), AskError> {
        self.coord
            .tell(CoordMessage::CancelKey(key))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn enqueue_tier2(&self, job: Tier2Job) -> Result<(), AskError> {
        self.enqueue(build_tier2_compile_job(Arc::clone(&self.device), job))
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
