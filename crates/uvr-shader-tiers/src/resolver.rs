// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use uvr_actor::Latest;
use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GpuFeatureFlags, GraphicsDevice, InlineSamplerBinding, PipelineCacheStats, PipelineHandle,
    PipelineResolver, PipelineResolverConfig, PipelineStateDescriptor, ResolvedPipeline,
    StageBytecodeRef, SubmissionTicket,
};
use uvr_shader_core::{LoweringTarget, ShaderStageTools};

use crate::bin_io::lowering_target_fingerprint;
use crate::cache::{
    CacheInsertOutcome, PipelineCacheKind, PipelineMetadata, ReadyPipelineInsert, ResolverCache,
    destroy_teardown_handles,
};
use crate::cache_actor::CacheStore;
use crate::cache_types::{
    ObservedPipelineInput, destroy_pipeline_handles, destroy_pipelines, map_actor_ask_error,
    map_actor_spawn_error,
};
use crate::disk_cache::{StartupCacheData, digest_winners, load_startup_cache};
use crate::gpl_build::{BuiltPipeline, PipelineBuilder};
use crate::headroom::{HeadroomMonitor, read_cpu_ticks};
use crate::keys::{compute_pipeline_key, graphics_pipeline_key};
use crate::observed_cache::digest_observed_manifest;
use crate::prewarm::{PrewarmContext, schedule_observed_prewarm, schedule_pso_registration_hint};
use crate::snapshot_worker::{
    CacheSnapshotContext, CacheSnapshotWorker, PersistedCacheState, SnapshotWorkerError,
};
use crate::worker::{CompileWorkerPool, HeadroomRegime, Tier2Job};

fn map_snapshot_error(err: SnapshotWorkerError) -> GfxError {
    match err {
        SnapshotWorkerError::Actor(ask_err) => map_actor_ask_error("snapshot worker", ask_err),
        SnapshotWorkerError::Persist(gfx_err) => gfx_err,
    }
}

pub struct Tier1PipelineResolver {
    device: Arc<dyn GraphicsDevice>,
    tools: Arc<ShaderStageTools>,
    target: LoweringTarget,
    target_fingerprint: ContentDigest,
    cache_dir: Option<PathBuf>,
    gpl_active: bool,
    enable_tier2: bool,
    headroom: HeadroomMonitor,
    worker: CompileWorkerPool,
    snapshot_worker: Option<Arc<CacheSnapshotWorker>>,
    cache: Arc<CacheStore>,
}

impl Tier1PipelineResolver {
    pub(crate) fn new(
        device: Arc<dyn GraphicsDevice>,
        tools: Arc<ShaderStageTools>,
        config: &PipelineResolverConfig,
    ) -> Result<Self, GfxError> {
        let caps = device.capabilities();
        let target = LoweringTarget::from_gpu_capabilities(caps);
        let target_fingerprint = lowering_target_fingerprint(&target);
        let gpl_active = caps.features.contains(
            GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY | GpuFeatureFlags::GPL_FAST_LINKING,
        );
        let startup = config
            .cache_dir
            .as_deref()
            .map_or_else(StartupCacheData::default, |dir| {
                load_startup_cache(dir, device.as_ref())
            });
        let startup_observed = startup.observed_pipelines.clone();
        let persist_state = PersistedCacheState::new(
            startup.loaded_vkcache_digest,
            digest_winners(&startup.warm_winners),
            digest_observed_manifest(&startup.observed_pipelines),
        );
        let disk_cache_saved_bytes = Latest::new(0);
        let cache = Arc::new(
            CacheStore::spawn(
                ResolverCache::new(gpl_active, config.enable_tier2, startup),
                disk_cache_saved_bytes.reader(),
            )
            .map_err(|err| map_actor_spawn_error("cache", &err))?,
        );
        let worker = CompileWorkerPool::spawn(Arc::clone(&device))
            .map_err(|err| map_actor_spawn_error("compile worker pool", &err))?;
        let snapshot_worker = match &config.cache_dir {
            Some(cache_dir) => Some(Arc::new(
                CacheSnapshotWorker::spawn(CacheSnapshotContext {
                    device: Arc::clone(&device),
                    cache_dir: cache_dir.clone(),
                    target_fingerprint,
                    persist_state,
                    winners: cache.winners_reader(),
                    observed: cache.observed_reader(),
                    pending_stages: cache.pending_stages_cell(),
                    saved_bytes: disk_cache_saved_bytes,
                })
                .map_err(|err| map_actor_spawn_error("snapshot worker", &err))?,
            )),
            None => None,
        };
        let resolver = Self {
            device,
            tools,
            target,
            target_fingerprint,
            cache_dir: config.cache_dir.clone(),
            gpl_active,
            enable_tier2: config.enable_tier2,
            headroom: HeadroomMonitor::new(),
            worker,
            snapshot_worker,
            cache,
        };
        schedule_observed_prewarm(
            &resolver.prewarm_context(),
            &resolver.worker,
            &startup_observed,
        );
        Ok(resolver)
    }

    fn prewarm_context(&self) -> PrewarmContext {
        PrewarmContext {
            device: Arc::clone(&self.device),
            tools: Arc::clone(&self.tools),
            target: self.target,
            target_fingerprint: self.target_fingerprint,
            cache_dir: self.cache_dir.clone(),
            gpl_active: self.gpl_active,
            enable_tier2: self.enable_tier2,
            cache: Arc::clone(&self.cache),
            snapshot_worker: self.snapshot_worker.as_ref().map(Arc::clone),
        }
    }

    fn pipeline_meta<T>(
        &self,
        handle: PipelineHandle,
        f: impl FnOnce(&PipelineMetadata) -> T,
    ) -> Option<T> {
        self.cache.pipeline_meta(handle).map(|meta| f(&meta))
    }

    fn builder(&self) -> PipelineBuilder<'_> {
        PipelineBuilder {
            device: self.device.as_ref(),
            tools: self.tools.as_ref(),
            target: &self.target,
            target_fingerprint: self.target_fingerprint,
            cache_dir: self.cache_dir.as_deref(),
            gpl_active: self.gpl_active,
            capture_tier2_template: self.enable_tier2,
            cache: &self.cache,
        }
    }

    fn enqueue_optional_job(&self, job: Option<Box<Tier2Job>>) {
        if let Some(job) = job {
            let key = job.key;
            if let Err(err) = self.worker.enqueue_tier2(*job) {
                eprintln!(
                    "uvr-shader-tiers: compile worker unavailable while queueing {key}: {err}"
                );
                if let Err(cache_err) = self.cache.mark_tier2_enqueue_failed(key) {
                    eprintln!(
                        "uvr-shader-tiers: failed marking tier2 enqueue failure for {key}: {cache_err}"
                    );
                }
            }
        }
    }

    fn collect_completed_retirement_tickets(&self) -> Result<HashSet<SubmissionTicket>, GfxError> {
        let tickets_to_check = self
            .cache
            .retiring_tickets()
            .map_err(|err| map_actor_ask_error("cache", err))?;
        let mut completed = HashSet::new();
        for ticket in tickets_to_check {
            if self.device.is_ticket_completed(ticket)? {
                completed.extend([ticket]);
            }
        }
        Ok(completed)
    }

    pub(crate) fn apply_frame_boundary(
        &self,
        latest_gpu_ticket: Option<SubmissionTicket>,
        regime: HeadroomRegime,
    ) -> Result<FrameOptimizationReport, GfxError> {
        let headroom_available = matches!(regime, HeadroomRegime::Open { .. });
        let drain = self
            .worker
            .set_regime_and_drain(regime)
            .map_err(|err| map_actor_ask_error("compile worker pool", err))?;
        let completed_tickets = self.collect_completed_retirement_tickets()?;
        let outcome = self
            .cache
            .finish_frame_boundary(completed_tickets, drain, latest_gpu_ticket)
            .map_err(|err| map_actor_ask_error("cache", err))?;
        let retired = destroy_pipeline_handles(&outcome.ready_retired, self.device.as_ref());
        let discarded = destroy_pipeline_handles(&outcome.discarded, self.device.as_ref());
        Ok(FrameOptimizationReport {
            headroom_available,
            queued_tier2_jobs: outcome.queued_tier2_jobs,
            completed_swaps: outcome.completed_swaps,
            retired_handles: retired.saturating_add(discarded),
        })
    }

    fn persist_cache_with_mode(&self, drain_pending: bool) -> Result<u64, GfxError> {
        let drain = if drain_pending {
            self.worker.flush_and_drain()
        } else {
            self.worker.cancel_pending_and_wait_in_flight()
        }
        .map_err(|err| map_actor_ask_error("compile worker pool", err))?;
        let drain_outcome = self
            .cache
            .apply_worker_drain(drain, None)
            .map_err(|err| map_actor_ask_error("cache", err))?;
        if let Err(err) = self.device.wait_idle() {
            destroy_pipelines(&drain_outcome.discarded, self.device.as_ref());
            return Err(err);
        }
        let to_destroy = self
            .cache
            .take_retiring_pipelines_through(drain_outcome.retiring_watermark)
            .map_err(|err| map_actor_ask_error("cache", err))?;
        destroy_pipelines(&to_destroy, self.device.as_ref());
        destroy_pipelines(&drain_outcome.discarded, self.device.as_ref());
        self.persist_cache_snapshot()
    }

    fn resolve_or_cache<F>(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
        observed: Option<ObservedPipelineInput>,
        build: F,
    ) -> Result<ResolvedPipeline, GfxError>
    where
        F: FnOnce() -> Result<BuiltPipeline, GfxError>,
    {
        if let Some(lookup) = self.cache.lookup_published_pipeline(kind, pipe_key) {
            if lookup.needs_observation
                && let Some(obs) = observed
            {
                self.cache.record_observed_pipeline(kind, pipe_key, obs);
            }
            return lookup.result;
        }
        if let Some(outcome) = self
            .cache
            .lookup_pipeline(kind, pipe_key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            if outcome.needs_observation
                && let Some(obs) = observed
            {
                self.cache.record_observed_pipeline(kind, pipe_key, obs);
            }
            self.enqueue_optional_job(outcome.tier2_job);
            return outcome.result;
        }
        match build() {
            Ok(pipeline) => {
                let built_handle = pipeline.handle;
                let inserted = match self.cache.insert_pipeline_ready(
                    kind,
                    pipe_key,
                    ReadyPipelineInsert {
                        handle: built_handle,
                        tier: pipeline.tier,
                        driver_cache_hit: pipeline.driver_cache_hit,
                        tier2_template: pipeline.tier2_template,
                        metadata: pipeline.metadata,
                        observed,
                        is_prewarm: false,
                        already_observed: false,
                    },
                ) {
                    Ok(outcome) => outcome,
                    Err(err) => {
                        if let Err(destroy_err) = self.device.destroy_pipeline(built_handle) {
                            eprintln!(
                                "uvr-shader-tiers: failed destroying pipeline {built_handle} after cache error: {destroy_err}"
                            );
                        }
                        return Err(map_actor_ask_error("cache", err));
                    }
                };
                match inserted {
                    CacheInsertOutcome::Inserted {
                        resolved,
                        tier2_job,
                    } => {
                        self.enqueue_optional_job(tier2_job);
                        Ok(resolved)
                    }
                    CacheInsertOutcome::Existing {
                        resolved,
                        tier2_job,
                    } => {
                        if let Err(err) = self.device.destroy_pipeline(built_handle) {
                            eprintln!(
                                "uvr-shader-tiers: failed destroying duplicate pipeline {built_handle}: {err}"
                            );
                        }
                        self.enqueue_optional_job(tier2_job);
                        Ok(resolved)
                    }
                }
            }
            Err(err) => {
                if let Err(cache_err) =
                    self.cache
                        .record_pipeline_failure(kind, pipe_key, err.clone())
                {
                    eprintln!(
                        "uvr-shader-tiers: failed recording pipeline failure in cache actor: {cache_err}"
                    );
                }
                Err(err)
            }
        }
    }
}

impl PipelineResolver for Tier1PipelineResolver {
    fn resolve_graphics(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        let pipe_key = graphics_pipeline_key(desc, variant)?;
        let observed = self.cache_dir.is_some().then(|| ObservedPipelineInput {
            desc: desc.clone(),
            variant: Some(variant.clone()),
            stage_digests: stages.iter().map(|s| (s.stage, s.digest)).collect(),
        });
        self.resolve_or_cache(PipelineCacheKind::Graphics, pipe_key, observed, || {
            self.builder()
                .build_graphics_pipeline(desc, variant, stages)
        })
    }

    fn resolve_compute(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        let pipe_key = compute_pipeline_key(desc, stage.digest);
        let observed = self.cache_dir.is_some().then(|| ObservedPipelineInput {
            desc: desc.clone(),
            variant: None,
            stage_digests: vec![(stage.stage, stage.digest)],
        });
        self.resolve_or_cache(PipelineCacheKind::Compute, pipe_key, observed, || {
            self.builder().build_compute_pipeline(desc, stage)
        })
    }

    fn hint_pipeline_registered(
        &self,
        desc: &PipelineStateDescriptor,
        stages: &[StageBytecodeRef<'_>],
    ) {
        schedule_pso_registration_hint(&self.prewarm_context(), &self.worker, desc, stages);
    }

    fn on_frame_boundary(
        &self,
        sample: FramePaceSample,
    ) -> Result<FrameOptimizationReport, GfxError> {
        let budget_snapshot = self.device.refresh_memory_budgets()?;
        let cpu_sample = read_cpu_ticks();
        let decision = self.headroom.evaluate_decision_with_samples(
            sample,
            budget_snapshot.budgets.is_some(),
            budget_snapshot.pressure,
            cpu_sample,
        );
        let regime = if decision.headroom_available {
            let max_workers = self.worker.worker_count();
            HeadroomRegime::Open {
                concurrency: decision.idle_cores.clamp(1, max_workers),
            }
        } else {
            HeadroomRegime::Tight
        };
        self.apply_frame_boundary(sample.latest_gpu_ticket, regime)
    }

    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        self.persist_cache_with_mode(true)
    }

    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        match &self.snapshot_worker {
            Some(worker) => worker.write_snapshot_sync().map_err(map_snapshot_error),
            None => Ok(0),
        }
    }

    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        match &self.snapshot_worker {
            Some(worker) => worker
                .schedule()
                .map_err(|err| map_actor_ask_error("snapshot worker", err)),
            None => Ok(()),
        }
    }

    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        self.persist_cache_with_mode(false)
    }

    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(self.cache.stats())
    }

    fn pipeline_descriptor_slot_count(&self, handle: PipelineHandle) -> Option<u32> {
        self.pipeline_meta(handle, |meta| meta.descriptor_slot_count)
    }

    fn pipeline_sampler_slot_count(&self, handle: PipelineHandle) -> Option<u32> {
        self.pipeline_meta(handle, |meta| meta.sampler_slot_count)
    }

    fn pipeline_table_slot_limits(&self, handle: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        self.pipeline_meta(handle, |meta| meta.table_slot_limits.clone())
    }

    fn pipeline_sampler_table_slot_limits(
        &self,
        handle: PipelineHandle,
    ) -> Option<Vec<(u32, u32)>> {
        self.pipeline_meta(handle, |meta| meta.sampler_table_slot_limits.clone())
    }

    fn pipeline_inline_samplers(
        &self,
        handle: PipelineHandle,
    ) -> Option<Vec<InlineSamplerBinding>> {
        self.pipeline_meta(handle, |meta| meta.inline_samplers.clone())
    }

    fn pipeline_uses_sampler_heap(&self, handle: PipelineHandle) -> bool {
        self.pipeline_meta(handle, |meta| meta.uses_sampler_heap)
            .unwrap_or(false)
    }

    fn pipeline_uses_global_va_table(&self, handle: PipelineHandle) -> bool {
        self.pipeline_meta(handle, |meta| meta.uses_global_va_table)
            .unwrap_or(false)
    }

    fn pipeline_uses_buffer_stride_table(&self, handle: PipelineHandle) -> bool {
        self.pipeline_meta(handle, |meta| meta.uses_buffer_stride_table)
            .unwrap_or(false)
    }

    fn compute_workgroup_size(&self, handle: PipelineHandle) -> Option<[u32; 3]> {
        self.pipeline_meta(handle, |meta| meta.compute_workgroup_size)
            .flatten()
    }
}

impl Drop for Tier1PipelineResolver {
    fn drop(&mut self) {
        let unapplied = self.worker.shutdown_and_join();
        if let Some(snapshot_worker) = self.snapshot_worker.as_ref() {
            snapshot_worker.shutdown_and_join();
        }
        if let Err(err) = self.device.wait_idle() {
            eprintln!("uvr-shader-tiers: failed waiting for device idle before teardown: {err}");
        }
        let unapplied_handles: Vec<PipelineHandle> =
            unapplied.into_iter().map(|item| item.handle).collect();
        destroy_pipelines(&unapplied_handles, self.device.as_ref());
        match self.cache.shutdown_and_take_handles() {
            Ok(handles) => destroy_teardown_handles(handles, self.device.as_ref()),
            Err(err) => {
                eprintln!("uvr-shader-tiers: failed shutting down cache actor on teardown: {err}");
            }
        }
    }
}
