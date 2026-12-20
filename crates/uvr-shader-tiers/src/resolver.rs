// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::mem;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GpuFeatureFlags, GraphicsDevice, InlineSamplerBinding, PipelineCacheStats, PipelineHandle,
    PipelineResolver, PipelineResolverConfig, PipelineResolverFactory, PipelineStateDescriptor,
    ResolvedPipeline, StageBytecodeRef, SubmissionTicket,
};
use uvr_shader_core::{LoweringTarget, ShaderStageTools};

use crate::cache::{
    CacheInsertOutcome, PipelineCacheKind, PipelineMetadata, ReadyPipelineInsert, ResolverCache,
};
use crate::disk_cache::{
    StartupCacheData, digest_non_empty, digest_winners, load_startup_cache, persist_disk_cache,
};
use crate::gpl_build::{BuiltPipeline, PipelineBuilder};
use crate::headroom::HeadroomTracker;
use crate::keys::{compute_pipeline_key, graphics_pipeline_key};
use crate::worker::{Tier2Job, Tier2Worker, WorkerDrain};

pub struct Tier1ResolverFactory {
    tools: Arc<ShaderStageTools>,
}

impl Tier1ResolverFactory {
    #[must_use]
    pub fn new(tools: ShaderStageTools) -> Self {
        Self {
            tools: Arc::new(tools),
        }
    }
}

impl PipelineResolverFactory for Tier1ResolverFactory {
    fn create_resolver(
        &self,
        device: Arc<dyn GraphicsDevice>,
        config: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        Ok(Arc::new(Tier1PipelineResolver::new(
            device,
            Arc::clone(&self.tools),
            config,
        )?))
    }
}

struct PersistedCacheState {
    last_vkcache_digest: Option<[u8; 32]>,
    last_winners_digest: Option<[u8; 32]>,
}

pub struct Tier1PipelineResolver {
    device: Arc<dyn GraphicsDevice>,
    tools: Arc<ShaderStageTools>,
    target: LoweringTarget,
    gpl_active: bool,
    cache_dir: Option<PathBuf>,
    headroom: Mutex<HeadroomTracker>,
    worker: Option<Tier2Worker>,
    persist_state: Mutex<PersistedCacheState>,
    cache: Mutex<ResolverCache>,
}

impl Tier1PipelineResolver {
    pub(crate) fn new(
        device: Arc<dyn GraphicsDevice>,
        tools: Arc<ShaderStageTools>,
        config: &PipelineResolverConfig,
    ) -> Result<Self, GfxError> {
        let caps = device.capabilities();
        let target = LoweringTarget::from_gpu_capabilities(caps);
        let gpl_active = caps.features.contains(
            GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY | GpuFeatureFlags::GPL_FAST_LINKING,
        );
        let startup = config
            .cache_dir
            .as_deref()
            .map_or_else(StartupCacheData::default, |dir| {
                load_startup_cache(dir, device.as_ref())
            });
        let persist_state = PersistedCacheState {
            last_vkcache_digest: startup.loaded_vkcache_digest,
            last_winners_digest: digest_winners(&startup.warm_winners),
        };
        let worker = if config.enable_tier2 {
            Some(Tier2Worker::spawn(Arc::clone(&device))?)
        } else {
            None
        };
        Ok(Self {
            device,
            tools,
            target,
            gpl_active,
            cache_dir: config.cache_dir.clone(),
            headroom: Mutex::new(HeadroomTracker::new()),
            worker,
            persist_state: Mutex::new(persist_state),
            cache: Mutex::new(ResolverCache::new(gpl_active, config.enable_tier2, startup)),
        })
    }

    fn lock_cache(&self) -> Result<MutexGuard<'_, ResolverCache>, GfxError> {
        self.cache
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)
    }

    fn lock_persist_state(&self) -> Result<MutexGuard<'_, PersistedCacheState>, GfxError> {
        self.persist_state
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)
    }

    fn pipeline_meta<T>(
        &self,
        handle: PipelineHandle,
        f: impl FnOnce(&PipelineMetadata) -> T,
    ) -> Option<T> {
        self.lock_cache()
            .ok()
            .and_then(|cache| cache.pipeline_meta.get(&handle).map(f))
    }

    fn lock_headroom(&self) -> Result<MutexGuard<'_, HeadroomTracker>, GfxError> {
        self.headroom
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)
    }

    fn builder(&self) -> PipelineBuilder<'_> {
        PipelineBuilder {
            device: self.device.as_ref(),
            tools: self.tools.as_ref(),
            target: &self.target,
            gpl_active: self.gpl_active,
            capture_tier2_template: self.worker.is_some(),
            cache: &self.cache,
        }
    }

    fn enqueue_optional_job(&self, job: Option<Box<Tier2Job>>) -> Result<(), GfxError> {
        if let (Some(worker), Some(job)) = (&self.worker, job) {
            worker.enqueue(*job)?;
        }
        Ok(())
    }

    fn destroy_pipeline_handles(&self, handles: &[PipelineHandle]) -> u64 {
        let mut destroyed = 0u64;
        for &handle in handles {
            if let Err(err) = self.device.destroy_pipeline(handle) {
                eprintln!("uvr-shader-tiers: failed destroying retired pipeline {handle}: {err}");
            } else {
                destroyed = destroyed.saturating_add(1);
            }
        }
        destroyed
    }

    fn collect_completed_retirement_tickets(&self) -> Result<HashSet<SubmissionTicket>, GfxError> {
        let tickets_to_check: HashSet<SubmissionTicket> = {
            let cache = self.lock_cache()?;
            cache
                .retiring_pipelines
                .iter()
                .filter_map(|entry| entry.retire_after)
                .collect()
        };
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
        headroom_available: bool,
    ) -> Result<FrameOptimizationReport, GfxError> {
        let drain = match &self.worker {
            Some(worker) => worker.set_headroom_and_drain(headroom_available)?,
            None => WorkerDrain::default(),
        };
        let completed_tickets = self.collect_completed_retirement_tickets()?;
        let (ready_retired, completed_swaps, discarded, queued_tier2_jobs) = {
            let mut cache = self.lock_cache()?;
            let ready_retired = cache.drain_completed_retirements(&completed_tickets);
            let (completed_swaps, discarded) = cache.apply_worker_drain(drain, latest_gpu_ticket);
            (
                ready_retired,
                completed_swaps,
                discarded,
                cache.stats.tier2_pending,
            )
        };
        let retired_handles = self.destroy_pipeline_handles(&ready_retired);
        let discarded_count = self.destroy_pipeline_handles(&discarded);
        Ok(FrameOptimizationReport {
            headroom_available,
            queued_tier2_jobs,
            completed_swaps,
            retired_handles: retired_handles.saturating_add(discarded_count),
        })
    }

    fn write_cache_snapshot(&self) -> Result<u64, GfxError> {
        let Some(cache_dir) = &self.cache_dir else {
            return Ok(0);
        };
        let mut persist_state = self.lock_persist_state()?;
        let winners = {
            let cache = self.lock_cache()?;
            cache.promoted_winners.clone()
        };
        let vkcache_bytes = self.device.export_pipeline_cache()?;
        let vkcache_digest = digest_non_empty(&vkcache_bytes);
        let winners_digest = digest_winners(&winners);
        if vkcache_digest == persist_state.last_vkcache_digest
            && winners_digest == persist_state.last_winners_digest
        {
            return Ok(0);
        }
        let saved_bytes = persist_disk_cache(
            cache_dir,
            &self.device.capabilities().pipeline_cache_id,
            &vkcache_bytes,
            &winners,
        )?;
        if vkcache_digest.is_some() {
            persist_state.last_vkcache_digest = vkcache_digest;
        }
        if winners_digest.is_some() {
            persist_state.last_winners_digest = winners_digest;
        }
        let mut cache = self.lock_cache()?;
        cache.stats.disk_cache_saved_bytes = saved_bytes;
        Ok(saved_bytes)
    }

    fn persist_cache_with_mode(&self, drain_pending: bool) -> Result<u64, GfxError> {
        let drain = match &self.worker {
            Some(worker) if drain_pending => worker.flush_and_drain()?,
            Some(worker) => worker.cancel_pending_and_wait_in_flight()?,
            None => WorkerDrain::default(),
        };
        let discarded = {
            let mut cache = self.lock_cache()?;
            let (_, discarded) = cache.apply_worker_drain(drain, None);
            discarded
        };
        self.device.wait_idle()?;
        let to_destroy: Vec<PipelineHandle> = {
            let mut cache = self.lock_cache()?;
            mem::take(&mut cache.retiring_pipelines)
                .into_iter()
                .map(|entry| entry.handle)
                .collect()
        };
        for handle in to_destroy.into_iter().chain(discarded) {
            if let Err(err) = self.device.destroy_pipeline(handle) {
                eprintln!("uvr-shader-tiers: failed destroying retired pipeline {handle}: {err}");
            }
        }

        self.write_cache_snapshot()
    }

    fn resolve_or_cache<F>(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
        build: F,
    ) -> Result<ResolvedPipeline, GfxError>
    where
        F: FnOnce() -> Result<BuiltPipeline, GfxError>,
    {
        let cached = {
            let mut cache = self.lock_cache()?;
            cache.lookup_pipeline(kind, pipe_key)
        };
        if let Some(outcome) = cached {
            self.enqueue_optional_job(outcome.tier2_job)?;
            return outcome.result;
        }
        match build() {
            Ok(pipeline) => {
                let built_handle = pipeline.handle;
                let inserted = {
                    let mut cache = self.lock_cache()?;
                    cache.insert_pipeline_ready(
                        kind,
                        pipe_key,
                        ReadyPipelineInsert {
                            handle: built_handle,
                            tier: pipeline.tier,
                            driver_cache_hit: pipeline.driver_cache_hit,
                            tier2_template: pipeline.tier2_template,
                            metadata: PipelineMetadata {
                                descriptor_slot_count: pipeline.descriptor_slot_count,
                                sampler_slot_count: pipeline.sampler_slot_count,
                                table_slot_limits: pipeline.table_slot_limits,
                                sampler_table_slot_limits: pipeline.sampler_table_slot_limits,
                                inline_samplers: pipeline.inline_samplers,
                                uses_sampler_heap: pipeline.uses_sampler_heap,
                                compute_workgroup_size: pipeline.compute_workgroup_size,
                            },
                        },
                    )
                };
                match inserted {
                    CacheInsertOutcome::Inserted {
                        resolved,
                        tier2_job,
                    } => {
                        self.enqueue_optional_job(tier2_job)?;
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
                        self.enqueue_optional_job(tier2_job)?;
                        Ok(resolved)
                    }
                }
            }
            Err(err) => {
                let mut cache = self.lock_cache()?;
                cache.record_pipeline_failure(kind, pipe_key, err.clone());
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
        self.resolve_or_cache(PipelineCacheKind::Graphics, pipe_key, || {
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
        self.resolve_or_cache(PipelineCacheKind::Compute, pipe_key, || {
            self.builder().build_compute_pipeline(desc, stage)
        })
    }

    fn on_frame_boundary(
        &self,
        sample: FramePaceSample,
    ) -> Result<FrameOptimizationReport, GfxError> {
        let headroom_available = {
            let mut tracker = self.lock_headroom()?;
            tracker.evaluate(sample, self.device.as_ref())?
        };
        self.apply_frame_boundary(sample.latest_gpu_ticket, headroom_available)
    }

    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        self.persist_cache_with_mode(true)
    }

    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        self.write_cache_snapshot()
    }

    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        self.persist_cache_with_mode(false)
    }

    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        let cache = self.lock_cache()?;
        Ok(cache.stats)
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

    fn compute_workgroup_size(&self, handle: PipelineHandle) -> Option<[u32; 3]> {
        self.pipeline_meta(handle, |meta| meta.compute_workgroup_size)
            .flatten()
    }
}

impl Drop for Tier1PipelineResolver {
    fn drop(&mut self) {
        let unapplied = self
            .worker
            .as_mut()
            .map_or_else(Vec::new, Tier2Worker::shutdown_and_join);
        if let Err(err) = self.device.wait_idle() {
            eprintln!("uvr-shader-tiers: failed waiting for device idle before teardown: {err}");
        }
        for item in unapplied {
            if let Err(err) = self.device.destroy_pipeline(item.handle) {
                eprintln!(
                    "uvr-shader-tiers: failed destroying unapplied tier2 pipeline {}: {err}",
                    item.handle
                );
            }
        }
        let cache = match self.cache.get_mut() {
            Ok(c) => c,
            Err(poisoned) => poisoned.into_inner(),
        };
        cache.destroy_all(self.device.as_ref());
    }
}
