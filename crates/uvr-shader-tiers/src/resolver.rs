// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_actor::Latest;
use uvr_gfx_core::{
    CompileActivityObserver, ContentDigest, DrawVariantKey, FrameOptimizationReport,
    FramePaceSample, GfxError, GpuFeatureFlags, GraphicsDevice, GraphicsResolveOutcome,
    InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineResolver,
    PipelineResolverConfig, PipelineStateDescriptor, ResolvedPipeline, StageBytecodeOwned,
    StageBytecodeRef,
};
use uvr_shader_core::{LoweringTarget, ShaderStageTools};

use crate::bin_io::lowering_target_fingerprint;
use crate::cache::{PipelineCacheKind, PipelineMetadata, ResolverCache, destroy_teardown_handles};
use crate::cache_actor::CacheStore;
use crate::cache_types::PipelineLayoutFlags;
use crate::cache_types::{destroy_pipelines, map_actor_ask_error, map_actor_spawn_error};
use crate::disk_cache::{StartupCacheData, digest_winners, load_startup_cache};
use crate::gpl_build::{LiftedIrRetention, PipelineBuilder};
use crate::headroom::{HeadroomMonitor, read_cpu_ticks};
use crate::observed_cache::{
    ObservedPipelineEntry, digest_observed_manifest, digest_observed_manifest_with_hits,
};
use crate::prewarm::{PrewarmContext, schedule_observed_prewarm, schedule_pso_registration_hint};
use crate::snapshot_worker::{
    CacheSnapshotContext, CacheSnapshotWorker, PersistedCacheState, SnapshotWorkerError,
};
use crate::stage_cache::stage_compiler_fingerprint;
use crate::stage_costs::StageCostIndex;
use crate::tier2_build::Tier2BuildEnv;
use crate::worker::{CompileWorkerPool, HeadroomRegime};
use uvr_runtime_core::TelemetrySink;

pub(crate) fn map_snapshot_error(err: SnapshotWorkerError) -> GfxError {
    match err {
        SnapshotWorkerError::Actor(ask_err) => map_actor_ask_error("snapshot worker", ask_err),
        SnapshotWorkerError::Persist(gfx_err) => gfx_err,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimestampQueryMode {
    Supported,
    Unsupported,
}

pub struct Tier1PipelineResolver {
    pub(crate) device: Arc<dyn GraphicsDevice>,
    pub(crate) tools: Arc<ShaderStageTools>,
    target: LoweringTarget,
    target_fingerprint: ContentDigest,
    compiler_fingerprint: ContentDigest,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) gpl_active: bool,
    pub(crate) enable_tier2: bool,
    pub(crate) timestamp_mode: TimestampQueryMode,
    frame_index: AtomicU64,
    pub(crate) async_graphics_compile: bool,
    pub(crate) headroom: HeadroomMonitor,
    pub(crate) worker: CompileWorkerPool,
    pub(crate) snapshot_worker: Option<Arc<CacheSnapshotWorker>>,
    pub(crate) cache: Arc<CacheStore>,
    pub(crate) stage_costs: StageCostIndex,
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
        let compiler_fingerprint = stage_compiler_fingerprint();
        let gpl_active = caps.features.contains(
            GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY | GpuFeatureFlags::GPL_FAST_LINKING,
        );
        let timestamp_mode = if caps.supports_pipeline_timestamps() {
            TimestampQueryMode::Supported
        } else {
            TimestampQueryMode::Unsupported
        };
        let mut startup = config
            .cache_dir
            .as_deref()
            .map_or_else(StartupCacheData::default, |dir| {
                load_startup_cache(dir, device.as_ref())
            });
        let startup_observed: Vec<(
            (PipelineCacheKind, ContentDigest),
            Arc<ObservedPipelineEntry>,
        )> = startup
            .observed_pipelines
            .iter()
            .map(|(&key, entry)| (key, Arc::clone(entry)))
            .collect();
        let persist_state = PersistedCacheState::new(
            startup.loaded_vkcache_digest,
            digest_winners(&startup.warm_winners),
            digest_observed_manifest(&startup.observed_pipelines),
            digest_observed_manifest_with_hits(&startup.observed_pipelines),
        )
        .with_vkcache_shards(std::mem::take(&mut startup.loaded_vkcache_shards));
        let disk_cache_saved_bytes = Latest::new(0);
        let cache = Arc::new(
            CacheStore::spawn(
                Arc::clone(&device),
                ResolverCache::new(caps, gpl_active, config.enable_tier2, startup),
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
                    pending_vk_deltas: VecDeque::new(),
                    winners: cache.winners_reader(),
                    cache: Arc::clone(&cache),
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
            compiler_fingerprint,
            cache_dir: config.cache_dir.clone(),
            gpl_active,
            enable_tier2: config.enable_tier2,
            timestamp_mode,
            frame_index: AtomicU64::new(0),
            async_graphics_compile: config.async_graphics_compile,
            headroom: HeadroomMonitor::new(),
            worker,
            snapshot_worker,
            cache,
            stage_costs: StageCostIndex::new(),
        };
        let prewarm_ctx = resolver.prewarm_context();
        if let Err(err) = resolver.worker.set_prewarm_context(prewarm_ctx.clone()) {
            eprintln!("uvr-shader-tiers: failed installing prewarm context on worker pool: {err}");
        }
        schedule_observed_prewarm(&prewarm_ctx, &resolver.worker, startup_observed);
        Ok(resolver)
    }

    pub(crate) fn attach_telemetry(&self, sink: Arc<dyn TelemetrySink>) {
        self.worker.attach_telemetry(sink);
    }

    fn evaluate_headroom_regime(
        &self,
        sample: FramePaceSample,
    ) -> Result<HeadroomRegime, GfxError> {
        let budget_snapshot = self.device.refresh_memory_budgets()?;
        let cpu_sample = read_cpu_ticks();
        Ok(self.headroom.evaluate_regime_with_samples(
            sample,
            budget_snapshot.budgets.is_some(),
            budget_snapshot.pressure,
            cpu_sample,
            self.worker.active_background_count(),
        ))
    }

    pub(crate) fn next_frame_index(&self) -> u64 {
        self.frame_index
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1)
    }

    pub(crate) fn tier2_build_env(&self) -> Tier2BuildEnv {
        Tier2BuildEnv {
            device: Arc::clone(&self.device),
            tools: Arc::clone(&self.tools),
            cache: Arc::clone(&self.cache),
        }
    }

    pub(crate) fn prewarm_context(&self) -> PrewarmContext {
        PrewarmContext {
            device: Arc::clone(&self.device),
            tools: Arc::clone(&self.tools),
            target: self.target,
            target_fingerprint: self.target_fingerprint,
            compiler_fingerprint: self.compiler_fingerprint,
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

    pub(crate) fn builder(&self) -> PipelineBuilder<'_> {
        PipelineBuilder {
            device: self.device.as_ref(),
            tools: self.tools.as_ref(),
            target: &self.target,
            target_fingerprint: self.target_fingerprint,
            compiler_fingerprint: self.compiler_fingerprint,
            cache_dir: self.cache_dir.as_deref(),
            persist_stage_artifacts: true,
            lifted_ir_retention: LiftedIrRetention::RetainInRam,
            gpl_active: self.gpl_active,
            capture_tier2_template: self.enable_tier2,
            cache: &self.cache,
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
        self.resolve_graphics_with_observer(desc, variant, stages, None)
    }

    fn resolve_graphics_non_blocking(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        self.resolve_graphics_non_blocking_impl(desc, variant, stages, None)
    }

    fn resolve_graphics_non_blocking_observed(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
        observer: &mut dyn CompileActivityObserver,
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        self.resolve_graphics_non_blocking_impl(desc, variant, stages, Some(observer))
    }

    fn supports_async_graphics(&self) -> bool {
        self.async_graphics_compile
    }

    fn record_deferred_draw(&self) {
        self.cache.record_async_graphics_deferred_draw();
    }

    fn resolve_compute(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        self.resolve_compute_with_observer(desc, stage, None)
    }

    fn resolve_compute_observed(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
        observer: &mut dyn CompileActivityObserver,
    ) -> Result<ResolvedPipeline, GfxError> {
        self.resolve_compute_with_observer(desc, stage, Some(observer))
    }

    fn estimate_compile_cost(&self, stages: &[StageBytecodeOwned]) -> Option<u64> {
        self.stage_costs.estimate(&self.tools, stages)
    }

    fn hint_pipeline_registered(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        stages: &[StageBytecodeOwned],
    ) {
        schedule_pso_registration_hint(
            &self.cache,
            &self.worker,
            |compiled| self.estimate_compile_cost(compiled),
            desc,
            stages,
        );
        self.refresh_headroom_if_needed();
    }

    fn on_frame_boundary(
        &self,
        sample: FramePaceSample,
    ) -> Result<FrameOptimizationReport, GfxError> {
        if sample.frame_duration_ns.is_some() {
            self.headroom.mark_present_observed();
        }
        let frame_index = self.next_frame_index();
        let has_worker = self.worker.has_work_or_drain();
        let has_retiring = self.cache.has_retiring_pipelines();
        let has_evals = self.cache.has_active_evaluations();
        let can_poll_timestamps = self.enable_tier2
            && self.timestamp_mode == TimestampQueryMode::Supported
            && self.cache.needs_timing_samples();
        if !has_worker && !has_retiring && !has_evals {
            if !can_poll_timestamps {
                return Ok(FrameOptimizationReport::default());
            }
            let device_timings = self.device.drain_pipeline_timestamps()?;
            if device_timings.is_empty() {
                return Ok(FrameOptimizationReport::default());
            }
            let regime = self.evaluate_headroom_regime(sample)?;
            return self.apply_frame_boundary_with_timings_at(
                frame_index,
                sample.latest_gpu_ticket,
                regime,
                device_timings,
            );
        }
        let regime = self.evaluate_headroom_regime(sample)?;
        self.apply_frame_boundary_at(frame_index, sample.latest_gpu_ticket, regime)
    }

    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        self.persist_cache_with_mode(true)
    }

    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        match &self.snapshot_worker {
            Some(worker) => worker
                .write_snapshot_sync(false)
                .map_err(map_snapshot_error),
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
        let mut stats = self.cache.stats();
        stats.prewarm_queued = stats
            .prewarm_queued
            .saturating_add(self.worker.prewarm_queued_count());
        stats.async_graphics_queued = stats
            .async_graphics_queued
            .saturating_add(self.worker.async_graphics_queued_count());
        stats.async_graphics_failed = stats
            .async_graphics_failed
            .saturating_add(self.worker.async_graphics_failed_count());
        stats.async_graphics_cancelled = stats
            .async_graphics_cancelled
            .saturating_add(self.worker.async_graphics_cancelled_count());
        Ok(stats)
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

    fn pipeline_fixed_storage_image_bindings(&self, handle: PipelineHandle) -> Vec<u32> {
        self.pipeline_meta(handle, |meta| meta.fixed_storage_image_bindings.clone())
            .unwrap_or_default()
    }

    fn pipeline_uses_sampler_heap(&self, handle: PipelineHandle) -> bool {
        self.pipeline_meta(handle, |meta| {
            meta.layout_flags
                .contains(PipelineLayoutFlags::SAMPLER_HEAP)
        })
        .unwrap_or(false)
    }

    fn pipeline_uses_global_va_table(&self, handle: PipelineHandle) -> bool {
        self.pipeline_meta(handle, |meta| {
            meta.layout_flags
                .contains(PipelineLayoutFlags::GLOBAL_VA_TABLE)
        })
        .unwrap_or(false)
    }

    fn pipeline_uses_buffer_stride_table(&self, handle: PipelineHandle) -> bool {
        self.pipeline_meta(handle, |meta| {
            meta.layout_flags
                .contains(PipelineLayoutFlags::BUFFER_STRIDE_TABLE)
        })
        .unwrap_or(false)
    }

    fn pipeline_uses_resource_heap(&self, handle: PipelineHandle) -> bool {
        self.pipeline_meta(handle, |meta| {
            meta.layout_flags
                .contains(PipelineLayoutFlags::RESOURCE_HEAP)
        })
        .unwrap_or(false)
    }

    fn pipeline_uses_resource_heap_sampled_images(&self, handle: PipelineHandle) -> bool {
        self.pipeline_meta(handle, |meta| {
            meta.layout_flags
                .contains(PipelineLayoutFlags::RESOURCE_HEAP_SAMPLED_IMAGES)
        })
        .unwrap_or(false)
    }

    fn pipeline_uses_resource_heap_storage_images(&self, handle: PipelineHandle) -> bool {
        self.pipeline_meta(handle, |meta| {
            meta.layout_flags
                .contains(PipelineLayoutFlags::RESOURCE_HEAP_STORAGE_IMAGES)
        })
        .unwrap_or(false)
    }

    fn pipeline_uses_resource_heap_stride_table(&self, handle: PipelineHandle) -> bool {
        self.pipeline_meta(handle, |meta| {
            meta.layout_flags
                .contains(PipelineLayoutFlags::RESOURCE_HEAP_STRIDE_TABLE)
        })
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
