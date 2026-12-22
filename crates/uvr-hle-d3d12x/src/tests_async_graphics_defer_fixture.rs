// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GraphicsDevice, GraphicsResolveOutcome, InlineSamplerBinding, PipelineCacheStats,
    PipelineErrorKind, PipelineHandle, PipelineResolver, PipelineResolverConfig,
    PipelineResolverFactory, PipelineStateDescriptor, PipelineTier, ResolvedPipeline,
    StageBytecodeOwned, StageBytecodeRef,
};
use uvr_runtime_core::{
    DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent, ShaderCompileActivity, TelemetrySink,
};

#[derive(Clone, Copy)]
pub(super) enum ScriptedGraphicsMode {
    Ready(u64),
    ReadyFirstAsyncClaim(u64),
    PendingAsync,
    Fail,
}

pub(super) struct ScriptedAsyncResolverState {
    modes: ConsistentCell<BTreeMap<ContentDigest, ScriptedGraphicsMode>>,
    pub(super) seen_async_config: AtomicBool,
    pub(super) compute_calls: AtomicUsize,
    pub(super) deferred_draws: AtomicU64,
}

impl ScriptedAsyncResolverState {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            modes: ConsistentCell::new(BTreeMap::new()),
            seen_async_config: AtomicBool::new(false),
            compute_calls: AtomicUsize::new(0),
            deferred_draws: AtomicU64::new(0),
        })
    }

    pub(super) fn set_mode(&self, digest: ContentDigest, mode: ScriptedGraphicsMode) {
        self.modes.modify(|cur| {
            let mut next = cur.clone();
            next.extend([(digest, mode)]);
            (next, ())
        });
    }
}

pub(super) fn handle_nz(id: u64) -> PipelineHandle {
    PipelineHandle::new(NonZeroU64::new(id).unwrap_or(NonZeroU64::MIN))
}

struct ScriptedAsyncResolver(Arc<ScriptedAsyncResolverState>);

impl PipelineResolver for ScriptedAsyncResolver {
    fn resolve_graphics(
        &self,
        _: &PipelineStateDescriptor,
        _: &DrawVariantKey,
        _: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        panic!("async graphics path should call resolve_graphics_non_blocking")
    }

    fn resolve_graphics_non_blocking(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        _: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        let mode = stages
            .first()
            .and_then(|stage| self.0.modes.read().get(&stage.digest).copied())
            .unwrap_or(ScriptedGraphicsMode::PendingAsync);
        match mode {
            ScriptedGraphicsMode::Ready(id) => {
                Ok(GraphicsResolveOutcome::Ready(ResolvedPipeline {
                    handle: handle_nz(id),
                    tier: PipelineTier::Tier1FastLinked,
                    gpl_fast_linked: true,
                    cache_hit: true,
                    driver_cache_hit: false,
                }))
            }
            ScriptedGraphicsMode::ReadyFirstAsyncClaim(id) => {
                Ok(GraphicsResolveOutcome::Ready(ResolvedPipeline {
                    handle: handle_nz(id),
                    tier: PipelineTier::Tier1FastLinked,
                    gpl_fast_linked: true,
                    cache_hit: false,
                    driver_cache_hit: false,
                }))
            }
            ScriptedGraphicsMode::PendingAsync => Ok(GraphicsResolveOutcome::CompilingAsync {
                job_key: desc.pipeline_digest,
            }),
            ScriptedGraphicsMode::Fail => Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::EmptyShaderBytecode,
            }),
        }
    }

    fn supports_async_graphics(&self) -> bool {
        true
    }

    fn record_deferred_draw(&self) {
        assert!(self.0.deferred_draws.fetch_add(1, Ordering::SeqCst) < u64::MAX);
    }

    fn resolve_compute(
        &self,
        _: &PipelineStateDescriptor,
        _: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        assert!(self.0.compute_calls.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(ResolvedPipeline {
            handle: handle_nz(900),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn on_frame_boundary(&self, _: FramePaceSample) -> Result<FrameOptimizationReport, GfxError> {
        Ok(FrameOptimizationReport::default())
    }
    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        Ok(())
    }
    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        Ok(0)
    }
    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(PipelineCacheStats::default())
    }
    fn pipeline_descriptor_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        None
    }
    fn pipeline_sampler_slot_count(&self, _: PipelineHandle) -> Option<u32> {
        None
    }
    fn pipeline_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_sampler_table_slot_limits(&self, _: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }
    fn pipeline_inline_samplers(&self, _: PipelineHandle) -> Option<Vec<InlineSamplerBinding>> {
        None
    }
    fn pipeline_uses_sampler_heap(&self, _: PipelineHandle) -> bool {
        false
    }
    fn pipeline_uses_global_va_table(&self, _: PipelineHandle) -> bool {
        false
    }
    fn compute_workgroup_size(&self, _: PipelineHandle) -> Option<[u32; 3]> {
        None
    }
}

pub(super) struct ScriptedAsyncResolverFactory(pub(super) Arc<ScriptedAsyncResolverState>);

impl PipelineResolverFactory for ScriptedAsyncResolverFactory {
    fn create_resolver(
        &self,
        _: Arc<dyn GraphicsDevice>,
        config: &PipelineResolverConfig,
    ) -> Result<Arc<dyn PipelineResolver>, GfxError> {
        self.0
            .seen_async_config
            .store(config.async_graphics_compile, Ordering::Release);
        Ok(Arc::new(ScriptedAsyncResolver(Arc::clone(&self.0))))
    }
}

pub(super) struct CountingTelemetrySink(ConsistentCell<Vec<(DxMetricKind, u64)>>);

impl CountingTelemetrySink {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self(ConsistentCell::new(Vec::new())))
    }

    pub(super) fn total(&self, target: DxMetricKind) -> u64 {
        self.0
            .read()
            .iter()
            .filter(|(kind, _)| *kind == target)
            .map(|(_, count)| *count)
            .sum()
    }
}

impl TelemetrySink for CountingTelemetrySink {
    fn metrics_enabled(&self) -> bool {
        true
    }
    fn record_dx_metric(&self, kind: DxMetricKind, count: u64) {
        self.0.modify(|cur| {
            let mut next = cur.clone();
            next.push((kind, count));
            (next, ())
        });
    }
    fn dx_trace_enabled(&self) -> bool {
        false
    }
    fn record_dx_trace(&self, _: DxTraceEvent<'_>) {}
    fn record_io(&self, _: IoMetricKind, _: u64, _: u64) {}
    fn record_io_file(&self, _: &str, _: u64) {}
    fn record_audio_playback(&self, _: uvr_runtime_core::AudioPlaybackTelemetry) {}
    fn record_missing_api(&self, _: MissingApiEvent<'_>) {}
    fn set_shader_compile_activity(&self, _: u64, _: Option<ShaderCompileActivity>) {}
}
