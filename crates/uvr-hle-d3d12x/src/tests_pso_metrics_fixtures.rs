// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::ThreadId;

use uvr_actor::ConsistentCell;

use uvr_gfx_core::{
    CompileActivityObserver, ContentDigest, DrawVariantKey, FrameOptimizationReport,
    FramePaceSample, GfxError, GraphicsResolveOutcome, InlineSamplerBinding, PipelineCacheStats,
    PipelineErrorKind, PipelineHandle, PipelineKind, PipelineResolver, PipelineStageMask,
    PipelineStateDescriptor, PipelineTier, PixelFormat, PrimitiveTopology, ResolvedPipeline,
    ShaderStage, StageBytecodeOwned, StageBytecodeRef,
};
use uvr_runtime_core::{
    DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent, ShaderCompileActivity, TelemetrySink,
};

use crate::pso_abi_types::ParsedPipelineDesc;
use crate::pso_resolve::SubmittedPipelineJob;

pub(crate) struct RecordingTelemetrySink {
    enabled: AtomicBool,
    dx_metrics: ConsistentCell<Vec<(DxMetricKind, u64)>>,
    activities: ConsistentCell<Vec<(u64, Option<ShaderCompileActivity>)>>,
}

impl RecordingTelemetrySink {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled: AtomicBool::new(enabled),
            dx_metrics: ConsistentCell::new(Vec::new()),
            activities: ConsistentCell::new(Vec::new()),
        }
    }

    pub(crate) fn dx_metrics(&self) -> Vec<(DxMetricKind, u64)> {
        (*self.dx_metrics.read()).clone()
    }

    pub(crate) fn activities(&self) -> Vec<(u64, Option<ShaderCompileActivity>)> {
        (*self.activities.read()).clone()
    }

    pub(crate) fn count_metric(&self, target: DxMetricKind) -> u64 {
        self.dx_metrics()
            .into_iter()
            .filter(|(kind, _)| *kind == target)
            .map(|(_, count)| count)
            .sum()
    }
}

impl TelemetrySink for RecordingTelemetrySink {
    fn metrics_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    fn record_dx_metric(&self, kind: DxMetricKind, count: u64) {
        self.dx_metrics.modify(|current| {
            let mut next = current.clone();
            next.push((kind, count));
            (next, ())
        });
    }

    fn dx_trace_enabled(&self) -> bool {
        false
    }

    fn record_dx_trace(&self, _event: DxTraceEvent<'_>) {}

    fn record_io(&self, _kind: IoMetricKind, _ops: u64, _bytes: u64) {}

    fn record_io_file(&self, _path: &str, _bytes: u64) {}

    fn record_audio_playback(&self, _: uvr_runtime_core::AudioPlaybackTelemetry) {}
    fn record_missing_api(&self, _event: MissingApiEvent<'_>) {}

    fn set_shader_compile_activity(&self, token: u64, activity: Option<ShaderCompileActivity>) {
        self.activities.modify(|current| {
            let mut next = current.clone();
            next.push((token, activity));
            (next, ())
        });
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StubGraphicsBehavior {
    Ready,
    Fail,
    AsyncPending,
    AsyncSyncFallback,
}

pub(crate) struct StubResolver {
    graphics_behavior: StubGraphicsBehavior,
    cache_hit: bool,
    driver_cache_hit: bool,
    cost_from_digest: bool,
    pub(super) calls: AtomicUsize,
    pub(crate) estimated_cost_calls: AtomicUsize,
    pub(super) snapshot_persists: AtomicUsize,
    pub(super) snapshot_schedules: AtomicUsize,
    barrier: Option<crate::tests::direct::ActorBarrier>,
    pub(super) leaders: AtomicUsize,
    pub(super) threads: ConsistentCell<HashSet<ThreadId>>,
    pub(super) compute_threads: ConsistentCell<HashSet<ThreadId>>,
}

impl StubResolver {
    pub(crate) fn new(fail_graphics: bool) -> Self {
        Self {
            graphics_behavior: if fail_graphics {
                StubGraphicsBehavior::Fail
            } else {
                StubGraphicsBehavior::Ready
            },
            cache_hit: false,
            driver_cache_hit: false,
            cost_from_digest: false,
            calls: AtomicUsize::new(0),
            estimated_cost_calls: AtomicUsize::new(0),
            snapshot_persists: AtomicUsize::new(0),
            snapshot_schedules: AtomicUsize::new(0),
            barrier: None,
            leaders: AtomicUsize::new(0),
            threads: ConsistentCell::new(HashSet::new()),
            compute_threads: ConsistentCell::new(HashSet::new()),
        }
    }

    pub(crate) fn with_async_graphics_and_compute_barrier(count: usize) -> Self {
        Self {
            graphics_behavior: StubGraphicsBehavior::AsyncPending,
            barrier: Some(crate::tests::direct::ActorBarrier::new(count)),
            ..Self::new(false)
        }
    }

    pub(crate) fn with_async_graphics_sync_fallback() -> Self {
        Self {
            graphics_behavior: StubGraphicsBehavior::AsyncSyncFallback,
            ..Self::new(false)
        }
    }

    pub(crate) fn with_cost_from_digest() -> Self {
        Self {
            cost_from_digest: true,
            ..Self::new(false)
        }
    }

    pub(crate) fn with_cache_hit(cache_hit: bool) -> Self {
        Self {
            cache_hit,
            ..Self::new(false)
        }
    }

    pub(super) fn with_driver_cache_hit(driver_cache_hit: bool) -> Self {
        Self {
            driver_cache_hit,
            ..Self::new(false)
        }
    }

    pub(super) fn with_barrier(count: usize) -> Self {
        Self {
            barrier: Some(crate::tests::direct::ActorBarrier::new(count)),
            ..Self::new(false)
        }
    }

    fn next_handle(&self) -> PipelineHandle {
        let prev = self.calls.fetch_add(1, Ordering::SeqCst);
        let id = u64::try_from(prev + 1)
            .ok()
            .and_then(NonZeroU64::new)
            .unwrap_or(NonZeroU64::MIN);
        PipelineHandle::new(id)
    }
}

impl PipelineResolver for StubResolver {
    fn estimate_compile_cost(&self, stages: &[StageBytecodeOwned]) -> Option<u64> {
        assert!(self.estimated_cost_calls.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        stages
            .first()
            .filter(|_| self.cost_from_digest)
            .map(|stage| u64::from(stage.digest.as_bytes()[0]))
    }

    fn resolve_graphics(
        &self,
        _desc: &PipelineStateDescriptor,
        _variant: &DrawVariantKey,
        _stages: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        self.threads.modify(|current| {
            let mut next = current.clone();
            next.extend([std::thread::current().id()]);
            (next, ())
        });
        if let Some(barrier) = &self.barrier
            && barrier.wait_is_leader()
        {
            assert!(self.leaders.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        }
        let handle = self.next_handle();
        if self.graphics_behavior == StubGraphicsBehavior::Fail {
            return Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::EmptyShaderBytecode,
            });
        }
        Ok(ResolvedPipeline {
            handle,
            tier: PipelineTier::Tier1FastLinked,
            gpl_fast_linked: true,
            cache_hit: self.cache_hit,
            driver_cache_hit: self.driver_cache_hit,
        })
    }

    fn resolve_graphics_non_blocking(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        if self.graphics_behavior == StubGraphicsBehavior::AsyncPending {
            self.threads.modify(|current| {
                let mut next = current.clone();
                next.extend([std::thread::current().id()]);
                (next, ())
            });
            assert!(self.calls.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            return Ok(GraphicsResolveOutcome::CompilingAsync {
                job_key: desc.pipeline_digest,
            });
        }
        let stage_refs: Vec<StageBytecodeRef<'_>> =
            stages.iter().map(StageBytecodeOwned::as_ref).collect();
        self.resolve_graphics(desc, variant, &stage_refs)
            .map(GraphicsResolveOutcome::Ready)
    }

    fn resolve_graphics_non_blocking_observed(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
        observer: &mut dyn CompileActivityObserver,
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        if self.cache_hit || self.graphics_behavior == StubGraphicsBehavior::AsyncPending {
            return self.resolve_graphics_non_blocking(desc, variant, stages);
        }
        observer.compile_wait_started();
        observer.compile_started();
        let result = self.resolve_graphics_non_blocking(desc, variant, stages);
        observer.compile_finished();
        observer.compile_wait_finished();
        result
    }

    fn supports_async_graphics(&self) -> bool {
        matches!(
            self.graphics_behavior,
            StubGraphicsBehavior::AsyncPending | StubGraphicsBehavior::AsyncSyncFallback
        )
    }

    fn resolve_compute(
        &self,
        _desc: &PipelineStateDescriptor,
        _stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        self.compute_threads.modify(|current| {
            let mut next = current.clone();
            next.extend([std::thread::current().id()]);
            (next, ())
        });
        if self.graphics_behavior == StubGraphicsBehavior::AsyncPending
            && let Some(barrier) = &self.barrier
            && barrier.wait_is_leader()
        {
            assert!(self.leaders.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        }
        Ok(ResolvedPipeline {
            handle: self.next_handle(),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: self.cache_hit,
            driver_cache_hit: self.driver_cache_hit,
        })
    }

    fn resolve_compute_observed(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
        observer: &mut dyn CompileActivityObserver,
    ) -> Result<ResolvedPipeline, GfxError> {
        if self.cache_hit {
            return self.resolve_compute(desc, stage);
        }
        observer.compile_wait_started();
        observer.compile_started();
        let result = self.resolve_compute(desc, stage);
        observer.compile_finished();
        observer.compile_wait_finished();
        result
    }

    fn on_frame_boundary(
        &self,
        _sample: FramePaceSample,
    ) -> Result<FrameOptimizationReport, GfxError> {
        Ok(FrameOptimizationReport::default())
    }

    fn flush_and_persist_cache(&self) -> Result<u64, GfxError> {
        Ok(0)
    }

    fn persist_cache_snapshot(&self) -> Result<u64, GfxError> {
        assert!(self.snapshot_persists.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(0)
    }

    fn schedule_cache_snapshot(&self) -> Result<(), GfxError> {
        assert!(self.snapshot_schedules.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        Ok(())
    }

    fn persist_cache_on_shutdown(&self) -> Result<u64, GfxError> {
        Ok(0)
    }

    fn stats(&self) -> Result<PipelineCacheStats, GfxError> {
        Ok(PipelineCacheStats::default())
    }

    fn pipeline_descriptor_slot_count(&self, _handle: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_sampler_slot_count(&self, _handle: PipelineHandle) -> Option<u32> {
        None
    }

    fn pipeline_table_slot_limits(&self, _handle: PipelineHandle) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_sampler_table_slot_limits(
        &self,
        _handle: PipelineHandle,
    ) -> Option<Vec<(u32, u32)>> {
        None
    }

    fn pipeline_inline_samplers(
        &self,
        _handle: PipelineHandle,
    ) -> Option<Vec<InlineSamplerBinding>> {
        None
    }

    fn pipeline_uses_sampler_heap(&self, _handle: PipelineHandle) -> bool {
        false
    }

    fn pipeline_uses_global_va_table(&self, _handle: PipelineHandle) -> bool {
        false
    }

    fn compute_workgroup_size(&self, _handle: PipelineHandle) -> Option<[u32; 3]> {
        None
    }
}

pub(crate) fn make_job(
    kind: PipelineKind,
    prefix: [u8; 4],
    with_stage: bool,
    already_resolved: bool,
    topology: PrimitiveTopology,
) -> SubmittedPipelineJob {
    let mut digest_bytes = [0u8; 32];
    digest_bytes[..4].copy_from_slice(&prefix);
    let pipeline_digest = ContentDigest::from_bytes(digest_bytes);
    let stage = match kind {
        PipelineKind::Graphics => ShaderStage::Vertex,
        PipelineKind::Compute => ShaderStage::Compute,
        PipelineKind::Mesh => ShaderStage::Mesh,
    };
    let stages = if with_stage {
        vec![StageBytecodeOwned {
            stage,
            digest: pipeline_digest,
            bytes: Arc::from(b"stub_dxbc".as_slice()),
        }]
    } else {
        Vec::new()
    };
    let defaults = ParsedPipelineDesc::default_d3d12(kind);
    let descriptor = Arc::new(PipelineStateDescriptor {
        pipeline_digest,
        kind,
        stages: PipelineStageMask::empty(),
        stage_digests: stages.iter().map(|s| (s.stage, s.digest)).collect(),
        root_signature_digest: None,
        root_argument_layout: None,
        color_formats: defaults.color_formats,
        depth_format: defaults.depth_format,
        sample_count: defaults.sample_count,
        sample_quality: defaults.sample_quality,
        topology_class: defaults.topology_class,
        strip_cut: defaults.strip_cut,
        blend: defaults.blend,
        rasterizer: defaults.rasterizer,
        depth_stencil: defaults.depth_stencil,
        input_elements: defaults.input_elements,
        stream_output: defaults.stream_output,
        view_instancing: defaults.view_instancing,
        sample_mask: defaults.sample_mask,
        flags: defaults.flags,
    });
    SubmittedPipelineJob {
        descriptor,
        variant: DrawVariantKey {
            primitive_topology: topology,
            vertex_strides: Vec::new(),
            index_format: PixelFormat::Unknown,
            bound_rtv_formats: Vec::new(),
            bound_dsv_format: PixelFormat::Unknown,
        },
        stages,
        already_resolved,
    }
}
