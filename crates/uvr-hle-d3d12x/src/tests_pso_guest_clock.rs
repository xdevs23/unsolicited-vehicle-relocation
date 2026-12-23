// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_gfx_core::{
    CompileActivityObserver, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GraphicsResolveOutcome, InlineSamplerBinding, PipelineCacheStats, PipelineHandle, PipelineKind,
    PipelineResolver, PipelineStateDescriptor, PipelineTier, PrimitiveTopology, ResolvedPipeline,
    StageBytecodeOwned, StageBytecodeRef,
};
use uvr_runtime_core::{DxMetricKind, GuestClock, GuestClockStallReason, TelemetrySink};

use crate::pso_resolve::resolve_submitted_pipelines;
use crate::state::D3D12XInner;
use crate::tests_pso_metrics::fixtures::{RecordingTelemetrySink, StubResolver, make_job};

struct RecordingClock {
    enters: AtomicU64,
    exits: AtomicU64,
    active: AtomicU64,
}

impl RecordingClock {
    const fn new() -> Self {
        Self {
            enters: AtomicU64::new(0),
            exits: AtomicU64::new(0),
            active: AtomicU64::new(0),
        }
    }

    fn counts(&self) -> (u64, u64, u64) {
        (
            self.enters.load(Ordering::Acquire),
            self.exits.load(Ordering::Acquire),
            self.active.load(Ordering::Acquire),
        )
    }
}

impl GuestClock for RecordingClock {
    fn enter_stall(&self, reason: GuestClockStallReason) {
        assert_eq!(reason, GuestClockStallReason::PipelineCompile);
        assert!(self.enters.fetch_add(1, Ordering::AcqRel) < u64::MAX);
        assert!(self.active.fetch_add(1, Ordering::AcqRel) < u64::MAX);
    }

    fn exit_stall(&self, reason: GuestClockStallReason) {
        assert_eq!(reason, GuestClockStallReason::PipelineCompile);
        let prev = self.active.fetch_sub(1, Ordering::AcqRel);
        assert!(prev >= 1);
        assert!(self.exits.fetch_add(1, Ordering::AcqRel) < u64::MAX);
    }
}

struct WaitOnlyJoinResolver {
    clock: Arc<RecordingClock>,
    active_during_wait: AtomicU64,
}

impl PipelineResolver for WaitOnlyJoinResolver {
    fn resolve_graphics(
        &self,
        _desc: &PipelineStateDescriptor,
        _variant: &DrawVariantKey,
        _stages: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1FastLinked,
            gpl_fast_linked: true,
            cache_hit: true,
            driver_cache_hit: false,
        })
    }

    fn resolve_compute(
        &self,
        _desc: &PipelineStateDescriptor,
        _stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: PipelineHandle::new(NonZeroU64::MIN),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: true,
            driver_cache_hit: false,
        })
    }

    fn resolve_compute_observed(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
        observer: &mut dyn CompileActivityObserver,
    ) -> Result<ResolvedPipeline, GfxError> {
        observer.compile_wait_started();
        self.active_during_wait
            .store(self.clock.active.load(Ordering::Acquire), Ordering::Release);
        let res = self.resolve_compute(desc, stage);
        observer.compile_wait_finished();
        res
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

    fn resolve_graphics_non_blocking_observed(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
        observer: &mut dyn CompileActivityObserver,
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        observer.compile_wait_started();
        self.active_during_wait
            .store(self.clock.active.load(Ordering::Acquire), Ordering::Release);
        let res = self.resolve_graphics_non_blocking(desc, variant, stages);
        observer.compile_wait_finished();
        res
    }
}

#[test]
fn guest_clock_stalls_only_on_blocking_misses_and_sync_graphics_fallbacks() {
    let inner = D3D12XInner::new();
    let sink = Arc::new(RecordingTelemetrySink::new(true));
    inner.attach_runtime_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
    let clock = Arc::new(RecordingClock::new());
    inner
        .services
        .attach_guest_clock(Arc::clone(&clock) as Arc<dyn GuestClock>);
    let graphics = |seed: u8, resolved: bool| {
        make_job(
            PipelineKind::Graphics,
            [seed, 1, 2, 3],
            true,
            resolved,
            PrimitiveTopology::TriangleList,
        )
    };
    let compute = |seed: u8, resolved: bool| {
        make_job(
            PipelineKind::Compute,
            [seed, 9, 8, 7],
            true,
            resolved,
            PrimitiveTopology::Undefined,
        )
    };

    let background = StubResolver::with_async_graphics_and_compute_barrier(1);
    let deferred = resolve_submitted_pipelines(&inner, 0, &background, &[graphics(1, false)]);
    assert!(!deferred.is_empty());
    assert_eq!(clock.counts(), (0, 0, 0));

    let cached = StubResolver::with_cache_hit(true);
    assert!(
        resolve_submitted_pipelines(&inner, 0, &cached, &[graphics(2, false), compute(3, false)])
            .is_empty()
    );
    assert_eq!(clock.counts(), (0, 0, 0));

    let blocking = StubResolver::new(false);
    assert!(resolve_submitted_pipelines(&inner, 0, &blocking, &[graphics(4, true)]).is_empty());
    assert_eq!(clock.counts(), (0, 0, 0));

    let sync_fallback = StubResolver::with_async_graphics_sync_fallback();
    assert!(
        resolve_submitted_pipelines(&inner, 0, &sync_fallback, &[graphics(5, false)]).is_empty()
    );
    assert_eq!(clock.counts(), (1, 1, 0));
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileStart), 0);

    let jobs = [graphics(6, false), graphics(7, false), graphics(8, true)];
    assert!(resolve_submitted_pipelines(&inner, 0, &blocking, &jobs).is_empty());
    assert_eq!(clock.counts(), (3, 3, 0));

    let failing = StubResolver::new(true);
    assert!(resolve_submitted_pipelines(&inner, 0, &failing, &[graphics(9, false)]).is_empty());
    assert_eq!(clock.counts(), (4, 4, 0));

    let join_wait = WaitOnlyJoinResolver {
        clock: Arc::clone(&clock),
        active_during_wait: AtomicU64::new(0),
    };
    let starts_before = sink.count_metric(DxMetricKind::ShaderCompileStart);
    assert!(resolve_submitted_pipelines(&inner, 0, &join_wait, &[compute(10, false)]).is_empty());
    assert_eq!(join_wait.active_during_wait.load(Ordering::Acquire), 1);
    assert_eq!(clock.counts(), (5, 5, 0));
    assert_eq!(
        sink.count_metric(DxMetricKind::ShaderCompileStart),
        starts_before
    );
}
