// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use uvr_actor::{Actor, ActorHandle, ConsistentCell, Flow, Intake, ReplySender, SendError, spawn};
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
pub(crate) enum ScriptedGraphicsMode {
    Ready(u64),
    ReadyFirstAsyncClaim(u64),
    PendingAsync,
    Fail,
}

pub(crate) struct ScriptedAsyncResolverState {
    modes: ConsistentCell<BTreeMap<ContentDigest, ScriptedGraphicsMode>>,
    pub(crate) seen_async_config: AtomicBool,
    pub(crate) compute_calls: AtomicUsize,
    pub(crate) deferred_draws: AtomicU64,
    pub(crate) frame_boundaries: AtomicUsize,
    compute_gate: ConsistentCell<Option<ActorHandle<CompileGateMsg>>>,
}

impl ScriptedAsyncResolverState {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            modes: ConsistentCell::new(BTreeMap::new()),
            seen_async_config: AtomicBool::new(false),
            compute_calls: AtomicUsize::new(0),
            deferred_draws: AtomicU64::new(0),
            frame_boundaries: AtomicUsize::new(0),
            compute_gate: ConsistentCell::new(None),
        })
    }

    pub(crate) fn set_mode(&self, digest: ContentDigest, mode: ScriptedGraphicsMode) {
        self.modes.modify(|cur| {
            let mut next = cur.clone();
            next.extend([(digest, mode)]);
            (next, ())
        });
    }

    pub(crate) fn hold_compute_compiles(&self) -> CompileGate {
        let gate = CompileGate::new();
        self.compute_gate
            .modify(|_| (Some(gate.handle.clone()), ()));
        gate
    }
}

pub(crate) enum CompileGateMsg {
    Enter(ReplySender<()>),
    AwaitEntry(ReplySender<()>),
    Open,
}

#[derive(Default)]
struct CompileGateActor {
    entered: bool,
    open: bool,
    held: Vec<ReplySender<()>>,
    entry_waiters: Vec<ReplySender<()>>,
}

impl Actor for CompileGateActor {
    type Message = CompileGateMsg;

    fn handle(&mut self, msg: Self::Message) -> Flow {
        match msg {
            CompileGateMsg::Enter(reply) => {
                self.entered = true;
                self.held.push(reply);
            }
            CompileGateMsg::AwaitEntry(reply) => self.entry_waiters.push(reply),
            CompileGateMsg::Open => self.open = true,
        }
        if self.entered {
            for waiter in self.entry_waiters.drain(..) {
                waiter.send(());
            }
        }
        if self.open {
            for compile in self.held.drain(..) {
                compile.send(());
            }
        }
        Flow::Continue
    }
}

pub(crate) struct CompileGate {
    handle: ActorHandle<CompileGateMsg>,
}

impl CompileGate {
    fn new() -> Self {
        match spawn(
            "uvr-d3d12-test-gate",
            Intake::unbounded(),
            CompileGateActor::default(),
        ) {
            Ok(handle) => Self { handle },
            Err(err) => panic!("failed spawning compile gate: {err}"),
        }
    }

    pub(crate) fn wait_for_compile(&self) {
        if let Err(err) = self.handle.ask(CompileGateMsg::AwaitEntry) {
            panic!("compile gate stopped before a compile started: {err}");
        }
    }

    pub(crate) fn open(&self) {
        if let Err(err) = self.handle.tell(CompileGateMsg::Open) {
            panic!("compile gate stopped before opening: {err}");
        }
    }
}

pub(crate) fn handle_nz(id: u64) -> PipelineHandle {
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
        let gate = self.0.compute_gate.read().clone();
        if let Some(gate) = gate.as_ref()
            && let Err(err) = gate.ask(CompileGateMsg::Enter)
        {
            panic!("compile gate stopped during a compile: {err}");
        }
        Ok(ResolvedPipeline {
            handle: handle_nz(900),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: false,
            driver_cache_hit: false,
        })
    }

    fn on_frame_boundary(&self, _: FramePaceSample) -> Result<FrameOptimizationReport, GfxError> {
        assert!(self.0.frame_boundaries.fetch_add(1, Ordering::SeqCst) < usize::MAX);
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

pub(crate) struct ScriptedAsyncResolverFactory(pub(crate) Arc<ScriptedAsyncResolverState>);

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

enum TelemetryWaitMsg {
    Record(DxMetricKind, u64),
    Wait {
        kind: DxMetricKind,
        min_total: u64,
        reply: ReplySender<()>,
    },
}

#[derive(Default)]
struct TelemetryWaitActor {
    totals: Vec<(DxMetricKind, u64)>,
    waiters: Vec<(DxMetricKind, u64, ReplySender<()>)>,
}

impl TelemetryWaitActor {
    fn total_for(&self, kind: DxMetricKind) -> u64 {
        self.totals
            .iter()
            .find_map(|&(k, total)| (k == kind).then_some(total))
            .unwrap_or(0)
    }

    fn add(&mut self, kind: DxMetricKind, count: u64) {
        if let Some((_, total)) = self.totals.iter_mut().find(|(k, _)| *k == kind) {
            *total = total.saturating_add(count);
        } else {
            self.totals.push((kind, count));
        }
    }

    fn flush_ready(&mut self) {
        let mut pending = Vec::new();
        for (kind, min_total, reply) in std::mem::take(&mut self.waiters) {
            if self.total_for(kind) >= min_total {
                reply.send(());
            } else {
                pending.push((kind, min_total, reply));
            }
        }
        self.waiters = pending;
    }
}

impl Actor for TelemetryWaitActor {
    type Message = TelemetryWaitMsg;

    fn handle(&mut self, msg: Self::Message) -> Flow {
        match msg {
            TelemetryWaitMsg::Record(kind, count) => {
                self.add(kind, count);
                self.flush_ready();
            }
            TelemetryWaitMsg::Wait {
                kind,
                min_total,
                reply,
            } => {
                if self.total_for(kind) >= min_total {
                    reply.send(());
                } else {
                    self.waiters.push((kind, min_total, reply));
                }
            }
        }
        Flow::Continue
    }
}

pub(crate) struct CountingTelemetrySink {
    events: ConsistentCell<Vec<(DxMetricKind, u64)>>,
    waiter: ActorHandle<TelemetryWaitMsg>,
}

impl CountingTelemetrySink {
    pub(crate) fn new() -> Arc<Self> {
        let waiter = match spawn(
            "uvr-d3d12-test-tel",
            Intake::unbounded(),
            TelemetryWaitActor::default(),
        ) {
            Ok(handle) => handle,
            Err(err) => panic!("failed spawning telemetry wait actor: {err}"),
        };
        Arc::new(Self {
            events: ConsistentCell::new(Vec::new()),
            waiter,
        })
    }

    pub(crate) fn total(&self, target: DxMetricKind) -> u64 {
        self.events
            .read()
            .iter()
            .filter(|(kind, _)| *kind == target)
            .map(|(_, count)| *count)
            .sum()
    }

    pub(crate) fn recorded_kinds(&self, kinds: &[DxMetricKind]) -> Vec<DxMetricKind> {
        self.events
            .read()
            .iter()
            .map(|&(kind, _)| kind)
            .filter(|kind| kinds.contains(kind))
            .collect()
    }

    pub(crate) fn wait_for_total(&self, kind: DxMetricKind, min_total: u64) {
        if let Err(err) = self.waiter.ask(|reply| TelemetryWaitMsg::Wait {
            kind,
            min_total,
            reply,
        }) {
            panic!("telemetry wait failed for {kind:?} >= {min_total}: {err}");
        }
    }
}

impl Drop for CountingTelemetrySink {
    fn drop(&mut self) {
        if let Err(err) = self.waiter.stop_and_wait() {
            eprintln!("uvr-hle-d3d12x test telemetry actor shutdown wait failed: {err}");
        }
    }
}

impl TelemetrySink for CountingTelemetrySink {
    fn metrics_enabled(&self) -> bool {
        true
    }
    fn record_dx_metric(&self, kind: DxMetricKind, count: u64) {
        self.events.modify(|cur| {
            let mut next = cur.clone();
            next.push((kind, count));
            (next, ())
        });
        if let Err(err) = self.waiter.tell(TelemetryWaitMsg::Record(kind, count))
            && !matches!(err, SendError::ActorStopped(_))
        {
            eprintln!("uvr-hle-d3d12x test telemetry wait record failed: {err}");
        }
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
