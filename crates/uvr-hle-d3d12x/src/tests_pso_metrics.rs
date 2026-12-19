// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread::ThreadId;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    PipelineCacheStats, PipelineErrorKind, PipelineHandle, PipelineKind, PipelineResolver,
    PipelineStageMask, PipelineStateDescriptor, PipelineTier, PixelFormat, PrimitiveTopology,
    ResolvedPipeline, ShaderStage, StageBytecodeRef,
};
use uvr_runtime_core::{
    DxMetricKind, DxTraceEvent, IoMetricKind, MissingApiEvent, ShaderCompileActivity,
    ShaderCompileKind, TelemetrySink,
};

use crate::pso_abi_types::ParsedPipelineDesc;
use crate::pso_resolve::{SubmittedPipelineJob, resolve_submitted_pipelines};
use crate::state::D3D12XInner;

struct RecordingTelemetrySink {
    enabled: AtomicBool,
    dx_metrics: Mutex<Vec<(DxMetricKind, u64)>>,
    activities: Mutex<Vec<(u64, Option<ShaderCompileActivity>)>>,
}

impl RecordingTelemetrySink {
    fn new(enabled: bool) -> Self {
        Self {
            enabled: AtomicBool::new(enabled),
            dx_metrics: Mutex::new(Vec::new()),
            activities: Mutex::new(Vec::new()),
        }
    }

    fn dx_metrics(&self) -> Vec<(DxMetricKind, u64)> {
        let Ok(guard) = self.dx_metrics.lock() else {
            panic!("dx_metrics lock poisoned");
        };
        guard.clone()
    }

    fn activities(&self) -> Vec<(u64, Option<ShaderCompileActivity>)> {
        let Ok(guard) = self.activities.lock() else {
            panic!("activities lock poisoned");
        };
        guard.clone()
    }

    fn count_metric(&self, target: DxMetricKind) -> u64 {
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
        if let Ok(mut guard) = self.dx_metrics.lock() {
            guard.push((kind, count));
        }
    }

    fn dx_trace_enabled(&self) -> bool {
        false
    }

    fn record_dx_trace(&self, _event: DxTraceEvent<'_>) {}

    fn record_io(&self, _kind: IoMetricKind, _ops: u64, _bytes: u64) {}

    fn record_io_file(&self, _path: &str, _bytes: u64) {}

    fn record_missing_api(&self, _event: MissingApiEvent<'_>) {}

    fn set_shader_compile_activity(&self, token: u64, activity: Option<ShaderCompileActivity>) {
        if let Ok(mut guard) = self.activities.lock() {
            guard.push((token, activity));
        }
    }
}

struct StubResolver {
    fail_graphics: bool,
    cache_hit: bool,
    calls: AtomicUsize,
    snapshot_persists: AtomicUsize,
    barrier: Option<Barrier>,
    leaders: AtomicUsize,
    threads: Mutex<HashSet<ThreadId>>,
}

impl StubResolver {
    fn new(fail_graphics: bool) -> Self {
        Self {
            fail_graphics,
            cache_hit: false,
            calls: AtomicUsize::new(0),
            snapshot_persists: AtomicUsize::new(0),
            barrier: None,
            leaders: AtomicUsize::new(0),
            threads: Mutex::new(HashSet::new()),
        }
    }

    fn with_cache_hit(cache_hit: bool) -> Self {
        Self {
            cache_hit,
            ..Self::new(false)
        }
    }

    fn with_barrier(count: usize) -> Self {
        Self {
            barrier: Some(Barrier::new(count)),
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
    fn resolve_graphics(
        &self,
        _desc: &PipelineStateDescriptor,
        _variant: &DrawVariantKey,
        _stages: &[StageBytecodeRef<'_>],
    ) -> Result<ResolvedPipeline, GfxError> {
        if let Ok(mut guard) = self.threads.lock() {
            guard.extend([std::thread::current().id()]);
        }
        if let Some(barrier) = &self.barrier
            && barrier.wait().is_leader()
        {
            assert!(self.leaders.fetch_add(1, Ordering::SeqCst) < usize::MAX);
        }
        let handle = self.next_handle();
        if self.fail_graphics {
            return Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::EmptyShaderBytecode,
            });
        }
        Ok(ResolvedPipeline {
            handle,
            tier: PipelineTier::Tier1FastLinked,
            gpl_fast_linked: true,
            cache_hit: self.cache_hit,
        })
    }

    fn resolve_compute(
        &self,
        _desc: &PipelineStateDescriptor,
        _stage: StageBytecodeRef<'_>,
    ) -> Result<ResolvedPipeline, GfxError> {
        Ok(ResolvedPipeline {
            handle: self.next_handle(),
            tier: PipelineTier::Tier1Monolithic,
            gpl_fast_linked: false,
            cache_hit: self.cache_hit,
        })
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

    fn compute_workgroup_size(&self, _handle: PipelineHandle) -> Option<[u32; 3]> {
        None
    }
}

fn make_job(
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
        vec![(stage, pipeline_digest, Arc::from(b"stub_dxbc".as_slice()))]
    } else {
        Vec::new()
    };
    let defaults = ParsedPipelineDesc::default_d3d12(kind);
    let descriptor = Arc::new(PipelineStateDescriptor {
        pipeline_digest,
        kind,
        stages: PipelineStageMask::empty(),
        stage_digests: stages.iter().map(|(s, d, _)| (*s, *d)).collect(),
        root_signature_digest: None,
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

#[test]
fn resolve_tracks_paired_tokens_and_skips_non_compilable_jobs_in_batch() {
    let inner = D3D12XInner::new();
    let sink = Arc::new(RecordingTelemetrySink::new(true));
    inner.attach_runtime_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
    let resolver = StubResolver::new(false);

    let jobs = vec![
        make_job(
            PipelineKind::Graphics,
            [0xaa, 1, 2, 3],
            true,
            false,
            PrimitiveTopology::TriangleList,
        ),
        make_job(
            PipelineKind::Mesh,
            [0xbb, 1, 2, 3],
            true,
            false,
            PrimitiveTopology::TriangleList,
        ),
        make_job(
            PipelineKind::Compute,
            [0xcc, 1, 2, 3],
            false,
            false,
            PrimitiveTopology::Undefined,
        ),
        make_job(
            PipelineKind::Graphics,
            [0xdd, 1, 2, 3],
            true,
            true,
            PrimitiveTopology::TriangleList,
        ),
        make_job(
            PipelineKind::Compute,
            [0xee, 1, 2, 3],
            true,
            false,
            PrimitiveTopology::Undefined,
        ),
    ];

    resolve_submitted_pipelines(&inner, 0, &resolver, &jobs);

    let activities = sink.activities();
    assert_eq!(activities.len(), 4);
    let mut started: BTreeMap<u64, ShaderCompileActivity> = BTreeMap::new();
    let mut ended: BTreeSet<u64> = BTreeSet::new();
    for (token, activity) in activities {
        if let Some(act) = activity {
            assert!(started.insert(token, act).is_none());
        } else {
            assert!(started.contains_key(&token));
            assert!(ended.insert(token));
        }
    }
    assert_eq!(started.len(), 2);
    assert_eq!(ended.len(), 2);
    let batch_indices: BTreeSet<u32> = started.values().map(|a| a.batch_index).collect();
    assert_eq!(batch_indices, BTreeSet::from([1, 2]));
    let mut observed: Vec<(ShaderCompileKind, [u8; 4], u32)> = started
        .values()
        .map(|a| (a.kind, a.digest_prefix, a.batch_total))
        .collect();
    observed.sort_by_key(|&(_, prefix, _)| prefix);
    assert_eq!(
        observed,
        vec![
            (ShaderCompileKind::Graphics, [0xaa, 1, 2, 3], 2),
            (ShaderCompileKind::Compute, [0xee, 1, 2, 3], 2),
        ]
    );
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileStart), 2);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileDone), 2);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompiled), 3);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileFailed), 1);
}

#[test]
fn resolve_counts_each_failed_pipeline_once_across_resubmits() {
    let inner = D3D12XInner::new();
    let sink = Arc::new(RecordingTelemetrySink::new(true));
    inner.attach_runtime_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
    let resolver = StubResolver::new(true);

    let job_a = make_job(
        PipelineKind::Graphics,
        [0x10, 0x20, 0x30, 0x40],
        true,
        false,
        PrimitiveTopology::TriangleList,
    );
    let job_b = make_job(
        PipelineKind::Graphics,
        [0x50, 0x60, 0x70, 0x80],
        true,
        false,
        PrimitiveTopology::TriangleList,
    );
    let job_a_strip = make_job(
        PipelineKind::Graphics,
        [0x10, 0x20, 0x30, 0x40],
        true,
        false,
        PrimitiveTopology::TriangleStrip,
    );

    resolve_submitted_pipelines(&inner, 0, &resolver, std::slice::from_ref(&job_a));
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileFailed), 1);

    resolve_submitted_pipelines(&inner, 0, &resolver, &[job_a, job_b]);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileFailed), 2);

    resolve_submitted_pipelines(&inner, 0, &resolver, std::slice::from_ref(&job_a_strip));
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileFailed), 3);

    resolve_submitted_pipelines(&inner, 0, &resolver, &[job_a_strip]);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileFailed), 3);
}

#[test]
fn resolve_skips_activity_and_metrics_when_metrics_disabled() {
    let inner = D3D12XInner::new();
    let sink = Arc::new(RecordingTelemetrySink::new(false));
    inner.attach_runtime_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
    let resolver = StubResolver::new(false);

    let jobs = vec![
        make_job(
            PipelineKind::Graphics,
            [0xaa, 0xbb, 0xcc, 0xdd],
            true,
            false,
            PrimitiveTopology::TriangleList,
        ),
        make_job(
            PipelineKind::Compute,
            [0x11, 0x22, 0x33, 0x44],
            true,
            false,
            PrimitiveTopology::Undefined,
        ),
        make_job(
            PipelineKind::Mesh,
            [0x99, 0x88, 0x77, 0x66],
            true,
            false,
            PrimitiveTopology::TriangleList,
        ),
    ];

    resolve_submitted_pipelines(&inner, 0, &resolver, &jobs);

    assert_eq!(resolver.calls.load(Ordering::SeqCst), 2);
    assert_eq!(sink.activities(), Vec::new());
    assert_eq!(sink.dx_metrics(), Vec::new());
}

#[test]
fn resolve_compiles_multiple_unresolved_pipelines_concurrently() {
    let inner = D3D12XInner::new();
    let expected_workers = std::thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .min(2);
    let resolver = StubResolver::with_barrier(expected_workers);
    let jobs = vec![
        make_job(
            PipelineKind::Graphics,
            [0x11, 0x22, 0x33, 0x44],
            true,
            false,
            PrimitiveTopology::TriangleList,
        ),
        make_job(
            PipelineKind::Graphics,
            [0x55, 0x66, 0x77, 0x88],
            true,
            false,
            PrimitiveTopology::TriangleList,
        ),
    ];

    resolve_submitted_pipelines(&inner, 0, &resolver, &jobs);

    assert_eq!(resolver.calls.load(Ordering::SeqCst), 2);
    assert_eq!(resolver.leaders.load(Ordering::SeqCst), 1);
    let distinct_threads = match resolver.threads.lock() {
        Ok(g) => g.len(),
        Err(err) => panic!("threads lock poisoned: {err}"),
    };
    assert_eq!(distinct_threads, expected_workers);
}

#[test]
fn resolve_snapshots_pipeline_cache_only_when_newly_compiled() {
    let inner = D3D12XInner::new();
    let jobs = vec![
        make_job(
            PipelineKind::Graphics,
            [0x21, 0x22, 0x23, 0x24],
            true,
            false,
            PrimitiveTopology::TriangleList,
        ),
        make_job(
            PipelineKind::Compute,
            [0x31, 0x32, 0x33, 0x34],
            true,
            false,
            PrimitiveTopology::Undefined,
        ),
    ];

    let compiled = StubResolver::with_cache_hit(false);
    resolve_submitted_pipelines(&inner, 0, &compiled, &jobs);
    assert_eq!(compiled.snapshot_persists.load(Ordering::SeqCst), 1);

    let cached = StubResolver::with_cache_hit(true);
    resolve_submitted_pipelines(&inner, 0, &cached, &jobs);
    assert_eq!(cached.snapshot_persists.load(Ordering::SeqCst), 0);
}
