// SPDX-License-Identifier: MIT

#[path = "tests_pso_metrics_fixtures.rs"]
mod fixtures;

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_gfx_core::{PipelineKind, PrimitiveTopology};
use uvr_runtime_core::{DxMetricKind, ShaderCompileActivity, ShaderCompileKind, TelemetrySink};

use self::fixtures::{RecordingTelemetrySink, StubResolver, make_job};
use crate::pso_resolve::resolve_submitted_pipelines;
use crate::state::D3D12XInner;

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
            PipelineKind::Mesh,
            [0xbc, 1, 2, 3],
            false,
            false,
            PrimitiveTopology::Undefined,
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

    assert!(resolve_submitted_pipelines(&inner, 0, &resolver, &jobs).is_empty());

    let activities = sink.activities();
    assert_eq!(activities.len(), 6);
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
    assert_eq!(started.len(), 3);
    assert_eq!(ended.len(), 3);
    let batch_indices: BTreeSet<u32> = started.values().map(|a| a.batch_index).collect();
    assert_eq!(batch_indices, BTreeSet::from([1, 2, 3]));
    let mut observed: Vec<(ShaderCompileKind, [u8; 4], u32)> = started
        .values()
        .map(|a| (a.kind, a.digest_prefix, a.batch_total))
        .collect();
    observed.sort_by_key(|&(_, prefix, _)| prefix);
    assert_eq!(
        observed,
        vec![
            (ShaderCompileKind::Graphics, [0xaa, 1, 2, 3], 3),
            (ShaderCompileKind::Mesh, [0xbb, 1, 2, 3], 3),
            (ShaderCompileKind::Compute, [0xee, 1, 2, 3], 3),
        ]
    );
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileStart), 3);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileDone), 3);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompiled), 3);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCacheHit), 0);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileFailed), 0);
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

    assert!(
        resolve_submitted_pipelines(&inner, 0, &resolver, std::slice::from_ref(&job_a)).is_empty()
    );
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileFailed), 1);

    assert!(resolve_submitted_pipelines(&inner, 0, &resolver, &[job_a, job_b]).is_empty());
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileFailed), 2);

    assert!(
        resolve_submitted_pipelines(&inner, 0, &resolver, std::slice::from_ref(&job_a_strip))
            .is_empty()
    );
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileFailed), 3);

    assert!(resolve_submitted_pipelines(&inner, 0, &resolver, &[job_a_strip]).is_empty());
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

    assert!(resolve_submitted_pipelines(&inner, 0, &resolver, &jobs).is_empty());

    assert_eq!(resolver.calls.load(Ordering::SeqCst), 3);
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

    assert!(resolve_submitted_pipelines(&inner, 0, &resolver, &jobs).is_empty());

    assert_eq!(resolver.calls.load(Ordering::SeqCst), 2);
    assert_eq!(resolver.leaders.load(Ordering::SeqCst), 1);
    let distinct_threads = resolver.threads.read().len();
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
    assert!(resolve_submitted_pipelines(&inner, 0, &compiled, &jobs).is_empty());
    assert_eq!(compiled.snapshot_schedules.load(Ordering::SeqCst), 2);
    assert_eq!(compiled.snapshot_persists.load(Ordering::SeqCst), 0);

    let cached = StubResolver::with_cache_hit(true);
    assert!(resolve_submitted_pipelines(&inner, 0, &cached, &jobs).is_empty());
    assert_eq!(cached.snapshot_schedules.load(Ordering::SeqCst), 0);
    assert_eq!(cached.snapshot_persists.load(Ordering::SeqCst), 0);

    let driver_cached = StubResolver::with_driver_cache_hit(true);
    assert!(resolve_submitted_pipelines(&inner, 0, &driver_cached, &jobs).is_empty());
    assert_eq!(driver_cached.snapshot_schedules.load(Ordering::SeqCst), 1);
    assert_eq!(driver_cached.snapshot_persists.load(Ordering::SeqCst), 0);
}

#[test]
fn resolve_records_shader_cache_hit_for_driver_and_memory_hits() {
    let jobs = vec![
        make_job(
            PipelineKind::Graphics,
            [0x41, 0x42, 0x43, 0x44],
            true,
            false,
            PrimitiveTopology::TriangleList,
        ),
        make_job(
            PipelineKind::Compute,
            [0x51, 0x52, 0x53, 0x54],
            true,
            false,
            PrimitiveTopology::Undefined,
        ),
    ];

    let inner_driver = D3D12XInner::new();
    let sink_driver = Arc::new(RecordingTelemetrySink::new(true));
    inner_driver.attach_runtime_telemetry(Arc::clone(&sink_driver) as Arc<dyn TelemetrySink>);
    let driver_hit = StubResolver::with_driver_cache_hit(true);
    assert!(resolve_submitted_pipelines(&inner_driver, 0, &driver_hit, &jobs).is_empty());
    assert_eq!(sink_driver.count_metric(DxMetricKind::ShaderCompiled), 2);
    assert_eq!(sink_driver.count_metric(DxMetricKind::ShaderCacheHit), 2);
    assert_eq!(driver_hit.snapshot_schedules.load(Ordering::SeqCst), 1);
    assert_eq!(driver_hit.snapshot_persists.load(Ordering::SeqCst), 0);

    let inner_mem = D3D12XInner::new();
    let sink_mem = Arc::new(RecordingTelemetrySink::new(true));
    inner_mem.attach_runtime_telemetry(Arc::clone(&sink_mem) as Arc<dyn TelemetrySink>);
    let mem_hit = StubResolver::with_cache_hit(true);
    assert!(resolve_submitted_pipelines(&inner_mem, 0, &mem_hit, &jobs).is_empty());
    assert_eq!(sink_mem.count_metric(DxMetricKind::ShaderCompiled), 2);
    assert_eq!(sink_mem.count_metric(DxMetricKind::ShaderCacheHit), 2);
    assert_eq!(mem_hit.snapshot_schedules.load(Ordering::SeqCst), 0);
    assert_eq!(mem_hit.snapshot_persists.load(Ordering::SeqCst), 0);

    let resubmitted = vec![
        make_job(
            PipelineKind::Graphics,
            [0x41, 0x42, 0x43, 0x44],
            true,
            true,
            PrimitiveTopology::TriangleList,
        ),
        make_job(
            PipelineKind::Compute,
            [0x51, 0x52, 0x53, 0x54],
            true,
            true,
            PrimitiveTopology::Undefined,
        ),
    ];

    let inner_resub_mem = D3D12XInner::new();
    let sink_resub_mem = Arc::new(RecordingTelemetrySink::new(true));
    inner_resub_mem.attach_runtime_telemetry(Arc::clone(&sink_resub_mem) as Arc<dyn TelemetrySink>);
    let resub_mem_hit = StubResolver::with_cache_hit(true);
    assert!(
        resolve_submitted_pipelines(&inner_resub_mem, 0, &resub_mem_hit, &resubmitted).is_empty()
    );
    assert_eq!(sink_resub_mem.count_metric(DxMetricKind::ShaderCompiled), 0);
    assert_eq!(sink_resub_mem.count_metric(DxMetricKind::ShaderCacheHit), 0);

    let inner_resub_driver = D3D12XInner::new();
    let sink_resub_driver = Arc::new(RecordingTelemetrySink::new(true));
    inner_resub_driver
        .attach_runtime_telemetry(Arc::clone(&sink_resub_driver) as Arc<dyn TelemetrySink>);
    let resub_driver_hit = StubResolver::with_driver_cache_hit(true);
    assert!(
        resolve_submitted_pipelines(&inner_resub_driver, 0, &resub_driver_hit, &resubmitted)
            .is_empty()
    );
    assert_eq!(
        sink_resub_driver.count_metric(DxMetricKind::ShaderCompiled),
        0
    );
    assert_eq!(
        sink_resub_driver.count_metric(DxMetricKind::ShaderCacheHit),
        0
    );
}

#[test]
fn async_graphics_runs_on_submit_thread_without_fake_activity_while_compute_stays_parallel() {
    let inner = D3D12XInner::new();
    let sink = Arc::new(RecordingTelemetrySink::new(true));
    inner.attach_runtime_telemetry(Arc::clone(&sink) as Arc<dyn TelemetrySink>);
    let expected_workers = std::thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .min(2);
    let resolver = StubResolver::with_async_graphics_and_compute_barrier(expected_workers);
    let submit_thread = std::thread::current().id();
    let jobs = vec![
        make_job(
            PipelineKind::Graphics,
            [0xa1, 0, 0, 1],
            true,
            false,
            PrimitiveTopology::TriangleList,
        ),
        make_job(
            PipelineKind::Mesh,
            [0xa2, 0, 0, 2],
            true,
            false,
            PrimitiveTopology::TriangleList,
        ),
        make_job(
            PipelineKind::Compute,
            [0xc1, 0, 0, 1],
            true,
            false,
            PrimitiveTopology::Undefined,
        ),
        make_job(
            PipelineKind::Compute,
            [0xc2, 0, 0, 2],
            true,
            false,
            PrimitiveTopology::Undefined,
        ),
    ];

    let pending = resolve_submitted_pipelines(&inner, 0, &resolver, &jobs);
    assert_eq!(
        pending.job_key(jobs[0].descriptor.pipeline_digest, &jobs[0].variant),
        Some(jobs[0].descriptor.pipeline_digest)
    );
    assert_eq!(
        pending.job_key(jobs[1].descriptor.pipeline_digest, &jobs[1].variant),
        Some(jobs[1].descriptor.pipeline_digest)
    );
    assert!(!pending.contains(jobs[2].descriptor.pipeline_digest, &jobs[2].variant));

    let gfx_threads = resolver.threads.read();
    assert_eq!(gfx_threads.len(), 1);
    assert!(gfx_threads.contains(&submit_thread));
    assert_eq!(resolver.compute_threads.read().len(), expected_workers);
    assert_eq!(resolver.leaders.load(Ordering::SeqCst), 1);

    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileStart), 2);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompileDone), 2);
    assert_eq!(sink.count_metric(DxMetricKind::ShaderCompiled), 2);
    assert_eq!(sink.activities().len(), 4);
    for (_, act) in sink.activities() {
        if let Some(act) = act {
            assert_eq!(act.kind, ShaderCompileKind::Compute);
            assert_eq!(act.batch_total, 2);
        }
    }
}
