// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_actor::{ConsistentCell, reply_channel};
use uvr_gfx_core::{
    ContentDigest, GpuFeatureFlags, GraphicsDevice, GraphicsResolveOutcome, PipelineCacheIdentity,
    PipelineKind, PipelineResolver, PipelineResolverConfig, PipelineStageMask,
    PipelineStateDescriptor, PipelineTier, ShaderStage, StageBytecodeOwned, StageBytecodeRef,
};

use crate::cache_types::PipelineCacheKind;
use crate::observed_cache::load_observed_manifest;
use crate::resolver::Tier1PipelineResolver;
use crate::tests_fixtures::{
    CountingTools, SampleGraphicsInput, TempCacheDir, build_tools, make_graphics_desc,
};
use crate::tests_mock::{MockCountersHandle, MockDevice};
use crate::worker::{CompileJob, CompileKey, CompilePriority, CompileWorkerPool, HeadroomRegime};

fn gpl_features() -> GpuFeatureFlags {
    GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING
}

fn sample_identity(driver_version: u32) -> PipelineCacheIdentity {
    PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x744C,
        cache_uuid: [0xA7; 16],
        driver_version,
    }
}

fn owned_stages(stages: &[StageBytecodeRef<'_>]) -> Vec<StageBytecodeOwned> {
    stages
        .iter()
        .map(|s| StageBytecodeOwned {
            stage: s.stage,
            digest: s.digest,
            bytes: Arc::from(s.bytes),
        })
        .collect()
}

fn sample_compute_input(tag: u8) -> (PipelineStateDescriptor, [u8; 4], ContentDigest) {
    let cs_bytes = [3u8, 0xFE, tag, 0x77];
    let cs_digest = ContentDigest::from_bytes(*blake3::hash(&cs_bytes).as_bytes());
    let base = make_graphics_desc(tag, false, cs_digest, cs_digest);
    let desc = PipelineStateDescriptor {
        pipeline_digest: ContentDigest::from_bytes([tag; 32]),
        kind: PipelineKind::Compute,
        stages: PipelineStageMask::COMPUTE,
        stage_digests: vec![(ShaderStage::Compute, cs_digest)],
        color_formats: Vec::new(),
        ..base
    };
    (desc, cs_bytes, cs_digest)
}

fn digest(tag: u8) -> ContentDigest {
    ContentDigest::from_bytes([tag; 32])
}

fn non_zero(n: usize) -> NonZeroUsize {
    match NonZeroUsize::new(n) {
        Some(v) => v,
        None => panic!("expected non-zero worker count"),
    }
}

fn task_job(
    key: CompileKey,
    priority: CompilePriority,
    work: impl FnOnce() + Send + 'static,
) -> CompileJob {
    CompileJob {
        key,
        priority,
        secondary_rank: 0,
        tertiary_rank: 0,
        tier2_key: None,
        counts_as_prewarm_pipeline: priority == CompilePriority::ObservedPrewarm,
        pso_warm_permit: None,
        work: Box::new(move || {
            work();
            None
        }),
    }
}

fn enqueue_lane_marker(
    pool: &CompileWorkerPool,
    tag: u8,
    priority: CompilePriority,
    label: &'static str,
    order: &ConsistentCell<Vec<(&'static str, CompilePriority)>>,
) {
    let log = order.clone();
    assert_eq!(
        pool.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(tag)),
            priority,
            move || {
                log.modify(|cur| {
                    let mut next = cur.clone();
                    next.push((label, priority));
                    (next, ())
                });
            },
        )),
        Ok(())
    );
}

fn new_async_resolver(
    driver_version: u32,
    enable_tier2: bool,
    cache_dir: Option<std::path::PathBuf>,
) -> (Tier1PipelineResolver, MockCountersHandle, CountingTools) {
    let config = PipelineResolverConfig {
        enable_tier2,
        cache_dir,
        async_graphics_compile: true,
    };
    let (dev, counters) =
        MockDevice::with_identity(gpl_features(), sample_identity(driver_version));
    let (tools, counts) = build_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };
    (resolver, counters, counts)
}

#[test]
fn cold_graphics_miss_compiles_async_while_compute_stays_synchronous() {
    let temp = TempCacheDir::new("async_gfx_cold");
    let id = sample_identity(10);
    let (resolver, counters, _) = new_async_resolver(10, false, Some(temp.path.clone()));

    let gfx = SampleGraphicsInput::new(11);
    let gfx_desc = Arc::new(gfx.desc.clone());
    let gfx_stages = owned_stages(&gfx.stages());

    let first = match resolver.resolve_graphics_non_blocking(&gfx_desc, &gfx.variant, &gfx_stages) {
        Ok(outcome) => outcome,
        Err(err) => panic!("first non-blocking graphics resolve failed: {err}"),
    };
    let job_key = match first {
        GraphicsResolveOutcome::CompilingAsync { job_key } => job_key,
        GraphicsResolveOutcome::Ready(_) => panic!("cold graphics miss must not block"),
    };

    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(12);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };
    let compute = match resolver.resolve_compute(&cs_desc, cs_stage) {
        Ok(pipe) => pipe,
        Err(err) => panic!("compute resolve failed: {err}"),
    };
    assert!(!compute.cache_hit);
    assert_eq!(counters.snapshot().compute_created, 1);

    assert!(resolver.flush_and_persist_cache().is_ok());

    let second = match resolver.resolve_graphics_non_blocking(&gfx_desc, &gfx.variant, &gfx_stages)
    {
        Ok(outcome) => outcome,
        Err(err) => panic!("second non-blocking graphics resolve failed: {err}"),
    };
    let ready = match second {
        GraphicsResolveOutcome::Ready(pipe) => pipe,
        GraphicsResolveOutcome::CompilingAsync { .. } => {
            panic!("graphics pipeline should be ready after background compile completes")
        }
    };
    assert!(ready.cache_hit);
    assert_eq!(ready.tier, PipelineTier::Tier1FastLinked);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.async_graphics_queued, 1);
    assert_eq!(stats.async_graphics_completed, 1);
    assert_eq!(stats.async_graphics_deferred_draws, 1);
    assert_eq!(stats.fast_linked_pipelines, 1);
    assert_eq!(stats.compute_pipelines, 1);
    assert!(resolver.flush_and_persist_cache().is_ok());

    let persisted = load_observed_manifest(&temp.path, &id);
    assert!(persisted.contains_key(&(PipelineCacheKind::Graphics, job_key)));
}

#[test]
fn urgent_async_draw_preempts_lower_lanes_and_promotes_prewarm() {
    let (dev1, _) = MockDevice::new(true);
    let pool1 =
        match CompileWorkerPool::spawn_with_workers(dev1 as Arc<dyn GraphicsDevice>, non_zero(1)) {
            Ok(p) => p,
            Err(err) => panic!("spawn pool1 failed: {err}"),
        };

    let (hold_started_tx, hold_started_rx) = reply_channel();
    let (hold_release_tx, hold_release_rx) = reply_channel();
    assert_eq!(
        pool1.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(1)),
            CompilePriority::ObservedPrewarm,
            move || {
                hold_started_tx.send(());
                assert_eq!(hold_release_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert_eq!(hold_started_rx.recv(), Ok(()));

    let order = ConsistentCell::new(Vec::<(&'static str, CompilePriority)>::new());
    let stale_prewarm_runs = Arc::new(AtomicUsize::new(0));
    let promoted_runs = Arc::new(AtomicUsize::new(0));

    enqueue_lane_marker(&pool1, 2, CompilePriority::Tier2Optimize, "tier2", &order);
    enqueue_lane_marker(
        &pool1,
        3,
        CompilePriority::PsoRegistrationWarm,
        "pso_warm",
        &order,
    );
    let stale_flag = Arc::clone(&stale_prewarm_runs);
    assert_eq!(
        pool1.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(4)),
            CompilePriority::ObservedPrewarm,
            move || {
                assert!(stale_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            },
        )),
        Ok(())
    );
    enqueue_lane_marker(
        &pool1,
        5,
        CompilePriority::ObservedPrewarm,
        "prewarm",
        &order,
    );
    let log = order.clone();
    let promoted_flag = Arc::clone(&promoted_runs);
    assert_eq!(
        pool1.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(4)),
            CompilePriority::UrgentAsyncDraw,
            move || {
                assert!(promoted_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                log.modify(|cur| {
                    let mut next = cur.clone();
                    next.push(("urgent_promoted", CompilePriority::UrgentAsyncDraw));
                    (next, ())
                });
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool1.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(4)),
            CompilePriority::UrgentAsyncDraw,
            || {
                panic!("duplicate UrgentAsyncDraw must be deduplicated");
            },
        )),
        Ok(())
    );
    assert!(
        pool1
            .set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    hold_release_tx.send(());
    assert!(pool1.flush_and_drain().is_ok());

    assert_eq!(stale_prewarm_runs.load(Ordering::SeqCst), 0);
    assert_eq!(promoted_runs.load(Ordering::SeqCst), 1);
    assert_eq!(pool1.async_graphics_queued_count(), 1);
    assert_eq!(
        *order.read(),
        vec![
            ("urgent_promoted", CompilePriority::UrgentAsyncDraw),
            ("prewarm", CompilePriority::ObservedPrewarm),
            ("pso_warm", CompilePriority::PsoRegistrationWarm),
            ("tier2", CompilePriority::Tier2Optimize),
        ]
    );
}

#[test]
fn urgent_async_draw_runs_with_single_worker_cap_in_tight_regime() {
    let (dev2, _) = MockDevice::new(true);
    let pool2 =
        match CompileWorkerPool::spawn_with_workers(dev2 as Arc<dyn GraphicsDevice>, non_zero(2)) {
            Ok(p) => p,
            Err(err) => panic!("spawn pool2 failed: {err}"),
        };
    assert!(pool2.set_regime_and_drain(HeadroomRegime::Tight).is_ok());

    let prewarm_ran = Arc::new(AtomicUsize::new(0));
    let prewarm_flag = Arc::clone(&prewarm_ran);
    assert_eq!(
        pool2.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(20)),
            CompilePriority::ObservedPrewarm,
            move || {
                assert!(prewarm_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
            },
        )),
        Ok(())
    );

    let (u1_start_tx, u1_start_rx) = reply_channel();
    let (u1_go_tx, u1_go_rx) = reply_channel();
    let u2_started = Arc::new(AtomicUsize::new(0));
    let u2_flag = Arc::clone(&u2_started);
    let (u2_done_tx, u2_done_rx) = reply_channel();

    assert_eq!(
        pool2.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(21)),
            CompilePriority::UrgentAsyncDraw,
            move || {
                u1_start_tx.send(());
                assert_eq!(u1_go_rx.recv(), Ok(()));
            },
        )),
        Ok(())
    );
    assert_eq!(
        pool2.enqueue(task_job(
            CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(22)),
            CompilePriority::UrgentAsyncDraw,
            move || {
                assert!(u2_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                u2_done_tx.send(());
            },
        )),
        Ok(())
    );

    assert_eq!(u1_start_rx.recv(), Ok(()));
    assert!(pool2.set_regime_and_drain(HeadroomRegime::Tight).is_ok());
    assert_eq!(u2_started.load(Ordering::SeqCst), 0);
    assert_eq!(prewarm_ran.load(Ordering::SeqCst), 0);

    u1_go_tx.send(());
    assert_eq!(u2_done_rx.recv(), Ok(()));
    assert_eq!(u2_started.load(Ordering::SeqCst), 1);
    assert_eq!(prewarm_ran.load(Ordering::SeqCst), 0);
    assert!(pool2.flush_and_drain().is_ok());
    assert_eq!(prewarm_ran.load(Ordering::SeqCst), 1);
}

#[test]
fn cached_gpl_shader_libs_fast_link_synchronously_for_new_blend_variant() {
    let (resolver, counters, counts) = new_async_resolver(20, false, None);

    let opaque = SampleGraphicsInput::new(31);
    let opaque_desc = Arc::new(opaque.desc.clone());
    let stages = owned_stages(&opaque.stages());

    let first = match resolver.resolve_graphics_non_blocking(&opaque_desc, &opaque.variant, &stages)
    {
        Ok(outcome) => outcome,
        Err(err) => panic!("opaque resolve failed: {err}"),
    };
    assert!(matches!(
        first,
        GraphicsResolveOutcome::CompilingAsync { .. }
    ));
    assert!(resolver.flush_and_persist_cache().is_ok());
    let emits_after_first = counts.emits.load(Ordering::SeqCst);

    let blended_desc = Arc::new(make_graphics_desc(
        32,
        true,
        stages[0].digest,
        stages[1].digest,
    ));
    let blended =
        match resolver.resolve_graphics_non_blocking(&blended_desc, &opaque.variant, &stages) {
            Ok(outcome) => outcome,
            Err(err) => panic!("blended resolve failed: {err}"),
        };
    let ready = match blended {
        GraphicsResolveOutcome::Ready(pipe) => pipe,
        GraphicsResolveOutcome::CompilingAsync { .. } => {
            panic!("variant with cached GPL shader libs should fast-link synchronously")
        }
    };
    assert_eq!(ready.tier, PipelineTier::Tier1FastLinked);
    assert!(!ready.cache_hit);
    assert_eq!(counts.emits.load(Ordering::SeqCst), emits_after_first);
    assert_eq!(counters.snapshot().fast_links, 2);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.async_graphics_queued, 1);
    assert_eq!(stats.async_graphics_completed, 1);
    assert_eq!(stats.async_graphics_deferred_draws, 1);
}

#[test]
fn failed_async_graphics_compile_caches_failure_without_reenqueueing() {
    let (resolver, _, _) = new_async_resolver(30, false, None);

    let gfx = SampleGraphicsInput::new(41);
    let desc = Arc::new(gfx.desc.clone());
    let empty_stages: Vec<StageBytecodeOwned> = Vec::new();

    let first = match resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &empty_stages) {
        Ok(outcome) => outcome,
        Err(err) => panic!("first resolve should enqueue async compile: {err}"),
    };
    assert!(matches!(
        first,
        GraphicsResolveOutcome::CompilingAsync { .. }
    ));
    assert!(resolver.flush_and_persist_cache().is_ok());

    let second = resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &empty_stages);
    assert!(second.is_err());
    let third = resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &empty_stages);
    assert!(third.is_err());

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.async_graphics_queued, 1);
    assert_eq!(stats.async_graphics_completed, 0);
    assert_eq!(stats.async_graphics_deferred_draws, 1);
}

#[test]
fn tier2_enabled_async_graphics_pops_in_ready_and_queues_tier2() {
    let (resolver, _, _) = new_async_resolver(40, true, None);

    let gfx = SampleGraphicsInput::new(51);
    let desc = Arc::new(gfx.desc.clone());
    let stages = owned_stages(&gfx.stages());

    let first = match resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &stages) {
        Ok(outcome) => outcome,
        Err(err) => panic!("first resolve failed: {err}"),
    };
    assert!(matches!(
        first,
        GraphicsResolveOutcome::CompilingAsync { .. }
    ));
    assert!(resolver.flush_and_persist_cache().is_ok());

    let second = match resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &stages) {
        Ok(outcome) => outcome,
        Err(err) => panic!("second resolve failed: {err}"),
    };
    let ready = match second {
        GraphicsResolveOutcome::Ready(pipe) => pipe,
        GraphicsResolveOutcome::CompilingAsync { .. } => {
            panic!("tier2-pending graphics pipeline should resolve Ready after async compile")
        }
    };
    assert_eq!(ready.tier, PipelineTier::Tier1FastLinked);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.tier2_pending, 1);
    assert_eq!(stats.async_graphics_queued, 1);
    assert_eq!(stats.async_graphics_completed, 1);
}
