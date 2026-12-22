// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uvr_actor::reply_channel;
use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, GfxError, GpuFeatureFlags, GraphicsDevice,
    GraphicsResolveOutcome, PipelineCacheIdentity, PipelineErrorKind, PipelineResolver,
    PipelineResolverConfig, PipelineTier, ShaderStage, StageBytecodeOwned, StageBytecodeRef,
};
use uvr_shader_core::{BindingCount, ResourceBinding, ResourceKind};

use crate::cache_types::PipelineCacheKind;
use crate::compile::CompiledStageEntry;
use crate::keys::{emitted_stage_cache_key, graphics_pipeline_key};
use crate::observed_cache::load_observed_manifest;
use crate::resolver::Tier1PipelineResolver;
use crate::tests_fixtures::{SampleGraphicsInput, TempCacheDir, build_tools};
use crate::tests_mock::{MockCacheHitKind, MockCountersHandle, MockDevice};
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
        cache_uuid: [0xB9; 16],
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

fn digest(tag: u8) -> ContentDigest {
    ContentDigest::from_bytes([tag; 32])
}

fn non_zero(n: usize) -> NonZeroUsize {
    match NonZeroUsize::new(n) {
        Some(v) => v,
        None => panic!("expected non-zero worker count"),
    }
}

fn new_async_resolver(
    driver_version: u32,
    enable_tier2: bool,
    cache_dir: Option<std::path::PathBuf>,
) -> (Tier1PipelineResolver, MockCountersHandle) {
    let config = PipelineResolverConfig {
        enable_tier2,
        cache_dir,
        async_graphics_compile: true,
    };
    let (dev, counters) =
        MockDevice::with_identity(gpl_features(), sample_identity(driver_version));
    let (tools, _) = build_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };
    (resolver, counters)
}

#[test]
fn tier2_enabled_async_graphics_first_claim_reports_cold_then_cache_hit_and_queues_tier2() {
    let (resolver, counters) = new_async_resolver(40, true, None);
    counters.update(|c| {
        c.driver_cache_hits.clear();
        c.driver_cache_hits.extend([
            MockCacheHitKind::LinkedGraphics,
            MockCacheHitKind::PreRasterLibrary,
            MockCacheHitKind::FragmentShaderLibrary,
        ]);
    });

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
        Ok(GraphicsResolveOutcome::Ready(pipe)) => pipe,
        Ok(GraphicsResolveOutcome::CompilingAsync { .. }) => {
            panic!("tier2-pending graphics pipeline should resolve Ready after async compile")
        }
        Err(err) => panic!("second resolve failed: {err}"),
    };
    assert_eq!(second.tier, PipelineTier::Tier1FastLinked);
    assert!(!second.cache_hit);
    assert!(second.driver_cache_hit);

    let third = match resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &stages) {
        Ok(GraphicsResolveOutcome::Ready(pipe)) => pipe,
        Ok(GraphicsResolveOutcome::CompilingAsync { .. }) => {
            panic!("third resolve should hit published cache")
        }
        Err(err) => panic!("third resolve failed: {err}"),
    };
    assert!(third.cache_hit);
    assert!(!third.driver_cache_hit);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.tier2_pending, 1);
    assert_eq!(stats.async_graphics_queued, 1);
    assert_eq!(stats.async_graphics_completed, 1);
    assert_eq!(stats.cache_hits, 1);
}

#[test]
fn cancel_key_preserves_urgent_async_draw_and_in_flight_prewarm_failure_still_runs_urgent() {
    let (dev, _) = MockDevice::new(true);
    let pool =
        match CompileWorkerPool::spawn_with_workers(dev as Arc<dyn GraphicsDevice>, non_zero(1)) {
            Ok(p) => p,
            Err(err) => panic!("spawn pool failed: {err}"),
        };
    assert!(
        pool.set_regime_and_drain(HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );

    let (started_tx, started_rx) = reply_channel();
    let (release_tx, release_rx) = reply_channel();
    let prewarm_key = CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(60));
    assert_eq!(
        pool.enqueue(CompileJob {
            key: prewarm_key,
            pipeline_digest: None,
            priority: CompilePriority::ObservedPrewarm,
            secondary_rank: 0,
            tertiary_rank: 0,
            tier2_key: None,
            counts_as_prewarm_pipeline: true,
            work: Box::new(move || {
                started_tx.send(());
                assert_eq!(release_rx.recv(), Ok(()));
                None
            }),
        }),
        Ok(())
    );
    assert_eq!(started_rx.recv(), Ok(()));

    let urgent_runs = Arc::new(AtomicUsize::new(0));
    let urgent_flag = Arc::clone(&urgent_runs);
    assert_eq!(
        pool.enqueue(CompileJob {
            key: prewarm_key,
            pipeline_digest: None,
            priority: CompilePriority::UrgentAsyncDraw,
            secondary_rank: 0,
            tertiary_rank: 0,
            tier2_key: None,
            counts_as_prewarm_pipeline: false,
            work: Box::new(move || {
                assert!(urgent_flag.fetch_add(1, Ordering::SeqCst) < usize::MAX);
                None
            }),
        }),
        Ok(())
    );
    assert_eq!(pool.cancel_key(prewarm_key), Ok(()));

    release_tx.send(());
    assert!(pool.flush_and_drain().is_ok());
    assert_eq!(urgent_runs.load(Ordering::SeqCst), 1);
    assert_eq!(pool.async_graphics_queued_count(), 1);
}

#[test]
fn lock_free_pending_fast_path_skips_reenqueue_and_clears_on_cancel_and_dead_worker_falls_back() {
    let (resolver, counters) = new_async_resolver(41, false, None);
    let gfx = SampleGraphicsInput::new(61);
    let desc = Arc::new(gfx.desc.clone());
    let stages = owned_stages(&gfx.stages());
    let pipe_key = match graphics_pipeline_key(&desc, &gfx.variant) {
        Ok(k) => k,
        Err(err) => panic!("graphics_pipeline_key failed: {err}"),
    };

    assert!(
        resolver
            .worker
            .set_regime_and_drain(HeadroomRegime::Tight)
            .is_ok()
    );
    let (hold_started_tx, hold_started_rx) = reply_channel();
    let (hold_release_tx, hold_release_rx) = reply_channel();
    assert_eq!(
        resolver.worker.enqueue(CompileJob {
            key: CompileKey::Pipeline(PipelineCacheKind::Graphics, digest(69)),
            pipeline_digest: None,
            priority: CompilePriority::UrgentAsyncDraw,
            secondary_rank: 0,
            tertiary_rank: 0,
            tier2_key: None,
            counts_as_prewarm_pipeline: false,
            work: Box::new(move || {
                hold_started_tx.send(());
                assert_eq!(hold_release_rx.recv(), Ok(()));
                None
            }),
        }),
        Ok(())
    );
    assert_eq!(hold_started_rx.recv(), Ok(()));

    let first = match resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &stages) {
        Ok(outcome) => outcome,
        Err(err) => panic!("first resolve failed: {err}"),
    };
    assert_eq!(
        first,
        GraphicsResolveOutcome::CompilingAsync { job_key: pipe_key }
    );
    assert!(resolver.cache.is_async_graphics_pending(pipe_key));

    for _ in 0..8 {
        let repeat = match resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &stages) {
            Ok(outcome) => outcome,
            Err(err) => panic!("repeat pending resolve failed: {err}"),
        };
        assert_eq!(
            repeat,
            GraphicsResolveOutcome::CompilingAsync { job_key: pipe_key }
        );
    }

    hold_release_tx.send(());
    assert!(resolver.persist_cache_on_shutdown().is_ok());
    assert!(!resolver.cache.is_async_graphics_pending(pipe_key));
    let stats_after_cancel = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats_after_cancel.async_graphics_queued, 2);
    assert_eq!(
        stats_after_cancel.async_graphics_completed + stats_after_cancel.async_graphics_cancelled,
        1
    );

    let unapplied = resolver.worker.shutdown_and_join();
    assert!(unapplied.is_empty());

    let fallback_gfx = SampleGraphicsInput::new(62);
    let fallback_desc = Arc::new(fallback_gfx.desc.clone());
    let fallback_stages = owned_stages(&fallback_gfx.stages());
    let fallback_key = match graphics_pipeline_key(&fallback_desc, &fallback_gfx.variant) {
        Ok(k) => k,
        Err(err) => panic!("fallback key failed: {err}"),
    };
    let fallback = match resolver.resolve_graphics_non_blocking(
        &fallback_desc,
        &fallback_gfx.variant,
        &fallback_stages,
    ) {
        Ok(GraphicsResolveOutcome::Ready(pipe)) => pipe,
        Ok(GraphicsResolveOutcome::CompilingAsync { .. }) => {
            panic!("dead compile coordinator must fall back to sync graphics compile")
        }
        Err(err) => panic!("sync fallback failed: {err}"),
    };
    assert!(!fallback.cache_hit);
    assert!(!resolver.cache.is_async_graphics_pending(fallback_key));
    assert!(counters.snapshot().fast_links >= 1);
}

#[test]
fn gpl_probe_error_falls_back_to_async_and_caches_failure_without_looping() {
    let (resolver, _) = new_async_resolver(42, false, None);
    let gfx = SampleGraphicsInput::new(71);
    let desc = Arc::new(gfx.desc.clone());
    let stages = owned_stages(&gfx.stages());

    let vs_key =
        match emitted_stage_cache_key(ShaderStage::Vertex, stages[0].digest, None, &[], false) {
            Ok(k) => k,
            Err(err) => panic!("vs key failed: {err}"),
        };
    let fs_key =
        match emitted_stage_cache_key(ShaderStage::Fragment, stages[1].digest, None, &[], false) {
            Ok(k) => k,
            Err(err) => panic!("fs key failed: {err}"),
        };
    let vs_entry = CompiledStageEntry {
        stage: CompiledShaderStage {
            stage: ShaderStage::Vertex,
            spirv_words: vec![0x0723_0203],
            entry_point: "main".to_string(),
            required_subgroup_size: None,
            require_full_subgroups: false,
        },
        bindings: vec![ResourceBinding {
            set: 0,
            binding: 0,
            kind: ResourceKind::UniformBuffer,
            count: BindingCount::Fixed(1),
        }],
        root_push_constant_bytes: 0,
        image_component_types: BTreeMap::new(),
        image_view_kinds: BTreeMap::new(),
        vertex_inputs: Vec::new(),
        workgroup_size: [0, 0, 0],
    };
    let fs_entry = CompiledStageEntry {
        stage: CompiledShaderStage {
            stage: ShaderStage::Fragment,
            spirv_words: vec![0x0723_0203],
            entry_point: "main".to_string(),
            required_subgroup_size: None,
            require_full_subgroups: false,
        },
        bindings: vec![ResourceBinding {
            set: 0,
            binding: 0,
            kind: ResourceKind::SampledTexture,
            count: BindingCount::Fixed(1),
        }],
        root_push_constant_bytes: 0,
        image_component_types: BTreeMap::new(),
        image_view_kinds: BTreeMap::new(),
        vertex_inputs: Vec::new(),
        workgroup_size: [0, 0, 0],
    };
    assert!(
        resolver
            .cache
            .insert_compiled_stage(vs_key, Arc::new(vs_entry))
            .is_ok()
    );
    assert!(
        resolver
            .cache
            .insert_compiled_stage(fs_key, Arc::new(fs_entry))
            .is_ok()
    );

    let first = match resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &stages) {
        Ok(outcome) => outcome,
        Err(err) => panic!("probe error must not propagate uncached: {err}"),
    };
    assert!(matches!(
        first,
        GraphicsResolveOutcome::CompilingAsync { .. }
    ));
    assert!(resolver.flush_and_persist_cache().is_ok());

    let second = resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &stages);
    assert!(matches!(
        second,
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::IncompatibleBindings { set: 0, binding: 0 },
        })
    ));
    let third = resolver.resolve_graphics_non_blocking(&desc, &gfx.variant, &stages);
    assert!(matches!(
        third,
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::IncompatibleBindings { set: 0, binding: 0 },
        })
    ));
    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.async_graphics_queued, 1);
    assert_eq!(stats.async_graphics_failed, 1);
    assert_eq!(stats.async_graphics_completed, 0);
}

#[test]
fn warm_driver_hit_schedules_observation_snapshot_in_sync_resolve() {
    let temp = TempCacheDir::new("warm_driver_obs_snap");
    let id = sample_identity(43);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: false,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    counters.update(|c| {
        c.driver_cache_hits.clear();
        c.driver_cache_hits.extend([
            MockCacheHitKind::LinkedGraphics,
            MockCacheHitKind::PreRasterLibrary,
            MockCacheHitKind::FragmentShaderLibrary,
        ]);
    });
    let (tools, _) = build_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };

    let gfx = SampleGraphicsInput::new(81);
    let stages = gfx.stages();
    let pipeline = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(pipe) => pipe,
        Err(err) => panic!("warm driver resolve failed: {err}"),
    };
    assert!(pipeline.driver_cache_hit);
    assert!(!pipeline.cache_hit);
    counters.wait_for_export_calls(1);
    drop(resolver);

    let persisted = load_observed_manifest(&temp.path, &id);
    assert_eq!(persisted.len(), 1);
}
