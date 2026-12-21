// SPDX-License-Identifier: MIT

use std::fs;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_actor::Latest;
use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, FramePaceSample, GraphicsDevice, PipelineCacheStats,
    PipelineHandle, PipelineResolver, PipelineResolverConfig, PipelineTier, PrimitiveTopology,
    ShaderStage, StageBytecodeRef,
};

use crate::cache::{PipelineCacheKind, PipelineInsertOrigin, ReadyPipelineInsert, ResolverCache};
use crate::cache_actor::CacheStore;
use crate::disk_cache::{StartupCacheData, cache_paths_for};
use crate::observed_cache::load_observed_manifest;
use crate::resolver::Tier1PipelineResolver;
use crate::tests_boot_prewarm::build_notifying_tools;
use crate::tests_cache_actor::empty_metadata;
use crate::tests_fixtures::{
    SampleGraphicsInput, TempCacheDir, build_tools, gpl_features, make_graphics_desc, owned_stages,
    sample_compute_input, sample_identity,
};
use crate::tests_inline_samplers::build_inline_sampler_tools;
use crate::tests_mock::MockDevice;
use crate::worker::HeadroomRegime;

pub(crate) fn resolver_stats(resolver: &Tier1PipelineResolver) -> PipelineCacheStats {
    match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    }
}

#[test]
fn observed_graphics_and_compute_prewarm_on_startup_and_hit_with_zero_sync_compile() {
    let temp = TempCacheDir::new("prewarm_observed");
    let id = sample_identity(0xD1, 1);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: false,
    };
    let gfx = SampleGraphicsInput::new(61);
    let gfx_stages = gfx.stages();
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(62);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };

    let (cold_dev, cold_counters) = MockDevice::with_identity(gpl_features(), id);
    let (cold_tools, cold_counts) = build_tools();
    let cold = match Tier1PipelineResolver::new(cold_dev, Arc::new(cold_tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("cold resolver failed: {err}"),
    };
    let cold_gfx = match cold.resolve_graphics(&gfx.desc, &gfx.variant, &gfx_stages) {
        Ok(r) => r,
        Err(err) => panic!("cold graphics resolve failed: {err}"),
    };
    assert!(!cold_gfx.cache_hit);
    let cold_cs = match cold.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("cold compute resolve failed: {err}"),
    };
    assert!(!cold_cs.cache_hit);
    assert!(cold_counts.emits.load(Ordering::SeqCst) >= 3);
    let cold_snap = cold_counters.snapshot();
    assert_eq!(cold_snap.fast_links, 1);
    assert_eq!(cold_snap.compute_created, 1);
    assert!(cold.flush_and_persist_cache().is_ok());
    drop(cold);

    let (warm_dev, warm_counters) = MockDevice::with_identity(gpl_features(), id);
    let (warm_tools, warm_counts) = build_tools();
    let warm = match Tier1PipelineResolver::new(warm_dev, Arc::new(warm_tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("warm resolver failed: {err}"),
    };
    assert!(
        warm.apply_frame_boundary(None, HeadroomRegime::Boot)
            .is_ok()
    );
    assert_eq!(resolver_stats(&warm).prewarm_queued, 2);
    assert!(warm.flush_and_persist_cache().is_ok());

    let pre_draw_stats = resolver_stats(&warm);
    assert_eq!(pre_draw_stats.prewarm_completed, 2);
    assert_eq!(pre_draw_stats.prewarm_hits, 0);
    assert_eq!(warm_counts.decodes.load(Ordering::SeqCst), 0);
    assert_eq!(warm_counts.lifts.load(Ordering::SeqCst), 0);
    assert_eq!(warm_counts.emits.load(Ordering::SeqCst), 0);

    let snap_before_draw = warm_counters.snapshot();
    assert_eq!(snap_before_draw.fast_links, 1);
    assert_eq!(snap_before_draw.compute_created, 1);

    let warm_gfx = match warm.resolve_graphics(&gfx.desc, &gfx.variant, &gfx_stages) {
        Ok(r) => r,
        Err(err) => panic!("warm graphics resolve failed: {err}"),
    };
    assert!(warm_gfx.cache_hit);
    assert_eq!(warm_gfx.tier, PipelineTier::Tier1FastLinked);

    let warm_cs = match warm.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("warm compute resolve failed: {err}"),
    };
    assert!(warm_cs.cache_hit);
    assert_eq!(warm_cs.tier, PipelineTier::Tier1Monolithic);

    let snap_after_draw = warm_counters.snapshot();
    assert_eq!(snap_after_draw.fast_links, 1);
    assert_eq!(snap_after_draw.compute_created, 1);

    assert_eq!(resolver_stats(&warm).prewarm_hits, 2);

    let repeat_cs = match warm.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("repeat compute resolve failed: {err}"),
    };
    assert!(repeat_cs.cache_hit);
    assert_eq!(repeat_cs.handle, warm_cs.handle);
    assert_eq!(resolver_stats(&warm).prewarm_hits, 2);
    assert!(warm.flush_and_persist_cache().is_ok());

    let persisted = load_observed_manifest(&temp.path, &id);
    assert_eq!(persisted.len(), 2);
    let cs_hits = persisted
        .iter()
        .find(|((kind, _), _)| *kind == PipelineCacheKind::Compute)
        .map(|(_, entry)| entry.hit_count);
    assert_eq!(cs_hits, Some(3));
}

#[test]
fn compute_registration_hint_prewarms_off_thread_and_persists_observed_on_first_hit() {
    let temp = TempCacheDir::new("prewarm_hint_compute");
    let id = sample_identity(0xD1, 2);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: false,
    };
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(71);
    let cs_desc_arc = Arc::new(cs_desc);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };

    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let (tools, counts) = build_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };
    resolver.hint_pipeline_registered(&cs_desc_arc, &owned_stages(&[cs_stage]));
    assert!(resolver.flush_and_persist_cache().is_ok());
    assert_eq!(counts.emits.load(Ordering::SeqCst), 1);

    let pre_stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("pre stats failed: {err}"),
    };
    assert_eq!(pre_stats.prewarm_queued, 1);
    assert_eq!(pre_stats.prewarm_completed, 1);
    assert_eq!(counters.snapshot().compute_created, 1);

    let outcome = match resolver.resolve_compute(&cs_desc_arc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("resolve_compute failed: {err}"),
    };
    assert!(outcome.cache_hit);
    assert_eq!(counters.snapshot().compute_created, 1);
    assert_eq!(
        resolver.compute_workgroup_size(outcome.handle),
        Some([64, 1, 1])
    );
    let post_stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("post stats failed: {err}"),
    };
    assert_eq!(post_stats.prewarm_hits, 1);
    drop(resolver);

    let persisted = load_observed_manifest(&temp.path, &id);
    assert_eq!(persisted.len(), 1);
}

#[test]
fn graphics_registration_hint_warms_all_stages_together_without_polluting_pipeline_counts() {
    let id = sample_identity(0xD1, 3);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: false,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let (tools, counts) = build_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };

    let gfx = SampleGraphicsInput::new(81);
    let stages = gfx.stages();
    let desc_arc = Arc::new(gfx.desc.clone());
    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    resolver.hint_pipeline_registered(&desc_arc, &owned_stages(&stages));
    assert!(resolver.flush_and_persist_cache().is_ok());

    let pre_stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("pre stats failed: {err}"),
    };
    assert_eq!(pre_stats.prewarm_queued, 0);
    assert_eq!(pre_stats.prewarm_completed, 0);
    assert_eq!(counters.snapshot().fast_links, 0);
    let emits_after_hint = counts.emits.load(Ordering::SeqCst);
    assert_eq!(emits_after_hint, 2);

    let outcome = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve_graphics failed: {err}"),
    };
    assert!(!outcome.cache_hit);
    assert_eq!(counters.snapshot().fast_links, 1);
    assert_eq!(counts.emits.load(Ordering::SeqCst), emits_after_hint);
}

#[test]
fn dead_observed_entry_with_missing_stage_artifact_is_pruned_on_boot() {
    let temp = TempCacheDir::new("prewarm_prune_dead");
    let id = sample_identity(0xD1, 4);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
        async_graphics_compile: false,
    };
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(91);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };

    let (cold_dev, cold_counters) = MockDevice::with_identity(gpl_features(), id);
    let (cold_tools, cold_counts) = build_tools();
    let cold = match Tier1PipelineResolver::new(cold_dev, Arc::new(cold_tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("cold resolver failed: {err}"),
    };
    assert!(cold.resolve_compute(&cs_desc, cs_stage).is_ok());
    assert_eq!(cold_counters.snapshot().compute_created, 1);
    assert_eq!(cold_counts.emits.load(Ordering::SeqCst), 1);
    assert!(cold.flush_and_persist_cache().is_ok());
    drop(cold);

    let paths = cache_paths_for(&temp.path, &id);
    assert!(paths.observed.exists());
    assert!(fs::remove_dir_all(&paths.stages_dir).is_ok());

    let (warm_dev, warm_counters) = MockDevice::with_identity(gpl_features(), id);
    let (warm_tools, warm_counts) = build_tools();
    let warm = match Tier1PipelineResolver::new(warm_dev, Arc::new(warm_tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("warm resolver failed: {err}"),
    };
    assert!(
        warm.on_frame_boundary(FramePaceSample {
            frame_duration_ns: None,
            target_frame_ns: NonZeroU64::new(16_666_667),
            latest_gpu_ticket: None,
        })
        .is_ok()
    );
    assert!(warm.flush_and_persist_cache().is_ok());
    assert_eq!(warm_counters.snapshot().compute_created, 0);
    assert_eq!(warm_counts.emits.load(Ordering::SeqCst), 0);
    drop(warm);

    assert!(load_observed_manifest(&temp.path, &id).is_empty());
}

#[test]
fn republishing_unchanged_ready_slot_does_not_reset_prewarm_or_observation_flags() {
    let saved = Latest::new(0);
    let (mock_dev, _) = MockDevice::with_identity(gpl_features(), sample_identity(0x55, 1));
    let cache = match CacheStore::spawn(
        Arc::clone(&mock_dev) as Arc<dyn GraphicsDevice>,
        ResolverCache::new(
            mock_dev.capabilities(),
            true,
            false,
            StartupCacheData::default(),
        ),
        saved.reader(),
    ) {
        Ok(store) => store,
        Err(err) => panic!("spawn CacheStore failed: {err}"),
    };
    let key = ContentDigest::from_bytes([0x55; 32]);
    let handle = PipelineHandle::new(NonZeroU64::MIN);
    assert!(
        cache
            .insert_pipeline_ready(
                PipelineCacheKind::Compute,
                key,
                ReadyPipelineInsert {
                    handle,
                    tier: PipelineTier::Tier1Monolithic,
                    driver_cache_hit: false,
                    compile_nanos: 0,
                    tier2_template: None,
                    metadata: empty_metadata(),
                    observed: None,
                    origin: PipelineInsertOrigin::Prewarm,
                    already_observed: false,
                },
            )
            .is_ok()
    );

    let first = cache.lookup_published_pipeline(PipelineCacheKind::Compute, key);
    assert!(first.as_ref().is_some_and(|l| l.needs_observation));
    assert_eq!(cache.stats().prewarm_hits, 1);

    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(55);
    assert_eq!(cs_bytes.len(), 4);
    assert!(
        cache
            .insert_pipeline_ready(
                PipelineCacheKind::Compute,
                key,
                ReadyPipelineInsert {
                    handle: PipelineHandle::new(NonZeroU64::MIN.saturating_add(1)),
                    tier: PipelineTier::Tier1Monolithic,
                    driver_cache_hit: false,
                    compile_nanos: 0,
                    tier2_template: None,
                    metadata: empty_metadata(),
                    observed: Some(crate::cache_types::ObservedPipelineInput {
                        desc: cs_desc,
                        variant: None,
                        stage_digests: vec![(ShaderStage::Compute, cs_digest)],
                    }),
                    origin: PipelineInsertOrigin::SyncDraw,
                    already_observed: false,
                },
            )
            .is_ok()
    );

    let second = cache.lookup_published_pipeline(PipelineCacheKind::Compute, key);
    assert!(second.as_ref().is_some_and(|l| !l.needs_observation));
    assert_eq!(cache.stats().prewarm_hits, 1);
    assert!(cache.shutdown_and_take_handles().is_ok());
}

#[test]
fn graphics_registration_hint_preserves_cross_stage_inline_sampler_remap() {
    let id = sample_identity(0xD1, 5);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: false,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let (tools, emitted) = build_inline_sampler_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };

    let vs_bytes = [1u8, 2, 0xAA];
    let fs_bytes = [2u8, 3, 0xBB];
    let vs = StageBytecodeRef {
        stage: ShaderStage::Vertex,
        digest: ContentDigest::from_bytes(*blake3::hash(&vs_bytes).as_bytes()),
        bytes: &vs_bytes,
    };
    let fs = StageBytecodeRef {
        stage: ShaderStage::Fragment,
        digest: ContentDigest::from_bytes(*blake3::hash(&fs_bytes).as_bytes()),
        bytes: &fs_bytes,
    };
    let desc = Arc::new(make_graphics_desc(88, false, vs.digest, fs.digest));
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        ..DrawVariantKey::default()
    };

    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    resolver.hint_pipeline_registered(&desc, &owned_stages(&[vs, fs]));
    assert!(resolver.flush_and_persist_cache().is_ok());
    assert_eq!(emitted.read().len(), 2);

    assert!(
        resolver
            .resolve_graphics(&desc, &variant, &[vs, fs])
            .is_ok()
    );
    assert_eq!(emitted.read().len(), 2);
    assert_eq!(counters.snapshot().fast_links, 1);
}

#[test]
fn speculative_graphics_burst_does_not_starve_compute_registration_in_resolver() {
    let id = sample_identity(0xE2, 2);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: true,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let (tools, emits, compute_emitted_rx) = build_notifying_tools(Some(ShaderStage::Compute), 1);
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };

    for idx in 1u8..=64 {
        let gfx = SampleGraphicsInput::new(idx);
        let stages = owned_stages(&gfx.stages());
        resolver.hint_pipeline_registered(&Arc::new(gfx.desc), &stages);
    }

    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(0xCC);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };
    resolver.hint_pipeline_registered(&Arc::new(cs_desc.clone()), &owned_stages(&[cs_stage]));

    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    assert_eq!(compute_emitted_rx.recv(), Ok(()));
    assert!(resolver.flush_and_persist_cache().is_ok());
    assert!(emits.load(Ordering::SeqCst) >= 1);
    assert_eq!(counters.snapshot().compute_created, 1);

    let outcome = match resolver.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("resolve_compute failed: {err}"),
    };
    assert!(outcome.cache_hit);
    assert_eq!(resolver_stats(&resolver).prewarm_hits, 1);
}
