// SPDX-License-Identifier: MIT

use std::fs;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_actor::Latest;
use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, FramePaceSample, GpuFeatureFlags, PipelineCacheIdentity,
    PipelineHandle, PipelineKind, PipelineResolver, PipelineResolverConfig, PipelineStageMask,
    PipelineStateDescriptor, PipelineTier, PrimitiveTopology, ShaderStage, StageBytecodeOwned,
    StageBytecodeRef,
};

use crate::cache::{PipelineCacheKind, PipelineInsertOrigin, ReadyPipelineInsert, ResolverCache};
use crate::cache_actor::CacheStore;
use crate::disk_cache::{StartupCacheData, cache_paths_for};
use crate::observed_cache::load_observed_manifest;
use crate::resolver::Tier1PipelineResolver;
use crate::tests_cache_actor::empty_metadata;
use crate::tests_fixtures::{SampleGraphicsInput, TempCacheDir, build_tools, make_graphics_desc};
use crate::tests_inline_samplers::build_inline_sampler_tools;
use crate::tests_mock::MockDevice;

fn sample_identity(driver_version: u32) -> PipelineCacheIdentity {
    PipelineCacheIdentity {
        vendor_id: 0x1002,
        device_id: 0x744C,
        cache_uuid: [0xD1; 16],
        driver_version,
    }
}

fn gpl_features() -> GpuFeatureFlags {
    GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING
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

#[test]
fn observed_graphics_and_compute_prewarm_on_startup_and_hit_with_zero_sync_compile() {
    let temp = TempCacheDir::new("prewarm_observed");
    let id = sample_identity(1);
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

    let (cold_dev, _) = MockDevice::with_identity(gpl_features(), id);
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
    assert!(cold.flush_and_persist_cache().is_ok());
    drop(cold);

    let (warm_dev, warm_counters) = MockDevice::with_identity(gpl_features(), id);
    let (warm_tools, warm_counts) = build_tools();
    let warm = match Tier1PipelineResolver::new(warm_dev, Arc::new(warm_tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("warm resolver failed: {err}"),
    };
    assert!(warm.flush_and_persist_cache().is_ok());

    let pre_draw_stats = match warm.stats() {
        Ok(s) => s,
        Err(err) => panic!("warm stats failed: {err}"),
    };
    assert_eq!(pre_draw_stats.prewarm_queued, 2);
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

    let post_draw_stats = match warm.stats() {
        Ok(s) => s,
        Err(err) => panic!("post-draw stats failed: {err}"),
    };
    assert_eq!(post_draw_stats.prewarm_hits, 2);

    let repeat_cs = match warm.resolve_compute(&cs_desc, cs_stage) {
        Ok(r) => r,
        Err(err) => panic!("repeat compute resolve failed: {err}"),
    };
    assert!(repeat_cs.cache_hit);
    assert_eq!(repeat_cs.handle, warm_cs.handle);
    let repeat_stats = match warm.stats() {
        Ok(s) => s,
        Err(err) => panic!("repeat stats failed: {err}"),
    };
    assert_eq!(repeat_stats.prewarm_hits, 2);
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
    let id = sample_identity(2);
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
    let (tools, _) = build_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };
    resolver.hint_pipeline_registered(&cs_desc_arc, &owned_stages(&[cs_stage]));
    assert!(resolver.flush_and_persist_cache().is_ok());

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
    let id = sample_identity(3);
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
    let id = sample_identity(4);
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

    let (cold_dev, _) = MockDevice::with_identity(gpl_features(), id);
    let (cold_tools, _) = build_tools();
    let cold = match Tier1PipelineResolver::new(cold_dev, Arc::new(cold_tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("cold resolver failed: {err}"),
    };
    assert!(cold.resolve_compute(&cs_desc, cs_stage).is_ok());
    assert!(cold.flush_and_persist_cache().is_ok());
    drop(cold);

    let paths = cache_paths_for(&temp.path, &id);
    assert!(paths.observed.exists());
    assert!(fs::remove_dir_all(&paths.stages_dir).is_ok());

    let (warm_dev, _) = MockDevice::with_identity(gpl_features(), id);
    let (warm_tools, _) = build_tools();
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
    drop(warm);

    assert!(load_observed_manifest(&temp.path, &id).is_empty());
}

#[test]
fn republishing_unchanged_ready_slot_does_not_reset_prewarm_or_observation_flags() {
    let saved = Latest::new(0);
    let cache = match CacheStore::spawn(
        ResolverCache::new(true, false, StartupCacheData::default()),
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

    let (cs_desc, _, cs_digest) = sample_compute_input(55);
    assert!(
        cache
            .insert_pipeline_ready(
                PipelineCacheKind::Compute,
                key,
                ReadyPipelineInsert {
                    handle: PipelineHandle::new(NonZeroU64::MIN.saturating_add(1)),
                    tier: PipelineTier::Tier1Monolithic,
                    driver_cache_hit: false,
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
    let id = sample_identity(5);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: false,
    };
    let (dev, _) = MockDevice::with_identity(gpl_features(), id);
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

    resolver.hint_pipeline_registered(&desc, &owned_stages(&[vs, fs]));
    assert!(resolver.flush_and_persist_cache().is_ok());
    assert_eq!(emitted.read().len(), 2);

    assert!(
        resolver
            .resolve_graphics(&desc, &variant, &[vs, fs])
            .is_ok()
    );
    assert_eq!(emitted.read().len(), 2);
}

#[test]
fn async_graphics_skips_speculative_graphics_registration_warm_but_warms_compute() {
    let id = sample_identity(6);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: true,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let (tools, counts) = build_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };

    let gfx = SampleGraphicsInput::new(82);
    let gfx_stages = gfx.stages();
    resolver.hint_pipeline_registered(&Arc::new(gfx.desc.clone()), &owned_stages(&gfx_stages));
    assert!(resolver.flush_and_persist_cache().is_ok());
    assert_eq!(counts.emits.load(Ordering::SeqCst), 0);

    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(83);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };
    resolver.hint_pipeline_registered(&Arc::new(cs_desc), &owned_stages(&[cs_stage]));
    assert!(resolver.flush_and_persist_cache().is_ok());
    assert_eq!(counters.snapshot().compute_created, 1);
}
