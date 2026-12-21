// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_gfx_core::{
    ContentDigest, GpuFeatureFlags, PipelineCacheIdentity, PipelineKind, PipelineResolver,
    PipelineResolverConfig, PipelineStageMask, PipelineStateDescriptor, PipelineTier, ShaderStage,
    StageBytecodeRef,
};

use crate::resolver::Tier1PipelineResolver;
use crate::tests_fixtures::{SampleGraphicsInput, TempCacheDir, build_tools, make_graphics_desc};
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

#[test]
fn observed_graphics_and_compute_prewarm_on_startup_and_hit_with_zero_sync_compile() {
    let temp = TempCacheDir::new("prewarm_observed");
    let id = sample_identity(1);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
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
}

#[test]
fn compute_registration_hint_prewarms_off_thread_and_hits_on_resolve_compute() {
    let temp = TempCacheDir::new("prewarm_hint_compute");
    let id = sample_identity(2);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: Some(temp.path.clone()),
    };
    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(71);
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
    resolver.hint_pipeline_registered(&cs_desc, &[cs_stage]);
    assert!(resolver.flush_and_persist_cache().is_ok());

    let pre_stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("pre stats failed: {err}"),
    };
    assert_eq!(pre_stats.prewarm_queued, 1);
    assert_eq!(pre_stats.prewarm_completed, 1);
    assert_eq!(counters.snapshot().compute_created, 1);

    let outcome = match resolver.resolve_compute(&cs_desc, cs_stage) {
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
}

#[test]
fn graphics_registration_hint_warms_stages_without_flooding_and_persists_observed() {
    let id = sample_identity(3);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
    };
    let (dev, counters) = MockDevice::with_identity(gpl_features(), id);
    let (tools, counts) = build_tools();
    let resolver = match Tier1PipelineResolver::new(dev, Arc::new(tools), &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver failed: {err}"),
    };

    let gfx = SampleGraphicsInput::new(81);
    let stages = gfx.stages();
    resolver.hint_pipeline_registered(&gfx.desc, &stages);
    assert!(resolver.flush_and_persist_cache().is_ok());

    assert_eq!(counters.snapshot().fast_links, 0);
    assert!(counts.emits.load(Ordering::SeqCst) >= 1);

    let outcome = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve_graphics failed: {err}"),
    };
    assert!(!outcome.cache_hit);
    assert_eq!(counters.snapshot().fast_links, 1);
}
