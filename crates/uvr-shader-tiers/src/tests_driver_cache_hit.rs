// SPDX-License-Identifier: MIT

use std::sync::Mutex;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, PipelineKind, PipelineResolverConfig, PipelineStageMask,
    PipelineStateDescriptor, PrimitiveTopology, ShaderStage, StageBytecodeRef,
};

use crate::tests_fixtures::{create_resolver_with, make_graphics_desc};
use crate::tests_mock::{MockCacheHitKind, MockDevice, MockDeviceCounters};

fn make_compute_desc(tag: u8, cs_digest: ContentDigest) -> PipelineStateDescriptor {
    let mut desc = make_graphics_desc(tag, false, cs_digest, cs_digest);
    desc.kind = PipelineKind::Compute;
    desc.stages = PipelineStageMask::COMPUTE;
    desc.stage_digests = vec![(ShaderStage::Compute, cs_digest)];
    desc
}

fn make_depth_only_desc(tag: u8, vs_digest: ContentDigest) -> PipelineStateDescriptor {
    let mut desc = make_graphics_desc(tag, false, vs_digest, vs_digest);
    desc.stages = PipelineStageMask::VERTEX;
    desc.stage_digests = vec![(ShaderStage::Vertex, vs_digest)];
    desc
}

fn no_tier2_config() -> PipelineResolverConfig {
    PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
    }
}

fn default_variant() -> DrawVariantKey {
    DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        ..DrawVariantKey::default()
    }
}

fn stage_ref(stage: ShaderStage, bytes: &[u8]) -> StageBytecodeRef<'_> {
    StageBytecodeRef {
        stage,
        digest: ContentDigest::from_bytes(*blake3::hash(bytes).as_bytes()),
        bytes,
    }
}

fn set_driver_hits(counters: &Mutex<MockDeviceCounters>, hits: &[MockCacheHitKind]) {
    let mut g = match counters.lock() {
        Ok(guard) => guard,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    g.driver_cache_hits.clear();
    g.driver_cache_hits.extend(hits.iter().copied());
}

#[test]
fn compute_driver_cache_hit_and_in_memory_repeat_are_tracked_accurately() {
    let (device, counters) = MockDevice::new(false);
    let resolver = create_resolver_with(device, &no_tier2_config());

    let cs_cold = [3u8, 0x01, 0x02];
    let cold_stage = stage_ref(ShaderStage::Compute, &cs_cold);
    let cold_desc = make_compute_desc(1, cold_stage.digest);
    let cold = match resolver.resolve_compute(&cold_desc, cold_stage) {
        Ok(r) => r,
        Err(err) => panic!("cold compute resolve failed: {err}"),
    };
    assert!(!cold.cache_hit);
    assert!(!cold.driver_cache_hit);

    set_driver_hits(&counters, &[MockCacheHitKind::Compute]);

    let cs_warm = [3u8, 0x03, 0x04];
    let warm_stage = stage_ref(ShaderStage::Compute, &cs_warm);
    let warm_desc = make_compute_desc(2, warm_stage.digest);
    let warm = match resolver.resolve_compute(&warm_desc, warm_stage) {
        Ok(r) => r,
        Err(err) => panic!("warm compute resolve failed: {err}"),
    };
    assert!(!warm.cache_hit);
    assert!(warm.driver_cache_hit);

    let repeat = match resolver.resolve_compute(&warm_desc, warm_stage) {
        Ok(r) => r,
        Err(err) => panic!("repeat compute resolve failed: {err}"),
    };
    assert!(repeat.cache_hit);
    assert!(!repeat.driver_cache_hit);
    assert_eq!(repeat.handle, warm.handle);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.compute_pipelines, 2);
    assert_eq!(stats.driver_cache_hits, 1);
    assert_eq!(stats.cache_hits, 1);
}

#[test]
fn monolithic_graphics_tracks_cold_miss_warm_driver_hit_and_repeat() {
    let (device, counters) = MockDevice::new(false);
    let resolver = create_resolver_with(device, &no_tier2_config());
    let variant = default_variant();

    let vs_a = [1u8, 0x10, 0x11];
    let fs_a = [2u8, 0x20, 0x21];
    let vs_a_ref = stage_ref(ShaderStage::Vertex, &vs_a);
    let fs_a_ref = stage_ref(ShaderStage::Fragment, &fs_a);
    let desc_a = make_graphics_desc(10, false, vs_a_ref.digest, fs_a_ref.digest);
    let stages_a = [vs_a_ref, fs_a_ref];

    let cold = match resolver.resolve_graphics(&desc_a, &variant, &stages_a) {
        Ok(r) => r,
        Err(err) => panic!("cold monolithic resolve failed: {err}"),
    };
    assert!(!cold.gpl_fast_linked);
    assert!(!cold.cache_hit);
    assert!(!cold.driver_cache_hit);

    set_driver_hits(&counters, &[MockCacheHitKind::MonolithicGraphics]);

    let desc_b = make_graphics_desc(11, true, vs_a_ref.digest, fs_a_ref.digest);
    let warm = match resolver.resolve_graphics(&desc_b, &variant, &stages_a) {
        Ok(r) => r,
        Err(err) => panic!("warm monolithic resolve failed: {err}"),
    };
    assert!(!warm.cache_hit);
    assert!(warm.driver_cache_hit);

    let repeat = match resolver.resolve_graphics(&desc_b, &variant, &stages_a) {
        Ok(r) => r,
        Err(err) => panic!("repeat monolithic resolve failed: {err}"),
    };
    assert!(repeat.cache_hit);
    assert!(!repeat.driver_cache_hit);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.monolithic_pipelines, 2);
    assert_eq!(stats.driver_cache_hits, 1);
    assert_eq!(stats.cache_hits, 1);
}

#[test]
fn gpl_graphics_tracks_cold_miss_partial_miss_and_warm_full_hit() {
    let (device, counters) = MockDevice::new(true);
    let resolver = create_resolver_with(device, &no_tier2_config());
    let variant = default_variant();

    let vs_1 = [1u8, 0x01, 0x01];
    let fs_1 = [2u8, 0x01, 0x02];
    let vs_2 = [1u8, 0x02, 0x01];
    let fs_2 = [2u8, 0x02, 0x02];
    let vs_3 = [1u8, 0x03, 0x01];
    let fs_3 = [2u8, 0x03, 0x02];
    let fs_4 = [2u8, 0x04, 0x02];

    let vs_1_ref = stage_ref(ShaderStage::Vertex, &vs_1);
    let fs_1_ref = stage_ref(ShaderStage::Fragment, &fs_1);
    let vs_2_ref = stage_ref(ShaderStage::Vertex, &vs_2);
    let fs_2_ref = stage_ref(ShaderStage::Fragment, &fs_2);
    let vs_3_ref = stage_ref(ShaderStage::Vertex, &vs_3);
    let fs_3_ref = stage_ref(ShaderStage::Fragment, &fs_3);
    let fs_4_ref = stage_ref(ShaderStage::Fragment, &fs_4);

    let cold_desc = make_graphics_desc(1, false, vs_1_ref.digest, fs_1_ref.digest);
    let cold = match resolver.resolve_graphics(&cold_desc, &variant, &[vs_1_ref, fs_1_ref]) {
        Ok(r) => r,
        Err(err) => panic!("cold GPL resolve failed: {err}"),
    };
    assert!(cold.gpl_fast_linked);
    assert!(!cold.cache_hit);
    assert!(!cold.driver_cache_hit);

    let partial_mem_vs_cold_fs = make_graphics_desc(2, false, vs_1_ref.digest, fs_2_ref.digest);
    let partial_a =
        match resolver.resolve_graphics(&partial_mem_vs_cold_fs, &variant, &[vs_1_ref, fs_2_ref]) {
            Ok(r) => r,
            Err(err) => panic!("partial GPL resolve A failed: {err}"),
        };
    assert!(!partial_a.cache_hit);
    assert!(!partial_a.driver_cache_hit);

    set_driver_hits(&counters, &[MockCacheHitKind::PreRasterLibrary]);
    let partial_warm_vs_cold_fs = make_graphics_desc(3, false, vs_2_ref.digest, fs_3_ref.digest);
    let partial_b = match resolver.resolve_graphics(
        &partial_warm_vs_cold_fs,
        &variant,
        &[vs_2_ref, fs_3_ref],
    ) {
        Ok(r) => r,
        Err(err) => panic!("partial GPL resolve B failed: {err}"),
    };
    assert!(!partial_b.cache_hit);
    assert!(!partial_b.driver_cache_hit);

    set_driver_hits(
        &counters,
        &[
            MockCacheHitKind::PreRasterLibrary,
            MockCacheHitKind::FragmentShaderLibrary,
        ],
    );
    let warm_desc = make_graphics_desc(4, false, vs_3_ref.digest, fs_4_ref.digest);
    let warm = match resolver.resolve_graphics(&warm_desc, &variant, &[vs_3_ref, fs_4_ref]) {
        Ok(r) => r,
        Err(err) => panic!("warm GPL resolve failed: {err}"),
    };
    assert!(!warm.cache_hit);
    assert!(warm.driver_cache_hit);

    let repeat = match resolver.resolve_graphics(&warm_desc, &variant, &[vs_3_ref, fs_4_ref]) {
        Ok(r) => r,
        Err(err) => panic!("repeat GPL resolve failed: {err}"),
    };
    assert!(repeat.cache_hit);
    assert!(!repeat.driver_cache_hit);
    assert_eq!(repeat.handle, warm.handle);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.fast_linked_pipelines, 4);
    assert_eq!(stats.driver_cache_hits, 1);
    assert_eq!(stats.cache_hits, 1);
}

#[test]
fn gpl_graphics_tracks_library_reuse_linked_hits_and_depth_only_driver_hits() {
    let (device, counters) = MockDevice::new(true);
    let resolver = create_resolver_with(device, &no_tier2_config());
    let variant = default_variant();

    let vs_1 = [1u8, 0x11, 0x01];
    let fs_1 = [2u8, 0x11, 0x02];
    let fs_2 = [2u8, 0x12, 0x02];
    let vs_2 = [1u8, 0x12, 0x01];
    let vs_3 = [1u8, 0x13, 0x01];
    let vs_1_ref = stage_ref(ShaderStage::Vertex, &vs_1);
    let fs_1_ref = stage_ref(ShaderStage::Fragment, &fs_1);
    let fs_2_ref = stage_ref(ShaderStage::Fragment, &fs_2);
    let vs_2_ref = stage_ref(ShaderStage::Vertex, &vs_2);
    let vs_3_ref = stage_ref(ShaderStage::Vertex, &vs_3);

    let base_desc = make_graphics_desc(1, false, vs_1_ref.digest, fs_1_ref.digest);
    let base = match resolver.resolve_graphics(&base_desc, &variant, &[vs_1_ref, fs_1_ref]) {
        Ok(r) => r,
        Err(err) => panic!("base GPL resolve failed: {err}"),
    };
    assert!(!base.driver_cache_hit);

    let blend_reuse_desc = make_graphics_desc(2, true, vs_1_ref.digest, fs_1_ref.digest);
    let blend_reuse =
        match resolver.resolve_graphics(&blend_reuse_desc, &variant, &[vs_1_ref, fs_1_ref]) {
            Ok(r) => r,
            Err(err) => panic!("blend reuse GPL resolve failed: {err}"),
        };
    assert!(!blend_reuse.cache_hit);
    assert!(!blend_reuse.driver_cache_hit);

    set_driver_hits(&counters, &[MockCacheHitKind::LinkedGraphics]);
    let linked_hit_desc = make_graphics_desc(5, true, vs_1_ref.digest, fs_1_ref.digest);
    let linked_hit =
        match resolver.resolve_graphics(&linked_hit_desc, &variant, &[vs_1_ref, fs_1_ref]) {
            Ok(r) => r,
            Err(err) => panic!("linked driver hit GPL resolve failed: {err}"),
        };
    assert!(!linked_hit.cache_hit);
    assert!(linked_hit.driver_cache_hit);

    let linked_hit_with_fs_miss_desc =
        make_graphics_desc(6, false, vs_1_ref.digest, fs_2_ref.digest);
    let linked_hit_with_fs_miss = match resolver.resolve_graphics(
        &linked_hit_with_fs_miss_desc,
        &variant,
        &[vs_1_ref, fs_2_ref],
    ) {
        Ok(r) => r,
        Err(err) => panic!("linked hit with fragment miss GPL resolve failed: {err}"),
    };
    assert!(!linked_hit_with_fs_miss.cache_hit);
    assert!(!linked_hit_with_fs_miss.driver_cache_hit);

    set_driver_hits(&counters, &[]);
    let depth_cold_desc = make_depth_only_desc(3, vs_2_ref.digest);
    let depth_cold = match resolver.resolve_graphics(&depth_cold_desc, &variant, &[vs_2_ref]) {
        Ok(r) => r,
        Err(err) => panic!("depth-only cold GPL resolve failed: {err}"),
    };
    assert!(!depth_cold.cache_hit);
    assert!(!depth_cold.driver_cache_hit);

    set_driver_hits(&counters, &[MockCacheHitKind::PreRasterLibrary]);
    let depth_warm_desc = make_depth_only_desc(4, vs_3_ref.digest);
    let depth_warm = match resolver.resolve_graphics(&depth_warm_desc, &variant, &[vs_3_ref]) {
        Ok(r) => r,
        Err(err) => panic!("depth-only warm GPL resolve failed: {err}"),
    };
    assert!(!depth_warm.cache_hit);
    assert!(depth_warm.driver_cache_hit);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.fast_linked_pipelines, 6);
    assert_eq!(stats.driver_cache_hits, 2);
    assert_eq!(stats.cache_hits, 0);
}
