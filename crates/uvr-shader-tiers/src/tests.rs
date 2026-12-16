// SPDX-License-Identifier: MIT

use std::sync::atomic::Ordering;

use uvr_gfx_core::{
    ContentDigest, CullMode, DrawVariantKey, GfxError, GpuFeatureFlags, PipelineErrorKind,
    PipelineKind, PipelineStageMask, PipelineTier, PixelFormat, PrimitiveTopology, ShaderStage,
    StageBytecodeRef,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::PipelineCompilerSlot;

use crate::keys::pre_raster_key;
use crate::register;
use crate::tests_fixtures::{build_tools, make_graphics_desc, tier2_test_config};
use crate::tests_mock::MockDevice;

#[test]
fn gpl_shares_shader_libraries_across_blend_permutations_and_waits_idle_before_destroy() {
    let mut store = LayerStore::new();
    register(&mut store);
    let compiler = match store.one::<PipelineCompilerSlot>() {
        Ok(c) => c,
        Err(err) => panic!("expected registered PipelineCompilerSlot: {err}"),
    };
    let (tools, counts) = build_tools();
    let factory = compiler.build_resolver_factory(tools);
    let (device, dev_counters) = MockDevice::new(true);
    let resolver = match factory.create_resolver(device, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("failed to create resolver: {err}"),
    };

    assert_eq!(counts.decodes.load(Ordering::SeqCst), 0);
    assert_eq!(counts.emits.load(Ordering::SeqCst), 0);

    let vs_bytes = [1u8, 0xAA, 0xBB];
    let fs_bytes = [2u8, 0xCC, 0xDD];
    let vs_digest = ContentDigest::from_bytes(*blake3::hash(&vs_bytes).as_bytes());
    let fs_digest = ContentDigest::from_bytes(*blake3::hash(&fs_bytes).as_bytes());
    let stages = [
        StageBytecodeRef {
            stage: ShaderStage::Vertex,
            digest: vs_digest,
            bytes: &vs_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_bytes,
        },
    ];
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        ..DrawVariantKey::default()
    };

    let opaque = make_graphics_desc(1, false, vs_digest, fs_digest);
    let blended = make_graphics_desc(2, true, vs_digest, fs_digest);

    let r1 = match resolver.resolve_graphics(&opaque, &variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("opaque resolve failed: {err}"),
    };
    assert!(r1.gpl_fast_linked);
    assert_eq!(r1.tier, PipelineTier::Tier1FastLinked);
    assert!(!r1.cache_hit);

    let r2 = match resolver.resolve_graphics(&blended, &variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("blended resolve failed: {err}"),
    };
    assert!(r2.gpl_fast_linked);
    assert!(!r2.cache_hit);
    assert_ne!(r1.handle, r2.handle);

    let r2_again = match resolver.resolve_graphics(&blended, &variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("blended cache hit failed: {err}"),
    };
    assert!(r2_again.cache_hit);
    assert!(r2_again.gpl_fast_linked);
    assert_eq!(r2_again.handle, r2.handle);

    assert_eq!(counts.decodes.load(Ordering::SeqCst), 2);
    assert_eq!(counts.lifts.load(Ordering::SeqCst), 2);
    assert_eq!(counts.emits.load(Ordering::SeqCst), 2);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert!(stats.gpl_active);
    assert_eq!(stats.vertex_input_libraries, 1);
    assert_eq!(stats.pre_raster_libraries, 1);
    assert_eq!(stats.fragment_shader_libraries, 1);
    assert_eq!(stats.fragment_output_libraries, 2);
    assert_eq!(stats.fast_linked_pipelines, 2);
    assert_eq!(stats.monolithic_pipelines, 0);
    assert_eq!(stats.cache_hits, 1);

    drop(resolver);
    let c = match dev_counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    assert_eq!(c.wait_idle_calls, 1);
    assert!(c.wait_idle_before_first_destroy);
    assert_eq!(c.layouts_created, 1);
    assert_eq!(c.layouts_destroyed, 1);
    assert_eq!(c.vi_libs_created, 1);
    assert_eq!(c.pr_libs_created, 1);
    assert_eq!(c.fs_libs_created, 1);
    assert_eq!(c.fo_libs_created, 2);
    assert_eq!(c.libs_destroyed, 5);
    assert_eq!(c.fast_links, 2);
    assert_eq!(c.last_link_lib_count, 4);
    assert_eq!(c.pipelines_destroyed, 2);
}

#[test]
fn depth_only_pipeline_links_four_libraries_and_preserves_empty_color_formats() {
    let mut store = LayerStore::new();
    register(&mut store);
    let compiler = match store.one::<PipelineCompilerSlot>() {
        Ok(c) => c,
        Err(err) => panic!("expected compiler: {err}"),
    };
    let (tools, _counts) = build_tools();
    let factory = compiler.build_resolver_factory(tools);
    let (device, dev_counters) = MockDevice::new(true);
    let resolver = match factory.create_resolver(device, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("failed to create resolver: {err}"),
    };

    let vs_bytes = [1u8, 0x55];
    let vs_digest = ContentDigest::from_bytes(*blake3::hash(&vs_bytes).as_bytes());
    let mut depth_only = make_graphics_desc(3, false, vs_digest, vs_digest);
    depth_only.stages = PipelineStageMask::VERTEX;
    depth_only.stage_digests = vec![(ShaderStage::Vertex, vs_digest)];
    depth_only.color_formats.clear();
    depth_only.depth_format = PixelFormat::D32Float;

    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        bound_rtv_formats: vec![PixelFormat::Rgba8Unorm],
        bound_dsv_format: PixelFormat::D32Float,
        ..DrawVariantKey::default()
    };
    let stages = [StageBytecodeRef {
        stage: ShaderStage::Vertex,
        digest: vs_digest,
        bytes: &vs_bytes,
    }];
    let res = match resolver.resolve_graphics(&depth_only, &variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("depth-only GPL resolve failed: {err}"),
    };
    assert!(res.gpl_fast_linked);

    let c = match dev_counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    assert_eq!(c.vi_libs_created, 1);
    assert_eq!(c.pr_libs_created, 1);
    assert_eq!(c.fs_libs_created, 1);
    assert_eq!(c.fo_libs_created, 1);
    assert_eq!(c.last_link_lib_count, 4);
    assert_eq!(c.last_fo_color_formats, Vec::<PixelFormat>::new());
}

#[test]
fn rejects_binding_collisions_missing_stages_mesh_and_caches_failures() {
    let mut store = LayerStore::new();
    register(&mut store);
    let compiler = match store.one::<PipelineCompilerSlot>() {
        Ok(c) => c,
        Err(err) => panic!("expected compiler: {err}"),
    };
    let (tools, counts) = build_tools();
    let factory = compiler.build_resolver_factory(tools);
    let (device, _dev_counters) = MockDevice::new(true);
    let resolver = match factory.create_resolver(device, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("failed to create resolver: {err}"),
    };

    let vs_bytes = [1u8, 0x01];
    let fs_conflict_bytes = [2u8, 0xFE];
    let vs_digest = ContentDigest::from_bytes(*blake3::hash(&vs_bytes).as_bytes());
    let fs_digest = ContentDigest::from_bytes(*blake3::hash(&fs_conflict_bytes).as_bytes());
    let desc = make_graphics_desc(4, false, vs_digest, fs_digest);
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        ..DrawVariantKey::default()
    };
    let stages = [
        StageBytecodeRef {
            stage: ShaderStage::Vertex,
            digest: vs_digest,
            bytes: &vs_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_conflict_bytes,
        },
    ];
    let expected = Err(GfxError::PipelineFailed {
        reason: PipelineErrorKind::IncompatibleBindings { set: 0, binding: 0 },
    });
    assert_eq!(
        resolver.resolve_graphics(&desc, &variant, &stages),
        expected
    );
    assert_eq!(counts.emits.load(Ordering::SeqCst), 2);
    assert_eq!(
        resolver.resolve_graphics(&desc, &variant, &stages),
        expected
    );
    assert_eq!(counts.emits.load(Ordering::SeqCst), 2);

    let missing_desc = make_graphics_desc(5, false, vs_digest, fs_digest);
    assert_eq!(
        resolver.resolve_graphics(&missing_desc, &variant, &stages[..1]),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::MissingRequiredStage {
                stage: ShaderStage::Fragment,
            },
        })
    );

    let mut mesh_desc = make_graphics_desc(6, false, vs_digest, fs_digest);
    mesh_desc.kind = PipelineKind::Mesh;
    assert_eq!(
        resolver.resolve_graphics(&mesh_desc, &variant, &stages),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Mesh,
            },
        })
    );
}

#[test]
fn falls_back_to_monolithic_without_fast_linking_and_caches_compute() {
    let mut store = LayerStore::new();
    register(&mut store);
    let compiler = match store.one::<PipelineCompilerSlot>() {
        Ok(c) => c,
        Err(err) => panic!("expected compiler: {err}"),
    };
    let (tools, counts) = build_tools();
    let factory = compiler.build_resolver_factory(tools);
    let (device, dev_counters) = MockDevice::with_features(
        GpuFeatureFlags::TIMELINE_SEMAPHORE
            | GpuFeatureFlags::DYNAMIC_RENDERING
            | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY,
    );
    let resolver = match factory.create_resolver(device, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("failed to create resolver: {err}"),
    };

    let vs_bytes = [1u8, 0x11];
    let fs_bytes = [2u8, 0x22];
    let cs_bytes = [3u8, 0x33];
    let vs_digest = ContentDigest::from_bytes(*blake3::hash(&vs_bytes).as_bytes());
    let fs_digest = ContentDigest::from_bytes(*blake3::hash(&fs_bytes).as_bytes());
    let cs_digest = ContentDigest::from_bytes(*blake3::hash(&cs_bytes).as_bytes());

    let gfx_desc = make_graphics_desc(10, false, vs_digest, fs_digest);
    let variant = DrawVariantKey::default();
    let stages = [
        StageBytecodeRef {
            stage: ShaderStage::Vertex,
            digest: vs_digest,
            bytes: &vs_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_bytes,
        },
    ];
    let g1 = match resolver.resolve_graphics(&gfx_desc, &variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("monolithic graphics failed: {err}"),
    };
    assert!(!g1.gpl_fast_linked);
    assert_eq!(g1.tier, PipelineTier::Tier1Monolithic);
    assert!(!g1.cache_hit);

    let g1_hit = match resolver.resolve_graphics(&gfx_desc, &variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("monolithic cache hit failed: {err}"),
    };
    assert!(g1_hit.cache_hit);
    assert!(!g1_hit.gpl_fast_linked);

    let mut cs_desc = make_graphics_desc(20, false, cs_digest, cs_digest);
    cs_desc.kind = PipelineKind::Compute;
    cs_desc.stages = PipelineStageMask::COMPUTE;
    cs_desc.stage_digests = vec![(ShaderStage::Compute, cs_digest)];
    let cs_ref = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };
    let c1 = match resolver.resolve_compute(&cs_desc, cs_ref) {
        Ok(r) => r,
        Err(err) => panic!("compute resolve failed: {err}"),
    };
    assert!(!c1.cache_hit);
    let c2 = match resolver.resolve_compute(&cs_desc, cs_ref) {
        Ok(r) => r,
        Err(err) => panic!("compute cache hit failed: {err}"),
    };
    assert!(c2.cache_hit);
    assert_eq!(c1.handle, c2.handle);
    assert_eq!(counts.emits.load(Ordering::SeqCst), 3);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert!(!stats.gpl_active);
    assert_eq!(stats.monolithic_pipelines, 1);
    assert_eq!(stats.compute_pipelines, 1);
    assert_eq!(stats.cache_hits, 2);

    drop(resolver);
    let c = match dev_counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    assert_eq!(c.monolithic_created, 1);
    assert_eq!(c.compute_created, 1);
    assert_eq!(c.pipelines_destroyed, 2);
    assert_eq!(c.libs_destroyed, 0);
}

#[test]
fn rect_list_disables_culling_and_separates_pre_raster_library_from_triangle_list() {
    let mut store = LayerStore::new();
    register(&mut store);
    let compiler = match store.one::<PipelineCompilerSlot>() {
        Ok(c) => c,
        Err(err) => panic!("expected compiler: {err}"),
    };
    let (tools, _counts) = build_tools();
    let factory = compiler.build_resolver_factory(tools);
    let (device, dev_counters) = MockDevice::new(true);
    let resolver = match factory.create_resolver(device, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("failed to create resolver: {err}"),
    };

    let vs_bytes = [1u8, 0x7A];
    let fs_bytes = [2u8, 0x7B];
    let vs_digest = ContentDigest::from_bytes(*blake3::hash(&vs_bytes).as_bytes());
    let fs_digest = ContentDigest::from_bytes(*blake3::hash(&fs_bytes).as_bytes());
    let layout_digest = ContentDigest::from_bytes([0x33; 32]);
    let mut desc = make_graphics_desc(30, false, vs_digest, fs_digest);
    desc.rasterizer.cull_mode = CullMode::Back;

    let tri_variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        ..DrawVariantKey::default()
    };
    let rect_variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::RectList,
        ..DrawVariantKey::default()
    };

    let tri_key = pre_raster_key(
        vs_digest,
        &desc.effective_rasterizer(&tri_variant),
        desc.topology_class,
        layout_digest,
    );
    let rect_key = pre_raster_key(
        vs_digest,
        &desc.effective_rasterizer(&rect_variant),
        desc.topology_class,
        layout_digest,
    );
    assert_ne!(tri_key, rect_key);

    let stages = [
        StageBytecodeRef {
            stage: ShaderStage::Vertex,
            digest: vs_digest,
            bytes: &vs_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_bytes,
        },
    ];
    let tri_res = match resolver.resolve_graphics(&desc, &tri_variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("triangle list resolve failed: {err}"),
    };
    assert!(tri_res.gpl_fast_linked);
    {
        let c = match dev_counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        assert_eq!(c.pr_libs_created, 1);
        assert_eq!(
            c.last_pr_rasterizer.map(|r| r.cull_mode),
            Some(CullMode::Back)
        );
    }

    let rect_res = match resolver.resolve_graphics(&desc, &rect_variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("rect list resolve failed: {err}"),
    };
    assert!(rect_res.gpl_fast_linked);
    assert_ne!(tri_res.handle, rect_res.handle);
    let c = match dev_counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    assert_eq!(c.pr_libs_created, 2);
    assert_eq!(
        c.last_pr_rasterizer.map(|r| r.cull_mode),
        Some(CullMode::None)
    );
}
