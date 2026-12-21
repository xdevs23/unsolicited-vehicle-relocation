// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, GfxError, GpuFeatureFlags, PipelineErrorKind, PipelineKind,
    PipelineResolver, PipelineStageMask, PipelineStateDescriptor, PipelineTier, PrimitiveTopology,
    ShaderStage, StageBytecodeRef,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::PipelineCompilerSlot;

use crate::register;
use crate::tests_fixtures::{CountingTools, build_tools, make_graphics_desc, tier2_test_config};
use crate::tests_mock::{MockDevice, MockDeviceCounters};

fn make_mesh_desc(
    tag: u8,
    stage_digests: Vec<(ShaderStage, ContentDigest)>,
) -> PipelineStateDescriptor {
    let mut desc = make_graphics_desc(
        tag,
        false,
        ContentDigest::from_bytes([0; 32]),
        ContentDigest::from_bytes([0; 32]),
    );
    desc.kind = PipelineKind::Mesh;
    desc.stages = stage_digests
        .iter()
        .fold(PipelineStageMask::empty(), |mask, (stage, _)| {
            mask | stage.to_stage_mask()
        });
    desc.stage_digests = stage_digests;
    desc
}

fn digest_of(bytes: &[u8]) -> ContentDigest {
    ContentDigest::from_bytes(*blake3::hash(bytes).as_bytes())
}

fn build_resolver(
    features: GpuFeatureFlags,
) -> (
    Arc<dyn PipelineResolver>,
    Arc<std::sync::Mutex<MockDeviceCounters>>,
    CountingTools,
) {
    let mut store = LayerStore::new();
    register(&mut store);
    let compiler = match store.one::<PipelineCompilerSlot>() {
        Ok(c) => c,
        Err(err) => panic!("expected compiler: {err}"),
    };
    let (dev, counters) = MockDevice::with_features(features);
    let (tools, counts) = build_tools();
    let resolver = match compiler
        .build_resolver_factory(tools)
        .create_resolver(dev, &tier2_test_config())
    {
        Ok(r) => r,
        Err(err) => panic!("failed to create resolver: {err}"),
    };
    (resolver, counters, counts)
}

#[test]
fn mesh_pipeline_resolves_monolithically_and_gates_mesh_capability() {
    let ms_bytes = [5u8, 0x02];
    let fs_bytes = [2u8, 0x03];
    let ms_digest = digest_of(&ms_bytes);
    let fs_digest = digest_of(&fs_bytes);
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::Undefined,
        ..DrawVariantKey::default()
    };
    let base_features = GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING;

    let (no_mesh_resolver, _no_mesh_counters, _no_mesh_counts) = build_resolver(base_features);
    let mesh_fs_desc = make_mesh_desc(
        40,
        vec![
            (ShaderStage::Mesh, ms_digest),
            (ShaderStage::Fragment, fs_digest),
        ],
    );
    let mesh_fs_stages = [
        StageBytecodeRef {
            stage: ShaderStage::Mesh,
            digest: ms_digest,
            bytes: &ms_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_bytes,
        },
    ];
    assert_eq!(
        no_mesh_resolver.resolve_graphics(&mesh_fs_desc, &variant, &mesh_fs_stages),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Mesh,
            },
        })
    );

    let (mesh_only_resolver, mesh_only_counters, counts) =
        build_resolver(base_features | GpuFeatureFlags::MESH_SHADERS);
    let mesh_res =
        match mesh_only_resolver.resolve_graphics(&mesh_fs_desc, &variant, &mesh_fs_stages) {
            Ok(r) => r,
            Err(err) => panic!("mesh pipeline resolve failed: {err}"),
        };
    assert!(!mesh_res.gpl_fast_linked);
    assert_eq!(mesh_res.tier, PipelineTier::Tier1Monolithic);
    assert!(!mesh_res.cache_hit);
    assert_eq!(counts.emits.load(Ordering::SeqCst), 2);
    let c = match mesh_only_counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    assert_eq!(c.monolithic_created, 1);
    assert_eq!(c.fast_links, 0);
    assert_eq!(c.pr_libs_created, 0);
}

#[test]
fn task_mesh_pipeline_gates_task_capability_and_rejects_invalid_stages() {
    let ts_bytes = [4u8, 0x01];
    let ms_bytes = [5u8, 0x02];
    let fs_bytes = [2u8, 0x03];
    let ts_digest = digest_of(&ts_bytes);
    let ms_digest = digest_of(&ms_bytes);
    let fs_digest = digest_of(&fs_bytes);
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::Undefined,
        ..DrawVariantKey::default()
    };
    let base_features = GpuFeatureFlags::TIMELINE_SEMAPHORE
        | GpuFeatureFlags::DYNAMIC_RENDERING
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING;

    let (mesh_only_resolver, _mesh_counters, _mesh_counts) =
        build_resolver(base_features | GpuFeatureFlags::MESH_SHADERS);
    let task_mesh_fs_desc = make_mesh_desc(
        41,
        vec![
            (ShaderStage::Task, ts_digest),
            (ShaderStage::Mesh, ms_digest),
            (ShaderStage::Fragment, fs_digest),
        ],
    );
    let task_mesh_fs_stages = [
        StageBytecodeRef {
            stage: ShaderStage::Task,
            digest: ts_digest,
            bytes: &ts_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Mesh,
            digest: ms_digest,
            bytes: &ms_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_bytes,
        },
    ];
    assert_eq!(
        mesh_only_resolver.resolve_graphics(&task_mesh_fs_desc, &variant, &task_mesh_fs_stages),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Task,
            },
        })
    );

    let (full_resolver, full_counters, full_counts) = build_resolver(
        base_features | GpuFeatureFlags::MESH_SHADERS | GpuFeatureFlags::TASK_SHADERS,
    );
    let task_mesh_res =
        match full_resolver.resolve_graphics(&task_mesh_fs_desc, &variant, &task_mesh_fs_stages) {
            Ok(r) => r,
            Err(err) => panic!("task+mesh pipeline resolve failed: {err}"),
        };
    assert!(!task_mesh_res.gpl_fast_linked);
    assert_eq!(task_mesh_res.tier, PipelineTier::Tier1Monolithic);
    assert_eq!(full_counts.emits.load(Ordering::SeqCst), 3);
    let c = match full_counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    assert_eq!(c.monolithic_created, 1);
    assert_eq!(c.fast_links, 0);
}

#[test]
fn mesh_pipeline_rejects_missing_mesh_and_vertex_stage_mixes() {
    let ts_bytes = [4u8, 0x01];
    let ms_bytes = [5u8, 0x02];
    let fs_bytes = [2u8, 0x03];
    let vs_bytes = [1u8, 0x04];
    let ts_digest = digest_of(&ts_bytes);
    let ms_digest = digest_of(&ms_bytes);
    let fs_digest = digest_of(&fs_bytes);
    let vs_digest = digest_of(&vs_bytes);
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::Undefined,
        ..DrawVariantKey::default()
    };
    let (full_resolver, _full_counters, _full_counts) = build_resolver(
        GpuFeatureFlags::TIMELINE_SEMAPHORE
            | GpuFeatureFlags::DYNAMIC_RENDERING
            | GpuFeatureFlags::MESH_SHADERS
            | GpuFeatureFlags::TASK_SHADERS,
    );

    let missing_mesh_desc = make_mesh_desc(
        42,
        vec![
            (ShaderStage::Task, ts_digest),
            (ShaderStage::Fragment, fs_digest),
        ],
    );
    let missing_mesh_stages = [
        StageBytecodeRef {
            stage: ShaderStage::Task,
            digest: ts_digest,
            bytes: &ts_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_bytes,
        },
    ];
    assert_eq!(
        full_resolver.resolve_graphics(&missing_mesh_desc, &variant, &missing_mesh_stages),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::MissingRequiredStage {
                stage: ShaderStage::Mesh,
            },
        })
    );

    let bad_vs_mesh_desc = make_mesh_desc(
        43,
        vec![
            (ShaderStage::Vertex, vs_digest),
            (ShaderStage::Mesh, ms_digest),
        ],
    );
    let bad_vs_mesh_stages = [
        StageBytecodeRef {
            stage: ShaderStage::Vertex,
            digest: vs_digest,
            bytes: &vs_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Mesh,
            digest: ms_digest,
            bytes: &ms_bytes,
        },
    ];
    assert_eq!(
        full_resolver.resolve_graphics(&bad_vs_mesh_desc, &variant, &bad_vs_mesh_stages),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Vertex,
            },
        })
    );
}
