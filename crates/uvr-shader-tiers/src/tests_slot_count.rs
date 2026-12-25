// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, GfxError, GpuFeatureFlags,
    ImageComponentType, ImageViewKind, PipelineErrorKind, PipelineHandle, PipelineKind,
    PipelineResolver, PipelineStageMask, PipelineTier, PrimitiveTopology, ShaderStage,
    StageBytecodeRef,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, ContainerDecoder, DecodedContainer, PipelineCompilerSlot, RegisterContract,
    ResourceBinding, ResourceKind, ShaderError, WaveSize,
};

use crate::compile::{CompiledStageEntry, LayoutHeapCaps, build_pipeline_layout_desc};
use crate::keys::layout_cache_key;
use crate::register;
use crate::tests_fixtures::{build_tools, make_graphics_desc, tier2_test_config};
use crate::tests_mock::MockDevice;

struct MultiBindingDecoder;

impl ContainerDecoder for MultiBindingDecoder {
    fn format_name(&self) -> &'static str {
        "multi_binding"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let (stage, bindings) = match raw.first().copied() {
            Some(1) => (
                ShaderStage::Vertex,
                vec![
                    ResourceBinding::new(0, 0, ResourceKind::UniformBuffer, BindingCount::Fixed(1)),
                    ResourceBinding::new(0, 4, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
                    ResourceBinding::new(2, 10, ResourceKind::Sampler, BindingCount::Fixed(1)),
                ],
            ),
            Some(2) => (
                ShaderStage::Fragment,
                vec![
                    ResourceBinding::new(
                        1,
                        2,
                        ResourceKind::SampledTexture,
                        BindingCount::Fixed(1),
                    ),
                    ResourceBinding::new(2, 12, ResourceKind::Sampler, BindingCount::Fixed(1)),
                ],
            ),
            _ => (
                ShaderStage::Compute,
                vec![
                    ResourceBinding::new(
                        3,
                        3,
                        ResourceKind::StorageTexture,
                        BindingCount::Fixed(1),
                    ),
                    ResourceBinding::new(2, 9, ResourceKind::Sampler, BindingCount::Fixed(1)),
                ],
            ),
        };
        Ok(DecodedContainer {
            stage,
            hw_stage: stage,
            bytecode: raw.to_vec(),
            bindings,
            register_contract: RegisterContract {
                user_sgpr_count: 4,
                input_vgpr_count: 2,
                wave_size: WaveSize::Wave32,
                workgroup_size: [64, 1, 1],
                workgroup_id_enables: [false; 3],
                interpolants: Vec::new(),
                vertex_inputs: Vec::new(),
                fragment_attr_locations: Vec::new(),
                mesh: None,
                ps_stage: None,
                vs_stage: None,
            },
            user_sgpr_layout: uvr_shader_core::UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

fn assert_slot_counts(
    resolver: &dyn PipelineResolver,
    handle: PipelineHandle,
    expected_desc: Option<u32>,
    expected_sampler: Option<u32>,
) {
    assert_eq!(
        resolver.pipeline_descriptor_slot_count(handle),
        expected_desc
    );
    assert_eq!(
        resolver.pipeline_sampler_slot_count(handle),
        expected_sampler
    );
}

#[test]
fn pipeline_descriptor_slot_count_returns_max_non_sampler_binding_plus_one() {
    let mut store = LayerStore::new();
    register(&mut store);
    let compiler = match store.one::<PipelineCompilerSlot>() {
        Ok(c) => c,
        Err(err) => panic!("expected compiler: {err}"),
    };
    let (mut tools, _counts) = build_tools();
    tools.decoders = vec![Box::new(MultiBindingDecoder)];
    let factory = compiler.build_resolver_factory(tools);
    let (device, _counters) = MockDevice::new(true);
    let resolver = match factory.create_resolver(device, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("failed to create resolver: {err}"),
    };

    let vs_bytes = [1u8, 0x01];
    let fs_bytes = [2u8, 0x02];
    let cs_bytes = [3u8, 0x03];
    let vs_digest = ContentDigest::from_bytes(*blake3::hash(&vs_bytes).as_bytes());
    let fs_digest = ContentDigest::from_bytes(*blake3::hash(&fs_bytes).as_bytes());
    let cs_digest = ContentDigest::from_bytes(*blake3::hash(&cs_bytes).as_bytes());
    let gfx_desc = make_graphics_desc(30, false, vs_digest, fs_digest);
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
            bytes: &fs_bytes,
        },
    ];
    let g1 = match resolver.resolve_graphics(&gfx_desc, &variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("graphics resolve failed: {err}"),
    };
    assert_slot_counts(resolver.as_ref(), g1.handle, Some(5), Some(13));
    assert_eq!(resolver.compute_workgroup_size(g1.handle), None);
    let missing = PipelineHandle::new(NonZeroU64::MAX);
    assert_slot_counts(resolver.as_ref(), missing, None, None);
    assert_eq!(resolver.compute_workgroup_size(missing), None);

    let g2 = match resolver.resolve_graphics(&gfx_desc, &variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("second graphics resolve failed: {err}"),
    };
    assert_eq!(g2.handle, g1.handle);
    assert_eq!(resolver.flush_and_persist_cache(), Ok(0));
    let g_tier2 = match resolver.resolve_graphics(&gfx_desc, &variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("tier2 graphics resolve failed: {err}"),
    };
    assert_eq!(g_tier2.tier, PipelineTier::Tier2Optimized);
    assert_slot_counts(resolver.as_ref(), g_tier2.handle, Some(5), Some(13));
    assert_eq!(
        resolver.pipeline_table_slot_limits(g_tier2.handle),
        Some(vec![(0, 1), (2, 1), (4, 1)])
    );
    assert_eq!(
        resolver.pipeline_sampler_table_slot_limits(g_tier2.handle),
        Some(vec![(10, 1), (12, 1)])
    );
    assert_eq!(resolver.pipeline_table_slot_limits(missing), None);
    assert_eq!(resolver.pipeline_sampler_table_slot_limits(missing), None);

    let mut cs_desc = make_graphics_desc(31, false, cs_digest, cs_digest);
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
    assert_slot_counts(resolver.as_ref(), c1.handle, Some(4), Some(10));
    assert_eq!(resolver.compute_workgroup_size(c1.handle), Some([64, 1, 1]));

    let (mono_dev, _mono_counters) = MockDevice::with_features(
        GpuFeatureFlags::TIMELINE_SEMAPHORE | GpuFeatureFlags::DYNAMIC_RENDERING,
    );
    let mono_resolver = match factory.create_resolver(mono_dev, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("failed to create monolithic resolver: {err}"),
    };
    let m1 = match mono_resolver.resolve_graphics(&gfx_desc, &variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("monolithic resolve failed: {err}"),
    };
    assert_eq!(m1.tier, PipelineTier::Tier1Monolithic);
    assert_slot_counts(mono_resolver.as_ref(), m1.handle, Some(5), Some(13));
}

#[test]
fn pipeline_layout_desc_preserves_image_component_types_and_distinct_layout_keys() {
    let make_stage = |comp: ImageComponentType, view_kind: ImageViewKind| CompiledStageEntry {
        stage: CompiledShaderStage {
            stage: ShaderStage::Compute,
            spirv_words: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
        },
        bindings: vec![
            ResourceBinding::new(0, 0, ResourceKind::UniformBuffer, BindingCount::Fixed(1)),
            ResourceBinding::new(2, 0, ResourceKind::Sampler, BindingCount::Fixed(1)),
            ResourceBinding::new(3, 0, ResourceKind::StorageTexture, BindingCount::Fixed(1)),
            ResourceBinding::new(3, 1, ResourceKind::StorageTexture, BindingCount::Fixed(1)),
        ],
        root_push_constant_bytes: 0,
        image_component_types: BTreeMap::from([
            ((3, 0), ImageComponentType::Float),
            ((3, 1), comp),
        ]),
        image_view_kinds: BTreeMap::from([((3, 0), ImageViewKind::Dim2D), ((3, 1), view_kind)]),
        vertex_inputs: Vec::new(),
        vs_outputs: Vec::new(),
        ps_flat_inputs: Vec::new(),
        workgroup_size: [64, 1, 1],
        uses_heap_guest_address: false,
    };

    let atomic_entry = make_stage(ImageComponentType::Uint, ImageViewKind::Dim2D);
    let float_entry = make_stage(ImageComponentType::Float, ImageViewKind::Dim2D);
    let vol_entry = make_stage(ImageComponentType::Float, ImageViewKind::Dim3D);
    let caps = LayoutHeapCaps {
        mesh_shaders: false,
        task_shaders: false,
        max_resource_heap_descriptors: 0,
    };
    let Ok(atomic_layout) = build_pipeline_layout_desc(&[&atomic_entry], caps) else {
        panic!("expected valid atomic pipeline layout desc");
    };
    let Ok(float_layout) = build_pipeline_layout_desc(&[&float_entry], caps) else {
        panic!("expected valid float pipeline layout desc");
    };
    let Ok(vol_layout) = build_pipeline_layout_desc(&[&vol_entry], caps) else {
        panic!("expected valid 3d pipeline layout desc");
    };
    assert_eq!(atomic_layout.bindings[0].image_component_type, None);
    assert_eq!(atomic_layout.bindings[0].image_view_kind, None);
    assert_eq!(atomic_layout.bindings[1].image_component_type, None);
    assert_eq!(atomic_layout.bindings[1].image_view_kind, None);
    assert_eq!(
        atomic_layout.bindings[2].image_component_type,
        Some(ImageComponentType::Float)
    );
    assert_eq!(
        atomic_layout.bindings[2].image_view_kind,
        Some(ImageViewKind::Dim2D)
    );
    assert_eq!(
        atomic_layout.bindings[3].image_component_type,
        Some(ImageComponentType::Uint)
    );
    assert_eq!(
        float_layout.bindings[3].image_component_type,
        Some(ImageComponentType::Float)
    );
    assert_eq!(
        vol_layout.bindings[3].image_view_kind,
        Some(ImageViewKind::Dim3D)
    );
    assert_ne!(
        layout_cache_key(&atomic_layout),
        layout_cache_key(&float_layout)
    );
    assert_ne!(
        layout_cache_key(&float_layout),
        layout_cache_key(&vol_layout)
    );
}

#[test]
fn build_pipeline_layout_desc_rejects_conflicting_cross_stage_image_metadata() {
    let make_stage = |stage: ShaderStage,
                      component: Option<ImageComponentType>,
                      view_kind: Option<ImageViewKind>| CompiledStageEntry {
        stage: CompiledShaderStage {
            stage,
            spirv_words: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
        },
        bindings: vec![ResourceBinding::new(
            1,
            0,
            ResourceKind::SampledTexture,
            BindingCount::Fixed(1),
        )],
        root_push_constant_bytes: 0,
        image_component_types: component.into_iter().map(|c| ((1, 0), c)).collect(),
        image_view_kinds: view_kind.into_iter().map(|v| ((1, 0), v)).collect(),
        vertex_inputs: Vec::new(),
        vs_outputs: Vec::new(),
        ps_flat_inputs: Vec::new(),
        workgroup_size: [1, 1, 1],
        uses_heap_guest_address: false,
    };

    let vs_float = make_stage(
        ShaderStage::Vertex,
        Some(ImageComponentType::Float),
        Some(ImageViewKind::Dim2D),
    );
    let fs_uint = make_stage(
        ShaderStage::Fragment,
        Some(ImageComponentType::Uint),
        Some(ImageViewKind::Dim2D),
    );
    let caps = LayoutHeapCaps {
        mesh_shaders: false,
        task_shaders: false,
        max_resource_heap_descriptors: 0,
    };
    assert_eq!(
        build_pipeline_layout_desc(&[&vs_float, &fs_uint], caps),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::IncompatibleBindings { set: 1, binding: 0 },
        })
    );

    let fs_3d = make_stage(
        ShaderStage::Fragment,
        Some(ImageComponentType::Float),
        Some(ImageViewKind::Dim3D),
    );
    assert_eq!(
        build_pipeline_layout_desc(&[&vs_float, &fs_3d], caps),
        Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::IncompatibleBindings { set: 1, binding: 0 },
        })
    );

    let vs_uint = make_stage(
        ShaderStage::Vertex,
        Some(ImageComponentType::Uint),
        Some(ImageViewKind::Dim2D),
    );
    let Ok(matched) = build_pipeline_layout_desc(&[&vs_uint, &fs_uint], caps) else {
        panic!("matching cross-stage metadata must merge");
    };
    assert_eq!(
        matched.bindings[0].image_component_type,
        Some(ImageComponentType::Uint)
    );
    assert_eq!(
        matched.bindings[0].image_view_kind,
        Some(ImageViewKind::Dim2D)
    );
    assert_eq!(
        matched.bindings[0].stages,
        PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT
    );

    let vs_none = make_stage(ShaderStage::Vertex, None, None);
    let frag_signed = make_stage(
        ShaderStage::Fragment,
        Some(ImageComponentType::Sint),
        Some(ImageViewKind::Dim2DArray),
    );
    let Ok(filled) = build_pipeline_layout_desc(&[&vs_none, &frag_signed], caps) else {
        panic!("unspecified stage metadata must adopt sibling stage metadata");
    };
    assert_eq!(
        filled.bindings[0].image_component_type,
        Some(ImageComponentType::Sint)
    );
    assert_eq!(
        filled.bindings[0].image_view_kind,
        Some(ImageViewKind::Dim2DArray)
    );
}

#[test]
fn build_pipeline_layout_desc_merges_uniform_buffer_across_vs_and_ps() {
    let make_stage = |stage: ShaderStage| CompiledStageEntry {
        stage: CompiledShaderStage {
            stage,
            spirv_words: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
        },
        bindings: vec![ResourceBinding::new(
            0,
            0,
            ResourceKind::UniformBuffer,
            BindingCount::Fixed(1),
        )],
        root_push_constant_bytes: 0,
        image_component_types: BTreeMap::new(),
        image_view_kinds: BTreeMap::new(),
        vertex_inputs: Vec::new(),
        vs_outputs: Vec::new(),
        ps_flat_inputs: Vec::new(),
        workgroup_size: [1, 1, 1],
        uses_heap_guest_address: false,
    };
    let vs = make_stage(ShaderStage::Vertex);
    let ps = make_stage(ShaderStage::Fragment);
    let caps = LayoutHeapCaps {
        mesh_shaders: false,
        task_shaders: false,
        max_resource_heap_descriptors: 0,
    };
    let Ok(layout) = build_pipeline_layout_desc(&[&vs, &ps], caps) else {
        panic!("matching VS and PS uniform buffers must merge cleanly");
    };
    assert_eq!(layout.bindings.len(), 1);
    assert_eq!(layout.bindings[0].set, 0);
    assert_eq!(layout.bindings[0].binding, 0);
    assert_eq!(
        layout.bindings[0].kind,
        uvr_gfx_core::DescriptorBindingKind::UniformBuffer
    );
    assert_eq!(
        layout.bindings[0].stages,
        PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT
    );
}
