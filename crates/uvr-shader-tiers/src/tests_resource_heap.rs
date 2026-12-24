// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DescriptorBindingKind, DescriptorBindingShape,
    GLOBAL_VA_TABLE_DESCRIPTOR_SET, PipelineKind, PipelineResolver, PipelineResolverConfig,
    PipelineStageMask, PipelineTier, RESOURCE_HEAP_BINDING, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET,
    RESOURCE_HEAP_STRIDE_BINDING, ShaderStage, StageBytecodeRef, sampler_heap_stage_mask,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, ContainerDecoder, DecodedContainer, PipelineCompilerSlot, RegisterContract,
    ResourceBinding, ResourceKind, ShaderError, UserSgprLayout, WaveSize,
};

use crate::bin_io::{BinReader, BinWriter};
use crate::compile::{CompiledStageEntry, LayoutHeapCaps, build_pipeline_layout_desc};
use crate::register;
use crate::resolver::Tier1PipelineResolver;
use crate::stage_codec::{decode_compiled_stage, encode_compiled_stage};
use crate::stage_slots::{
    layout_uses_resource_heap, layout_uses_resource_heap_sampled_images,
    layout_uses_resource_heap_storage_images, layout_uses_resource_heap_stride_table,
    layout_uses_sampler_heap,
};
use crate::tests_fixtures::{
    SampleGraphicsInput, build_tools, make_graphics_desc, tier2_test_config,
};
use crate::tests_mock::MockDevice;

struct ResourceHeapComputeDecoder;

impl ContainerDecoder for ResourceHeapComputeDecoder {
    fn format_name(&self) -> &'static str {
        "resource_heap_compute_test"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        Ok(DecodedContainer {
            stage: ShaderStage::Compute,
            hw_stage: ShaderStage::Compute,
            bytecode: raw.to_vec(),
            bindings: vec![
                ResourceBinding::new(
                    RESOURCE_HEAP_STORAGE_BUFFER_SET,
                    RESOURCE_HEAP_BINDING,
                    ResourceKind::ResourceHeapBuffers,
                    BindingCount::Unbounded,
                ),
                ResourceBinding::new(
                    RESOURCE_HEAP_SAMPLED_IMAGE_SET,
                    RESOURCE_HEAP_BINDING,
                    ResourceKind::ResourceHeapSampledImages,
                    BindingCount::Unbounded,
                ),
                ResourceBinding::new(
                    RESOURCE_HEAP_STORAGE_IMAGE_SET,
                    RESOURCE_HEAP_BINDING,
                    ResourceKind::ResourceHeapStorageImages,
                    BindingCount::Unbounded,
                ),
                ResourceBinding::new(
                    GLOBAL_VA_TABLE_DESCRIPTOR_SET,
                    RESOURCE_HEAP_STRIDE_BINDING,
                    ResourceKind::ResourceHeapStrideTable,
                    BindingCount::Fixed(1),
                ),
            ],
            register_contract: RegisterContract {
                user_sgpr_count: 4,
                input_vgpr_count: 1,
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
            user_sgpr_layout: UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

struct ResourceHeapGraphicsDecoder;

impl ContainerDecoder for ResourceHeapGraphicsDecoder {
    fn format_name(&self) -> &'static str {
        "resource_heap_graphics_test"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let stage = match raw.first().copied() {
            Some(1) => ShaderStage::Vertex,
            _ => ShaderStage::Fragment,
        };
        let bindings = if stage == ShaderStage::Fragment {
            vec![
                ResourceBinding::new(
                    RESOURCE_HEAP_STORAGE_BUFFER_SET,
                    RESOURCE_HEAP_BINDING,
                    ResourceKind::ResourceHeapBuffers,
                    BindingCount::Unbounded,
                ),
                ResourceBinding::new(
                    GLOBAL_VA_TABLE_DESCRIPTOR_SET,
                    RESOURCE_HEAP_STRIDE_BINDING,
                    ResourceKind::ResourceHeapStrideTable,
                    BindingCount::Fixed(1),
                ),
            ]
        } else {
            Vec::new()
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
                workgroup_size: [1, 1, 1],
                workgroup_id_enables: [false; 3],
                interpolants: Vec::new(),
                vertex_inputs: Vec::new(),
                fragment_attr_locations: Vec::new(),
                mesh: None,
                ps_stage: None,
                vs_stage: None,
            },
            user_sgpr_layout: UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

fn sample_resource_heap_stage() -> CompiledStageEntry {
    CompiledStageEntry {
        stage: CompiledShaderStage {
            stage: ShaderStage::Compute,
            spirv_words: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
        },
        bindings: vec![
            ResourceBinding::new(
                RESOURCE_HEAP_STORAGE_BUFFER_SET,
                RESOURCE_HEAP_BINDING,
                ResourceKind::ResourceHeapBuffers,
                BindingCount::Unbounded,
            ),
            ResourceBinding::new(
                RESOURCE_HEAP_SAMPLED_IMAGE_SET,
                RESOURCE_HEAP_BINDING,
                ResourceKind::ResourceHeapSampledImages,
                BindingCount::Unbounded,
            ),
            ResourceBinding::new(
                RESOURCE_HEAP_STORAGE_IMAGE_SET,
                RESOURCE_HEAP_BINDING,
                ResourceKind::ResourceHeapStorageImages,
                BindingCount::Unbounded,
            ),
            ResourceBinding::new(
                GLOBAL_VA_TABLE_DESCRIPTOR_SET,
                RESOURCE_HEAP_STRIDE_BINDING,
                ResourceKind::ResourceHeapStrideTable,
                BindingCount::Fixed(1),
            ),
        ],
        root_push_constant_bytes: 0,
        image_component_types: BTreeMap::new(),
        image_view_kinds: BTreeMap::new(),
        vertex_inputs: Vec::new(),
        vs_outputs: Vec::new(),
        ps_flat_inputs: Vec::new(),
        workgroup_size: [64, 1, 1],
        uses_heap_guest_address: false,
    }
}

#[test]
fn stage_codec_roundtrips_all_resource_heap_binding_kinds() {
    let stage = sample_resource_heap_stage();
    let mut writer = BinWriter::new();
    let Ok(()) = encode_compiled_stage(&mut writer, &stage) else {
        panic!("resource heap stage must encode");
    };
    let bytes = writer.into_vec();
    let mut reader = BinReader::new(&bytes);
    let Ok(decoded) = decode_compiled_stage(&mut reader) else {
        panic!("resource heap stage must decode");
    };
    assert!(reader.is_empty());
    assert_eq!(decoded, stage);
}

#[test]
fn resource_heap_layout_desc_matches_vulkan_sets_counts_and_stage_masks() {
    let stage = sample_resource_heap_stage();
    let caps = LayoutHeapCaps {
        mesh_shaders: true,
        task_shaders: false,
        max_resource_heap_descriptors: 500_000,
    };
    let Ok(layout_desc) = build_pipeline_layout_desc(&[&stage], caps) else {
        panic!("resource heap layout desc must build");
    };
    let mut expected_stages = sampler_heap_stage_mask(true);
    expected_stages.remove(PipelineStageMask::TASK);
    assert!(layout_desc.bindings.iter().any(|b| {
        b.set == RESOURCE_HEAP_STORAGE_BUFFER_SET
            && b.binding == RESOURCE_HEAP_BINDING
            && b.kind == DescriptorBindingKind::StorageBuffer
            && b.count == 500_000
            && b.stages == expected_stages
            && b.shape == DescriptorBindingShape::VariableUpdateAfterBind { max_count: 500_000 }
    }));
    assert!(layout_desc.bindings.iter().any(|b| {
        b.set == RESOURCE_HEAP_SAMPLED_IMAGE_SET
            && b.binding == RESOURCE_HEAP_BINDING
            && b.kind == DescriptorBindingKind::SampledTexture
            && b.count == 500_000
            && b.stages == expected_stages
            && b.image_component_type.is_none()
            && b.image_view_kind.is_none()
    }));
    assert!(layout_desc.bindings.iter().any(|b| {
        b.set == RESOURCE_HEAP_STORAGE_IMAGE_SET
            && b.binding == RESOURCE_HEAP_BINDING
            && b.kind == DescriptorBindingKind::StorageTexture
            && b.count == 500_000
            && b.stages == expected_stages
            && b.image_component_type.is_none()
            && b.image_view_kind.is_none()
    }));
    assert!(layout_desc.bindings.iter().any(|b| {
        b.set == GLOBAL_VA_TABLE_DESCRIPTOR_SET
            && b.binding == RESOURCE_HEAP_STRIDE_BINDING
            && b.kind == DescriptorBindingKind::StorageBuffer
            && b.count == 1
            && b.stages == PipelineStageMask::COMPUTE
            && b.shape == DescriptorBindingShape::Fixed
    }));
    assert!(!layout_uses_sampler_heap(&layout_desc));
    assert!(layout_uses_resource_heap(&layout_desc));
    assert!(layout_uses_resource_heap_sampled_images(&layout_desc));
    assert!(layout_uses_resource_heap_storage_images(&layout_desc));
    assert!(layout_uses_resource_heap_stride_table(&layout_desc));
}

#[test]
fn pipeline_resolver_reports_resource_heap_flags_without_false_sampler_heap_flag() {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(compilers) = store.all::<PipelineCompilerSlot>() else {
        panic!("compiler must be registered");
    };
    let (mut tools, _) = build_tools();
    tools.decoders = vec![Box::new(ResourceHeapComputeDecoder)];
    let factory = compilers[0].build_resolver_factory(tools);
    let (dev, _) = MockDevice::new(false);
    let Ok(resolver) = factory.create_resolver(
        dev,
        &PipelineResolverConfig {
            enable_tier2: false,
            cache_dir: None,
            async_graphics_compile: false,
        },
    ) else {
        panic!("resolver must build");
    };
    let cs_bytes = [3u8, 0];
    let cs_digest = ContentDigest::from_bytes(*blake3::hash(&cs_bytes).as_bytes());
    let mut desc = make_graphics_desc(1, false, cs_digest, cs_digest);
    desc.kind = PipelineKind::Compute;
    desc.stages = PipelineStageMask::COMPUTE;
    desc.stage_digests = vec![(ShaderStage::Compute, cs_digest)];
    let Ok(pipeline) = resolver.resolve_compute(
        &desc,
        StageBytecodeRef {
            stage: ShaderStage::Compute,
            digest: cs_digest,
            bytes: &cs_bytes,
        },
    ) else {
        panic!("compute resolve with resource heap must succeed");
    };
    assert_eq!(
        resolver.pipeline_descriptor_slot_count(pipeline.handle),
        Some(0)
    );
    assert_eq!(
        resolver.pipeline_sampler_slot_count(pipeline.handle),
        Some(0)
    );
    assert!(!resolver.pipeline_uses_sampler_heap(pipeline.handle));
    assert!(resolver.pipeline_uses_resource_heap(pipeline.handle));
    assert!(resolver.pipeline_uses_resource_heap_sampled_images(pipeline.handle));
    assert!(resolver.pipeline_uses_resource_heap_storage_images(pipeline.handle));
    assert!(resolver.pipeline_uses_resource_heap_stride_table(pipeline.handle));
}

#[test]
fn pipeline_uses_resource_heap_persists_across_tier2_swap() {
    let (mut tools, _) = build_tools();
    tools.decoders = vec![Box::new(ResourceHeapGraphicsDecoder)];
    let (dev, _) = MockDevice::new(true);
    let Ok(resolver) =
        Tier1PipelineResolver::new(dev, std::sync::Arc::new(tools), &tier2_test_config())
    else {
        panic!("resolver must build");
    };
    let input = SampleGraphicsInput::new(41);
    let stages = input.stages();
    let Ok(first) = resolver.resolve_graphics(&input.desc, &input.variant, &stages) else {
        panic!("initial graphics resolve must succeed");
    };
    assert_eq!(first.tier, PipelineTier::Tier1FastLinked);
    assert!(resolver.pipeline_uses_resource_heap(first.handle));
    assert!(!resolver.pipeline_uses_resource_heap_sampled_images(first.handle));
    assert!(!resolver.pipeline_uses_resource_heap_storage_images(first.handle));
    assert!(resolver.pipeline_uses_resource_heap_stride_table(first.handle));
    assert!(!resolver.pipeline_uses_sampler_heap(first.handle));

    let Ok(second) = resolver.resolve_graphics(&input.desc, &input.variant, &stages) else {
        panic!("second graphics resolve must succeed");
    };
    assert_eq!(second.handle, first.handle);

    assert_eq!(resolver.flush_and_persist_cache(), Ok(0));
    let Ok(promoted) = resolver.resolve_graphics(&input.desc, &input.variant, &stages) else {
        panic!("promoted graphics resolve must succeed");
    };
    assert_eq!(promoted.tier, PipelineTier::Tier2Optimized);
    assert!(resolver.pipeline_uses_resource_heap(promoted.handle));
    assert!(!resolver.pipeline_uses_resource_heap_sampled_images(promoted.handle));
    assert!(!resolver.pipeline_uses_resource_heap_storage_images(promoted.handle));
    assert!(resolver.pipeline_uses_resource_heap_stride_table(promoted.handle));
    assert!(!resolver.pipeline_uses_sampler_heap(promoted.handle));
}
