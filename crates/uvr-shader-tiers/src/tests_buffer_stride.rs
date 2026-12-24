// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, CompiledShaderStage,
    ContentDigest, DescriptorBindingKind, DescriptorBindingShape, PipelineKind, PipelineResolver,
    PipelineResolverConfig, PipelineStageMask, PipelineTier, ShaderStage, StageBytecodeRef,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, ContainerDecoder, DecodedContainer, PipelineCompilerSlot, RegisterContract,
    ResourceBinding, ResourceKind, ShaderError, UserSgprLayout, WaveSize,
};

use crate::compile::{CompiledStageEntry, LayoutHeapCaps, build_pipeline_layout_desc};
use crate::register;
use crate::resolver::Tier1PipelineResolver;
use crate::tests_fixtures::{
    SampleGraphicsInput, build_tools, make_graphics_desc, tier2_test_config,
};
use crate::tests_mock::MockDevice;

struct BufferStrideComputeDecoder;

impl ContainerDecoder for BufferStrideComputeDecoder {
    fn format_name(&self) -> &'static str {
        "buffer_stride_compute_test"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        Ok(DecodedContainer {
            stage: ShaderStage::Compute,
            hw_stage: ShaderStage::Compute,
            bytecode: raw.to_vec(),
            bindings: vec![
                ResourceBinding::new(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
                ResourceBinding::new(
                    BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
                    BUFFER_STRIDE_TABLE_BINDING,
                    ResourceKind::BufferStrideTable,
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

struct BufferStrideGraphicsDecoder;

impl ContainerDecoder for BufferStrideGraphicsDecoder {
    fn format_name(&self) -> &'static str {
        "buffer_stride_graphics_test"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let stage = match raw.first().copied() {
            Some(1) => ShaderStage::Vertex,
            _ => ShaderStage::Fragment,
        };
        let bindings = if stage == ShaderStage::Vertex {
            vec![ResourceBinding::new(
                BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
                BUFFER_STRIDE_TABLE_BINDING,
                ResourceKind::BufferStrideTable,
                BindingCount::Fixed(1),
            )]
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
                input_vgpr_count: 1,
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

#[test]
fn buffer_stride_table_maps_to_set5_binding1_and_sets_pipeline_flag() {
    let stage = CompiledStageEntry {
        stage: CompiledShaderStage {
            stage: ShaderStage::Compute,
            spirv_words: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
        },
        bindings: vec![
            ResourceBinding::new(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
            ResourceBinding::new(
                BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
                BUFFER_STRIDE_TABLE_BINDING,
                ResourceKind::BufferStrideTable,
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
    };
    let Ok(layout_desc) = build_pipeline_layout_desc(
        &[&stage],
        LayoutHeapCaps {
            mesh_shaders: false,
            task_shaders: false,
            max_resource_heap_descriptors: 0,
        },
    ) else {
        panic!("buffer stride table layout desc must succeed");
    };
    assert!(layout_desc.bindings.iter().any(|b| {
        b.set == BUFFER_STRIDE_TABLE_DESCRIPTOR_SET
            && b.binding == BUFFER_STRIDE_TABLE_BINDING
            && b.kind == DescriptorBindingKind::StorageBuffer
            && b.count == 1
            && b.stages == PipelineStageMask::COMPUTE
            && b.shape == DescriptorBindingShape::Fixed
    }));

    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(compilers) = store.all::<PipelineCompilerSlot>() else {
        panic!("compiler must be registered");
    };
    let (mut tools, _) = build_tools();
    tools.decoders = vec![Box::new(BufferStrideComputeDecoder)];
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
        panic!("compute resolve with buffer stride table must succeed");
    };
    assert_eq!(
        resolver.pipeline_descriptor_slot_count(pipeline.handle),
        Some(1)
    );
    assert!(resolver.pipeline_uses_buffer_stride_table(pipeline.handle));
    assert!(!resolver.pipeline_uses_global_va_table(pipeline.handle));
    assert!(!resolver.pipeline_uses_sampler_heap(pipeline.handle));
}

#[test]
fn pipeline_uses_buffer_stride_table_persists_across_tier2_swap() {
    let (mut tools, _) = build_tools();
    tools.decoders = vec![Box::new(BufferStrideGraphicsDecoder)];
    let (dev, _) = MockDevice::new(true);
    let Ok(resolver) =
        Tier1PipelineResolver::new(dev, std::sync::Arc::new(tools), &tier2_test_config())
    else {
        panic!("tier2 resolver must build");
    };
    let sample = SampleGraphicsInput::new(17);
    let stages = sample.stages();
    let Ok(first) = resolver.resolve_graphics(&sample.desc, &sample.variant, &stages) else {
        panic!("initial graphics resolve must succeed");
    };
    assert_eq!(first.tier, PipelineTier::Tier1FastLinked);
    assert!(resolver.pipeline_uses_buffer_stride_table(first.handle));

    let Ok(second) = resolver.resolve_graphics(&sample.desc, &sample.variant, &stages) else {
        panic!("second graphics resolve must succeed");
    };
    assert_eq!(second.handle, first.handle);

    assert_eq!(resolver.flush_and_persist_cache(), Ok(0));

    let Ok(promoted) = resolver.resolve_graphics(&sample.desc, &sample.variant, &stages) else {
        panic!("promoted graphics resolve must succeed");
    };
    assert_eq!(promoted.tier, PipelineTier::Tier2Optimized);
    assert!(resolver.pipeline_uses_buffer_stride_table(promoted.handle));
}
