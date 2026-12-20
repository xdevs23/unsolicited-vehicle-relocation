// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DescriptorBindingKind, PipelineKind,
    PipelineResolverConfig, PipelineStageMask, RootArgumentKind, RootArgumentLayout,
    SAMPLER_HEAP_BINDING, SAMPLER_HEAP_DESCRIPTOR_SET, ShaderStage, StageBytecodeRef,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, ContainerDecoder, DecodedContainer, PipelineCompilerSlot, RegisterContract,
    ResourceBinding, ResourceKind, ShaderError, UserSgprLayout, WaveSize,
};

use crate::compile::{CompiledStageEntry, build_pipeline_layout_desc};
use crate::keys::{emitted_stage_cache_key, stage_cache_key};
use crate::register;
use crate::tests_fixtures::{build_tools, make_graphics_desc};
use crate::tests_mock::MockDevice;

struct SamplerHeapOnlyDecoder;

impl ContainerDecoder for SamplerHeapOnlyDecoder {
    fn format_name(&self) -> &'static str {
        "sampler_heap_only_test"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        Ok(DecodedContainer {
            stage: ShaderStage::Compute,
            hw_stage: ShaderStage::Compute,
            bytecode: raw.to_vec(),
            bindings: vec![
                ResourceBinding::new(1, 0, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
                ResourceBinding::new(
                    SAMPLER_HEAP_DESCRIPTOR_SET,
                    SAMPLER_HEAP_BINDING,
                    ResourceKind::SamplerHeap,
                    BindingCount::Unbounded,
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
            },
            user_sgpr_layout: UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

#[test]
fn sampler_heap_excluded_from_sampler_slot_count_and_root_push_constants_propagated() {
    let stage = CompiledStageEntry {
        stage: CompiledShaderStage {
            stage: ShaderStage::Fragment,
            spirv_words: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
        },
        bindings: vec![
            ResourceBinding::new(1, 0, ResourceKind::SampledTexture, BindingCount::Fixed(1)),
            ResourceBinding::new(
                SAMPLER_HEAP_DESCRIPTOR_SET,
                SAMPLER_HEAP_BINDING,
                ResourceKind::SamplerHeap,
                BindingCount::Unbounded,
            ),
        ],
        root_push_constant_bytes: 16,
        image_component_types: BTreeMap::new(),
        image_view_kinds: BTreeMap::new(),
        vertex_inputs: Vec::new(),
        workgroup_size: [1, 1, 1],
    };
    let Ok(layout_desc) = build_pipeline_layout_desc(&[&stage]) else {
        panic!("sampler heap layout desc must succeed");
    };
    assert_eq!(layout_desc.push_constant_bytes, 16);
    assert!(layout_desc.bindings.iter().any(|b| {
        b.set == SAMPLER_HEAP_DESCRIPTOR_SET
            && b.binding == SAMPLER_HEAP_BINDING
            && b.kind == DescriptorBindingKind::Sampler
            && b.count == 1
    }));

    let layout_a = RootArgumentLayout::new(vec![RootArgumentKind::RootConstants {
        num_32bit_values: 2,
    }]);
    let layout_b = RootArgumentLayout::new(vec![
        RootArgumentKind::DescriptorTable,
        RootArgumentKind::RootConstants {
            num_32bit_values: 2,
        },
    ]);
    let digest = ContentDigest::from_bytes([0x42; 32]);
    assert_ne!(
        stage_cache_key(ShaderStage::Fragment, digest, Some(&layout_a)),
        stage_cache_key(ShaderStage::Fragment, digest, Some(&layout_b))
    );
    assert_ne!(
        emitted_stage_cache_key(ShaderStage::Fragment, digest, Some(&layout_a), &[]),
        emitted_stage_cache_key(ShaderStage::Fragment, digest, None, &[])
    );

    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(compilers) = store.all::<PipelineCompilerSlot>() else {
        panic!("compiler must be registered");
    };
    let (mut tools, _) = build_tools();
    tools.decoders = vec![Box::new(SamplerHeapOnlyDecoder)];
    let factory = compilers[0].build_resolver_factory(tools);
    let (dev, _) = MockDevice::new(false);
    let Ok(resolver) = factory.create_resolver(
        dev,
        &PipelineResolverConfig {
            enable_tier2: false,
            cache_dir: None,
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
    desc.root_argument_layout = Some(layout_a);
    let Ok(pipeline) = resolver.resolve_compute(
        &desc,
        StageBytecodeRef {
            stage: ShaderStage::Compute,
            digest: cs_digest,
            bytes: &cs_bytes,
        },
    ) else {
        panic!("compute resolve with sampler heap must succeed");
    };
    assert_eq!(
        resolver.pipeline_sampler_slot_count(pipeline.handle),
        Some(0)
    );
    assert_eq!(
        resolver.pipeline_descriptor_slot_count(pipeline.handle),
        Some(1)
    );
}
