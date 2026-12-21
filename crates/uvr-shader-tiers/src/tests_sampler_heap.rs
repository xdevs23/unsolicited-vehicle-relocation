// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, D3D12_MAX_ROOT_COST,
    D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE, DESCRIPTOR_BINDING_PARAM_STRIDE,
    DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec, PipelineKind,
    PipelineLayoutDesc, PipelineResolver, PipelineResolverConfig, PipelineStageMask, PipelineTier,
    RootArgumentKind, RootArgumentLayout, SAMPLER_HEAP_BINDING, SAMPLER_HEAP_DESCRIPTOR_SET,
    ShaderStage, StageBytecodeRef, sampler_heap_stage_mask,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, ContainerDecoder, DecodedContainer, PipelineCompilerSlot, RegisterContract,
    ResourceBinding, ResourceKind, ShaderError, UserSgprLayout, WaveSize,
};

use crate::compile::{CompiledStageEntry, build_pipeline_layout_desc};
use crate::keys::{emitted_stage_cache_key, layout_cache_key, stage_cache_key};
use crate::register;
use crate::resolver::Tier1PipelineResolver;
use crate::tests_fixtures::{
    SampleGraphicsInput, build_tools, make_graphics_desc, tier2_test_config, wait_for_lto_count,
};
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
                mesh: None,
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
    let Ok(layout_desc) = build_pipeline_layout_desc(&[&stage], false) else {
        panic!("sampler heap layout desc must succeed");
    };
    assert_eq!(layout_desc.push_constant_bytes, 16);
    assert!(layout_desc.bindings.iter().any(|b| {
        b.set == SAMPLER_HEAP_DESCRIPTOR_SET
            && b.binding == SAMPLER_HEAP_BINDING
            && b.kind == DescriptorBindingKind::Sampler
            && b.count == D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE
            && b.stages == sampler_heap_stage_mask(false)
            && b.shape
                == DescriptorBindingShape::VariableUpdateAfterBind {
                    max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
                }
    }));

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
    desc.root_argument_layout = Some(RootArgumentLayout::new(vec![
        RootArgumentKind::RootConstants {
            num_32bit_values: 2,
        },
    ]));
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
    assert!(resolver.pipeline_uses_sampler_heap(pipeline.handle));
}

#[test]
fn sampler_heap_layout_desc_adds_task_and_mesh_stages_when_enabled() {
    let stage = CompiledStageEntry {
        stage: CompiledShaderStage {
            stage: ShaderStage::Fragment,
            spirv_words: vec![0x0723_0203, 0x0001_0500, 0, 1, 0],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
        },
        bindings: vec![ResourceBinding::new(
            SAMPLER_HEAP_DESCRIPTOR_SET,
            SAMPLER_HEAP_BINDING,
            ResourceKind::SamplerHeap,
            BindingCount::Unbounded,
        )],
        root_push_constant_bytes: 0,
        image_component_types: BTreeMap::new(),
        image_view_kinds: BTreeMap::new(),
        vertex_inputs: Vec::new(),
        workgroup_size: [1, 1, 1],
    };
    let Ok(mesh_layout_desc) = build_pipeline_layout_desc(&[&stage], true) else {
        panic!("sampler heap mesh layout desc must succeed");
    };
    assert!(mesh_layout_desc.bindings.iter().any(|b| {
        b.set == SAMPLER_HEAP_DESCRIPTOR_SET && b.stages == sampler_heap_stage_mask(true)
    }));
}

#[test]
fn layout_cache_key_distinguishes_fixed_and_variable_update_after_bind_shapes() {
    let fixed_layout = PipelineLayoutDesc {
        bindings: vec![DescriptorBindingSpec {
            set: SAMPLER_HEAP_DESCRIPTOR_SET,
            binding: SAMPLER_HEAP_BINDING,
            kind: DescriptorBindingKind::Sampler,
            count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
            stages: PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE,
            shape: DescriptorBindingShape::Fixed,
            image_component_type: None,
            image_view_kind: None,
        }],
        push_constant_bytes: 0,
    };
    let variable_layout = PipelineLayoutDesc {
        bindings: vec![DescriptorBindingSpec {
            shape: DescriptorBindingShape::VariableUpdateAfterBind {
                max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
            },
            ..fixed_layout.bindings[0]
        }],
        push_constant_bytes: 0,
    };
    assert_ne!(
        layout_cache_key(&fixed_layout),
        layout_cache_key(&variable_layout)
    );
}

struct SamplerHeapGraphicsDecoder;

impl ContainerDecoder for SamplerHeapGraphicsDecoder {
    fn format_name(&self) -> &'static str {
        "sampler_heap_graphics_test"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let stage = match raw.first().copied() {
            Some(1) => ShaderStage::Vertex,
            Some(2) => ShaderStage::Fragment,
            _ => ShaderStage::Compute,
        };
        let bindings = if stage == ShaderStage::Fragment {
            vec![ResourceBinding::new(
                SAMPLER_HEAP_DESCRIPTOR_SET,
                SAMPLER_HEAP_BINDING,
                ResourceKind::SamplerHeap,
                BindingCount::Unbounded,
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
            },
            user_sgpr_layout: UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

#[test]
fn pipeline_uses_sampler_heap_persists_across_tier2_swap() {
    let (mut tools, _) = build_tools();
    tools.decoders = vec![Box::new(SamplerHeapGraphicsDecoder)];
    let (device, counters) = MockDevice::new(true);
    let Ok(resolver) =
        Tier1PipelineResolver::new(device, std::sync::Arc::new(tools), &tier2_test_config())
    else {
        panic!("tier2 resolver must build");
    };
    let input = SampleGraphicsInput::new(7);
    let stages = input.stages();

    let first = match resolver.resolve_graphics(&input.desc, &input.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("first graphics resolve failed: {err}"),
    };
    assert_eq!(first.tier, PipelineTier::Tier1FastLinked);
    assert!(resolver.pipeline_uses_sampler_heap(first.handle));

    let second = match resolver.resolve_graphics(&input.desc, &input.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("second graphics resolve failed: {err}"),
    };
    assert_eq!(second.handle, first.handle);

    let report = match resolver.apply_frame_boundary(None, true) {
        Ok(r) => r,
        Err(err) => panic!("apply_frame_boundary(headroom=true) failed: {err}"),
    };
    assert!(report.headroom_available);
    wait_for_lto_count(&counters, 1);

    let swap_report = match resolver.apply_frame_boundary(None, true) {
        Ok(r) => r,
        Err(err) => panic!("apply_frame_boundary swap failed: {err}"),
    };
    assert_eq!(swap_report.completed_swaps, 1);

    let promoted = match resolver.resolve_graphics(&input.desc, &input.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("promoted graphics resolve failed: {err}"),
    };
    assert_eq!(promoted.tier, PipelineTier::Tier2Optimized);
    assert_ne!(promoted.handle, first.handle);
    assert!(resolver.pipeline_uses_sampler_heap(promoted.handle));
}

#[test]
fn stage_cache_key_distinguishes_descriptor_table_size_and_heap_class() {
    let digest = ContentDigest::from_bytes([0x42; 32]);
    let constants_only = RootArgumentLayout::new(vec![RootArgumentKind::RootConstants {
        num_32bit_values: 2,
    }]);
    let res4 = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
        num_descriptors: Some(4),
        is_sampler: false,
    }]);
    let res8 = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
        num_descriptors: Some(8),
        is_sampler: false,
    }]);
    let res_unbounded = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
        num_descriptors: None,
        is_sampler: false,
    }]);
    let samp4 = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
        num_descriptors: Some(4),
        is_sampler: true,
    }]);
    let k_rc = stage_cache_key(ShaderStage::Fragment, digest, Some(&constants_only));
    let k_res4 = stage_cache_key(ShaderStage::Fragment, digest, Some(&res4));
    let k_res8 = stage_cache_key(ShaderStage::Fragment, digest, Some(&res8));
    let k_unb = stage_cache_key(ShaderStage::Fragment, digest, Some(&res_unbounded));
    let k_samp4 = stage_cache_key(ShaderStage::Fragment, digest, Some(&samp4));
    assert_ne!(k_rc, k_res4);
    assert_ne!(k_res4, k_res8);
    assert_ne!(k_res4, k_unb);
    assert_ne!(k_res4, k_samp4);
    assert_ne!(
        emitted_stage_cache_key(
            ShaderStage::Fragment,
            digest,
            Some(&constants_only),
            &[],
            false
        ),
        emitted_stage_cache_key(ShaderStage::Fragment, digest, None, &[], false)
    );
}

struct InterleavedBindingDecoder;

impl ContainerDecoder for InterleavedBindingDecoder {
    fn format_name(&self) -> &'static str {
        "interleaved_binding"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let inline_desc = uvr_shader_core::SamplerDesc {
            mag_filter: uvr_shader_core::SamplerFilter::Linear,
            min_filter: uvr_shader_core::SamplerFilter::Linear,
            mipmap_mode: uvr_shader_core::SamplerFilter::Nearest,
            address_u: uvr_shader_core::SamplerAddressMode::ClampToEdge,
            address_v: uvr_shader_core::SamplerAddressMode::ClampToEdge,
            address_w: uvr_shader_core::SamplerAddressMode::ClampToEdge,
            mip_lod_bias_bits: 0,
            anisotropy_enable: false,
            max_anisotropy: 1,
            compare_op: None,
            min_lod_bits: 0,
            max_lod_bits: 0,
            border_color: uvr_shader_core::SamplerBorderColor::TransparentBlack,
        };
        let bindings = vec![
            ResourceBinding::new(
                0,
                2 * DESCRIPTOR_BINDING_PARAM_STRIDE,
                ResourceKind::UniformBuffer,
                BindingCount::Fixed(1),
            ),
            ResourceBinding::new(
                0,
                D3D12_MAX_ROOT_COST + 6,
                ResourceKind::StorageBuffer,
                BindingCount::Fixed(1),
            ),
            ResourceBinding::new(
                1,
                5 * DESCRIPTOR_BINDING_PARAM_STRIDE + 1,
                ResourceKind::SampledTexture,
                BindingCount::Fixed(1),
            ),
            ResourceBinding::new(2, 2, ResourceKind::Sampler, BindingCount::Fixed(1)),
            ResourceBinding::new(
                2,
                6 + 3 * DESCRIPTOR_BINDING_PARAM_STRIDE + 4,
                ResourceKind::Sampler,
                BindingCount::Fixed(1),
            ),
            ResourceBinding::new(
                2,
                99,
                ResourceKind::InlineSampler(inline_desc),
                BindingCount::Fixed(1),
            ),
        ];
        Ok(DecodedContainer {
            stage: ShaderStage::Compute,
            hw_stage: ShaderStage::Compute,
            bytecode: raw.to_vec(),
            bindings,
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
            },
            user_sgpr_layout: UserSgprLayout::default(),
            content_digest: *blake3::hash(raw).as_bytes(),
        })
    }
}

#[test]
fn pipeline_table_slot_limits_decode_interleaved_bindings_and_skip_static_and_inline_samplers() {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(compiler) = store.one::<PipelineCompilerSlot>() else {
        panic!("expected compiler");
    };
    let (mut tools, _) = build_tools();
    tools.decoders = vec![Box::new(InterleavedBindingDecoder)];
    let factory = compiler.build_resolver_factory(tools);
    let (device, _) = MockDevice::new(false);
    let Ok(resolver) = factory.create_resolver(device, &tier2_test_config()) else {
        panic!("resolver must build");
    };

    let cs_bytes = [7u8, 0x07];
    let cs_digest = ContentDigest::from_bytes(*blake3::hash(&cs_bytes).as_bytes());
    let mut cs_desc = make_graphics_desc(40, false, cs_digest, cs_digest);
    cs_desc.kind = PipelineKind::Compute;
    cs_desc.stages = PipelineStageMask::COMPUTE;
    cs_desc.stage_digests = vec![(ShaderStage::Compute, cs_digest)];
    cs_desc.root_argument_layout = Some(
        RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(1),
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(1),
                is_sampler: false,
            },
            RootArgumentKind::RootCbv,
            RootArgumentKind::RootSrv,
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(1),
                is_sampler: true,
            },
        ])
        .with_static_sampler_slot_end(6),
    );
    let Ok(pipeline) = resolver.resolve_compute(
        &cs_desc,
        StageBytecodeRef {
            stage: ShaderStage::Compute,
            digest: cs_digest,
            bytes: &cs_bytes,
        },
    ) else {
        panic!("compute resolve failed");
    };
    assert_eq!(
        resolver.pipeline_table_slot_limits(pipeline.handle),
        Some(vec![(0, 3), (1, 6)])
    );
    assert_eq!(
        resolver.pipeline_sampler_table_slot_limits(pipeline.handle),
        Some(vec![(4, 4)])
    );
    assert_eq!(
        resolver.pipeline_sampler_slot_count(pipeline.handle),
        Some(3)
    );
}
