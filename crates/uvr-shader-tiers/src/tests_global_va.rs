// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DescriptorBindingKind, DescriptorBindingShape,
    GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GraphicsDevice, PipelineKind,
    PipelineResolver, PipelineResolverConfig, PipelineStageMask, PipelineTier, ShaderStage,
    StageBytecodeRef,
};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    BindingCount, BlockId, ContainerDecoder, DecodedContainer, FragmentExecutionControl,
    IndexUniformity, IrBlock, IrInst, IrModule, IrOp, IrType, IsaLifter, LoweringProfile,
    PipelineCompilerSlot, RegisterContract, ResourceBinding, ResourceKind, ResourceRef,
    RootArgumentLayout, ScalarType, ShaderError, UserSgprLayout, ValueId, WaveSize,
};

use crate::bin_io::{BinReader, BinWriter};
use crate::cache_types::PipelineLayoutFlags;
use crate::compile::{
    CompiledStageEntry, LayoutHeapCaps, build_pipeline_layout_desc, emit_stage_with_profile,
    lift_stage,
};
use crate::register;
use crate::resolver::Tier1PipelineResolver;
use crate::stage_codec::{decode_compiled_stage, encode_compiled_stage};
use crate::stage_slots::build_pipeline_metadata;
use crate::tests_fixtures::{
    SampleGraphicsInput, TempCacheDir, build_tools, make_graphics_desc, tier2_test_config,
};
use crate::tests_mock::MockDevice;

struct GlobalVaComputeDecoder;

impl ContainerDecoder for GlobalVaComputeDecoder {
    fn format_name(&self) -> &'static str {
        "global_va_compute_test"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        Ok(DecodedContainer {
            stage: ShaderStage::Compute,
            hw_stage: ShaderStage::Compute,
            bytecode: raw.to_vec(),
            bindings: vec![
                ResourceBinding::new(0, 0, ResourceKind::StorageBuffer, BindingCount::Fixed(1)),
                ResourceBinding::new(
                    GLOBAL_VA_TABLE_DESCRIPTOR_SET,
                    GLOBAL_VA_TABLE_BINDING,
                    ResourceKind::GlobalVaTable,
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

struct GlobalVaGraphicsDecoder;

impl ContainerDecoder for GlobalVaGraphicsDecoder {
    fn format_name(&self) -> &'static str {
        "global_va_graphics_test"
    }

    fn decode(&self, raw: &[u8]) -> Result<DecodedContainer, ShaderError> {
        let stage = match raw.first().copied() {
            Some(1) => ShaderStage::Vertex,
            _ => ShaderStage::Fragment,
        };
        let bindings = if stage == ShaderStage::Fragment {
            vec![ResourceBinding::new(
                GLOBAL_VA_TABLE_DESCRIPTOR_SET,
                GLOBAL_VA_TABLE_BINDING,
                ResourceKind::GlobalVaTable,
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
fn global_va_table_maps_to_set5_storage_buffer_and_sets_pipeline_flag() {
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
                GLOBAL_VA_TABLE_DESCRIPTOR_SET,
                GLOBAL_VA_TABLE_BINDING,
                ResourceKind::GlobalVaTable,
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
        panic!("global VA table layout desc must succeed");
    };
    assert!(layout_desc.bindings.iter().any(|b| {
        b.set == GLOBAL_VA_TABLE_DESCRIPTOR_SET
            && b.binding == GLOBAL_VA_TABLE_BINDING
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
    tools.decoders = vec![Box::new(GlobalVaComputeDecoder)];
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
        panic!("compute resolve with global VA table must succeed");
    };
    assert_eq!(
        resolver.pipeline_descriptor_slot_count(pipeline.handle),
        Some(1)
    );
    assert!(resolver.pipeline_uses_global_va_table(pipeline.handle));
    assert!(!resolver.pipeline_uses_sampler_heap(pipeline.handle));
}

#[test]
fn pipeline_uses_global_va_table_persists_across_tier2_swap() {
    let (mut tools, _) = build_tools();
    tools.decoders = vec![Box::new(GlobalVaGraphicsDecoder)];
    let (dev, _) = MockDevice::new(true);
    let Ok(resolver) =
        Tier1PipelineResolver::new(dev, std::sync::Arc::new(tools), &tier2_test_config())
    else {
        panic!("tier2 resolver must build");
    };
    let sample = SampleGraphicsInput::new(11);
    let stages = sample.stages();
    let Ok(first) = resolver.resolve_graphics(&sample.desc, &sample.variant, &stages) else {
        panic!("initial graphics resolve must succeed");
    };
    assert_eq!(first.tier, PipelineTier::Tier1FastLinked);
    assert!(resolver.pipeline_uses_global_va_table(first.handle));

    let Ok(second) = resolver.resolve_graphics(&sample.desc, &sample.variant, &stages) else {
        panic!("second graphics resolve must succeed");
    };
    assert_eq!(second.handle, first.handle);

    assert_eq!(resolver.flush_and_persist_cache(), Ok(0));

    let Ok(promoted) = resolver.resolve_graphics(&sample.desc, &sample.variant, &stages) else {
        panic!("promoted graphics resolve must succeed");
    };
    assert_eq!(promoted.tier, PipelineTier::Tier2Optimized);
    assert!(resolver.pipeline_uses_global_va_table(promoted.handle));
}

struct HeapGuestAddressLifter;

impl IsaLifter for HeapGuestAddressLifter {
    fn lift(
        &self,
        container: &DecodedContainer,
        root_layout: Option<&RootArgumentLayout>,
    ) -> Result<IrModule, ShaderError> {
        let buffer = if container.bytecode.first() == Some(&1) {
            ResourceRef::Heap {
                index: ValueId(0),
                uniformity: IndexUniformity::DrawUniform,
            }
        } else {
            ResourceRef::Binding(0)
        };
        Ok(IrModule {
            stage: container.stage,
            hw_stage: container.hw_stage,
            wave_size: WaveSize::Wave32,
            workgroup_size: [64, 1, 1],
            entry_block: BlockId(0),
            bindings: container.bindings.clone(),
            root_argument_layout: root_layout.cloned().unwrap_or_default(),
            mesh: None,
            fragment_control: FragmentExecutionControl::default(),
            code_data: None,
            blocks: vec![IrBlock {
                id: BlockId(0),
                instructions: vec![
                    IrInst {
                        result: Some(ValueId(0)),
                        result_type: IrType::Scalar(ScalarType::U32),
                        op: IrOp::Const { bits: 0 },
                    },
                    IrInst {
                        result: Some(ValueId(1)),
                        result_type: IrType::Scalar(ScalarType::U64),
                        op: IrOp::BufferGuestAddress { buffer },
                    },
                    IrInst {
                        result: None,
                        result_type: IrType::Void,
                        op: IrOp::Return,
                    },
                ],
            }],
        })
    }
}

fn make_compute_desc(digest: ContentDigest) -> uvr_gfx_core::PipelineStateDescriptor {
    let mut desc = make_graphics_desc(2, false, digest, digest);
    desc.kind = PipelineKind::Compute;
    desc.stages = PipelineStageMask::COMPUTE;
    desc.stage_digests = vec![(ShaderStage::Compute, digest)];
    desc
}

fn check_resolver_heap_guest_address(
    tools: &std::sync::Arc<uvr_shader_core::ShaderStageTools>,
    cache_dir: &std::path::Path,
    heap_ref: StageBytecodeRef<'_>,
    bound_ref: StageBytecodeRef<'_>,
    persist: bool,
) {
    let (dev, _) = MockDevice::new(false);
    let Ok(resolver) = Tier1PipelineResolver::new(
        dev,
        std::sync::Arc::clone(tools),
        &PipelineResolverConfig {
            enable_tier2: false,
            cache_dir: Some(cache_dir.to_path_buf()),
            async_graphics_compile: false,
        },
    ) else {
        panic!("resolver must build");
    };
    let Ok(heap_pipe) = resolver.resolve_compute(&make_compute_desc(heap_ref.digest), heap_ref)
    else {
        panic!("heap compute resolve must succeed");
    };
    let Ok(bound_pipe) = resolver.resolve_compute(&make_compute_desc(bound_ref.digest), bound_ref)
    else {
        panic!("bound compute resolve must succeed");
    };
    assert!(resolver.pipeline_uses_heap_guest_address(heap_pipe.handle));
    assert!(!resolver.pipeline_uses_heap_guest_address(bound_pipe.handle));
    if persist {
        assert!(resolver.flush_and_persist_cache().is_ok());
    }
}

#[test]
fn heap_guest_address_flag_flows_through_compile_codec_metadata_and_resolver() {
    let (mut tools, _) = build_tools();
    tools.decoders = vec![Box::new(GlobalVaComputeDecoder)];
    tools.lifter = Box::new(HeapGuestAddressLifter);

    let heap_bytes = [1u8, 0xAB];
    let heap_digest = ContentDigest::from_bytes(*blake3::hash(&heap_bytes).as_bytes());
    let heap_ref = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: heap_digest,
        bytes: &heap_bytes,
    };
    let Ok(lifted) = lift_stage(&tools, heap_ref, None) else {
        panic!("heap guest address shader must lift");
    };
    let (dev_profile, _) = MockDevice::new(false);
    let profile = LoweringProfile::from_gpu_capabilities(dev_profile.capabilities());
    let Ok(compiled) = emit_stage_with_profile(
        &tools,
        &profile,
        heap_ref,
        &lifted.module,
        lifted.vertex_inputs,
    ) else {
        panic!("heap guest address shader must emit");
    };
    assert!(compiled.uses_heap_guest_address);

    let mut writer = BinWriter::new();
    assert!(encode_compiled_stage(&mut writer, &compiled).is_ok());
    let encoded = writer.into_vec();
    let mut reader = BinReader::new(&encoded);
    let Ok(decoded) = decode_compiled_stage(&mut reader) else {
        panic!("encoded stage must decode");
    };
    assert!(decoded.uses_heap_guest_address);

    let Ok(layout_desc) = build_pipeline_layout_desc(
        &[&decoded],
        LayoutHeapCaps {
            mesh_shaders: false,
            task_shaders: false,
            max_resource_heap_descriptors: 0,
        },
    ) else {
        panic!("layout desc must build");
    };
    let meta = build_pipeline_metadata(
        &layout_desc,
        &[&decoded],
        None,
        Vec::new(),
        Some([64, 1, 1]),
    );
    assert!(
        meta.layout_flags
            .contains(PipelineLayoutFlags::HEAP_GUEST_ADDRESS)
    );

    let cache_dir = TempCacheDir::new("heap-guest-addr");
    let tools = std::sync::Arc::new(tools);
    let bound_bytes = [0u8, 0xCD];
    let bound_digest = ContentDigest::from_bytes(*blake3::hash(&bound_bytes).as_bytes());
    let bound_ref = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: bound_digest,
        bytes: &bound_bytes,
    };
    check_resolver_heap_guest_address(&tools, &cache_dir.path, heap_ref, bound_ref, true);
    check_resolver_heap_guest_address(&tools, &cache_dir.path, heap_ref, bound_ref, false);
}
