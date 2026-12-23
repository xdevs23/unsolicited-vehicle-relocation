// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use rspirv::binary::parse_words;
use rspirv::dr::{Loader, Module, Operand};
use spirv::{Capability, Decoration, Op};
use uvr_gfx_core::{PipelineStageMask, SubgroupControlFlags, SubgroupOperationFlags};
use uvr_registry_core::LayerStore;
use uvr_shader_core::{
    AtomicOp, BindingCount, BlockId, BuiltInKind, GLOBAL_VA_TABLE_DESCRIPTOR_SET, ImageDim,
    ImageSampleLod, IndexUniformity, IrBlock, IrInst, IrModule, IrOp, IrType, LoweringFeatureFlags,
    LoweringTarget, RESOURCE_HEAP_BINDING, RESOURCE_HEAP_SAMPLED_IMAGE_SET,
    RESOURCE_HEAP_STORAGE_BUFFER_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET,
    RESOURCE_HEAP_STRIDE_BINDING, ResourceBinding, ResourceKind, ResourceRef, RootArgumentLayout,
    SamplerRef, ScalarType, ShaderError, ShaderStage, SpirvEmitterSlot, ValueId, WaveSize,
};

use crate::register;

pub(crate) fn target_with(
    features: LoweringFeatureFlags,
    subgroup_size: u32,
    max_sg: u32,
) -> LoweringTarget {
    LoweringTarget {
        subgroup_size,
        subgroup_min_size: Some(subgroup_size),
        subgroup_max_size: Some(max_sg),
        max_compute_workgroup_subgroups: None,
        max_compute_shared_memory_bytes: 32_768,
        max_uniform_buffer_bytes: 65_536,
        subgroup_supported_stages: PipelineStageMask::all(),
        subgroup_required_size_stages: PipelineStageMask::COMPUTE,
        subgroup_quad_operations_in_all_stages: true,
        subgroup_operations: SubgroupOperationFlags::all(),
        subgroup_controls: SubgroupControlFlags::SIZE_CONTROL
            | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
        features,
    }
}

pub(crate) fn emit_module(
    module: &IrModule,
    target: &LoweringTarget,
) -> Result<Vec<u32>, ShaderError> {
    let mut store = LayerStore::new();
    register(&mut store);
    let Ok(emitter) = store.one::<SpirvEmitterSlot>() else {
        panic!("spirv emitter must be registered");
    };
    emitter.emit(module, target).map(|spv| spv.words)
}

pub(crate) fn parse_module(words: &[u32]) -> Module {
    let mut loader = Loader::new();
    if let Err(err) = parse_words(words, &mut loader) {
        panic!("emitted SPIR-V failed to parse: {err:?}");
    }
    loader.module()
}

pub(crate) fn has_capability(module: &Module, cap: Capability) -> bool {
    module
        .capabilities
        .iter()
        .any(|inst| inst.operands.first() == Some(&Operand::Capability(cap)))
}

pub(crate) fn has_extension(module: &Module, name: &str) -> bool {
    module
        .extensions
        .iter()
        .any(|inst| inst.operands.first() == Some(&Operand::LiteralString(String::from(name))))
}

pub(crate) fn count_descriptor_vars(module: &Module, set: u32, binding: u32) -> usize {
    let mut sets = HashSet::new();
    let mut bindings = HashSet::new();
    for inst in &module.annotations {
        if inst.class.opcode != Op::Decorate {
            continue;
        }
        let Some(Operand::IdRef(target)) = inst.operands.first() else {
            continue;
        };
        match (inst.operands.get(1), inst.operands.get(2)) {
            (
                Some(&Operand::Decoration(Decoration::DescriptorSet)),
                Some(&Operand::LiteralBit32(s)),
            ) if s == set => {
                sets.extend([*target]);
            }
            (Some(&Operand::Decoration(Decoration::Binding)), Some(&Operand::LiteralBit32(b)))
                if b == binding =>
            {
                bindings.extend([*target]);
            }
            _ => {}
        }
    }
    sets.intersection(&bindings).count()
}

fn non_uniform_count(module: &Module) -> usize {
    module
        .annotations
        .iter()
        .filter(|inst| {
            inst.class.opcode == Op::Decorate
                && inst.operands.get(1) == Some(&Operand::Decoration(Decoration::NonUniform))
        })
        .count()
}

pub(crate) fn inst(id: Option<u32>, ty: IrType, op: IrOp) -> IrInst {
    IrInst {
        result: id.map(ValueId),
        result_type: ty,
        op,
    }
}

pub(crate) fn heap_buffer_compute_module(
    uniformity: IndexUniformity,
    wave_size: WaveSize,
) -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let idx = ResourceRef::Heap {
        index: ValueId(0),
        uniformity,
    };
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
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
        ],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(
                    Some(0),
                    u32_t,
                    IrOp::LoadBuiltIn(BuiltInKind::LocalInvocationIndex),
                ),
                inst(Some(1), u32_t, IrOp::Const { bits: 0 }),
                inst(
                    Some(2),
                    u32_t,
                    IrOp::BufferStride {
                        buffer: idx,
                        fallback_stride: 16,
                    },
                ),
                inst(
                    Some(3),
                    u32_t,
                    IrOp::BufferLoad {
                        buffer: idx,
                        byte_offset: ValueId(2),
                    },
                ),
                inst(
                    Some(4),
                    u32_t,
                    IrOp::BufferAtomic {
                        op: AtomicOp::Add,
                        buffer: idx,
                        byte_offset: ValueId(1),
                        value: ValueId(3),
                        predicate: None,
                    },
                ),
                inst(
                    Some(5),
                    u32_t,
                    IrOp::BufferAtomicCompareExchange {
                        buffer: idx,
                        byte_offset: ValueId(1),
                        comparator: ValueId(4),
                        value: ValueId(3),
                        predicate: None,
                    },
                ),
                inst(
                    None,
                    IrType::Void,
                    IrOp::BufferStore {
                        buffer: idx,
                        byte_offset: ValueId(2),
                        value: ValueId(5),
                        predicate: None,
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }],
    }
}

#[test]
fn emits_resource_heap_buffers_strides_atomics_and_wave64_emulation() {
    let target = target_with(LoweringFeatureFlags::all(), 32, 32);
    let Ok(words) = emit_module(
        &heap_buffer_compute_module(IndexUniformity::NonUniform, WaveSize::Wave64),
        &target,
    ) else {
        panic!("wave64 emulated non-uniform resource heap buffer module must emit");
    };
    let parsed = parse_module(&words);
    assert!(has_extension(&parsed, "SPV_EXT_descriptor_indexing"));
    assert!(has_capability(&parsed, Capability::RuntimeDescriptorArray));
    assert!(has_capability(
        &parsed,
        Capability::StorageBufferArrayDynamicIndexing
    ));
    assert!(has_capability(
        &parsed,
        Capability::StorageBufferArrayNonUniformIndexing
    ));
    assert!(has_capability(&parsed, Capability::ShaderNonUniform));
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            RESOURCE_HEAP_STORAGE_BUFFER_SET,
            RESOURCE_HEAP_BINDING
        ),
        1
    );
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            RESOURCE_HEAP_STRIDE_BINDING
        ),
        1
    );
    assert!(non_uniform_count(&parsed) >= 4);
    assert_eq!(parsed.functions[0].blocks.len(), 1);
    assert!(parsed.functions.iter().any(|f| {
        f.blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .any(|i| i.class.opcode == Op::ArrayLength)
    }));
}

const fn vec_ty(lanes: u8, scalar: ScalarType) -> IrType {
    IrType::Vector { lanes, scalar }
}

fn aliased_sampled_image_insts(
    non_uniform_tex: ResourceRef,
    uniform_tex: ResourceRef,
    srv_load_tex: ResourceRef,
) -> Vec<IrInst> {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let vec4_f32 = vec_ty(4, ScalarType::F32);
    let uvec4 = vec_ty(4, ScalarType::U32);
    vec![
        inst(
            Some(6),
            vec4_f32,
            IrOp::ImageSample {
                texture: non_uniform_tex,
                sampler: SamplerRef::Binding(0),
                dim: ImageDim::D1,
                coords: ValueId(1),
                lod: ImageSampleLod::Explicit(ValueId(1)),
                dref: None,
                const_offset: None,
                min_lod: None,
            },
        ),
        inst(
            Some(7),
            f32_t,
            IrOp::ImageSample {
                texture: uniform_tex,
                sampler: SamplerRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(2),
                lod: ImageSampleLod::Explicit(ValueId(1)),
                dref: Some(ValueId(1)),
                const_offset: None,
                min_lod: None,
            },
        ),
        inst(
            Some(8),
            uvec4,
            IrOp::ImageSample {
                texture: uniform_tex,
                sampler: SamplerRef::Binding(0),
                dim: ImageDim::Cube,
                coords: ValueId(3),
                lod: ImageSampleLod::Explicit(ValueId(1)),
                dref: None,
                const_offset: None,
                min_lod: None,
            },
        ),
        inst(
            Some(9),
            vec4_f32,
            IrOp::ImageLoad {
                texture: srv_load_tex,
                dim: ImageDim::D2,
                coords: ValueId(4),
                sample: None,
                lod: None,
            },
        ),
    ]
}

fn aliased_storage_image_insts(non_uniform_tex: ResourceRef) -> Vec<IrInst> {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let u64_t = IrType::Scalar(ScalarType::U64);
    vec![
        inst(
            None,
            IrType::Void,
            IrOp::ImageStore {
                texture: non_uniform_tex,
                dim: ImageDim::D2,
                coords: ValueId(4),
                sample: None,
                value: ValueId(6),
                predicate: None,
            },
        ),
        inst(
            Some(10),
            u32_t,
            IrOp::ImageAtomic {
                op: AtomicOp::Add,
                texture: non_uniform_tex,
                dim: ImageDim::D2,
                coords: ValueId(4),
                sample: None,
                value: ValueId(0),
                predicate: None,
            },
        ),
        inst(
            Some(11),
            u64_t,
            IrOp::ImageAtomic {
                op: AtomicOp::Add,
                texture: non_uniform_tex,
                dim: ImageDim::D2,
                coords: ValueId(4),
                sample: None,
                value: ValueId(5),
                predicate: None,
            },
        ),
    ]
}

fn aliased_resource_heap_images_module() -> IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let u64_t = IrType::Scalar(ScalarType::U64);
    let f32_t = IrType::Scalar(ScalarType::F32);
    let non_uniform_tex = ResourceRef::Heap {
        index: ValueId(0),
        uniformity: IndexUniformity::NonUniform,
    };
    let uniform_tex = ResourceRef::Heap {
        index: ValueId(0),
        uniformity: IndexUniformity::DrawUniform,
    };
    let srv_load_tex = ResourceRef::Heap {
        index: ValueId(12),
        uniformity: IndexUniformity::DrawUniform,
    };
    let mut instructions = vec![
        inst(Some(0), u32_t, IrOp::Const { bits: 2 }),
        inst(Some(12), u32_t, IrOp::Const { bits: 3 }),
        inst(Some(1), f32_t, IrOp::Const { bits: 0 }),
        inst(
            Some(2),
            vec_ty(2, ScalarType::F32),
            IrOp::Construct {
                elements: vec![ValueId(1), ValueId(1)],
            },
        ),
        inst(
            Some(3),
            vec_ty(3, ScalarType::F32),
            IrOp::Construct {
                elements: vec![ValueId(1), ValueId(1), ValueId(1)],
            },
        ),
        inst(
            Some(4),
            vec_ty(2, ScalarType::U32),
            IrOp::Construct {
                elements: vec![ValueId(0), ValueId(0)],
            },
        ),
        inst(Some(5), u64_t, IrOp::Const { bits: 7 }),
    ];
    instructions.extend(aliased_sampled_image_insts(
        non_uniform_tex,
        uniform_tex,
        srv_load_tex,
    ));
    instructions.extend(aliased_storage_image_insts(non_uniform_tex));
    instructions.push(inst(None, IrType::Void, IrOp::Return));
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [32, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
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
            ResourceBinding::new(2, 0, ResourceKind::Sampler, BindingCount::Fixed(1)),
        ],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

#[test]
fn emits_aliased_multi_type_sampled_and_storage_resource_heap_images() {
    let target = target_with(LoweringFeatureFlags::all(), 32, 64);
    let module = aliased_resource_heap_images_module();
    let Ok(words) = emit_module(&module, &target) else {
        panic!("multi-type resource heap image module must emit");
    };
    let parsed = parse_module(&words);
    assert!(has_capability(&parsed, Capability::Sampled1D));
    assert!(has_capability(
        &parsed,
        Capability::SampledImageArrayNonUniformIndexing
    ));
    assert!(has_capability(
        &parsed,
        Capability::StorageImageArrayNonUniformIndexing
    ));
    assert!(has_capability(
        &parsed,
        Capability::StorageImageWriteWithoutFormat
    ));
    assert!(has_capability(&parsed, Capability::Int64ImageEXT));
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            RESOURCE_HEAP_SAMPLED_IMAGE_SET,
            RESOURCE_HEAP_BINDING
        ),
        4
    );
    assert_eq!(
        count_descriptor_vars(
            &parsed,
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING
        ),
        3
    );
}
