// SPDX-License-Identifier: MIT

use spirv::Capability;
use uvr_shader_core::{
    AtomicOp, BindingCount, BlockId, ImageDim, ImageSampleLod, IndexUniformity, IrBlock, IrInst,
    IrModule, IrOp, IrType, LoweringFeatureFlags, RESOURCE_HEAP_BINDING,
    RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_IMAGE_SET, ResourceBinding,
    ResourceKind, ResourceRef, RootArgumentLayout, SamplerRef, ScalarType, ShaderStage, ValueId,
    WaveSize,
};

use crate::tests_resource_heap::{
    count_descriptor_vars, emit_module, has_capability, inst, parse_module, target_with,
};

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
                coherent: false,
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
                coherent: false,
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
        code_data: None,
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
    for capability in [
        Capability::Sampled1D,
        Capability::SampledImageArrayNonUniformIndexing,
        Capability::StorageImageArrayNonUniformIndexing,
        Capability::StorageImageWriteWithoutFormat,
        Capability::Int64ImageEXT,
    ] {
        assert!(has_capability(&parsed, capability), "{capability:?}");
    }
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
