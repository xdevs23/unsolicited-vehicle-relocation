// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Capability, ImageOperands, Op};
use uvr_shader_core::{
    BinaryOp, BlockId, EmissionErrorKind, ImageConstOffset, ImageDim, ImageOffset, ImageSampleLod,
    IrBlock, IrModule, IrOp, IrType, LoweringFeatureFlags, ResourceKind, ResourceRef,
    RootArgumentLayout, SamplerRef, ScalarType, ShaderError, ShaderStage, SubgroupOp, ValueId,
    WaveSize,
};

use crate::tests::{decode_spirv_module, emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{collect_body_ops, fixed_binding, validate_spirv};

fn has_capability(words: &[u32], cap: Capability) -> bool {
    decode_spirv_module(words)
        .capabilities
        .iter()
        .any(|inst| inst.operands.first() == Some(&Operand::Capability(cap)))
}

fn vec_ty(lanes: u8, scalar: ScalarType) -> IrType {
    IrType::Vector { lanes, scalar }
}

fn build_dynamic_gather_module() -> IrModule {
    let i32_t = IrType::Scalar(ScalarType::I32);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let f32_t = IrType::Scalar(ScalarType::F32);
    let uv_t = vec_ty(2, ScalarType::F32);
    let ivec2_t = vec_ty(2, ScalarType::I32);
    let vec4_t = vec_ty(4, ScalarType::F32);
    IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave64,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(2, 0, ResourceKind::Sampler),
        ],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    0,
                    u32_t,
                    IrOp::Subgroup {
                        op: SubgroupOp::LaneId,
                        args: Vec::new(),
                    },
                ),
                val(1, i32_t, IrOp::Bitcast { value: ValueId(0) }),
                val(2, i32_t, IrOp::Const { bits: 26 }),
                val(
                    3,
                    i32_t,
                    IrOp::Binary {
                        op: BinaryOp::Shl,
                        lhs: ValueId(1),
                        rhs: ValueId(2),
                    },
                ),
                val(
                    4,
                    i32_t,
                    IrOp::Binary {
                        op: BinaryOp::ShrArith,
                        lhs: ValueId(3),
                        rhs: ValueId(2),
                    },
                ),
                val(
                    5,
                    ivec2_t,
                    IrOp::Construct {
                        elements: vec![ValueId(4), ValueId(4)],
                    },
                ),
                val(6, f32_t, IrOp::Const { bits: 0 }),
                val(
                    7,
                    uv_t,
                    IrOp::Construct {
                        elements: vec![ValueId(6), ValueId(6)],
                    },
                ),
                val(
                    8,
                    vec4_t,
                    IrOp::ImageGather {
                        texture: ResourceRef::Binding(0),
                        sampler: uvr_shader_core::SamplerRef::Binding(0),
                        dim: ImageDim::D2,
                        coords: ValueId(7),
                        component: 1,
                        dref: None,
                        offset: ImageOffset::Dynamic(ValueId(5)),
                    },
                ),
                val(
                    9,
                    vec4_t,
                    IrOp::ImageGather {
                        texture: ResourceRef::Binding(0),
                        sampler: uvr_shader_core::SamplerRef::Binding(0),
                        dim: ImageDim::D2,
                        coords: ValueId(7),
                        component: 0,
                        dref: Some(ValueId(6)),
                        offset: ImageOffset::Dynamic(ValueId(5)),
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    }
}

#[test]
fn emits_valid_spirv_for_dynamic_gather_offset_including_dref_and_wave64() {
    let module = build_dynamic_gather_module();
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("dynamic offset gather and dref gather under wave64 emulation must emit");
    };
    validate_spirv(&bin.words);
    assert!(has_capability(&bin.words, Capability::ImageGatherExtended));
    let ops = collect_body_ops(&bin.words);
    assert!(ops.contains(&Op::ImageGather));
    assert!(ops.contains(&Op::ImageDrefGather));
}

#[test]
fn emits_valid_spirv_for_image_query_size_on_sampled_1d_2d_3d_and_storage() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let uvec4_t = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::U32,
    };
    let module = IrModule {
        stage: ShaderStage::Compute,
        hw_stage: ShaderStage::Compute,
        wave_size: WaveSize::Wave32,
        workgroup_size: [64, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(1, 1, ResourceKind::SampledTexture),
            fixed_binding(1, 2, ResourceKind::SampledTexture),
            fixed_binding(3, 3, ResourceKind::StorageTexture),
        ],
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    uvec4_t,
                    IrOp::ImageQuerySize {
                        texture: ResourceRef::Binding(0),
                        dim: ImageDim::D1,
                        lod: ValueId(0),
                    },
                ),
                val(
                    2,
                    uvec4_t,
                    IrOp::ImageQuerySize {
                        texture: ResourceRef::Binding(1),
                        dim: ImageDim::D2,
                        lod: ValueId(0),
                    },
                ),
                val(
                    3,
                    uvec4_t,
                    IrOp::ImageQuerySize {
                        texture: ResourceRef::Binding(2),
                        dim: ImageDim::D3,
                        lod: ValueId(0),
                    },
                ),
                val(
                    4,
                    uvec4_t,
                    IrOp::ImageQuerySize {
                        texture: ResourceRef::Binding(3),
                        dim: ImageDim::D2,
                        lod: ValueId(0),
                    },
                ),
                void_op(IrOp::Return),
            ],
        }],
    };
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("image query size on 1D/2D/3D sampled and storage textures must emit");
    };
    validate_spirv(&bin.words);
    assert!(has_capability(&bin.words, Capability::ImageQuery));
    assert!(has_capability(&bin.words, Capability::Sampled1D));
    let ops = collect_body_ops(&bin.words);
    assert_eq!(
        ops.iter()
            .filter(|&&op| op == Op::ImageQuerySizeLod)
            .count(),
        3
    );
    assert_eq!(
        ops.iter().filter(|&&op| op == Op::ImageQueryLevels).count(),
        3
    );
    assert_eq!(
        ops.iter().filter(|&&op| op == Op::ImageQuerySize).count(),
        1
    );
}

#[test]
fn emits_and_validates_fragment_image_query_lod() {
    let f32_ty = IrType::Scalar(ScalarType::F32);
    let vec2_f32 = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::F32,
    };
    let vec4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    let module = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            fixed_binding(0, 0, ResourceKind::SampledTexture),
            fixed_binding(0, 1, ResourceKind::Sampler),
        ],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    0,
                    f32_ty,
                    IrOp::Const {
                        bits: u64::from(0.5_f32.to_bits()),
                    },
                ),
                val(
                    1,
                    vec2_f32,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                val(
                    2,
                    vec2_f32,
                    IrOp::ImageQueryLod {
                        texture: ResourceRef::Binding(0),
                        sampler: SamplerRef::Binding(1),
                        dim: ImageDim::D2Array,
                        coords: ValueId(1),
                    },
                ),
                val(
                    3,
                    f32_ty,
                    IrOp::Extract {
                        vector: ValueId(2),
                        index: 0,
                    },
                ),
                val(
                    4,
                    f32_ty,
                    IrOp::Extract {
                        vector: ValueId(2),
                        index: 1,
                    },
                ),
                val(
                    5,
                    vec4_f32,
                    IrOp::Construct {
                        elements: vec![ValueId(3), ValueId(4), ValueId(0), ValueId(0)],
                    },
                ),
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(5),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("fragment ImageQueryLod must emit cleanly");
    };
    validate_spirv(&bin.words);
    assert!(has_capability(&bin.words, Capability::ImageQuery));
    let ops = collect_body_ops(&bin.words);
    assert_eq!(ops.iter().filter(|&&op| op == Op::ImageQueryLod).count(), 1);
}

fn build_min_lod_fragment_module() -> IrModule {
    let f32_ty = IrType::Scalar(ScalarType::F32);
    let vec2_f32 = vec_ty(2, ScalarType::F32);
    let vec4_f32 = vec_ty(4, ScalarType::F32);
    let sample = |id, ty, lod, dref, const_offset| {
        val(
            id,
            ty,
            IrOp::ImageSample {
                texture: ResourceRef::Binding(0),
                sampler: SamplerRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(2),
                lod,
                dref,
                const_offset,
                min_lod: Some(ValueId(1)),
            },
        )
    };
    let store = |location, id| {
        void_op(IrOp::StoreOutput {
            location,
            value: ValueId(id),
            predicate: None,
        })
    };
    IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(2, 0, ResourceKind::Sampler),
        ],
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    0,
                    f32_ty,
                    IrOp::Const {
                        bits: u64::from(0.5_f32.to_bits()),
                    },
                ),
                val(
                    1,
                    f32_ty,
                    IrOp::Const {
                        bits: u64::from(2.0_f32.to_bits()),
                    },
                ),
                val(
                    2,
                    vec2_f32,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                sample(3, vec4_f32, ImageSampleLod::Implicit, None, None),
                sample(4, vec4_f32, ImageSampleLod::Bias(ValueId(0)), None, None),
                sample(
                    5,
                    vec4_f32,
                    ImageSampleLod::Grad {
                        dx: ValueId(2),
                        dy: ValueId(2),
                    },
                    None,
                    Some(ImageConstOffset::D2([1, -2])),
                ),
                sample(
                    6,
                    f32_ty,
                    ImageSampleLod::Grad {
                        dx: ValueId(2),
                        dy: ValueId(2),
                    },
                    Some(ValueId(0)),
                    Some(ImageConstOffset::D2([1, -2])),
                ),
                store(0, 3),
                store(1, 4),
                store(2, 5),
                store(3, 6),
                void_op(IrOp::Return),
            ],
        }],
    }
}

#[test]
fn emits_valid_spirv_min_lod_capability_and_rejects_without_feature() {
    let module = build_min_lod_fragment_module();

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("fragment ImageSample with min_lod must emit cleanly");
    };
    validate_spirv(&bin.words);
    assert!(has_capability(&bin.words, Capability::MinLod));
    let decoded = decode_spirv_module(&bin.words);
    let min_lod_count = decoded
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| &b.instructions))
        .filter(|inst| {
            inst.operands.iter().any(|op| {
                matches!(op, Operand::ImageOperands(mask) if mask.contains(ImageOperands::MIN_LOD))
            })
        })
        .count();
    assert_eq!(min_lod_count, 4);

    let mut no_min_lod_target = target_wave32_max();
    no_min_lod_target
        .features
        .remove(LoweringFeatureFlags::SHADER_RESOURCE_MIN_LOD);
    assert!(matches!(
        emit_via_registry(&module, &no_min_lod_target),
        Err(ShaderError::EmissionFailed {
            reason: EmissionErrorKind::UnsupportedMinLod,
            ..
        })
    ));
}
