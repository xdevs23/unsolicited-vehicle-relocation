// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Capability, Op};
use uvr_shader_core::{
    BinaryOp, BlockId, ImageDim, ImageOffset, IrBlock, IrModule, IrOp, IrType, ResourceKind,
    ScalarType, ShaderStage, SubgroupOp, ValueId, WaveSize,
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
                        texture_binding: 0,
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
                        texture_binding: 0,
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
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0 }),
                val(
                    1,
                    uvec4_t,
                    IrOp::ImageQuerySize {
                        texture_binding: 0,
                        dim: ImageDim::D1,
                        lod: ValueId(0),
                    },
                ),
                val(
                    2,
                    uvec4_t,
                    IrOp::ImageQuerySize {
                        texture_binding: 1,
                        dim: ImageDim::D2,
                        lod: ValueId(0),
                    },
                ),
                val(
                    3,
                    uvec4_t,
                    IrOp::ImageQuerySize {
                        texture_binding: 2,
                        dim: ImageDim::D3,
                        lod: ValueId(0),
                    },
                ),
                val(
                    4,
                    uvec4_t,
                    IrOp::ImageQuerySize {
                        texture_binding: 3,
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
