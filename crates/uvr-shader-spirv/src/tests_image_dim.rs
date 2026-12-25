// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Capability, Dim, Op};
use uvr_shader_core::{
    BlockId, ImageConstOffset, ImageDim, ImageOffset, ImageSampleLod, IrBlock, IrInst, IrModule,
    IrOp, IrType, ResourceBinding, ResourceKind, ResourceRef, SamplerAddressMode,
    SamplerBorderColor, SamplerDesc, SamplerFilter, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_compute_audit::{collect_body_ops, fixed_binding, validate_spirv};

pub(super) fn vec_ty(lanes: u8, scalar: ScalarType) -> IrType {
    IrType::Vector { lanes, scalar }
}

pub(super) fn single_block_module(
    stage: ShaderStage,
    wave_size: WaveSize,
    bindings: Vec<ResourceBinding>,
    instructions: Vec<IrInst>,
) -> IrModule {
    let wg_x = match (stage, wave_size) {
        (ShaderStage::Compute, WaveSize::Wave64) => 64,
        (ShaderStage::Compute, WaveSize::Wave32) => 32,
        _ => 1,
    };
    IrModule {
        stage,
        hw_stage: stage,
        wave_size,
        workgroup_size: [wg_x, 1, 1],
        entry_block: BlockId(0),
        bindings,
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions,
        }],
    }
}

pub(super) fn sample_op(
    texture_binding: u32,
    dim: ImageDim,
    coords: ValueId,
    lod: ImageSampleLod,
    const_offset: Option<ImageConstOffset>,
) -> IrOp {
    IrOp::ImageSample {
        texture: ResourceRef::Binding(texture_binding),
        sampler: uvr_shader_core::SamplerRef::Binding(0),
        dim,
        coords,
        lod,
        dref: None,
        const_offset,
        min_lod: None,
    }
}

pub(super) fn collect_type_images(words: &[u32]) -> Vec<(Dim, u32, u32, u32)> {
    decode_spirv_module(words)
        .types_global_values
        .iter()
        .filter(|inst| inst.class.opcode == Op::TypeImage)
        .filter_map(|inst| {
            let Some(&Operand::Dim(dim)) = inst.operands.get(1) else {
                return None;
            };
            let Some(&Operand::LiteralBit32(arrayed)) = inst.operands.get(3) else {
                return None;
            };
            let Some(&Operand::LiteralBit32(ms)) = inst.operands.get(4) else {
                return None;
            };
            let Some(&Operand::LiteralBit32(sampled)) = inst.operands.get(5) else {
                return None;
            };
            Some((dim, arrayed, ms, sampled))
        })
        .collect()
}

fn build_sampled_non_msaa_tail() -> [IrInst; 5] {
    let texel_ty = vec_ty(4, ScalarType::F32);
    let query_ty = vec_ty(4, ScalarType::U32);
    [
        val(
            10,
            texel_ty,
            IrOp::ImageGather {
                texture: ResourceRef::Binding(5),
                sampler: uvr_shader_core::SamplerRef::Binding(0),
                dim: ImageDim::D2Array,
                coords: ValueId(2),
                component: 0,
                dref: None,
                offset: ImageOffset::Const([1, -1]),
            },
        ),
        val(
            11,
            texel_ty,
            IrOp::ImageGather {
                texture: ResourceRef::Binding(3),
                sampler: uvr_shader_core::SamplerRef::Binding(0),
                dim: ImageDim::Cube,
                coords: ValueId(2),
                component: 2,
                dref: None,
                offset: ImageOffset::None,
            },
        ),
        val(
            12,
            texel_ty,
            sample_op(
                3,
                ImageDim::Cube,
                ValueId(2),
                ImageSampleLod::Grad {
                    dx: ValueId(2),
                    dy: ValueId(2),
                },
                None,
            ),
        ),
        val(
            13,
            query_ty,
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(5),
                dim: ImageDim::D2Array,
                lod: ValueId(3),
            },
        ),
        void_op(IrOp::Return),
    ]
}

fn build_sampled_non_msaa_instructions() -> Vec<IrInst> {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let texel_ty = vec_ty(4, ScalarType::F32);
    let mut insts = vec![
        val(0, f32_t, IrOp::Const { bits: 0 }),
        val(
            1,
            vec_ty(2, ScalarType::F32),
            IrOp::Construct {
                elements: vec![ValueId(0); 2],
            },
        ),
        val(
            2,
            vec_ty(3, ScalarType::F32),
            IrOp::Construct {
                elements: vec![ValueId(0); 3],
            },
        ),
        val(3, u32_t, IrOp::Const { bits: 0 }),
    ];
    let cases = [
        (
            0u32,
            ImageDim::D1,
            ValueId(0),
            Some(ImageConstOffset::D1(1)),
        ),
        (
            1,
            ImageDim::D2,
            ValueId(1),
            Some(ImageConstOffset::D2([1, -2])),
        ),
        (
            2,
            ImageDim::D3,
            ValueId(2),
            Some(ImageConstOffset::D3([1, -2, 3])),
        ),
        (3, ImageDim::Cube, ValueId(2), None),
        (
            4,
            ImageDim::D1Array,
            ValueId(1),
            Some(ImageConstOffset::D1(-3)),
        ),
        (
            5,
            ImageDim::D2Array,
            ValueId(2),
            Some(ImageConstOffset::D2([-3, 4])),
        ),
    ];
    for (res_id, (binding, dim, coord_id, off)) in (4u32..).zip(cases) {
        insts.push(val(
            res_id,
            texel_ty,
            sample_op(binding, dim, coord_id, ImageSampleLod::Implicit, off),
        ));
    }
    insts.extend(build_sampled_non_msaa_tail());
    insts
}

#[test]
fn emits_exact_op_type_image_for_all_sampled_non_msaa_dims_and_validates() {
    let bindings = vec![
        fixed_binding(1, 0, ResourceKind::SampledTexture),
        fixed_binding(1, 1, ResourceKind::SampledTexture),
        fixed_binding(1, 2, ResourceKind::SampledTexture),
        fixed_binding(1, 3, ResourceKind::SampledTexture),
        fixed_binding(1, 4, ResourceKind::SampledTexture),
        fixed_binding(1, 5, ResourceKind::SampledTexture),
        fixed_binding(2, 0, ResourceKind::Sampler),
    ];
    let module = single_block_module(
        ShaderStage::Fragment,
        WaveSize::Wave32,
        bindings,
        build_sampled_non_msaa_instructions(),
    );

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("all non-MSAA sampled dims must emit cleanly");
    };
    validate_spirv(&bin.words);
    let spv = decode_spirv_module(&bin.words);
    assert!(has_capability(&spv, Capability::Sampled1D));
    assert!(has_capability(&spv, Capability::ImageQuery));
    assert_eq!(
        collect_type_images(&bin.words),
        vec![
            (Dim::Dim1D, 0, 0, 1),
            (Dim::Dim2D, 0, 0, 1),
            (Dim::Dim3D, 0, 0, 1),
            (Dim::DimCube, 0, 0, 1),
            (Dim::Dim1D, 1, 0, 1),
            (Dim::Dim2D, 1, 0, 1),
        ]
    );
}

#[test]
fn emits_sampled_1d_and_image_1d_capabilities_for_1d_array_textures() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let f32_t = IrType::Scalar(ScalarType::F32);
    let module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(2, 0, ResourceKind::Sampler),
            fixed_binding(3, 1, ResourceKind::StorageTexture),
        ],
        vec![
            val(0, f32_t, IrOp::Const { bits: 0 }),
            val(1, u32_t, IrOp::Const { bits: 0 }),
            val(
                2,
                vec_ty(2, ScalarType::F32),
                IrOp::Construct {
                    elements: vec![ValueId(0); 2],
                },
            ),
            val(
                3,
                vec_ty(2, ScalarType::U32),
                IrOp::Construct {
                    elements: vec![ValueId(1); 2],
                },
            ),
            val(
                4,
                vec_ty(4, ScalarType::F32),
                sample_op(
                    0,
                    ImageDim::D1Array,
                    ValueId(2),
                    ImageSampleLod::Explicit(ValueId(0)),
                    None,
                ),
            ),
            void_op(IrOp::ImageStore {
                texture: ResourceRef::Binding(1),
                dim: ImageDim::D1Array,
                coords: ValueId(3),
                sample: None,
                value: ValueId(4),
                predicate: None,
                coherent: false,
            }),
            void_op(IrOp::Return),
        ],
    );
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("1D array sampled and storage shader must emit");
    };
    validate_spirv(&bin.words);
    let spv = decode_spirv_module(&bin.words);
    assert!(has_capability(&spv, Capability::Sampled1D));
    assert!(has_capability(&spv, Capability::Image1D));
    assert_eq!(
        collect_type_images(&bin.words),
        vec![(Dim::Dim1D, 1, 0, 1), (Dim::Dim1D, 1, 0, 2)]
    );
}

#[test]
fn emits_valid_image_query_size_for_all_eight_dims_sampled_and_storage() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let uvec4_t = vec_ty(4, ScalarType::U32);
    let sampled_dims = [
        ImageDim::D1,
        ImageDim::D2,
        ImageDim::D3,
        ImageDim::Cube,
        ImageDim::D1Array,
        ImageDim::D2Array,
        ImageDim::D2Msaa,
        ImageDim::D2MsaaArray,
    ];
    let storage_dims = [
        ImageDim::Cube,
        ImageDim::D1Array,
        ImageDim::D2Array,
        ImageDim::D2Msaa,
        ImageDim::D2MsaaArray,
    ];
    let mut bindings = Vec::new();
    let mut instructions = vec![val(0, u32_t, IrOp::Const { bits: 0 })];
    let mut next_val = 1u32;
    for (b, dim) in (0u32..).zip(sampled_dims) {
        bindings.push(fixed_binding(1, b, ResourceKind::SampledTexture));
        instructions.push(val(
            next_val,
            uvec4_t,
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(b),
                dim,
                lod: ValueId(0),
            },
        ));
        next_val += 1;
    }
    for (b, dim) in (10u32..).zip(storage_dims) {
        bindings.push(fixed_binding(3, b, ResourceKind::StorageTexture));
        instructions.push(val(
            next_val,
            uvec4_t,
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(b),
                dim,
                lod: ValueId(0),
            },
        ));
        next_val += 1;
    }
    instructions.push(void_op(IrOp::Return));

    let module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        bindings,
        instructions,
    );
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("ImageQuerySize for all 8 sampled and storage dims must emit");
    };
    validate_spirv(&bin.words);
    let spv = decode_spirv_module(&bin.words);
    assert!(has_capability(&spv, Capability::ImageQuery));
    assert!(has_capability(&spv, Capability::Sampled1D));
    assert!(has_capability(&spv, Capability::Image1D));
    assert!(has_capability(&spv, Capability::StorageImageMultisample));
    assert!(has_capability(&spv, Capability::ImageMSArray));

    let ops = collect_body_ops(&bin.words);
    assert_eq!(
        ops.iter()
            .filter(|&&op| op == Op::ImageQuerySizeLod)
            .count(),
        6
    );
    assert_eq!(
        ops.iter().filter(|&&op| op == Op::ImageQueryLevels).count(),
        6
    );
    assert_eq!(
        ops.iter().filter(|&&op| op == Op::ImageQuerySize).count(),
        7
    );
    assert_eq!(
        ops.iter()
            .filter(|&&op| op == Op::ImageQuerySamples)
            .count(),
        4
    );
}

#[test]
fn emits_valid_spirv_for_inline_sampler_alongside_dynamic_sampler() {
    let inline_desc = SamplerDesc {
        mag_filter: SamplerFilter::Linear,
        min_filter: SamplerFilter::Linear,
        mipmap_mode: SamplerFilter::Nearest,
        address_u: SamplerAddressMode::ClampToEdge,
        address_v: SamplerAddressMode::ClampToEdge,
        address_w: SamplerAddressMode::ClampToEdge,
        mip_lod_bias_bits: 0.0f32.to_bits(),
        anisotropy_enable: false,
        max_anisotropy: 1,
        compare_op: None,
        min_lod_bits: 0.0f32.to_bits(),
        max_lod_bits: 12.0f32.to_bits(),
        border_color: SamplerBorderColor::TransparentBlack,
    };
    let f32_t = IrType::Scalar(ScalarType::F32);
    let vec2_f32 = vec_ty(2, ScalarType::F32);
    let vec4_f32 = vec_ty(4, ScalarType::F32);
    let module = single_block_module(
        ShaderStage::Fragment,
        WaveSize::Wave32,
        vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(2, 0, ResourceKind::Sampler),
            fixed_binding(2, 1, ResourceKind::InlineSampler(inline_desc)),
        ],
        vec![
            val(0, f32_t, IrOp::Const { bits: 0 }),
            val(
                1,
                vec2_f32,
                IrOp::Construct {
                    elements: vec![ValueId(0), ValueId(0)],
                },
            ),
            val(
                2,
                vec4_f32,
                IrOp::ImageSample {
                    texture: ResourceRef::Binding(0),
                    sampler: uvr_shader_core::SamplerRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                    min_lod: None,
                },
            ),
            val(
                3,
                vec4_f32,
                IrOp::ImageSample {
                    texture: ResourceRef::Binding(0),
                    sampler: uvr_shader_core::SamplerRef::Binding(1),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    lod: ImageSampleLod::Implicit,
                    dref: None,
                    const_offset: None,
                    min_lod: None,
                },
            ),
            void_op(IrOp::StoreOutput {
                location: 0,
                value: ValueId(3),
                predicate: None,
            }),
            void_op(IrOp::Return),
        ],
    );
    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("fragment shader with dynamic and inline samplers must emit");
    };
    validate_spirv(&bin.words);
}
