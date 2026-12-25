// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Capability, Dim, ImageOperands, Op};
use uvr_shader_core::{
    AtomicOp, EmissionErrorKind, ImageDim, IrOp, IrType, LoweringFeatureFlags, ResourceKind,
    ResourceRef, ScalarType, ShaderError, ShaderStage, SubgroupOp, ValueId, WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_compute_audit::{fixed_binding, validate_spirv};
use crate::tests_image_dim::{collect_type_images, single_block_module, vec_ty};

#[test]
fn emits_valid_msaa_sampled_only_without_storage_msaa_capabilities() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let vec4_t = vec_ty(4, ScalarType::F32);
    let module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(1, 1, ResourceKind::SampledTexture),
        ],
        vec![
            val(0, u32_t, IrOp::Const { bits: 1 }),
            val(
                1,
                vec_ty(2, ScalarType::U32),
                IrOp::Construct {
                    elements: vec![ValueId(0); 2],
                },
            ),
            val(
                2,
                vec_ty(3, ScalarType::U32),
                IrOp::Construct {
                    elements: vec![ValueId(0); 3],
                },
            ),
            val(
                3,
                vec4_t,
                IrOp::ImageLoad {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2Msaa,
                    coords: ValueId(1),
                    sample: Some(ValueId(0)),
                    lod: None,
                    coherent: false,
                },
            ),
            val(
                4,
                vec4_t,
                IrOp::ImageLoad {
                    texture: ResourceRef::Binding(1),
                    dim: ImageDim::D2MsaaArray,
                    coords: ValueId(2),
                    sample: Some(ValueId(0)),
                    lod: None,
                    coherent: false,
                },
            ),
            void_op(IrOp::Return),
        ],
    );
    let mut no_storage_msaa = target_wave32_max();
    no_storage_msaa
        .features
        .remove(LoweringFeatureFlags::STORAGE_IMAGE_MULTISAMPLE);
    let Ok(bin) = emit_via_registry(&module, &no_storage_msaa) else {
        panic!("sampled-only MSAA fetch shader must emit even without storage MSAA feature");
    };
    validate_spirv(&bin.words);
    let spv = decode_spirv_module(&bin.words);
    assert!(!has_capability(&spv, Capability::StorageImageMultisample));
    assert!(!has_capability(&spv, Capability::ImageMSArray));
    assert_eq!(
        collect_type_images(&bin.words),
        vec![(Dim::Dim2D, 0, 1, 1), (Dim::Dim2D, 1, 1, 1)]
    );
}

fn build_msaa_wave64_instructions() -> Vec<uvr_shader_core::IrInst> {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let vec4_t = vec_ty(4, ScalarType::F32);
    let msaa_load = |id, binding, dim, coords, sample| {
        val(
            id,
            vec4_t,
            IrOp::ImageLoad {
                texture: ResourceRef::Binding(binding),
                dim,
                coords,
                sample: Some(sample),
                lod: None,
                coherent: false,
            },
        )
    };
    vec![
        val(
            0,
            u32_t,
            IrOp::Subgroup {
                op: SubgroupOp::LaneId,
                args: Vec::new(),
            },
        ),
        val(1, u32_t, IrOp::Const { bits: 1 }),
        val(
            2,
            vec_ty(2, ScalarType::U32),
            IrOp::Construct {
                elements: vec![ValueId(0), ValueId(1)],
            },
        ),
        val(
            3,
            vec_ty(3, ScalarType::U32),
            IrOp::Construct {
                elements: vec![ValueId(0), ValueId(1), ValueId(1)],
            },
        ),
        msaa_load(4, 0, ImageDim::D2Msaa, ValueId(2), ValueId(0)),
        msaa_load(5, 1, ImageDim::D2MsaaArray, ValueId(3), ValueId(1)),
        msaa_load(6, 2, ImageDim::D2Msaa, ValueId(2), ValueId(0)),
        void_op(IrOp::ImageStore {
            texture: ResourceRef::Binding(2),
            dim: ImageDim::D2Msaa,
            coords: ValueId(2),
            sample: Some(ValueId(0)),
            value: ValueId(4),
            predicate: None,
            coherent: false,
        }),
        void_op(IrOp::ImageStore {
            texture: ResourceRef::Binding(3),
            dim: ImageDim::D2MsaaArray,
            coords: ValueId(3),
            sample: Some(ValueId(1)),
            value: ValueId(5),
            predicate: None,
            coherent: false,
        }),
        val(
            7,
            u32_t,
            IrOp::ImageAtomic {
                op: AtomicOp::Add,
                texture: ResourceRef::Binding(4),
                dim: ImageDim::D2MsaaArray,
                coords: ValueId(3),
                sample: Some(ValueId(0)),
                value: ValueId(1),
                predicate: None,
            },
        ),
        val(
            8,
            u32_t,
            IrOp::ImageAtomicCompareExchange {
                texture: ResourceRef::Binding(4),
                dim: ImageDim::D2MsaaArray,
                coords: ValueId(3),
                sample: Some(ValueId(0)),
                comparator: ValueId(7),
                value: ValueId(1),
                predicate: None,
            },
        ),
        void_op(IrOp::Return),
    ]
}

#[test]
fn emits_valid_msaa_sampled_fetch_storage_rw_and_atomic_spirv_including_wave64() {
    let module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave64,
        vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(1, 1, ResourceKind::SampledTexture),
            fixed_binding(3, 2, ResourceKind::StorageTexture),
            fixed_binding(3, 3, ResourceKind::StorageTexture),
            fixed_binding(3, 4, ResourceKind::StorageTexture),
        ],
        build_msaa_wave64_instructions(),
    );

    let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
        panic!("MSAA sampled fetch, storage read/write, and atomics under Wave64 must emit");
    };
    validate_spirv(&bin.words);
    let spv = decode_spirv_module(&bin.words);
    assert!(has_capability(&spv, Capability::StorageImageMultisample));
    assert!(has_capability(&spv, Capability::ImageMSArray));

    let type_images = collect_type_images(&bin.words);
    assert!(type_images.contains(&(Dim::Dim2D, 0, 1, 1)));
    assert!(type_images.contains(&(Dim::Dim2D, 1, 1, 1)));
    assert!(type_images.contains(&(Dim::Dim2D, 0, 1, 2)));
    assert!(type_images.contains(&(Dim::Dim2D, 1, 1, 2)));

    let body_insts: Vec<_> = spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .collect();
    let fetch_insts: Vec<_> = body_insts
        .iter()
        .filter(|i| i.class.opcode == Op::ImageFetch)
        .collect();
    assert_eq!(fetch_insts.len(), 4);
    for inst in fetch_insts {
        assert_eq!(
            inst.operands.get(2),
            Some(&Operand::ImageOperands(ImageOperands::SAMPLE))
        );
    }

    let read_insts: Vec<_> = body_insts
        .iter()
        .filter(|i| i.class.opcode == Op::ImageRead)
        .collect();
    assert_eq!(read_insts.len(), 2);
    for inst in read_insts {
        assert_eq!(
            inst.operands.get(2),
            Some(&Operand::ImageOperands(ImageOperands::SAMPLE))
        );
    }

    let write_insts: Vec<_> = body_insts
        .iter()
        .filter(|i| i.class.opcode == Op::ImageWrite)
        .collect();
    assert_eq!(write_insts.len(), 4);
    for inst in write_insts {
        assert_eq!(
            inst.operands.get(3),
            Some(&Operand::ImageOperands(ImageOperands::SAMPLE))
        );
    }

    let zero_consts: Vec<u32> = spv
        .types_global_values
        .iter()
        .filter(|i| {
            i.class.opcode == Op::Constant && i.operands.first() == Some(&Operand::LiteralBit32(0))
        })
        .filter_map(|i| i.result_id)
        .collect();
    let texel_ptr_samples: Vec<u32> = body_insts
        .iter()
        .filter(|i| i.class.opcode == Op::ImageTexelPointer)
        .filter_map(|i| match i.operands.get(2) {
            Some(&Operand::IdRef(w)) => Some(w),
            _ => None,
        })
        .collect();
    assert_eq!(texel_ptr_samples.len(), 4);
    for sample_w in &texel_ptr_samples {
        assert!(!zero_consts.contains(sample_w));
    }
    assert_ne!(texel_ptr_samples[0], texel_ptr_samples[1]);
}

fn build_storage_msaa_module(inst: uvr_shader_core::IrInst) -> uvr_shader_core::IrModule {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let vec4_t = vec_ty(4, ScalarType::F32);
    single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        vec![fixed_binding(3, 0, ResourceKind::StorageTexture)],
        vec![
            val(0, u32_t, IrOp::Const { bits: 1 }),
            val(
                1,
                vec_ty(2, ScalarType::U32),
                IrOp::Construct {
                    elements: vec![ValueId(0); 2],
                },
            ),
            val(
                2,
                vec_ty(3, ScalarType::U32),
                IrOp::Construct {
                    elements: vec![ValueId(0); 3],
                },
            ),
            val(
                3,
                vec4_t,
                IrOp::Construct {
                    elements: vec![ValueId(0); 4],
                },
            ),
            inst,
            void_op(IrOp::Return),
        ],
    )
}

#[test]
fn rejects_storage_msaa_when_target_feature_is_absent() {
    let u32_t = IrType::Scalar(ScalarType::U32);
    let vec4_t = vec_ty(4, ScalarType::F32);
    let mut no_msaa = target_wave32_max();
    no_msaa
        .features
        .remove(LoweringFeatureFlags::STORAGE_IMAGE_MULTISAMPLE);

    let cases: [(&str, uvr_shader_core::IrInst); 4] = [
        (
            "storage load",
            val(
                4,
                vec4_t,
                IrOp::ImageLoad {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2Msaa,
                    coords: ValueId(1),
                    sample: Some(ValueId(0)),
                    lod: None,
                    coherent: false,
                },
            ),
        ),
        (
            "storage store",
            void_op(IrOp::ImageStore {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2MsaaArray,
                coords: ValueId(2),
                sample: Some(ValueId(0)),
                value: ValueId(3),
                predicate: None,
                coherent: false,
            }),
        ),
        (
            "storage atomic",
            val(
                4,
                u32_t,
                IrOp::ImageAtomic {
                    op: AtomicOp::Add,
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2MsaaArray,
                    coords: ValueId(2),
                    sample: Some(ValueId(0)),
                    value: ValueId(0),
                    predicate: None,
                },
            ),
        ),
        (
            "storage query",
            val(
                4,
                vec_ty(4, ScalarType::U32),
                IrOp::ImageQuerySize {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2Msaa,
                    lod: ValueId(0),
                },
            ),
        ),
    ];

    for (label, inst) in cases {
        let module = build_storage_msaa_module(inst);
        assert_eq!(
            emit_via_registry(&module, &no_msaa),
            Err(ShaderError::EmissionFailed {
                stage: ShaderStage::Compute,
                reason: EmissionErrorKind::UnsupportedOperation,
            }),
            "{label} must fail without STORAGE_IMAGE_MULTISAMPLE"
        );
    }
}
