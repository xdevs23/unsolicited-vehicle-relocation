// SPDX-License-Identifier: MIT

use spirv::Op;
use uvr_shader_core::{
    BlockId, EmissionErrorKind, ImageConstOffset, ImageDim, ImageOffset, ImageSampleLod,
    IrErrorKind, IrOp, IrType, ResourceKind, ResourceRef, ScalarType, ShaderError, ShaderStage,
    ValueId, WaveSize,
};

use crate::tests::{emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::{collect_body_ops, fixed_binding, validate_spirv};
use crate::tests_image_dim::{sample_op, single_block_module, vec_ty};

fn build_rejected_image_op_module(op: IrOp) -> uvr_shader_core::IrModule {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let i32_t = IrType::Scalar(ScalarType::I32);
    single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        vec![
            fixed_binding(1, 0, ResourceKind::SampledTexture),
            fixed_binding(2, 0, ResourceKind::Sampler),
        ],
        vec![
            val(0, f32_t, IrOp::Const { bits: 0 }),
            val(1, u32_t, IrOp::Const { bits: 0 }),
            val(2, i32_t, IrOp::Const { bits: 0 }),
            val(
                3,
                vec_ty(2, ScalarType::F32),
                IrOp::Construct {
                    elements: vec![ValueId(0); 2],
                },
            ),
            val(
                4,
                vec_ty(3, ScalarType::F32),
                IrOp::Construct {
                    elements: vec![ValueId(0); 3],
                },
            ),
            val(
                5,
                vec_ty(2, ScalarType::U32),
                IrOp::Construct {
                    elements: vec![ValueId(1); 2],
                },
            ),
            val(
                6,
                vec_ty(3, ScalarType::U32),
                IrOp::Construct {
                    elements: vec![ValueId(1); 3],
                },
            ),
            val(
                7,
                vec_ty(2, ScalarType::I32),
                IrOp::Construct {
                    elements: vec![ValueId(2); 2],
                },
            ),
            val(8, vec_ty(4, ScalarType::F32), op),
            void_op(IrOp::Return),
        ],
    )
}

#[test]
fn rejects_illegal_image_dim_combinations_in_spirv_emitter() {
    let rejected_ops = [
        sample_op(
            0,
            ImageDim::Cube,
            ValueId(4),
            ImageSampleLod::Explicit(ValueId(0)),
            Some(ImageConstOffset::D2([1, -1])),
        ),
        sample_op(
            0,
            ImageDim::D3,
            ValueId(4),
            ImageSampleLod::Explicit(ValueId(0)),
            Some(ImageConstOffset::D2([1, -1])),
        ),
        sample_op(
            0,
            ImageDim::D1,
            ValueId(0),
            ImageSampleLod::Explicit(ValueId(0)),
            Some(ImageConstOffset::D1(8)),
        ),
        sample_op(
            0,
            ImageDim::Cube,
            ValueId(4),
            ImageSampleLod::Grad {
                dx: ValueId(3),
                dy: ValueId(3),
            },
            None,
        ),
        sample_op(
            0,
            ImageDim::D2,
            ValueId(3),
            ImageSampleLod::Grad {
                dx: ValueId(4),
                dy: ValueId(4),
            },
            None,
        ),
        sample_op(
            0,
            ImageDim::D2Msaa,
            ValueId(3),
            ImageSampleLod::Explicit(ValueId(0)),
            None,
        ),
        IrOp::ImageGather {
            texture: ResourceRef::Binding(0),
            sampler: uvr_shader_core::SamplerRef::Binding(0),
            dim: ImageDim::Cube,
            coords: ValueId(4),
            component: 0,
            dref: None,
            offset: ImageOffset::Const([1, -1]),
        },
        IrOp::ImageGather {
            texture: ResourceRef::Binding(0),
            sampler: uvr_shader_core::SamplerRef::Binding(0),
            dim: ImageDim::Cube,
            coords: ValueId(4),
            component: 0,
            dref: None,
            offset: ImageOffset::Dynamic(ValueId(7)),
        },
        IrOp::ImageGather {
            texture: ResourceRef::Binding(0),
            sampler: uvr_shader_core::SamplerRef::Binding(0),
            dim: ImageDim::D1Array,
            coords: ValueId(3),
            component: 0,
            dref: None,
            offset: ImageOffset::None,
        },
        IrOp::ImageLoad {
            texture: ResourceRef::Binding(0),
            dim: ImageDim::Cube,
            coords: ValueId(6),
            sample: None,
            lod: None,
        },
    ];

    for op in rejected_ops {
        let module = build_rejected_image_op_module(op);
        assert_eq!(
            emit_via_registry(&module, &target_wave32_max()),
            Err(ShaderError::EmissionFailed {
                stage: ShaderStage::Compute,
                reason: EmissionErrorKind::UnsupportedOperation,
            })
        );
    }
}

#[test]
fn rejects_invalid_image_ir_coords_and_sample() {
    let bad_single_ops = [
        sample_op(
            0,
            ImageDim::D2,
            ValueId(4),
            ImageSampleLod::Explicit(ValueId(0)),
            None,
        ),
        IrOp::ImageLoad {
            texture: ResourceRef::Binding(0),
            dim: ImageDim::D2Msaa,
            coords: ValueId(5),
            sample: None,
            lod: None,
        },
        IrOp::ImageLoad {
            texture: ResourceRef::Binding(0),
            dim: ImageDim::D2,
            coords: ValueId(5),
            sample: Some(ValueId(1)),
            lod: None,
        },
    ];
    for op in bad_single_ops {
        let module = build_rejected_image_op_module(op);
        assert_eq!(
            emit_via_registry(&module, &target_wave32_max()),
            Err(ShaderError::InvalidIr {
                block: BlockId(0),
                reason: IrErrorKind::TypeMismatch,
            })
        );
    }
}

#[test]
fn rejects_conflicting_image_dims_on_same_binding() {
    let conflict_pairs: [(IrOp, IrOp); 4] = [
        (
            sample_op(
                0,
                ImageDim::D2,
                ValueId(3),
                ImageSampleLod::Explicit(ValueId(0)),
                None,
            ),
            sample_op(
                0,
                ImageDim::D2Array,
                ValueId(4),
                ImageSampleLod::Explicit(ValueId(0)),
                None,
            ),
        ),
        (
            sample_op(
                0,
                ImageDim::D2,
                ValueId(3),
                ImageSampleLod::Explicit(ValueId(0)),
                None,
            ),
            IrOp::ImageLoad {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2Array,
                coords: ValueId(6),
                sample: None,
                lod: None,
            },
        ),
        (
            sample_op(
                0,
                ImageDim::D2,
                ValueId(3),
                ImageSampleLod::Explicit(ValueId(0)),
                None,
            ),
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D3,
                lod: ValueId(1),
            },
        ),
        (
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                lod: ValueId(1),
            },
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2Array,
                lod: ValueId(1),
            },
        ),
    ];
    for (op_a, op_b) in conflict_pairs {
        let mut module = build_rejected_image_op_module(op_a);
        let ret = module.blocks[0].instructions.pop();
        module.blocks[0]
            .instructions
            .push(val(9, vec_ty(4, ScalarType::F32), op_b));
        if let Some(r) = ret {
            module.blocks[0].instructions.push(r);
        }
        assert_eq!(
            emit_via_registry(&module, &target_wave32_max()),
            Err(ShaderError::InvalidIr {
                block: BlockId(0),
                reason: IrErrorKind::TypeMismatch,
            })
        );
    }
}

fn dual_binding_zero_prelude(
    storage_dim: ImageDim,
    storage_coords: ValueId,
) -> Vec<uvr_shader_core::IrInst> {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let color_ty = vec_ty(4, ScalarType::F32);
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
            vec_ty(3, ScalarType::U32),
            IrOp::Construct {
                elements: vec![ValueId(1); 3],
            },
        ),
        val(
            5,
            color_ty,
            sample_op(
                0,
                ImageDim::D2,
                ValueId(2),
                ImageSampleLod::Explicit(ValueId(0)),
                None,
            ),
        ),
        void_op(IrOp::ImageStore {
            texture: ResourceRef::Binding(0),
            dim: storage_dim,
            coords: storage_coords,
            sample: None,
            value: ValueId(5),
            predicate: None,
        }),
    ]
}

fn dual_binding_zero_instructions() -> Vec<uvr_shader_core::IrInst> {
    let color_ty = vec_ty(4, ScalarType::F32);
    let size_ty = vec_ty(4, ScalarType::U32);
    let mut insts = dual_binding_zero_prelude(ImageDim::D2Array, ValueId(4));
    insts.extend([
        val(
            6,
            color_ty,
            IrOp::ImageLoad {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2Array,
                coords: ValueId(4),
                sample: None,
                lod: None,
            },
        ),
        val(
            7,
            color_ty,
            IrOp::ImageLoad {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(3),
                sample: None,
                lod: None,
            },
        ),
        val(
            8,
            size_ty,
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2Array,
                lod: ValueId(1),
            },
        ),
        val(
            9,
            size_ty,
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                lod: ValueId(1),
            },
        ),
        void_op(IrOp::Return),
    ]);
    insts
}

#[test]
fn disambiguates_image_load_and_query_when_sampled_and_storage_share_binding_with_different_dims() {
    let base_bindings = vec![
        fixed_binding(1, 0, ResourceKind::SampledTexture),
        fixed_binding(2, 0, ResourceKind::Sampler),
        fixed_binding(3, 0, ResourceKind::StorageTexture),
    ];
    let base_insts = dual_binding_zero_instructions();
    let module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        base_bindings.clone(),
        base_insts.clone(),
    );
    let bin = match emit_via_registry(&module, &target_wave32_max()) {
        Ok(b) => b,
        Err(err) => panic!("expected dual sampled/storage binding 0 to emit cleanly, got {err}"),
    };
    let ops = collect_body_ops(&bin.words);
    assert!(ops.contains(&Op::ImageFetch));
    assert!(ops.contains(&Op::ImageRead));
    assert!(ops.contains(&Op::ImageQuerySizeLod));
    assert!(ops.contains(&Op::ImageQuerySize));
    validate_spirv(&bin.words);

    let mut bad_insts = base_insts;
    let ret = bad_insts.pop();
    bad_insts.push(val(
        10,
        vec_ty(4, ScalarType::U32),
        IrOp::ImageQuerySize {
            texture: ResourceRef::Binding(0),
            dim: ImageDim::D3,
            lod: ValueId(1),
        },
    ));
    if let Some(r) = ret {
        bad_insts.push(r);
    }
    let bad_module = single_block_module(
        ShaderStage::Compute,
        WaveSize::Wave32,
        base_bindings,
        bad_insts,
    );
    assert_eq!(
        emit_via_registry(&bad_module, &target_wave32_max()),
        Err(ShaderError::InvalidIr {
            block: BlockId(0),
            reason: IrErrorKind::TypeMismatch,
        })
    );
}

#[test]
fn rejects_ambiguous_image_load_and_query_when_sampled_and_storage_share_binding_and_dim() {
    let bindings = vec![
        fixed_binding(1, 0, ResourceKind::SampledTexture),
        fixed_binding(2, 0, ResourceKind::Sampler),
        fixed_binding(3, 0, ResourceKind::StorageTexture),
    ];
    let base = dual_binding_zero_prelude(ImageDim::D2, ValueId(3));
    let ambiguous_ops = [
        val(
            6,
            vec_ty(4, ScalarType::F32),
            IrOp::ImageLoad {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                coords: ValueId(3),
                sample: None,
                lod: None,
            },
        ),
        val(
            6,
            vec_ty(4, ScalarType::U32),
            IrOp::ImageQuerySize {
                texture: ResourceRef::Binding(0),
                dim: ImageDim::D2,
                lod: ValueId(1),
            },
        ),
    ];
    for extra in ambiguous_ops {
        let mut insts = base.clone();
        insts.push(extra);
        insts.push(void_op(IrOp::Return));
        let module = single_block_module(
            ShaderStage::Compute,
            WaveSize::Wave32,
            bindings.clone(),
            insts,
        );
        assert_eq!(
            emit_via_registry(&module, &target_wave32_max()),
            Err(ShaderError::InvalidIr {
                block: BlockId(0),
                reason: IrErrorKind::TypeMismatch,
            })
        );
    }
}
