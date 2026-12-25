// SPDX-License-Identifier: MIT

use uvr_shader_core::{
    BlockId, EmissionErrorKind, ImageConstOffset, ImageDim, ImageOffset, ImageSampleLod,
    IrErrorKind, IrOp, IrType, ResourceKind, ResourceRef, ScalarType, ShaderError, ShaderStage,
    ValueId, WaveSize,
};

use crate::tests::{emit_via_registry, target_wave32_max, val, void_op};
use crate::tests_compute_audit::fixed_binding;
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
            coherent: false,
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
            coherent: false,
        },
        IrOp::ImageLoad {
            texture: ResourceRef::Binding(0),
            dim: ImageDim::D2,
            coords: ValueId(5),
            sample: Some(ValueId(1)),
            lod: None,
            coherent: false,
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
                coherent: false,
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
