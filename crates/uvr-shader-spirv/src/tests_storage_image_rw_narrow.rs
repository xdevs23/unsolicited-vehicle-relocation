// SPDX-License-Identifier: MIT

use spirv::{Capability, Op};
use uvr_shader_core::{
    ImageDim, IrOp, IrType, LoweringFeatureFlags, ResourceRef, ScalarType, ValueId, WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_compute_audit::validate_spirv;
use crate::tests_storage_image::{U32_T, UVEC2_T, storage_compute_module};
use crate::tests_storage_image_rw::image_write_texel_def_ops;

#[test]
fn converts_16bit_image_store_texels_to_32bit_sampled_type() {
    let cases = [
        (ScalarType::F16, Op::FConvert),
        (ScalarType::U16, Op::UConvert),
        (ScalarType::I16, Op::SConvert),
    ];
    for (scalar, expected_op) in cases {
        let vec4_t = IrType::Vector { lanes: 4, scalar };
        let module = storage_compute_module(
            WaveSize::Wave32,
            32,
            0,
            vec![
                val(0, U32_T, IrOp::Const { bits: 0 }),
                val(
                    1,
                    UVEC2_T,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                val(2, IrType::Scalar(scalar), IrOp::Const { bits: 1 }),
                val(
                    3,
                    vec4_t,
                    IrOp::Construct {
                        elements: vec![ValueId(2); 4],
                    },
                ),
                void_op(IrOp::ImageStore {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    value: ValueId(3),
                    predicate: None,
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        );
        let Ok(bin) = emit_via_registry(&module, &target_wave32_max()) else {
            panic!("16-bit image store shader must emit");
        };
        validate_spirv(&bin.words);
        assert_eq!(image_write_texel_def_ops(&bin.words), vec![expected_op]);
    }
}

#[test]
fn lowers_16bit_image_store_texels_without_native_16bit_features() {
    let cases = [
        (ScalarType::F16, Op::CompositeConstruct),
        (ScalarType::U16, Op::BitwiseAnd),
        (ScalarType::I16, Op::BitFieldSExtract),
    ];
    let mut target = target_wave32_max();
    target.features = LoweringFeatureFlags::empty();
    for (scalar, expected_op) in cases {
        let vec4_t = IrType::Vector { lanes: 4, scalar };
        let module = storage_compute_module(
            WaveSize::Wave32,
            32,
            0,
            vec![
                val(0, U32_T, IrOp::Const { bits: 0 }),
                val(
                    1,
                    UVEC2_T,
                    IrOp::Construct {
                        elements: vec![ValueId(0), ValueId(0)],
                    },
                ),
                val(2, IrType::Scalar(scalar), IrOp::Const { bits: 1 }),
                val(
                    3,
                    vec4_t,
                    IrOp::Construct {
                        elements: vec![ValueId(2); 4],
                    },
                ),
                void_op(IrOp::ImageStore {
                    texture: ResourceRef::Binding(0),
                    dim: ImageDim::D2,
                    coords: ValueId(1),
                    sample: None,
                    value: ValueId(3),
                    predicate: None,
                    coherent: false,
                }),
                void_op(IrOp::Return),
            ],
        );
        let Ok(bin) = emit_via_registry(&module, &target) else {
            panic!("16-bit image store without native 16-bit types must emit");
        };
        validate_spirv(&bin.words);
        let spv = decode_spirv_module(&bin.words);
        assert!(!has_capability(&spv, Capability::Float16));
        assert!(!has_capability(&spv, Capability::Int16));
        assert_eq!(image_write_texel_def_ops(&bin.words), vec![expected_op]);
    }
}
