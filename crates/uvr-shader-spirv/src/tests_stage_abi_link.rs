// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{BuiltIn, Capability, Decoration, Op};
use uvr_gfx_core::PixelFormat;
use uvr_shader_core::{
    BlockId, BuiltInKind, EmissionErrorKind, FragmentExecutionControl, InterpolationMode, IrBlock,
    IrModule, IrOp, IrType, LoweringFeatureFlags, LoweringProfile, RootArgumentLayout, ScalarType,
    ShaderError, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{
    decode_spirv_module, emit_via_registry, has_capability, target_wave32_max, val, void_op,
};
use crate::tests_stage_abi::{emit_with_profile, validate_spirv_vulkan13};

const U16_T: IrType = IrType::Scalar(ScalarType::U16);
const U32_T: IrType = IrType::Scalar(ScalarType::U32);
const F32_T: IrType = IrType::Scalar(ScalarType::F32);
const VEC4_U16: IrType = IrType::Vector {
    lanes: 4,
    scalar: ScalarType::U16,
};
const VEC4_F32: IrType = IrType::Vector {
    lanes: 4,
    scalar: ScalarType::F32,
};

#[test]
fn compressed_u16_fragment_outputs_emit_typed_float_uint_and_sint_unpacks() {
    let module = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, U16_T, IrOp::Const { bits: 0x3C00 }),
                val(
                    1,
                    VEC4_U16,
                    IrOp::Construct {
                        elements: vec![ValueId(0); 4],
                    },
                ),
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(1),
                    predicate: None,
                }),
                void_op(IrOp::StoreOutput {
                    location: 1,
                    value: ValueId(1),
                    predicate: None,
                }),
                void_op(IrOp::StoreOutput {
                    location: 2,
                    value: ValueId(1),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };

    for native_i16 in [true, false] {
        let mut target = target_wave32_max();
        if !native_i16 {
            target.features.remove(LoweringFeatureFlags::INT16);
            target.features.remove(LoweringFeatureFlags::FLOAT16);
        }
        let profile = LoweringProfile::from_target(target).with_render_target_formats(&[
            PixelFormat::Rgba16Float,
            PixelFormat::Rgba32Uint,
            PixelFormat::Rgba32Sint,
        ]);
        let words = emit_with_profile(&module, &profile);
        validate_spirv_vulkan13(&words);
        let spv = decode_spirv_module(&words);
        let body_ops: Vec<Op> = spv.functions[0]
            .blocks
            .iter()
            .flat_map(|b| b.instructions.iter().map(|i| i.class.opcode))
            .collect();
        assert!(body_ops.contains(&Op::ExtInst));
        if native_i16 {
            assert!(body_ops.contains(&Op::UConvert));
            assert!(body_ops.contains(&Op::SConvert));
        } else {
            assert!(body_ops.contains(&Op::BitFieldSExtract));
        }
    }
}

#[test]
fn draw_parameters_and_sample_rate_shading_respect_target_feature_flags() {
    let vs = IrModule {
        stage: ShaderStage::Vertex,
        hw_stage: ShaderStage::Vertex,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, U32_T, IrOp::LoadBuiltIn(BuiltInKind::VertexId)),
                val(1, F32_T, IrOp::Convert { value: ValueId(0) }),
                val(
                    2,
                    VEC4_F32,
                    IrOp::Construct {
                        elements: vec![ValueId(1); 4],
                    },
                ),
                void_op(IrOp::StoreBuiltIn {
                    kind: BuiltInKind::Position,
                    value: ValueId(2),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let mut no_draw_params = target_wave32_max();
    no_draw_params
        .features
        .remove(LoweringFeatureFlags::SHADER_DRAW_PARAMETERS);
    let Ok(vs_bin) = emit_via_registry(&vs, &no_draw_params) else {
        panic!("VS without DrawParameters must fall back cleanly");
    };
    validate_spirv_vulkan13(&vs_bin.words);
    let vs_spv = decode_spirv_module(&vs_bin.words);
    assert!(!has_capability(&vs_spv, Capability::DrawParameters));
    assert!(!vs_spv.annotations.iter().any(|a| {
        a.class.opcode == Op::Decorate
            && a.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn))
            && a.operands.get(2) == Some(&Operand::BuiltIn(BuiltIn::BaseVertex))
    }));

    let fs_sample = IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: RootArgumentLayout::default(),
        mesh: None,
        fragment_control: FragmentExecutionControl::default(),
        code_data: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    0,
                    VEC4_F32,
                    IrOp::LoadInput {
                        location: 0,
                        interpolation: InterpolationMode::SmoothSample,
                    },
                ),
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(0),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    };
    let mut no_sample_rate = target_wave32_max();
    no_sample_rate
        .features
        .remove(LoweringFeatureFlags::SAMPLE_RATE_SHADING);
    assert_eq!(
        emit_via_registry(&fs_sample, &no_sample_rate),
        Err(ShaderError::EmissionFailed {
            stage: ShaderStage::Fragment,
            reason: EmissionErrorKind::UnsupportedOperation,
        })
    );
}
