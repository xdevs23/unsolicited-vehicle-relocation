// SPDX-License-Identifier: MIT

use rspirv::dr::Operand;
use spirv::{Capability, Decoration, Op};
use uvr_gfx_core::{GpuFeatureFlags, PipelineTier, PixelFormat, SubgroupControlFlags};
use uvr_shader_core::{
    BinaryOp, BlockId, InterpolationMode, IrBlock, IrModule, IrOp, IrType, LoweringObservation,
    LoweringProfile, PrecisionFlags, ScalarType, ShaderStage, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, has_capability, val, void_op};
use crate::tests_profile_subgroup::{
    emit_profile_via_registry, simulated_caps, subgroup_caps, validate_spirv_vulkan13,
};

fn count_relaxed_precision_decorations(words: &[u32]) -> usize {
    let spv = decode_spirv_module(words);
    spv.annotations
        .iter()
        .filter(|inst| {
            inst.class.opcode == Op::Decorate
                && inst.operands.get(1) == Some(&Operand::Decoration(Decoration::RelaxedPrecision))
        })
        .count()
}

fn build_16bit_and_demote_fragment() -> IrModule {
    let f16_t = IrType::Scalar(ScalarType::F16);
    let i16_t = IrType::Scalar(ScalarType::I16);
    let u32_t = IrType::Scalar(ScalarType::U32);
    let f32_t = IrType::Scalar(ScalarType::F32);
    let half2_ty = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::F16,
    };
    let short2_ty = IrType::Vector {
        lanes: 2,
        scalar: ScalarType::I16,
    };
    let v4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(0, u32_t, IrOp::Const { bits: 0x3C00_3C00 }),
                val(1, half2_ty, IrOp::Bitcast { value: ValueId(0) }),
                val(
                    2,
                    f16_t,
                    IrOp::Extract {
                        vector: ValueId(1),
                        index: 0,
                    },
                ),
                val(
                    3,
                    f16_t,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(2),
                        rhs: ValueId(2),
                    },
                ),
                val(4, short2_ty, IrOp::Bitcast { value: ValueId(0) }),
                val(
                    5,
                    i16_t,
                    IrOp::Extract {
                        vector: ValueId(4),
                        index: 1,
                    },
                ),
                val(
                    6,
                    i16_t,
                    IrOp::Binary {
                        op: BinaryOp::Add,
                        lhs: ValueId(5),
                        rhs: ValueId(5),
                    },
                ),
                val(7, f32_t, IrOp::Convert { value: ValueId(3) }),
                val(8, f32_t, IrOp::Convert { value: ValueId(6) }),
                val(9, IrType::Scalar(ScalarType::Bool), IrOp::Const { bits: 0 }),
                void_op(IrOp::Demote {
                    predicate: Some(ValueId(9)),
                }),
                val(
                    10,
                    v4_f32,
                    IrOp::Construct {
                        elements: vec![ValueId(7), ValueId(8), ValueId(7), ValueId(8)],
                    },
                ),
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(10),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    }
}

#[test]
fn validates_fp16_int16_packed_and_demote_capabilities_strictly_honored() {
    let module = build_16bit_and_demote_fragment();
    let sg = subgroup_caps(32, Some(32), Some(32), SubgroupControlFlags::SIZE_CONTROL);

    let full_caps = simulated_caps(
        sg,
        GpuFeatureFlags::SHADER_FLOAT16
            | GpuFeatureFlags::SHADER_INT16
            | GpuFeatureFlags::SHADER_DEMOTE_TO_HELPER
            | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
            | GpuFeatureFlags::GPL_FAST_LINKING,
    );
    let full_profile = LoweringProfile::from_gpu_capabilities(&full_caps);
    let Ok(full_bin) = emit_profile_via_registry(&module, &full_profile) else {
        panic!("full fp16+int16+demote fragment must emit");
    };
    let full_spv = decode_spirv_module(&full_bin.words);
    assert!(has_capability(&full_spv, Capability::Float16));
    assert!(has_capability(&full_spv, Capability::Int16));
    assert!(has_capability(
        &full_spv,
        Capability::DemoteToHelperInvocation
    ));
    validate_spirv_vulkan13(&full_bin.words);

    let telemetry_widened = full_profile.adapt(&LoweringObservation::Native16BitTiming {
        native_16bit_nanos: 240_000,
        widened_32bit_nanos: 110_000,
    });
    let Ok(widened_bin) = emit_profile_via_registry(&module, &telemetry_widened) else {
        panic!("telemetry-widened fragment must emit");
    };
    let widened_spv = decode_spirv_module(&widened_bin.words);
    assert!(!has_capability(&widened_spv, Capability::Float16));
    assert!(!has_capability(&widened_spv, Capability::Int16));
    validate_spirv_vulkan13(&widened_bin.words);

    let mut no_packed = full_profile;
    no_packed
        .precision
        .flags
        .remove(PrecisionFlags::PACKED_16BIT_MATH);
    let Ok(no_packed_bin) = emit_profile_via_registry(&module, &no_packed) else {
        panic!("non-packed 16-bit fallback fragment must emit");
    };
    let no_packed_spv = decode_spirv_module(&no_packed_bin.words);
    assert!(!has_capability(&no_packed_spv, Capability::Float16));
    assert!(!has_capability(&no_packed_spv, Capability::Int16));
    validate_spirv_vulkan13(&no_packed_bin.words);

    let bare_caps = simulated_caps(sg, GpuFeatureFlags::empty());
    let mut forged = LoweringProfile::from_gpu_capabilities(&bare_caps);
    forged.precision.flags = PrecisionFlags::all();
    forged.control_flow.prefer_demote_to_helper = true;
    let Ok(bare_bin) = emit_profile_via_registry(&module, &forged) else {
        panic!("bare device fragment must sanitize and emit");
    };
    let bare_spv = decode_spirv_module(&bare_bin.words);
    assert!(!has_capability(&bare_spv, Capability::Float16));
    assert!(!has_capability(&bare_spv, Capability::Int16));
    assert!(!has_capability(
        &bare_spv,
        Capability::DemoteToHelperInvocation
    ));
    validate_spirv_vulkan13(&bare_bin.words);
}

fn build_dual_output_fragment() -> IrModule {
    let f32_t = IrType::Scalar(ScalarType::F32);
    let v4_f32 = IrType::Vector {
        lanes: 4,
        scalar: ScalarType::F32,
    };
    IrModule {
        stage: ShaderStage::Fragment,
        hw_stage: ShaderStage::Fragment,
        wave_size: WaveSize::Wave32,
        workgroup_size: [1, 1, 1],
        entry_block: BlockId(0),
        bindings: Vec::new(),
        root_argument_layout: uvr_shader_core::RootArgumentLayout::default(),
        mesh: None,
        blocks: vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                val(
                    0,
                    v4_f32,
                    IrOp::LoadInput {
                        location: 0,
                        interpolation: InterpolationMode::Smooth,
                    },
                ),
                val(1, f32_t, IrOp::Const { bits: 0x3F00_0000 }),
                val(
                    2,
                    f32_t,
                    IrOp::Extract {
                        vector: ValueId(0),
                        index: 0,
                    },
                ),
                val(
                    3,
                    f32_t,
                    IrOp::Binary {
                        op: BinaryOp::Mul,
                        lhs: ValueId(2),
                        rhs: ValueId(1),
                    },
                ),
                val(
                    4,
                    f32_t,
                    IrOp::Fma {
                        a: ValueId(3),
                        b: ValueId(1),
                        c: ValueId(1),
                    },
                ),
                val(
                    5,
                    v4_f32,
                    IrOp::Construct {
                        elements: vec![ValueId(4), ValueId(4), ValueId(4), ValueId(1)],
                    },
                ),
                val(
                    6,
                    v4_f32,
                    IrOp::Construct {
                        elements: vec![ValueId(2), ValueId(2), ValueId(2), ValueId(1)],
                    },
                ),
                void_op(IrOp::StoreOutput {
                    location: 0,
                    value: ValueId(5),
                    predicate: None,
                }),
                void_op(IrOp::StoreOutput {
                    location: 1,
                    value: ValueId(6),
                    predicate: None,
                }),
                void_op(IrOp::Return),
            ],
        }],
    }
}

#[test]
fn validates_tier1_vs_tier2_relaxed_8bit_fragment_precision() {
    let module = build_dual_output_fragment();

    let caps = simulated_caps(
        subgroup_caps(32, Some(32), Some(32), SubgroupControlFlags::SIZE_CONTROL),
        GpuFeatureFlags::SHADER_FLOAT16
            | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
            | GpuFeatureFlags::GPL_FAST_LINKING,
    );
    let strict = LoweringProfile::from_gpu_capabilities(&caps);
    let Ok(strict_bin) = emit_profile_via_registry(&module, &strict) else {
        panic!("strict fragment must emit");
    };
    assert_eq!(count_relaxed_precision_decorations(&strict_bin.words), 0);
    validate_spirv_vulkan13(&strict_bin.words);

    let rtvs = [PixelFormat::Rgba8UnormSrgb, PixelFormat::Rgba32Float];
    let tier1 = strict
        .for_tier(PipelineTier::Tier1FastLinked)
        .with_render_target_formats(&rtvs);
    let Ok(tier1_bin) = emit_profile_via_registry(&module, &tier1) else {
        panic!("tier1 relaxed fragment must emit");
    };
    assert_eq!(count_relaxed_precision_decorations(&tier1_bin.words), 2);
    validate_spirv_vulkan13(&tier1_bin.words);

    let tier2 = tier1.for_tier(PipelineTier::Tier2Optimized);
    let Ok(tier2_bin) = emit_profile_via_registry(&module, &tier2) else {
        panic!("tier2 register-pressure-aware fragment must emit");
    };
    assert_eq!(count_relaxed_precision_decorations(&tier2_bin.words), 4);
    validate_spirv_vulkan13(&tier2_bin.words);
}
