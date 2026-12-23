// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use rspirv::dr::Operand;
use spirv::{Capability, Decoration, Op, Word};
use uvr_gfx_core::{GpuFeatureFlags, PipelineTier, PixelFormat, SubgroupControlFlags};
use uvr_shader_core::{
    BinaryOp, BlockId, InterpolationMode, IrBlock, IrModule, IrOp, IrType, LoweringObservation,
    LoweringProfile, PrecisionFlags, ScalarType, ShaderStage, UnaryOp, ValueId, WaveSize,
};

use crate::tests::{decode_spirv_module, has_capability, val, void_op};
use crate::tests_compute_audit::validate_spirv;
use crate::tests_profile_subgroup::{emit_profile_via_registry, simulated_caps, subgroup_caps};

fn relaxed_decorated_ids(words: &[u32]) -> BTreeSet<Word> {
    let spv = decode_spirv_module(words);
    spv.annotations
        .iter()
        .filter_map(|inst| {
            if inst.class.opcode == Op::Decorate
                && inst.operands.get(1) == Some(&Operand::Decoration(Decoration::RelaxedPrecision))
                && let Some(&Operand::IdRef(target)) = inst.operands.first()
            {
                Some(target)
            } else {
                None
            }
        })
        .collect()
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
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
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
fn validates_independent_fp16_int16_and_demote_capabilities() {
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
    validate_spirv(&full_bin.words);

    let fp16_only_caps = simulated_caps(sg, GpuFeatureFlags::SHADER_FLOAT16);
    let fp16_only = LoweringProfile::from_gpu_capabilities(&fp16_only_caps);
    let Ok(fp16_bin) = emit_profile_via_registry(&module, &fp16_only) else {
        panic!("fp16-only fragment must emit");
    };
    let fp16_spv = decode_spirv_module(&fp16_bin.words);
    assert!(has_capability(&fp16_spv, Capability::Float16));
    assert!(!has_capability(&fp16_spv, Capability::Int16));
    validate_spirv(&fp16_bin.words);

    let int16_only_caps = simulated_caps(sg, GpuFeatureFlags::SHADER_INT16);
    let int16_only = LoweringProfile::from_gpu_capabilities(&int16_only_caps);
    let Ok(int16_bin) = emit_profile_via_registry(&module, &int16_only) else {
        panic!("int16-only fragment must emit");
    };
    let int16_spv = decode_spirv_module(&int16_bin.words);
    assert!(!has_capability(&int16_spv, Capability::Float16));
    assert!(has_capability(&int16_spv, Capability::Int16));
    validate_spirv(&int16_bin.words);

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
    validate_spirv(&widened_bin.words);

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
    validate_spirv(&bare_bin.words);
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
        fragment_control: uvr_shader_core::FragmentExecutionControl::default(),
        code_data: None,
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
                val(1, f32_t, IrOp::Const { bits: 0x472A_E680 }),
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
                    IrOp::Unary {
                        op: UnaryOp::Fract,
                        value: ValueId(3),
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
fn validates_relaxed_precision_never_decorates_alu_and_honors_dual_src_blend_mask() {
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
    assert!(relaxed_decorated_ids(&strict_bin.words).is_empty());
    validate_spirv(&strict_bin.words);

    let rtvs = [PixelFormat::Rgba8UnormSrgb, PixelFormat::Rgba32Float];
    let relaxed = strict
        .for_tier(PipelineTier::Tier2Optimized)
        .with_render_target_formats(&rtvs);
    let Ok(relaxed_bin) = emit_profile_via_registry(&module, &relaxed) else {
        panic!("relaxed fragment must emit");
    };
    let relaxed_ids = relaxed_decorated_ids(&relaxed_bin.words);
    assert_eq!(relaxed_ids.len(), 2);
    let spv = decode_spirv_module(&relaxed_bin.words);
    for inst in spv.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
    {
        if matches!(inst.class.opcode, Op::FMul | Op::FSub | Op::ExtInst)
            && let Some(id) = inst.result_id
        {
            assert!(!relaxed_ids.contains(&id));
        }
    }
    validate_spirv(&relaxed_bin.words);

    let mut dual_src_rt0_8bit = strict;
    dual_src_rt0_8bit.target = dual_src_rt0_8bit.target.with_dual_src_blend(true);
    let dual_src_rt0_8bit = dual_src_rt0_8bit
        .with_render_target_formats(&[PixelFormat::Rgba8Unorm, PixelFormat::Rgba32Float]);
    let Ok(ds_8bit_bin) = emit_profile_via_registry(&module, &dual_src_rt0_8bit) else {
        panic!("dual-source 8-bit RT0 fragment must emit");
    };
    assert_eq!(relaxed_decorated_ids(&ds_8bit_bin.words).len(), 4);
    validate_spirv(&ds_8bit_bin.words);

    let mut dual_src_rt0_f32 = strict;
    dual_src_rt0_f32.target = dual_src_rt0_f32.target.with_dual_src_blend(true);
    let dual_src_rt0_f32 = dual_src_rt0_f32
        .with_render_target_formats(&[PixelFormat::Rgba32Float, PixelFormat::Rgba8Unorm]);
    let Ok(ds_f32_bin) = emit_profile_via_registry(&module, &dual_src_rt0_f32) else {
        panic!("dual-source f32 RT0 fragment must emit");
    };
    assert!(relaxed_decorated_ids(&ds_f32_bin.words).is_empty());
    validate_spirv(&ds_f32_bin.words);
}
