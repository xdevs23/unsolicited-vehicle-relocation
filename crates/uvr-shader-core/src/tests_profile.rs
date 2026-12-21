// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    GpuCapabilities, GpuFeatureFlags, PipelineStageMask, PipelineTier, PixelFormat, ShaderStage,
    SubgroupCapabilities, SubgroupControlFlags, SubgroupOperationFlags,
};

use crate::target::tests::make_caps;
use crate::{
    AdaptationGoal, BranchLoweringPolicy, FullSubgroupPolicy, LoopControlPolicy,
    LoweringObservation, LoweringProfile, ObservedProfileComparison, PolicyMeasurement,
    PrecisionFlags, PrecisionPolicy, ProfileDecodeError, RelaxedPrecisionMode,
    SelectLoweringPolicy, StageSubgroupWidth, WaveNarrowingPolicy,
};

fn build_caps(
    vendor_id: u32,
    device_id: u32,
    subgroup: SubgroupCapabilities,
    features: GpuFeatureFlags,
) -> GpuCapabilities {
    let mut caps = make_caps(features, 32);
    caps.device_name = format!("synthetic-device-{vendor_id:04x}-{device_id:04x}");
    caps.vendor_id = vendor_id;
    caps.device_id = device_id;
    caps.pipeline_cache_id.vendor_id = vendor_id;
    caps.pipeline_cache_id.device_id = device_id;
    caps.subgroup = subgroup;
    caps
}

fn dual_wave_subgroup() -> SubgroupCapabilities {
    SubgroupCapabilities {
        size: 32,
        min_size: Some(32),
        max_size: Some(64),
        max_compute_workgroup_subgroups: Some(64),
        supported_stages: PipelineStageMask::all(),
        required_size_stages: PipelineStageMask::COMPUTE | PipelineStageMask::FRAGMENT,
        quad_operations_in_all_stages: true,
        operations: SubgroupOperationFlags::all(),
        controls: SubgroupControlFlags::SIZE_CONTROL | SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS,
    }
}

#[test]
fn profile_derivation_ignores_vendor_and_device_ids_and_keeps_16bit_flags_independent() {
    let features = GpuFeatureFlags::SHADER_FLOAT16
        | GpuFeatureFlags::SHADER_INT16
        | GpuFeatureFlags::SHADER_DEMOTE_TO_HELPER
        | GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY
        | GpuFeatureFlags::GPL_FAST_LINKING;
    let caps_a = build_caps(0x1111, 0x2222, dual_wave_subgroup(), features);
    let caps_b = build_caps(0x3333, 0x4444, dual_wave_subgroup(), features);

    let prof_a = LoweringProfile::from_gpu_capabilities(&caps_a);
    let prof_b = LoweringProfile::from_gpu_capabilities(&caps_b);

    assert_eq!(prof_a, prof_b);
    assert_eq!(prof_a.encode_canonical(), prof_b.encode_canonical());
    assert_eq!(prof_a.pipeline_tier, PipelineTier::Tier1FastLinked);
    assert!(prof_a.precision.native_f16());
    assert!(prof_a.precision.native_i16());
    assert!(prof_a.control_flow.prefer_demote_to_helper);

    let fp16_only = LoweringProfile::from_gpu_capabilities(&build_caps(
        0,
        0,
        dual_wave_subgroup(),
        GpuFeatureFlags::SHADER_FLOAT16,
    ));
    assert!(fp16_only.precision.native_f16());
    assert!(!fp16_only.precision.native_i16());

    let i16_only = LoweringProfile::from_gpu_capabilities(&build_caps(
        0,
        0,
        dual_wave_subgroup(),
        GpuFeatureFlags::SHADER_INT16,
    ));
    assert!(!i16_only.precision.native_f16());
    assert!(i16_only.precision.native_i16());
}

#[test]
fn sanitization_clamps_unsupported_precision_demote_subgroup_and_contradictory_hints() {
    let fixed_wave32 = SubgroupCapabilities {
        size: 32,
        min_size: Some(32),
        max_size: Some(32),
        max_compute_workgroup_subgroups: Some(32),
        supported_stages: PipelineStageMask::COMPUTE,
        required_size_stages: PipelineStageMask::empty(),
        quad_operations_in_all_stages: false,
        operations: SubgroupOperationFlags::BASIC,
        controls: SubgroupControlFlags::empty(),
    };
    let caps = build_caps(0, 0, fixed_wave32, GpuFeatureFlags::empty());
    let mut profile = LoweringProfile::from_gpu_capabilities(&caps);
    assert_eq!(profile.pipeline_tier, PipelineTier::Tier1Monolithic);
    assert_eq!(
        profile.subgroup.wave_narrowing,
        WaveNarrowingPolicy::PreferNarrowing
    );
    assert_eq!(
        profile.subgroup.full_subgroups,
        FullSubgroupPolicy::AvoidUnlessRequired
    );

    profile.precision.flags = PrecisionFlags::all();
    profile.precision.relaxed_precision = RelaxedPrecisionMode::LowPrecisionFragmentOutputs;
    profile.precision.relaxed_fragment_output_mask = 0;
    profile.control_flow.prefer_demote_to_helper = true;
    profile.control_flow.branch_lowering = BranchLoweringPolicy::PreferPredicatedSelect;
    profile.control_flow.select_lowering = SelectLoweringPolicy::StructuredBranch;
    profile.subgroup.compute_width = StageSubgroupWidth::PreferWidth(64);
    profile.subgroup.fragment_width = StageSubgroupWidth::PreferWidth(32);
    profile.subgroup.full_subgroups = FullSubgroupPolicy::WhenDivisible;

    let clean = profile.sanitized();
    assert!(!clean.precision.native_f16());
    assert!(!clean.precision.native_i16());
    assert_eq!(
        clean.precision.relaxed_precision,
        RelaxedPrecisionMode::Strict
    );
    assert!(!clean.control_flow.prefer_demote_to_helper);
    assert_eq!(
        clean.control_flow.branch_lowering,
        BranchLoweringPolicy::PreferStructuredBranch
    );
    assert_eq!(
        clean.control_flow.select_lowering,
        SelectLoweringPolicy::StructuredBranch
    );
    assert_eq!(clean.subgroup.compute_width, StageSubgroupWidth::Auto);
    assert_eq!(clean.subgroup.fragment_width, StageSubgroupWidth::Auto);
    assert_eq!(
        clean.subgroup.full_subgroups,
        FullSubgroupPolicy::AvoidUnlessRequired
    );
}

#[test]
fn render_target_formats_and_tier_transitions_preserve_adapted_policies() {
    let caps = build_caps(
        0,
        0,
        dual_wave_subgroup(),
        GpuFeatureFlags::SHADER_FLOAT16 | GpuFeatureFlags::SHADER_INT16,
    );
    let base = LoweringProfile::from_gpu_capabilities(&caps);
    let mask = PrecisionPolicy::relaxed_mask_from_render_targets(&[
        PixelFormat::Rgba8UnormSrgb,
        PixelFormat::Rgba16Float,
        PixelFormat::Bgra8Unorm,
        PixelFormat::Rgba32Float,
    ]);
    assert_eq!(mask, 0b0101);

    let adapted = base.adapt(&LoweringObservation::BranchPolicyTiming {
        predicated_nanos: 210_000,
        structured_branch_nanos: 120_000,
    });
    let tier1 = adapted
        .for_tier(PipelineTier::Tier1FastLinked)
        .with_render_target_formats(&[PixelFormat::Rgba8Unorm, PixelFormat::Rgba32Float]);
    assert_eq!(
        tier1.control_flow.loop_control,
        LoopControlPolicy::DontUnroll
    );
    assert_eq!(
        tier1.control_flow.branch_lowering,
        BranchLoweringPolicy::PreferStructuredBranch
    );
    assert_eq!(
        tier1.control_flow.select_lowering,
        SelectLoweringPolicy::StructuredBranch
    );
    assert_eq!(tier1.precision.relaxed_fragment_output_mask, 0b0001);
    assert_eq!(
        tier1.precision.relaxed_precision,
        RelaxedPrecisionMode::LowPrecisionFragmentOutputs
    );

    let tier2 = tier1.for_tier(PipelineTier::Tier2Optimized);
    assert_eq!(
        tier2.control_flow.loop_control,
        LoopControlPolicy::DriverDefault
    );
    assert_eq!(
        tier2.control_flow.branch_lowering,
        BranchLoweringPolicy::PreferStructuredBranch
    );
    assert_eq!(
        tier2.control_flow.select_lowering,
        SelectLoweringPolicy::StructuredBranch
    );
    assert_eq!(
        tier2.precision.relaxed_precision,
        RelaxedPrecisionMode::LowPrecisionFragmentOutputs
    );

    let hdr_pipeline = adapted.with_render_target_formats(&[PixelFormat::Rgba16Float]);
    assert_eq!(hdr_pipeline.precision.relaxed_fragment_output_mask, 0);
    assert_eq!(
        hdr_pipeline.precision.relaxed_precision,
        RelaxedPrecisionMode::Strict
    );
}

#[test]
fn telemetry_observations_adapt_policies_and_reset_narrowing_on_wave64_win() {
    let caps = build_caps(
        0,
        0,
        dual_wave_subgroup(),
        GpuFeatureFlags::SHADER_FLOAT16 | GpuFeatureFlags::SHADER_INT16,
    );
    let base = LoweringProfile::from_gpu_capabilities(&caps);
    let adapted = base.adapt_all(&[
        LoweringObservation::SubgroupStageTiming {
            stage: ShaderStage::Compute,
            preferred_width: 32,
            alternate_width: 64,
            preferred_nanos: 120_000,
            alternate_nanos: 185_000,
        },
        LoweringObservation::BranchPolicyTiming {
            predicated_nanos: 210_000,
            structured_branch_nanos: 140_000,
        },
        LoweringObservation::FullSubgroupTiming {
            full_subgroups_nanos: 190_000,
            unconstrained_nanos: 150_000,
        },
        LoweringObservation::Native16BitTiming {
            native_16bit_nanos: 200_000,
            widened_32bit_nanos: 130_000,
        },
        LoweringObservation::LoopUnrollCompileTiming {
            dont_unroll_compile_nanos: 400_000,
            default_compile_nanos: 1_200_000,
            goal: AdaptationGoal::MinimizeCompileLatency,
        },
    ]);

    assert_eq!(
        adapted.subgroup.compute_width,
        StageSubgroupWidth::PreferWidth(32)
    );
    assert_eq!(
        adapted.subgroup.wave_narrowing,
        WaveNarrowingPolicy::PreferNarrowing
    );
    assert_eq!(
        adapted.subgroup.full_subgroups,
        FullSubgroupPolicy::AvoidUnlessRequired
    );
    assert_eq!(
        adapted.control_flow.branch_lowering,
        BranchLoweringPolicy::PreferStructuredBranch
    );
    assert_eq!(
        adapted.control_flow.select_lowering,
        SelectLoweringPolicy::StructuredBranch
    );
    assert_eq!(
        adapted.control_flow.loop_control,
        LoopControlPolicy::DontUnroll
    );
    assert!(!adapted.precision.native_f16());
    assert!(!adapted.precision.native_i16());

    let wave64_won = adapted.adapt(&LoweringObservation::SubgroupStageTiming {
        stage: ShaderStage::Compute,
        preferred_width: 64,
        alternate_width: 32,
        preferred_nanos: 100_000,
        alternate_nanos: 150_000,
    });
    assert_eq!(
        wave64_won.subgroup.compute_width,
        StageSubgroupWidth::PreferWidth(64)
    );
    assert_eq!(
        wave64_won.subgroup.wave_narrowing,
        WaveNarrowingPolicy::NativeFirst
    );

    let after_spill =
        adapted.adapt(&LoweringObservation::RegisterPressureObserved { spilling: true });
    assert_eq!(
        after_spill.precision.relaxed_precision,
        RelaxedPrecisionMode::Strict
    );
    assert!(after_spill.precision.native_f16());
    assert!(after_spill.precision.native_i16());
}

#[test]
fn select_winner_honors_execution_and_compile_goals() {
    let caps = build_caps(
        0,
        0,
        dual_wave_subgroup(),
        GpuFeatureFlags::SHADER_FLOAT16 | GpuFeatureFlags::SHADER_INT16,
    );
    let base = LoweringProfile::from_gpu_capabilities(&caps);
    let adapted = base.adapt(&LoweringObservation::BranchPolicyTiming {
        predicated_nanos: 210_000,
        structured_branch_nanos: 140_000,
    });

    let winner = LoweringProfile::select_winner(&ObservedProfileComparison {
        baseline: base,
        baseline_metrics: PolicyMeasurement {
            compile_nanos: 500_000,
            execution_nanos: Some(200_000),
            spilled_registers: true,
        },
        candidate: adapted,
        candidate_metrics: PolicyMeasurement {
            compile_nanos: 900_000,
            execution_nanos: Some(140_000),
            spilled_registers: false,
        },
        goal: AdaptationGoal::MinimizeExecutionTime,
    });
    assert_eq!(winner, adapted);

    let compile_winner = LoweringProfile::select_winner(&ObservedProfileComparison {
        baseline: base,
        baseline_metrics: PolicyMeasurement {
            compile_nanos: 500_000,
            execution_nanos: Some(200_000),
            spilled_registers: true,
        },
        candidate: adapted,
        candidate_metrics: PolicyMeasurement {
            compile_nanos: 900_000,
            execution_nanos: Some(140_000),
            spilled_registers: false,
        },
        goal: AdaptationGoal::MinimizeCompileLatency,
    });
    assert_eq!(compile_winner, base);
}

#[test]
fn canonical_encoding_round_trips_and_reports_typed_decode_errors() {
    let caps = build_caps(
        0,
        0,
        dual_wave_subgroup(),
        GpuFeatureFlags::SHADER_FLOAT16
            | GpuFeatureFlags::SHADER_INT16
            | GpuFeatureFlags::SHADER_DEMOTE_TO_HELPER,
    );
    let base = LoweringProfile::from_gpu_capabilities(&caps);
    let bytes = base.encode_canonical();
    assert_eq!(LoweringProfile::decode_canonical(&bytes), Ok(base));

    let mut streamed = Vec::new();
    base.write_fingerprint_bytes(&mut |chunk| streamed.extend_from_slice(chunk));
    assert_eq!(streamed, bytes);

    assert_eq!(
        LoweringProfile::decode_canonical(b"BADMAGIC"),
        Err(ProfileDecodeError::InvalidMagic)
    );
    assert!(matches!(
        LoweringProfile::decode_canonical(&bytes[..bytes.len() - 1]),
        Err(ProfileDecodeError::UnexpectedEof { .. })
    ));
    let mut with_trailing = bytes.clone();
    with_trailing.push(0);
    assert_eq!(
        LoweringProfile::decode_canonical(&with_trailing),
        Err(ProfileDecodeError::TrailingBytes { remaining: 1 })
    );
    let mut bad_tier = bytes.clone();
    if let Some(last) = bad_tier.last_mut() {
        *last = 99;
    }
    assert!(matches!(
        LoweringProfile::decode_canonical(&bad_tier),
        Err(ProfileDecodeError::InvalidPolicyTag { tag: 99, .. })
    ));

    let variants = [
        base.for_tier(PipelineTier::Tier2Optimized),
        base.with_render_target_formats(&[PixelFormat::Rgba8Unorm]),
        base.adapt(&LoweringObservation::BranchPolicyTiming {
            predicated_nanos: 200,
            structured_branch_nanos: 100,
        }),
        base.adapt(&LoweringObservation::SubgroupStageTiming {
            stage: ShaderStage::Compute,
            preferred_width: 64,
            alternate_width: 32,
            preferred_nanos: 100,
            alternate_nanos: 200,
        }),
    ];
    for variant in variants {
        let encoded = variant.encode_canonical();
        assert_ne!(encoded, bytes);
        assert_eq!(LoweringProfile::decode_canonical(&encoded), Ok(variant));
    }
}
