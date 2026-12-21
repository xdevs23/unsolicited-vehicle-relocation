// SPDX-License-Identifier: MIT

use uvr_gfx_core::{GpuCapabilities, PipelineTier, PixelFormat, ShaderStage};

use crate::profile_codec::{decode_profile, encode_profile};
pub use crate::profile_policies::{
    BranchLoweringPolicy, ControlFlowPolicy, FullSubgroupPolicy, LoopControlPolicy, PrecisionFlags,
    PrecisionPolicy, RelaxedPrecisionMode, SelectLoweringPolicy, StageSubgroupWidth,
    SubgroupPolicy, WaveNarrowingPolicy, is_low_precision_render_target,
};
use crate::target::LoweringTarget;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PolicyMeasurement {
    pub compile_nanos: u64,
    pub execution_nanos: Option<u64>,
    pub spilled_registers: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdaptationGoal {
    MinimizeCompileLatency,
    MinimizeExecutionTime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObservedProfileComparison {
    pub baseline: LoweringProfile,
    pub baseline_metrics: PolicyMeasurement,
    pub candidate: LoweringProfile,
    pub candidate_metrics: PolicyMeasurement,
    pub goal: AdaptationGoal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoweringObservation {
    RenderTargetFormats {
        relaxed_output_mask: u8,
    },
    SubgroupStageTiming {
        stage: ShaderStage,
        preferred_width: u32,
        alternate_width: u32,
        preferred_nanos: u64,
        alternate_nanos: u64,
    },
    BranchPolicyTiming {
        predicated_nanos: u64,
        structured_branch_nanos: u64,
    },
    LoopUnrollCompileTiming {
        dont_unroll_compile_nanos: u64,
        default_compile_nanos: u64,
        goal: AdaptationGoal,
    },
    RegisterPressureObserved {
        spilling: bool,
    },
    FullSubgroupTiming {
        full_subgroups_nanos: u64,
        unconstrained_nanos: u64,
    },
    Native16BitTiming {
        native_16bit_nanos: u64,
        widened_32bit_nanos: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LoweringProfile {
    pub target: LoweringTarget,
    pub precision: PrecisionPolicy,
    pub subgroup: SubgroupPolicy,
    pub control_flow: ControlFlowPolicy,
    pub pipeline_tier: PipelineTier,
}

impl LoweringProfile {
    #[must_use]
    pub fn from_gpu_capabilities(caps: &GpuCapabilities) -> Self {
        Self::from_target(LoweringTarget::from_gpu_capabilities(caps))
    }

    #[must_use]
    pub const fn from_target(target: LoweringTarget) -> Self {
        let pipeline_tier =
            if target.supports_graphics_pipeline_library() && target.supports_gpl_fast_linking() {
                PipelineTier::Tier1FastLinked
            } else {
                PipelineTier::Tier1Monolithic
            };
        Self {
            precision: PrecisionPolicy::from_target(&target),
            subgroup: SubgroupPolicy::from_target(&target),
            control_flow: ControlFlowPolicy::from_target(&target),
            pipeline_tier,
            target,
        }
    }

    #[must_use]
    pub const fn sanitized(&self) -> Self {
        Self {
            target: self.target,
            precision: self.precision.sanitized_for(&self.target),
            subgroup: self.subgroup.sanitized_for(&self.target),
            control_flow: self.control_flow.sanitized_for(&self.target),
            pipeline_tier: self.pipeline_tier,
        }
    }

    #[must_use]
    pub const fn for_tier(&self, tier: PipelineTier) -> Self {
        let mut next = self.sanitized();
        next.pipeline_tier = tier;
        match tier {
            PipelineTier::Tier1FastLinked | PipelineTier::Tier1Monolithic => {
                next.control_flow.loop_control = LoopControlPolicy::DontUnroll;
                next.control_flow.branch_lowering = BranchLoweringPolicy::DriverDefault;
                next.control_flow.select_lowering = SelectLoweringPolicy::PredicatedSelect;
                next.precision.relaxed_precision =
                    if next.precision.relaxed_fragment_output_mask != 0 {
                        RelaxedPrecisionMode::FragmentOutputs
                    } else {
                        RelaxedPrecisionMode::Strict
                    };
            }
            PipelineTier::Tier2Optimized => {
                next.control_flow.loop_control = LoopControlPolicy::DriverDefault;
                next.precision.relaxed_precision =
                    if next.precision.relaxed_fragment_output_mask != 0 {
                        RelaxedPrecisionMode::RegisterPressureAware
                    } else {
                        RelaxedPrecisionMode::Strict
                    };
            }
        }
        next.sanitized()
    }

    #[must_use]
    pub fn with_render_target_formats(&self, formats: &[PixelFormat]) -> Self {
        let mask = PrecisionPolicy::relaxed_mask_from_render_targets(formats);
        self.adapt(&LoweringObservation::RenderTargetFormats {
            relaxed_output_mask: mask,
        })
    }

    #[must_use]
    pub fn adapt(&self, observation: &LoweringObservation) -> Self {
        let mut next = self.sanitized();
        match *observation {
            LoweringObservation::RenderTargetFormats {
                relaxed_output_mask,
            } => {
                next.precision.relaxed_fragment_output_mask = relaxed_output_mask;
                next.precision.relaxed_precision = if relaxed_output_mask == 0 {
                    RelaxedPrecisionMode::Strict
                } else if next.pipeline_tier == PipelineTier::Tier2Optimized {
                    RelaxedPrecisionMode::RegisterPressureAware
                } else {
                    RelaxedPrecisionMode::FragmentOutputs
                };
            }
            LoweringObservation::SubgroupStageTiming {
                stage,
                preferred_width,
                alternate_width,
                preferred_nanos,
                alternate_nanos,
            } => {
                let winner = if preferred_nanos <= alternate_nanos {
                    preferred_width
                } else {
                    alternate_width
                };
                if next.target.supports_required_subgroup_size(stage, winner) {
                    next.subgroup = next
                        .subgroup
                        .with_stage_width(stage, StageSubgroupWidth::PreferWidth(winner));
                    if winner == 32 && next.target.supports_wave64() {
                        next.subgroup.wave_narrowing = WaveNarrowingPolicy::PreferNarrowing;
                    }
                }
            }
            LoweringObservation::BranchPolicyTiming {
                predicated_nanos,
                structured_branch_nanos,
            } => {
                if structured_branch_nanos < predicated_nanos {
                    next.control_flow.branch_lowering =
                        BranchLoweringPolicy::PreferStructuredBranch;
                    next.control_flow.select_lowering = SelectLoweringPolicy::StructuredBranch;
                } else {
                    next.control_flow.branch_lowering =
                        BranchLoweringPolicy::PreferPredicatedSelect;
                    next.control_flow.select_lowering = SelectLoweringPolicy::PredicatedSelect;
                }
            }
            LoweringObservation::LoopUnrollCompileTiming {
                dont_unroll_compile_nanos,
                default_compile_nanos,
                goal,
            } => {
                next.control_flow.loop_control = match goal {
                    AdaptationGoal::MinimizeCompileLatency
                        if dont_unroll_compile_nanos < default_compile_nanos =>
                    {
                        LoopControlPolicy::DontUnroll
                    }
                    AdaptationGoal::MinimizeCompileLatency
                    | AdaptationGoal::MinimizeExecutionTime => LoopControlPolicy::DriverDefault,
                };
            }
            LoweringObservation::RegisterPressureObserved { spilling } => {
                if spilling {
                    next.precision.relaxed_precision = RelaxedPrecisionMode::RegisterPressureAware;
                    next.precision.flags = PrecisionPolicy::from_target(&next.target).flags;
                }
            }
            LoweringObservation::FullSubgroupTiming {
                full_subgroups_nanos,
                unconstrained_nanos,
            } => {
                next.subgroup.full_subgroups = if full_subgroups_nanos <= unconstrained_nanos {
                    FullSubgroupPolicy::WhenDivisible
                } else {
                    FullSubgroupPolicy::AvoidUnlessRequired
                };
            }
            LoweringObservation::Native16BitTiming {
                native_16bit_nanos,
                widened_32bit_nanos,
            } => {
                if native_16bit_nanos <= widened_32bit_nanos {
                    next.precision.flags = PrecisionPolicy::from_target(&next.target).flags;
                } else {
                    next.precision.flags.remove(
                        PrecisionFlags::NATIVE_F16
                            | PrecisionFlags::NATIVE_I16
                            | PrecisionFlags::PACKED_16BIT_MATH,
                    );
                }
            }
        }
        next.sanitized()
    }

    #[must_use]
    pub fn adapt_all(&self, observations: &[LoweringObservation]) -> Self {
        observations
            .iter()
            .fold(self.sanitized(), |acc, obs| acc.adapt(obs))
    }

    #[must_use]
    pub const fn select_winner(cmp: &ObservedProfileComparison) -> Self {
        let candidate_wins = match cmp.goal {
            AdaptationGoal::MinimizeCompileLatency => {
                cmp.candidate_metrics.compile_nanos < cmp.baseline_metrics.compile_nanos
            }
            AdaptationGoal::MinimizeExecutionTime => match (
                cmp.candidate_metrics.execution_nanos,
                cmp.baseline_metrics.execution_nanos,
            ) {
                (Some(cand), Some(base)) if cand != base => cand < base,
                (Some(_), None) => true,
                (None, Some(_)) => false,
                _ => {
                    (!cmp.candidate_metrics.spilled_registers
                        && cmp.baseline_metrics.spilled_registers)
                        || (cmp.candidate_metrics.spilled_registers
                            == cmp.baseline_metrics.spilled_registers
                            && cmp.candidate_metrics.compile_nanos
                                < cmp.baseline_metrics.compile_nanos)
                }
            },
        };
        if candidate_wins {
            cmp.candidate.sanitized()
        } else {
            cmp.baseline.sanitized()
        }
    }

    #[must_use]
    pub fn encode_canonical(&self) -> Vec<u8> {
        encode_profile(self)
    }

    #[must_use]
    pub fn decode_canonical(bytes: &[u8]) -> Option<Self> {
        decode_profile(bytes)
    }

    pub fn write_fingerprint_bytes(&self, sink: &mut impl FnMut(&[u8])) {
        let encoded = self.encode_canonical();
        sink(&encoded);
    }
}
