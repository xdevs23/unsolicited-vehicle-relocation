// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use uvr_gfx_core::{
    ContentDigest, GpuCapabilities, PipelineTier, PixelFormat, QueueRole, ShaderStage,
    SubgroupControlFlags,
};
use uvr_shader_core::{
    AdaptationGoal, BranchLoweringPolicy, FullSubgroupPolicy, IrModule, IrOp, IrType,
    LoopControlPolicy, LoweringProfile, LoweringTarget, ObservedProfileComparison,
    PolicyMeasurement, PrecisionFlags, ScalarType, SelectLoweringPolicy, StageSubgroupWidth,
    WaveNarrowingPolicy, WaveSize,
};

use crate::cache_types::PipelineCacheKind;
use crate::winners_codec::{Tier2Strategy, WinnerRecord};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tier2Key {
    pub kind: PipelineCacheKind,
    pub digest: ContentDigest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tier2Candidate {
    pub profile: LoweringProfile,
    pub strategy: Tier2Strategy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IrCharacteristics {
    pub has_loops: bool,
    pub has_branches_or_selects: bool,
    pub has_f16_or_i16: bool,
}

const fn type_uses_16bit(ty: IrType) -> bool {
    match ty {
        IrType::Scalar(scalar) | IrType::Vector { scalar, .. } => {
            matches!(scalar, ScalarType::F16 | ScalarType::I16 | ScalarType::U16)
        }
        IrType::Void => false,
    }
}

#[must_use]
pub fn scan_ir_characteristics(modules: &[IrModule]) -> IrCharacteristics {
    let mut chars = IrCharacteristics::default();
    for module in modules {
        for block in &module.blocks {
            for inst in &block.instructions {
                if type_uses_16bit(inst.result_type) {
                    chars.has_f16_or_i16 = true;
                }
                match inst.op {
                    IrOp::LoopMerge { .. } => chars.has_loops = true,
                    IrOp::BranchConditional { .. } | IrOp::Select { .. } => {
                        chars.has_branches_or_selects = true;
                    }
                    _ => {}
                }
            }
        }
    }
    chars
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PipelineTimingAccumulator {
    pub total_gpu_ns: u64,
    pub invocations: u64,
}

impl PipelineTimingAccumulator {
    pub fn record(&mut self, gpu_duration_ns: u64, invocation_count: u64) {
        if invocation_count == 0 {
            return;
        }
        self.total_gpu_ns = self.total_gpu_ns.saturating_add(gpu_duration_ns);
        self.invocations = self.invocations.saturating_add(invocation_count);
    }

    #[must_use]
    pub const fn mean_gpu_ns(self) -> Option<u64> {
        self.total_gpu_ns.checked_div(self.invocations)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeasuredCandidate {
    pub candidate: Tier2Candidate,
    pub compile_nanos: u64,
    pub execution_nanos: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateVerdict {
    KeepIncumbent,
    AdoptChallenger,
}

#[must_use]
pub fn select_faster_candidate(
    incumbent: MeasuredCandidate,
    challenger: MeasuredCandidate,
) -> CandidateVerdict {
    let base_profile = incumbent.candidate.profile.sanitized();
    let cand_profile = challenger.candidate.profile.sanitized();
    if base_profile != cand_profile {
        let cmp = ObservedProfileComparison {
            baseline: base_profile,
            baseline_metrics: PolicyMeasurement {
                compile_nanos: incumbent.compile_nanos,
                execution_nanos: incumbent.execution_nanos,
                spilled_registers: false,
            },
            candidate: cand_profile,
            candidate_metrics: PolicyMeasurement {
                compile_nanos: challenger.compile_nanos,
                execution_nanos: challenger.execution_nanos,
                spilled_registers: false,
            },
            goal: AdaptationGoal::MinimizeExecutionTime,
        };
        return if LoweringProfile::select_winner(&cmp) == cand_profile {
            CandidateVerdict::AdoptChallenger
        } else {
            CandidateVerdict::KeepIncumbent
        };
    }
    let challenger_wins = match (challenger.execution_nanos, incumbent.execution_nanos) {
        (Some(cand), Some(base)) if cand != base => cand < base,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        _ => challenger.compile_nanos < incumbent.compile_nanos,
    };
    if challenger_wins {
        CandidateVerdict::AdoptChallenger
    } else {
        CandidateVerdict::KeepIncumbent
    }
}

#[must_use]
pub const fn sanitize_strategy(
    kind: PipelineCacheKind,
    has_gpl_libs: bool,
    strategy: Tier2Strategy,
) -> Tier2Strategy {
    match kind {
        PipelineCacheKind::Graphics if has_gpl_libs => strategy,
        PipelineCacheKind::Compute | PipelineCacheKind::Graphics => Tier2Strategy::Monolithic,
    }
}

fn push_unique_candidate(
    out: &mut VecDeque<Tier2Candidate>,
    primary: Tier2Candidate,
    candidate: Tier2Candidate,
) {
    let sanitized = Tier2Candidate {
        profile: candidate.profile.sanitized(),
        strategy: candidate.strategy,
    };
    if sanitized != primary && !out.contains(&sanitized) {
        out.push_back(sanitized);
    }
}

fn push_subgroup_width_candidates(
    out: &mut VecDeque<Tier2Candidate>,
    target: &LoweringTarget,
    stage: ShaderStage,
    primary: Tier2Candidate,
) {
    let min_w = target.subgroup_min_bound();
    let max_w = target.subgroup_max_bound();
    if min_w >= max_w {
        return;
    }
    let mut width = min_w;
    while width <= max_w && width > 0 {
        if target.supports_required_subgroup_size(stage, width) {
            let mut profile = primary.profile;
            profile.subgroup = profile
                .subgroup
                .with_stage_width(stage, StageSubgroupWidth::PreferWidth(width));
            if width == WaveSize::Wave32.lanes() && target.supports_wave64() {
                profile.subgroup.wave_narrowing = WaveNarrowingPolicy::PreferNarrowing;
            } else if width == WaveSize::Wave64.lanes() {
                profile.subgroup.wave_narrowing = WaveNarrowingPolicy::NativeFirst;
            }
            push_unique_candidate(
                out,
                primary,
                Tier2Candidate {
                    profile,
                    strategy: primary.strategy,
                },
            );
        }
        let Some(next) = width.checked_mul(2) else {
            break;
        };
        width = next;
    }
}

#[derive(Debug, Clone)]
pub struct DeviceCostModel {
    target: LoweringTarget,
    supports_graphics_timestamps: bool,
    supports_compute_timestamps: bool,
    observed_gpu_timestamps: bool,
    tier2_compile_total_ns: u64,
    tier2_compile_count: u64,
    lto_wins: u64,
    monolithic_wins: u64,
}

impl DeviceCostModel {
    #[must_use]
    pub fn new(caps: &GpuCapabilities) -> Self {
        Self {
            target: LoweringTarget::from_gpu_capabilities(caps),
            supports_graphics_timestamps: caps.supports_timestamp_queries(QueueRole::Graphics),
            supports_compute_timestamps: caps.supports_timestamp_queries(QueueRole::Compute),
            observed_gpu_timestamps: false,
            tier2_compile_total_ns: 0,
            tier2_compile_count: 0,
            lto_wins: 0,
            monolithic_wins: 0,
        }
    }

    #[must_use]
    pub const fn target(&self) -> LoweringTarget {
        self.target
    }

    #[must_use]
    pub const fn supports_timestamps(&self, kind: PipelineCacheKind) -> bool {
        match kind {
            PipelineCacheKind::Graphics => self.supports_graphics_timestamps,
            PipelineCacheKind::Compute => self.supports_compute_timestamps,
        }
    }

    #[must_use]
    pub const fn uses_gpu_timestamps(&self, kind: PipelineCacheKind) -> bool {
        self.observed_gpu_timestamps && self.supports_timestamps(kind)
    }

    pub const fn note_gpu_timestamps_observed(&mut self) {
        self.observed_gpu_timestamps = true;
    }

    pub const fn record_tier2_compile(&mut self, compile_nanos: u64) {
        self.tier2_compile_total_ns = self.tier2_compile_total_ns.saturating_add(compile_nanos);
        self.tier2_compile_count = self.tier2_compile_count.saturating_add(1);
    }

    #[must_use]
    pub const fn estimated_tier2_compile_ns(&self, fallback_tier1_compile_ns: u64) -> u64 {
        match self
            .tier2_compile_total_ns
            .checked_div(self.tier2_compile_count)
        {
            Some(mean) => mean,
            None => fallback_tier1_compile_ns,
        }
    }

    pub const fn record_strategy_outcome(&mut self, winner: Tier2Strategy, loser: Tier2Strategy) {
        if winner.to_tag() == loser.to_tag() {
            return;
        }
        match winner {
            Tier2Strategy::LinkTimeOptimized => {
                self.lto_wins = self.lto_wins.saturating_add(1);
            }
            Tier2Strategy::Monolithic => {
                self.monolithic_wins = self.monolithic_wins.saturating_add(1);
            }
        }
    }

    #[must_use]
    pub fn default_tier2_profile(
        &self,
        kind: PipelineCacheKind,
        color_formats: &[PixelFormat],
    ) -> LoweringProfile {
        let base = LoweringProfile::from_target(self.target).for_tier(PipelineTier::Tier2Optimized);
        match kind {
            PipelineCacheKind::Graphics => base.with_render_target_formats(color_formats),
            PipelineCacheKind::Compute => base,
        }
    }

    #[must_use]
    pub const fn preferred_strategy(
        &self,
        kind: PipelineCacheKind,
        has_gpl_libs: bool,
    ) -> Tier2Strategy {
        if matches!(kind, PipelineCacheKind::Compute) || !has_gpl_libs {
            return Tier2Strategy::Monolithic;
        }
        if self.monolithic_wins > self.lto_wins {
            Tier2Strategy::Monolithic
        } else {
            Tier2Strategy::LinkTimeOptimized
        }
    }

    #[must_use]
    pub fn initial_candidate(
        &self,
        kind: PipelineCacheKind,
        has_gpl_libs: bool,
        color_formats: &[PixelFormat],
        warm_winner: Option<&WinnerRecord>,
    ) -> Tier2Candidate {
        if let Some(winner) = warm_winner {
            return Tier2Candidate {
                profile: winner.profile.sanitized(),
                strategy: sanitize_strategy(kind, has_gpl_libs, winner.strategy),
            };
        }
        Tier2Candidate {
            profile: self.default_tier2_profile(kind, color_formats),
            strategy: self.preferred_strategy(kind, has_gpl_libs),
        }
    }

    #[must_use]
    pub fn followup_candidates(
        &self,
        kind: PipelineCacheKind,
        has_gpl_libs: bool,
        primary: Tier2Candidate,
        ir_chars: IrCharacteristics,
    ) -> VecDeque<Tier2Candidate> {
        let mut out = VecDeque::new();
        if !self.uses_gpu_timestamps(kind) {
            return out;
        }
        if kind == PipelineCacheKind::Graphics && has_gpl_libs {
            let alt_strategy = match primary.strategy {
                Tier2Strategy::LinkTimeOptimized => Tier2Strategy::Monolithic,
                Tier2Strategy::Monolithic => Tier2Strategy::LinkTimeOptimized,
            };
            push_unique_candidate(
                &mut out,
                primary,
                Tier2Candidate {
                    profile: primary.profile,
                    strategy: alt_strategy,
                },
            );
        }
        let primary_stage = match kind {
            PipelineCacheKind::Graphics => ShaderStage::Fragment,
            PipelineCacheKind::Compute => ShaderStage::Compute,
        };
        push_subgroup_width_candidates(&mut out, &self.target, primary_stage, primary);

        if ir_chars.has_loops {
            let mut profile = primary.profile;
            profile.control_flow.loop_control = LoopControlPolicy::PreferUnroll;
            push_unique_candidate(
                &mut out,
                primary,
                Tier2Candidate {
                    profile,
                    strategy: primary.strategy,
                },
            );
        }
        if ir_chars.has_branches_or_selects {
            let mut profile = primary.profile;
            profile.control_flow.branch_lowering = BranchLoweringPolicy::PreferStructuredBranch;
            profile.control_flow.select_lowering = SelectLoweringPolicy::StructuredBranch;
            push_unique_candidate(
                &mut out,
                primary,
                Tier2Candidate {
                    profile,
                    strategy: primary.strategy,
                },
            );
        }
        if ir_chars.has_f16_or_i16
            && (primary.profile.precision.native_f16() || primary.profile.precision.native_i16())
        {
            let mut profile = primary.profile;
            profile
                .precision
                .flags
                .remove(PrecisionFlags::NATIVE_F16 | PrecisionFlags::NATIVE_I16);
            push_unique_candidate(
                &mut out,
                primary,
                Tier2Candidate {
                    profile,
                    strategy: primary.strategy,
                },
            );
        }
        if kind == PipelineCacheKind::Compute
            && self
                .target
                .subgroup_controls
                .contains(SubgroupControlFlags::COMPUTE_FULL_SUBGROUPS)
        {
            let mut profile = primary.profile;
            profile.subgroup.full_subgroups = match profile.subgroup.full_subgroups {
                FullSubgroupPolicy::WhenDivisible => FullSubgroupPolicy::AvoidUnlessRequired,
                FullSubgroupPolicy::AvoidUnlessRequired => FullSubgroupPolicy::WhenDivisible,
            };
            push_unique_candidate(
                &mut out,
                primary,
                Tier2Candidate {
                    profile,
                    strategy: primary.strategy,
                },
            );
        }
        out
    }

    #[must_use]
    pub const fn should_promote(
        &self,
        kind: PipelineCacheKind,
        touch_count: u64,
        is_warm_winner: bool,
        tier1_compile_ns: u64,
        tier1_gpu: PipelineTimingAccumulator,
    ) -> bool {
        if is_warm_winner {
            return touch_count >= 1;
        }
        if touch_count < 2 {
            return false;
        }
        if self.uses_gpu_timestamps(kind) {
            return tier1_gpu.invocations > 0
                && tier1_gpu.total_gpu_ns >= self.estimated_tier2_compile_ns(tier1_compile_ns);
        }
        true
    }

    #[must_use]
    pub const fn priority_ranks(
        &self,
        kind: PipelineCacheKind,
        touch_count: u64,
        tier1_compile_ns: u64,
        tier1_gpu: PipelineTimingAccumulator,
    ) -> (u64, u64) {
        if self.uses_gpu_timestamps(kind) && tier1_gpu.total_gpu_ns > 0 {
            (tier1_gpu.total_gpu_ns, touch_count)
        } else {
            (touch_count, tier1_compile_ns)
        }
    }
}
