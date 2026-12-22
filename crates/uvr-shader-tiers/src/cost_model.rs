// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use uvr_gfx_core::{
    ContentDigest, GpuCapabilities, PipelineTier, PixelFormat, ShaderStage, SubgroupControlFlags,
};
use uvr_shader_core::{
    BranchLoweringPolicy, FullSubgroupPolicy, IrModule, IrOp, IrType, LoopControlPolicy,
    LoweringProfile, LoweringTarget, PrecisionFlags, ScalarType, SelectLoweringPolicy,
    StageSubgroupWidth, WaveNarrowingPolicy, WaveSize,
};

use crate::cache_types::PipelineCacheKind;
use crate::winners_codec::{Tier2Strategy, WinnerOutcome, WinnerRecord};

pub const MEDIAN_SAMPLE_WINDOW: usize = 3;
const MEDIAN_SAMPLE_WINDOW_U64: u64 = 3;

const fn is_reused(touch_count: u64) -> bool {
    touch_count > 1
}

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
pub fn scan_ir_characteristics(modules: &[&IrModule]) -> IrCharacteristics {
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
    pub sample_count: u64,
    recent_means: [u64; MEDIAN_SAMPLE_WINDOW],
}

impl PipelineTimingAccumulator {
    pub fn record(&mut self, gpu_duration_ns: u64, invocation_count: u64) {
        if invocation_count == 0 {
            return;
        }
        let sample_mean = gpu_duration_ns / invocation_count;
        let slot = usize::try_from(self.sample_count % MEDIAN_SAMPLE_WINDOW_U64).unwrap_or(0);
        self.recent_means[slot] = sample_mean;
        self.total_gpu_ns = self.total_gpu_ns.saturating_add(gpu_duration_ns);
        self.invocations = self.invocations.saturating_add(invocation_count);
        self.sample_count = self.sample_count.saturating_add(1);
    }

    fn recent_slice(&self) -> &[u64] {
        let len = usize::try_from(self.sample_count)
            .unwrap_or(MEDIAN_SAMPLE_WINDOW)
            .min(MEDIAN_SAMPLE_WINDOW);
        &self.recent_means[..len]
    }

    #[must_use]
    pub fn median_gpu_ns(self) -> Option<u64> {
        match self.sample_count {
            0 => None,
            1 => Some(self.recent_means[0]),
            2 => Some(self.recent_means[0].midpoint(self.recent_means[1])),
            _ => {
                let mut sorted = self.recent_means;
                sorted.sort_unstable();
                Some(sorted[1])
            }
        }
    }

    #[must_use]
    pub const fn is_stable(self) -> bool {
        self.sample_count >= MEDIAN_SAMPLE_WINDOW_U64 && self.invocations > 0
    }

    #[must_use]
    pub fn spread_ns(self) -> u64 {
        let slice = self.recent_slice();
        if slice.len() < 2 {
            return 0;
        }
        let mut min_v = u64::MAX;
        let mut max_v = 0u64;
        for &v in slice {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        max_v.saturating_sub(min_v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateVerdict {
    KeepIncumbent,
    AdoptChallenger,
}

#[must_use]
pub fn select_faster_candidate(
    incumbent: PipelineTimingAccumulator,
    challenger: PipelineTimingAccumulator,
    quantization_floor_ns: u64,
) -> CandidateVerdict {
    if !incumbent.is_stable() || !challenger.is_stable() {
        return CandidateVerdict::KeepIncumbent;
    }
    let (Some(inc_median), Some(chal_median)) =
        (incumbent.median_gpu_ns(), challenger.median_gpu_ns())
    else {
        return CandidateVerdict::KeepIncumbent;
    };
    let Some(improvement_ns) = inc_median.checked_sub(chal_median) else {
        return CandidateVerdict::KeepIncumbent;
    };
    let noise_floor_ns = incumbent
        .spread_ns()
        .max(challenger.spread_ns())
        .max(quantization_floor_ns);
    if improvement_ns > noise_floor_ns {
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
    supports_timestamps: bool,
    timestamp_quantization_ns: u64,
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
            supports_timestamps: caps.supports_pipeline_timestamps(),
            timestamp_quantization_ns: caps.timestamp_pair_quantization_ns(),
            tier2_compile_total_ns: 0,
            tier2_compile_count: 0,
            lto_wins: 0,
            monolithic_wins: 0,
        }
    }

    #[must_use]
    pub const fn supports_timestamps(&self) -> bool {
        self.supports_timestamps
    }

    #[must_use]
    pub const fn timestamp_quantization_ns(&self) -> u64 {
        self.timestamp_quantization_ns
    }

    #[must_use]
    pub const fn awaits_promotion_touch(&self, touch_count: u64) -> bool {
        !self.supports_timestamps && !is_reused(touch_count)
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
    ) -> Option<Tier2Candidate> {
        if let Some(winner) = warm_winner {
            return match &winner.outcome {
                WinnerOutcome::KeepTier1 { .. } => None,
                WinnerOutcome::Tier2 {
                    strategy, profile, ..
                } => Some(Tier2Candidate {
                    profile: profile.sanitized(),
                    strategy: sanitize_strategy(kind, has_gpl_libs, *strategy),
                }),
            };
        }
        Some(Tier2Candidate {
            profile: self.default_tier2_profile(kind, color_formats),
            strategy: self.preferred_strategy(kind, has_gpl_libs),
        })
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
        if !self.supports_timestamps {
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
        touch_count: u64,
        warm_winner: Option<&WinnerRecord>,
        tier1_compile_ns: u64,
        tier1_gpu: PipelineTimingAccumulator,
    ) -> bool {
        if let Some(winner) = warm_winner {
            return match winner.outcome {
                WinnerOutcome::KeepTier1 { .. } => false,
                WinnerOutcome::Tier2 { .. } => touch_count >= 1,
            };
        }
        if !is_reused(touch_count) {
            return false;
        }
        if self.supports_timestamps {
            return tier1_gpu.is_stable()
                && tier1_gpu.total_gpu_ns >= self.estimated_tier2_compile_ns(tier1_compile_ns);
        }
        true
    }

    #[must_use]
    pub const fn priority_ranks(
        &self,
        touch_count: u64,
        tier1_compile_ns: u64,
        tier1_gpu: PipelineTimingAccumulator,
    ) -> (u64, u64) {
        if self.supports_timestamps && tier1_gpu.total_gpu_ns > 0 {
            (tier1_gpu.total_gpu_ns, touch_count)
        } else {
            (touch_count, tier1_compile_ns)
        }
    }
}
