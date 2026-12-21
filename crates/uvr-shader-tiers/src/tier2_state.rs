// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::time::Duration;

use uvr_gfx_core::{ContentDigest, PipelineHandle, PipelineTier, SubmissionTicket};

use crate::cache::ResolverCache;
use crate::cache_types::{PipelineCacheKind, PipelineSlot, PublishedPipeline, RetiredPipeline};
use crate::cost_model::{
    CandidateVerdict, PipelineTimingAccumulator, Tier2Candidate, Tier2Key, select_faster_candidate,
};
use crate::winners_codec::{Tier2Strategy, WinnerOutcome, WinnerRecord};
use crate::worker_types::{Tier2Job, duration_as_micros_u64};

#[derive(Debug, Default)]
pub struct Tier2Tracking {
    pub evaluating_keys: BTreeSet<Tier2Key>,
    pub timing_eligible_keys: BTreeSet<Tier2Key>,
    pub frame_index: u64,
    pub max_swap_to_sample_frames: u64,
}

impl Tier2Tracking {
    pub fn update(&mut self, key: Tier2Key, is_evaluating: bool, needs_timing: bool) {
        if is_evaluating {
            self.evaluating_keys.extend([key]);
        } else if self.evaluating_keys.contains(&key) {
            self.evaluating_keys.retain(|&existing| existing != key);
        }
        if needs_timing {
            self.timing_eligible_keys.extend([key]);
        } else if self.timing_eligible_keys.contains(&key) {
            self.timing_eligible_keys
                .retain(|&existing| existing != key);
        }
    }

    pub fn clear(&mut self) {
        self.evaluating_keys.clear();
        self.timing_eligible_keys.clear();
    }

    #[must_use]
    pub const fn trial_expiry_frames(&self, slot_max_gap: u64) -> u64 {
        let observed = self.max_swap_to_sample_frames.saturating_add(slot_max_gap);
        if observed == 0 { 1 } else { observed }
    }
}

#[derive(Debug, Clone)]
pub struct QueuedTrial {
    pub is_warm_winner: bool,
    pub incumbent_candidate: Option<Tier2Candidate>,
    pub incumbent_timing: PipelineTimingAccumulator,
    pub attempted_candidates: Vec<Tier2Candidate>,
    pub remaining_candidates: VecDeque<Tier2Candidate>,
    pub promoted_from_tier1: bool,
}

#[derive(Debug, Clone)]
pub struct ActiveTrial {
    pub candidate: Tier2Candidate,
    pub compile_duration: Duration,
    pub incumbent_handle: PipelineHandle,
    pub incumbent_tier: PipelineTier,
    pub incumbent_candidate: Option<Tier2Candidate>,
    pub incumbent_timing: PipelineTimingAccumulator,
    pub attempted_candidates: Vec<Tier2Candidate>,
    pub remaining_candidates: VecDeque<Tier2Candidate>,
    pub trial_timing: PipelineTimingAccumulator,
    pub promoted_from_tier1: bool,
    pub started_frame: u64,
    pub last_sample_frame: u64,
    pub expiry_frames: u64,
}

#[derive(Debug, Clone)]
pub enum Tier2JobState {
    Idle,
    Queued(Box<QueuedTrial>),
    Evaluating(Box<ActiveTrial>),
    Settled,
    Failed,
}

impl Tier2JobState {
    #[must_use]
    pub const fn is_idle(&self) -> bool {
        matches!(self, Self::Idle)
    }

    #[must_use]
    pub const fn incumbent_handle(&self) -> Option<PipelineHandle> {
        match self {
            Self::Evaluating(trial) => Some(trial.incumbent_handle),
            Self::Idle | Self::Queued(_) | Self::Settled | Self::Failed => None,
        }
    }
}

pub(crate) struct TimingIngestOutcome {
    pub(crate) followup_jobs: Vec<Tier2Job>,
    pub(crate) rollback_swaps: u64,
    pub(crate) winners_updated: bool,
}

pub(crate) struct TrialResolution {
    pub(crate) retire_handle: PipelineHandle,
    pub(crate) publish_rollback: Option<(PipelineHandle, PipelineTier)>,
    pub(crate) next_incumbent_cand: Option<Tier2Candidate>,
    pub(crate) next_incumbent_timing: PipelineTimingAccumulator,
    pub(crate) promoted_from_tier1: bool,
    pub(crate) strategy_pair: Option<(Tier2Strategy, Tier2Strategy)>,
    pub(crate) new_winner: Option<WinnerRecord>,
    pub(crate) first_promotion: bool,
}

pub(crate) fn resolve_trial_verdict(
    key: Tier2Key,
    current_handle: PipelineHandle,
    trial: &ActiveTrial,
    quantization_floor_ns: u64,
) -> TrialResolution {
    match select_faster_candidate(
        trial.incumbent_timing,
        trial.trial_timing,
        quantization_floor_ns,
    ) {
        CandidateVerdict::AdoptChallenger => TrialResolution {
            retire_handle: trial.incumbent_handle,
            publish_rollback: None,
            next_incumbent_cand: Some(trial.candidate),
            next_incumbent_timing: trial.trial_timing,
            promoted_from_tier1: true,
            strategy_pair: trial
                .incumbent_candidate
                .map(|prev| (trial.candidate.strategy, prev.strategy)),
            new_winner: Some(WinnerRecord {
                kind: key.kind,
                outcome: WinnerOutcome::Tier2 {
                    strategy: trial.candidate.strategy,
                    profile: trial.candidate.profile.sanitized(),
                    build_us: duration_as_micros_u64(trial.compile_duration),
                    gpu_exec_ns: trial.trial_timing.median_gpu_ns(),
                },
            }),
            first_promotion: !trial.promoted_from_tier1,
        },
        CandidateVerdict::KeepIncumbent => TrialResolution {
            retire_handle: current_handle,
            publish_rollback: Some((trial.incumbent_handle, trial.incumbent_tier)),
            next_incumbent_cand: trial.incumbent_candidate,
            next_incumbent_timing: trial.incumbent_timing,
            promoted_from_tier1: trial.promoted_from_tier1,
            strategy_pair: trial
                .incumbent_candidate
                .map(|prev| (prev.strategy, trial.candidate.strategy)),
            new_winner: None,
            first_promotion: false,
        },
    }
}

pub(crate) fn pop_next_unattempted(
    remaining: &mut VecDeque<Tier2Candidate>,
    attempted: &[Tier2Candidate],
) -> Option<Tier2Candidate> {
    while let Some(cand) = remaining.pop_front() {
        if !attempted.contains(&cand) {
            return Some(cand);
        }
    }
    None
}

pub(crate) fn ready_published(handle: PipelineHandle, tier: PipelineTier) -> PublishedPipeline {
    PublishedPipeline::Ready {
        handle,
        tier,
        driver_cache_hit: false,
        prewarmed_unclaimed: AtomicBool::new(false),
        async_unclaimed: AtomicBool::new(false),
        needs_observation: AtomicBool::new(false),
        fast_hits: AtomicU64::new(0),
    }
}

impl ResolverCache {
    pub(crate) fn pipeline_slot(&self, key: Tier2Key) -> Option<&PipelineSlot> {
        match key.kind {
            PipelineCacheKind::Graphics => self.linked_pipelines.get(&key.digest),
            PipelineCacheKind::Compute => self.compute_pipelines.get(&key.digest),
        }
    }

    pub(crate) fn pipeline_slot_mut(&mut self, key: Tier2Key) -> Option<&mut PipelineSlot> {
        match key.kind {
            PipelineCacheKind::Graphics => self.linked_pipelines.get_mut(&key.digest),
            PipelineCacheKind::Compute => self.compute_pipelines.get_mut(&key.digest),
        }
    }

    pub(crate) fn sync_tier2_tracking(&mut self, key: Tier2Key) {
        let (is_evaluating, needs_timing) = match self.pipeline_slot(key) {
            Some(PipelineSlot::Ready {
                tier,
                tier2_state,
                tier2_template,
                ..
            }) => {
                let eval = matches!(tier2_state, Tier2JobState::Evaluating(_));
                let timing = self.enable_tier2
                    && (eval
                        || (*tier != PipelineTier::Tier2Optimized
                            && tier2_state.is_idle()
                            && tier2_template.is_some())
                        || matches!(
                            tier2_state,
                            Tier2JobState::Queued(q)
                                if q.incumbent_candidate.is_none() && !q.is_warm_winner
                        ));
                (eval, timing)
            }
            Some(PipelineSlot::Failed(_)) | None => (false, false),
        };
        self.tier2_tracking.update(key, is_evaluating, needs_timing);
    }

    #[must_use]
    pub fn has_active_tier2_evaluations(&self) -> bool {
        !self.tier2_tracking.evaluating_keys.is_empty()
    }

    #[must_use]
    pub fn needs_timing_samples(&self) -> bool {
        self.enable_tier2 && !self.tier2_tracking.timing_eligible_keys.is_empty()
    }

    pub(crate) const fn set_frame_index(&mut self, frame_index: u64) {
        if frame_index > self.tier2_tracking.frame_index {
            self.tier2_tracking.frame_index = frame_index;
        }
    }

    pub(crate) fn retire_pipeline_handle(
        &mut self,
        handle: PipelineHandle,
        retire_after: Option<SubmissionTicket>,
    ) {
        self.next_retirement_seq = self.next_retirement_seq.saturating_add(1);
        self.retiring_pipelines.push(RetiredPipeline {
            seq: self.next_retirement_seq,
            handle,
            retire_after,
        });
    }

    pub(crate) fn record_handle_mapping(&mut self, handle: PipelineHandle, key: Tier2Key) {
        self.handle_to_pipeline.extend([(handle, key)]);
    }

    pub(crate) fn remove_handle_mappings(&mut self, handles: &[PipelineHandle]) {
        self.handle_to_pipeline
            .retain(|handle, _| !handles.contains(handle));
    }

    pub(crate) fn lookup_warm_winner(
        &self,
        kind: PipelineCacheKind,
        digest: ContentDigest,
    ) -> Option<WinnerRecord> {
        self.warm_winners
            .get(&digest)
            .filter(|rec| rec.kind == kind)
            .cloned()
    }
}
