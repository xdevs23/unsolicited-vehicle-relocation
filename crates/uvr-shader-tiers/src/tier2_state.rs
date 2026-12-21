// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use uvr_gfx_core::{
    ContentDigest, PipelineHandle, PipelineTier, PipelineTimestampSample, SubmissionTicket,
};
use uvr_shader_core::LoweringProfile;

use crate::cache::ResolverCache;
use crate::cache_drain::maybe_take_tier2_job;
use crate::cache_types::{
    PipelineCacheKind, PipelineSlot, PublishedPipeline, RetiredPipeline, published_entry_for_slot,
};
use crate::cost_model::{
    CandidateVerdict, MeasuredCandidate, PipelineTimingAccumulator, Tier2Candidate, Tier2Key,
    select_faster_candidate,
};
use crate::winners_codec::{Tier2Strategy, WinnerRecord};
use crate::worker_types::Tier2Job;

#[derive(Debug, Clone)]
pub struct QueuedTrial {
    pub is_warm_winner: bool,
    pub incumbent_candidate: Option<Tier2Candidate>,
    pub incumbent_compile_nanos: u64,
    pub incumbent_exec_ns: Option<u64>,
    pub remaining_candidates: VecDeque<Tier2Candidate>,
    pub promoted_from_tier1: bool,
}

#[derive(Debug, Clone)]
pub struct ActiveTrial {
    pub candidate: Tier2Candidate,
    pub compile_nanos: u64,
    pub incumbent_handle: PipelineHandle,
    pub incumbent_tier: PipelineTier,
    pub incumbent_candidate: Option<Tier2Candidate>,
    pub incumbent_compile_nanos: u64,
    pub incumbent_exec_ns: Option<u64>,
    pub remaining_candidates: VecDeque<Tier2Candidate>,
    pub trial_timing: PipelineTimingAccumulator,
    pub promoted_from_tier1: bool,
}

#[derive(Debug, Clone)]
pub enum Tier2JobState {
    Idle,
    Queued(Box<QueuedTrial>),
    Evaluating(Box<ActiveTrial>),
    Promoted,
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
            Self::Idle | Self::Queued(_) | Self::Promoted | Self::Failed => None,
        }
    }
}

pub(crate) struct TimingIngestOutcome {
    pub(crate) followup_jobs: Vec<Tier2Job>,
    pub(crate) rollback_swaps: u64,
    pub(crate) winners_updated: bool,
}

struct TrialResolution {
    retire_handle: PipelineHandle,
    publish_rollback: Option<(PipelineHandle, PipelineTier)>,
    next_incumbent_cand: Option<Tier2Candidate>,
    next_incumbent_compile: u64,
    next_incumbent_exec: Option<u64>,
    promoted_from_tier1: bool,
    strategy_pair: Option<(Tier2Strategy, Tier2Strategy)>,
    new_winner: Option<WinnerRecord>,
    first_promotion: bool,
}

fn resolve_trial_verdict(
    key: Tier2Key,
    base_target: uvr_shader_core::LoweringTarget,
    current_handle: PipelineHandle,
    trial: &ActiveTrial,
    challenger_exec_ns: u64,
) -> TrialResolution {
    let incumbent_candidate = trial.incumbent_candidate.unwrap_or(Tier2Candidate {
        profile: LoweringProfile::from_target(base_target).for_tier(trial.incumbent_tier),
        strategy: match trial.incumbent_tier {
            PipelineTier::Tier1FastLinked => Tier2Strategy::LinkTimeOptimized,
            PipelineTier::Tier1Monolithic | PipelineTier::Tier2Optimized => {
                Tier2Strategy::Monolithic
            }
        },
    });
    let verdict = select_faster_candidate(
        MeasuredCandidate {
            candidate: incumbent_candidate,
            compile_nanos: trial.incumbent_compile_nanos,
            execution_nanos: trial.incumbent_exec_ns,
        },
        MeasuredCandidate {
            candidate: trial.candidate,
            compile_nanos: trial.compile_nanos,
            execution_nanos: Some(challenger_exec_ns),
        },
    );
    match verdict {
        CandidateVerdict::AdoptChallenger => TrialResolution {
            retire_handle: trial.incumbent_handle,
            publish_rollback: None,
            next_incumbent_cand: Some(trial.candidate),
            next_incumbent_compile: trial.compile_nanos,
            next_incumbent_exec: Some(challenger_exec_ns),
            promoted_from_tier1: true,
            strategy_pair: trial
                .incumbent_candidate
                .map(|prev| (trial.candidate.strategy, prev.strategy)),
            new_winner: Some(WinnerRecord {
                kind: key.kind,
                strategy: trial.candidate.strategy,
                profile: trial.candidate.profile.sanitized(),
                build_us: trial.compile_nanos / 1_000,
                gpu_exec_ns: Some(challenger_exec_ns),
            }),
            first_promotion: !trial.promoted_from_tier1,
        },
        CandidateVerdict::KeepIncumbent => TrialResolution {
            retire_handle: current_handle,
            publish_rollback: Some((trial.incumbent_handle, trial.incumbent_tier)),
            next_incumbent_cand: trial.incumbent_candidate,
            next_incumbent_compile: trial.incumbent_compile_nanos,
            next_incumbent_exec: trial.incumbent_exec_ns,
            promoted_from_tier1: trial.promoted_from_tier1,
            strategy_pair: trial
                .incumbent_candidate
                .map(|prev| (prev.strategy, trial.candidate.strategy)),
            new_winner: None,
            first_promotion: false,
        },
    }
}

impl ResolverCache {
    pub(crate) fn pipeline_slot_mut(&mut self, key: Tier2Key) -> Option<&mut PipelineSlot> {
        match key.kind {
            PipelineCacheKind::Graphics => self.linked_pipelines.get_mut(&key.digest),
            PipelineCacheKind::Compute => self.compute_pipelines.get_mut(&key.digest),
        }
    }

    pub(crate) fn has_active_tier2_evaluations(&self) -> bool {
        self.linked_pipelines
            .values()
            .chain(self.compute_pipelines.values())
            .any(|slot| {
                matches!(
                    slot,
                    PipelineSlot::Ready {
                        tier2_state: Tier2JobState::Evaluating(_),
                        ..
                    }
                )
            })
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

    fn sync_fast_hits_for(&mut self, key: Tier2Key) {
        let Some(published) = self.published_pipelines.get(&(key.kind, key.digest)) else {
            return;
        };
        let PublishedPipeline::Ready { fast_hits, .. } = published.as_ref() else {
            return;
        };
        let delta = fast_hits.swap(0, Ordering::AcqRel);
        if delta == 0 {
            return;
        }
        if let Some(PipelineSlot::Ready { touch_count, .. }) = self.pipeline_slot_mut(key) {
            *touch_count = touch_count.saturating_add(delta);
        }
        if let Some(obs_arc) = self.observed_pipelines.get_mut(&(key.kind, key.digest)) {
            let obs = std::sync::Arc::make_mut(obs_arc);
            obs.hit_count = obs.hit_count.saturating_add(delta);
        }
    }

    fn settle_evaluating_trial(
        &mut self,
        key: Tier2Key,
        retire_after: Option<SubmissionTicket>,
        outcome: &mut TimingIngestOutcome,
    ) {
        let base_target = self.cost_model.target();
        let slot_entry = self.pipeline_slot_mut(key);
        let Some(PipelineSlot::Ready {
            handle,
            tier,
            touch_count,
            tier1_compile_ns,
            tier1_timing,
            tier2_state,
            tier2_template,
            ..
        }) = slot_entry
        else {
            return;
        };
        let current_handle = *handle;
        let current_touch = *touch_count;
        let current_t1_compile = *tier1_compile_ns;
        let current_t1_timing = *tier1_timing;
        let prev_state = std::mem::replace(tier2_state, Tier2JobState::Promoted);
        let Tier2JobState::Evaluating(mut trial) = prev_state else {
            *tier2_state = prev_state;
            return;
        };
        let Some(challenger_exec_ns) = trial.trial_timing.mean_gpu_ns() else {
            *tier2_state = Tier2JobState::Evaluating(trial);
            return;
        };
        let res =
            resolve_trial_verdict(key, base_target, current_handle, &trial, challenger_exec_ns);
        if let Some((restored_handle, restored_tier)) = res.publish_rollback {
            *handle = restored_handle;
            *tier = restored_tier;
        }

        let next_job = if let Some(next_cand) = trial.remaining_candidates.pop_front()
            && let Some(template) = tier2_template.clone()
        {
            *tier2_state = Tier2JobState::Queued(Box::new(QueuedTrial {
                is_warm_winner: false,
                incumbent_candidate: res.next_incumbent_cand,
                incumbent_compile_nanos: res.next_incumbent_compile,
                incumbent_exec_ns: res.next_incumbent_exec,
                remaining_candidates: trial.remaining_candidates,
                promoted_from_tier1: res.promoted_from_tier1,
            }));
            Some((next_cand, template))
        } else {
            *tier2_state = Tier2JobState::Promoted;
            *tier2_template = None;
            None
        };

        if let Some((winner_strat, loser_strat)) = res.strategy_pair {
            self.cost_model
                .record_strategy_outcome(winner_strat, loser_strat);
        }
        if res.first_promotion {
            self.stats.tier2_promoted = self.stats.tier2_promoted.saturating_add(1);
        }
        if let Some(winner) = res.new_winner {
            self.promoted_winners.extend([(key.digest, winner)]);
            outcome.winners_updated = true;
        }
        if let Some((restored_handle, restored_tier)) = res.publish_rollback {
            self.publish_pipeline(
                key.kind,
                key.digest,
                PublishedPipeline::Ready {
                    handle: restored_handle,
                    tier: restored_tier,
                    driver_cache_hit: false,
                    prewarmed_unclaimed: AtomicBool::new(false),
                    async_unclaimed: AtomicBool::new(false),
                    needs_observation: AtomicBool::new(false),
                    fast_hits: AtomicU64::new(0),
                },
            );
            outcome.rollback_swaps = outcome.rollback_swaps.saturating_add(1);
        }
        self.retire_pipeline_handle(res.retire_handle, retire_after);

        if let Some((next_cand, template)) = next_job {
            self.stats.tier2_pending = self.stats.tier2_pending.saturating_add(1);
            let (secondary_rank, tertiary_rank) = self.cost_model.priority_ranks(
                key.kind,
                current_touch,
                current_t1_compile,
                current_t1_timing,
            );
            outcome.followup_jobs.push(Tier2Job {
                key,
                template,
                candidate: next_cand,
                secondary_rank,
                tertiary_rank,
            });
        }
    }

    pub(crate) fn ingest_pipeline_timings(
        &mut self,
        samples: &[PipelineTimestampSample],
        retire_after: Option<SubmissionTicket>,
    ) -> TimingIngestOutcome {
        let mut outcome = TimingIngestOutcome {
            followup_jobs: Vec::new(),
            rollback_swaps: 0,
            winners_updated: false,
        };
        if samples.is_empty() {
            return outcome;
        }
        self.cost_model.note_gpu_timestamps_observed();

        let mut idle_candidates: BTreeSet<Tier2Key> = BTreeSet::new();
        let mut evaluating_candidates: BTreeSet<Tier2Key> = BTreeSet::new();
        for sample in samples {
            let Some(&key) = self.handle_to_pipeline.get(&sample.handle) else {
                continue;
            };
            self.sync_fast_hits_for(key);
            let Some(PipelineSlot::Ready {
                handle,
                tier1_timing,
                tier2_state,
                ..
            }) = self.pipeline_slot_mut(key)
            else {
                continue;
            };
            if *handle != sample.handle {
                continue;
            }
            match tier2_state {
                Tier2JobState::Idle => {
                    tier1_timing.record(sample.gpu_duration_ns, sample.invocation_count);
                    idle_candidates.extend([key]);
                }
                Tier2JobState::Queued(queued) if queued.incumbent_candidate.is_none() => {
                    tier1_timing.record(sample.gpu_duration_ns, sample.invocation_count);
                    queued.incumbent_exec_ns = tier1_timing.mean_gpu_ns();
                }
                Tier2JobState::Evaluating(trial) => {
                    trial
                        .trial_timing
                        .record(sample.gpu_duration_ns, sample.invocation_count);
                    evaluating_candidates.extend([key]);
                }
                Tier2JobState::Queued(_) | Tier2JobState::Promoted | Tier2JobState::Failed => {}
            }
        }

        for key in evaluating_candidates {
            self.settle_evaluating_trial(key, retire_after, &mut outcome);
        }

        for key in idle_candidates {
            let warm_winner = self.lookup_warm_winner(key.kind, key.digest);
            let enable_tier2 = self.enable_tier2;
            let cost_model = self.cost_model.clone();
            let mut tier2_pending = self.stats.tier2_pending;
            let (job, publish_entry) = match self.pipeline_slot_mut(key) {
                Some(slot) => {
                    let job = maybe_take_tier2_job(
                        enable_tier2,
                        &cost_model,
                        warm_winner.as_ref(),
                        key,
                        slot,
                        &mut tier2_pending,
                    );
                    let publish = job
                        .as_ref()
                        .and_then(|_| published_entry_for_slot(enable_tier2, slot));
                    (job, publish)
                }
                None => (None, None),
            };
            self.stats.tier2_pending = tier2_pending;
            if let Some(entry) = publish_entry {
                self.publish_pipeline(key.kind, key.digest, entry);
            }
            if let Some(job) = job {
                outcome.followup_jobs.push(*job);
            }
        }

        outcome
    }

    pub(crate) fn mark_tier2_enqueue_failed_for(&mut self, key: Tier2Key) {
        self.stats.tier2_pending = self.stats.tier2_pending.saturating_sub(1);
        let enable_tier2 = self.enable_tier2;
        let publish_entry = if let Some(slot) = self.pipeline_slot_mut(key) {
            if let PipelineSlot::Ready {
                tier2_state,
                tier2_template,
                ..
            } = slot
                && let Tier2JobState::Queued(queued) = tier2_state
            {
                if queued.promoted_from_tier1 {
                    *tier2_state = Tier2JobState::Promoted;
                    *tier2_template = None;
                } else {
                    *tier2_state = Tier2JobState::Failed;
                }
            }
            published_entry_for_slot(enable_tier2, slot)
        } else {
            None
        };
        if let Some(entry) = publish_entry {
            self.publish_pipeline(key.kind, key.digest, entry);
        }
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
