// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::mem;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_gfx_core::{PipelineTier, PipelineTimestampSample, SubmissionTicket};

use crate::cache::ResolverCache;
use crate::cache_drain::maybe_take_tier2_job;
use crate::cache_types::{PipelineSlot, PublishedPipeline, published_entry_for_slot};
use crate::cost_model::Tier2Key;
use crate::tier2_state::{
    QueuedTrial, Tier2JobState, TimingIngestOutcome, pop_next_unattempted, ready_published,
    resolve_trial_verdict,
};
use crate::winners_codec::{WinnerOutcome, WinnerRecord};
use crate::worker_types::Tier2Job;

impl ResolverCache {
    pub(crate) fn sync_fast_hits_for(&mut self, key: Tier2Key) {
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
            let obs = Arc::make_mut(obs_arc);
            obs.hit_count = obs.hit_count.saturating_add(delta);
        }
    }

    fn settle_evaluating_trial(
        &mut self,
        key: Tier2Key,
        retire_after: Option<SubmissionTicket>,
        outcome: &mut TimingIngestOutcome,
    ) {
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
        let prev_state = mem::replace(tier2_state, Tier2JobState::Settled);
        let Tier2JobState::Evaluating(mut trial) = prev_state else {
            *tier2_state = prev_state;
            return;
        };
        if !trial.trial_timing.is_stable() {
            *tier2_state = Tier2JobState::Evaluating(trial);
            return;
        }

        let res = resolve_trial_verdict(key, current_handle, &trial);
        if let Some((restored_handle, restored_tier)) = res.publish_rollback {
            *handle = restored_handle;
            *tier = restored_tier;
        }

        let next_job = if let Some(next_cand) =
            pop_next_unattempted(&mut trial.remaining_candidates, &trial.attempted_candidates)
            && let Some(template) = tier2_template.clone()
        {
            *tier2_state = Tier2JobState::Queued(Box::new(QueuedTrial {
                is_warm_winner: false,
                incumbent_candidate: res.next_incumbent_cand,
                incumbent_timing: res.next_incumbent_timing,
                attempted_candidates: trial.attempted_candidates,
                remaining_candidates: trial.remaining_candidates,
                promoted_from_tier1: res.promoted_from_tier1,
            }));
            Some((next_cand, template))
        } else {
            *tier2_state = Tier2JobState::Settled;
            *tier2_template = None;
            None
        };

        let terminal_tier1_win = next_job.is_none() && !res.promoted_from_tier1;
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
        } else if terminal_tier1_win {
            self.promoted_winners.extend([(
                key.digest,
                WinnerRecord {
                    kind: key.kind,
                    outcome: WinnerOutcome::KeepTier1 {
                        gpu_exec_ns: res.next_incumbent_timing.mean_gpu_ns(),
                    },
                },
            )]);
            outcome.winners_updated = true;
        }
        if let Some((restored_handle, restored_tier)) = res.publish_rollback {
            self.publish_pipeline(
                key.kind,
                key.digest,
                ready_published(restored_handle, restored_tier),
            );
            outcome.rollback_swaps = outcome.rollback_swaps.saturating_add(1);
        }
        self.retire_pipeline_handle(res.retire_handle, retire_after);

        if let Some((next_cand, template)) = next_job {
            self.stats.tier2_pending = self.stats.tier2_pending.saturating_add(1);
            let (secondary_rank, tertiary_rank) = self.cost_model.priority_ranks(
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
        self.sync_tier2_tracking(key);
    }

    pub(crate) fn expire_abandoned_trials(
        &mut self,
        retire_after: Option<SubmissionTicket>,
        outcome: &mut TimingIngestOutcome,
    ) {
        if self.tier2_tracking.evaluating_keys.is_empty() {
            return;
        }
        let now = self.tier2_tracking.frame_index;
        let expired: Vec<Tier2Key> = self
            .tier2_tracking
            .evaluating_keys
            .iter()
            .copied()
            .filter(|&key| {
                matches!(
                    self.pipeline_slot(key),
                    Some(PipelineSlot::Ready {
                        tier2_state: Tier2JobState::Evaluating(trial),
                        ..
                    }) if now.saturating_sub(trial.last_sample_frame) >= trial.expiry_frames
                )
            })
            .collect();

        for key in expired {
            let Some(PipelineSlot::Ready {
                handle,
                tier,
                tier2_state,
                tier2_template,
                ..
            }) = self.pipeline_slot_mut(key)
            else {
                self.sync_tier2_tracking(key);
                continue;
            };
            let current_handle = *handle;
            let prev_state = mem::replace(tier2_state, Tier2JobState::Settled);
            let Tier2JobState::Evaluating(trial) = prev_state else {
                *tier2_state = prev_state;
                self.sync_tier2_tracking(key);
                continue;
            };
            let restored_handle = trial.incumbent_handle;
            let restored_tier = trial.incumbent_tier;
            *handle = restored_handle;
            *tier = restored_tier;
            *tier2_template = None;
            self.publish_pipeline(
                key.kind,
                key.digest,
                ready_published(restored_handle, restored_tier),
            );
            self.retire_pipeline_handle(current_handle, retire_after);
            outcome.rollback_swaps = outcome.rollback_swaps.saturating_add(1);
            self.sync_tier2_tracking(key);
        }
    }

    fn promote_idle_candidates(
        &mut self,
        idle_candidates: BTreeSet<Tier2Key>,
        outcome: &mut TimingIngestOutcome,
    ) {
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
                        .and_then(|_| published_entry_for_slot(enable_tier2, &cost_model, slot));
                    (job, publish)
                }
                None => (None, None),
            };
            self.stats.tier2_pending = tier2_pending;
            if let Some(entry) = publish_entry {
                self.publish_pipeline(key.kind, key.digest, entry);
            }
            if let Some(job) = job {
                self.sync_tier2_tracking(key);
                outcome.followup_jobs.push(*job);
            }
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

        let now = self.tier2_tracking.frame_index;
        let mut idle_candidates: BTreeSet<Tier2Key> = BTreeSet::new();
        let mut evaluating_candidates: BTreeSet<Tier2Key> = BTreeSet::new();
        let mut observed_swap_latency: u64 = 0;

        for sample in samples {
            let Some(&key) = self.handle_to_pipeline.get(&sample.handle) else {
                continue;
            };
            self.sync_fast_hits_for(key);
            let Some(PipelineSlot::Ready {
                handle,
                tier1_timing,
                last_sample_frame,
                max_sample_gap_frames,
                tier2_state,
                ..
            }) = self.pipeline_slot_mut(key)
            else {
                continue;
            };
            if *handle != sample.handle {
                continue;
            }
            if let Some(prev_frame) = *last_sample_frame
                && now > prev_frame
            {
                *max_sample_gap_frames = (*max_sample_gap_frames).max(now - prev_frame);
            }
            *last_sample_frame = Some(now);
            match tier2_state {
                Tier2JobState::Idle => {
                    tier1_timing.record(sample.gpu_duration_ns, sample.invocation_count);
                    idle_candidates.extend([key]);
                }
                Tier2JobState::Queued(queued) if queued.incumbent_candidate.is_none() => {
                    tier1_timing.record(sample.gpu_duration_ns, sample.invocation_count);
                    queued.incumbent_timing = *tier1_timing;
                }
                Tier2JobState::Evaluating(trial) => {
                    if trial.trial_timing.sample_count == 0 {
                        observed_swap_latency =
                            observed_swap_latency.max(now.saturating_sub(trial.started_frame));
                    }
                    trial.last_sample_frame = now;
                    trial
                        .trial_timing
                        .record(sample.gpu_duration_ns, sample.invocation_count);
                    if trial.trial_timing.is_stable() {
                        evaluating_candidates.extend([key]);
                    }
                }
                Tier2JobState::Queued(_) | Tier2JobState::Settled | Tier2JobState::Failed => {}
            }
        }
        self.tier2_tracking.max_swap_to_sample_frames = self
            .tier2_tracking
            .max_swap_to_sample_frames
            .max(observed_swap_latency);

        for key in evaluating_candidates {
            self.settle_evaluating_trial(key, retire_after, &mut outcome);
        }
        self.promote_idle_candidates(idle_candidates, &mut outcome);
        outcome
    }

    pub(crate) fn mark_tier2_enqueue_failed_for(&mut self, key: Tier2Key) {
        self.stats.tier2_pending = self.stats.tier2_pending.saturating_sub(1);
        let enable_tier2 = self.enable_tier2;
        let cost_model = self.cost_model.clone();
        let publish_entry = if let Some(slot) = self.pipeline_slot_mut(key) {
            if let PipelineSlot::Ready {
                tier,
                tier2_state,
                tier2_template,
                ..
            } = slot
                && let Tier2JobState::Queued(queued) = tier2_state
            {
                if queued.promoted_from_tier1
                    || !queued.attempted_candidates.is_empty()
                    || *tier == PipelineTier::Tier2Optimized
                {
                    *tier2_state = Tier2JobState::Settled;
                } else {
                    *tier2_state = Tier2JobState::Failed;
                }
                *tier2_template = None;
            }
            published_entry_for_slot(enable_tier2, &cost_model, slot)
        } else {
            None
        };
        if let Some(entry) = publish_entry {
            self.publish_pipeline(key.kind, key.digest, entry);
        }
        self.sync_tier2_tracking(key);
    }
}
