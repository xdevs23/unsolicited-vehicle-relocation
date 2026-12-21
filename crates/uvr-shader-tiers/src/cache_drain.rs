// SPDX-License-Identifier: MIT

use std::collections::{HashSet, VecDeque};
use std::mem;
use std::sync::atomic::{AtomicBool, AtomicU64};

use uvr_gfx_core::{
    PipelineHandle, PipelineLayoutHandle, PipelineLibraryHandle, PipelineTier, SubmissionTicket,
};

use crate::cache::ResolverCache;
use crate::cache_types::{
    PipelineCacheKind, PipelineSlot, PublishedPipeline, TeardownHandles, Tier2JobState,
    published_entry_for_slot,
};
use crate::cost_model::{DeviceCostModel, PipelineTimingAccumulator, Tier2Candidate, Tier2Key};
use crate::disk_cache::{WinnerOutcome, WinnerRecord};
use crate::tier2_state::{ActiveTrial, QueuedTrial};
use crate::worker::{CompletedTier2, Tier2Job, WorkerDrain};
use crate::worker_types::{duration_as_micros_u64, duration_as_nanos_u64};

pub(crate) fn maybe_take_tier2_job(
    enable_tier2: bool,
    cost_model: &DeviceCostModel,
    warm_winner: Option<&WinnerRecord>,
    key: Tier2Key,
    slot: &mut PipelineSlot,
    tier2_pending: &mut u64,
) -> Option<Box<Tier2Job>> {
    if !enable_tier2 {
        return None;
    }
    let PipelineSlot::Ready {
        tier,
        touch_count,
        tier1_compile_ns,
        tier1_timing,
        tier2_state,
        tier2_template,
        ..
    } = slot
    else {
        return None;
    };
    if *tier == PipelineTier::Tier2Optimized || !tier2_state.is_idle() {
        return None;
    }
    if !cost_model.should_promote(*touch_count, warm_winner, *tier1_compile_ns, *tier1_timing) {
        return None;
    }
    let is_warm_winner = matches!(
        warm_winner,
        Some(WinnerRecord {
            outcome: WinnerOutcome::Tier2 { .. },
            ..
        })
    );
    let has_gpl_libs = tier2_template
        .as_ref()
        .is_some_and(|tpl| tpl.has_gpl_libraries());
    let color_formats = tier2_template
        .as_ref()
        .map_or(&[][..], |tpl| tpl.color_formats());
    let candidate =
        cost_model.initial_candidate(key.kind, has_gpl_libs, color_formats, warm_winner)?;
    let template = if cost_model.supports_timestamps() && !is_warm_winner {
        tier2_template.clone()?
    } else {
        tier2_template.take()?
    };
    let (secondary_rank, tertiary_rank) =
        cost_model.priority_ranks(*touch_count, *tier1_compile_ns, *tier1_timing);
    *tier2_state = Tier2JobState::Queued(Box::new(QueuedTrial {
        is_warm_winner,
        incumbent_candidate: None,
        incumbent_timing: *tier1_timing,
        attempted_candidates: Vec::new(),
        remaining_candidates: VecDeque::new(),
        promoted_from_tier1: false,
    }));
    *tier2_pending = tier2_pending.saturating_add(1);
    Some(Box::new(Tier2Job {
        key,
        template,
        candidate,
        secondary_rank,
        tertiary_rank,
    }))
}

impl ResolverCache {
    fn remove_retired_meta(&mut self, handles: &[PipelineHandle]) {
        if !handles.is_empty() {
            self.pipeline_meta
                .modify(|meta| meta.retain(|handle, _| !handles.contains(handle)));
            self.remove_handle_mappings(handles);
        }
    }

    pub fn drain_completed_retirements(
        &mut self,
        completed_tickets: &HashSet<SubmissionTicket>,
    ) -> Vec<PipelineHandle> {
        let mut ready = Vec::new();
        self.retiring_pipelines.retain(|entry| {
            let done = entry
                .retire_after
                .is_some_and(|ticket| completed_tickets.contains(&ticket));
            if done {
                ready.push(entry.handle);
            }
            !done
        });
        self.remove_retired_meta(&ready);
        ready
    }

    pub fn take_retiring_pipelines_through(&mut self, max_seq: u64) -> Vec<PipelineHandle> {
        let mut taken = Vec::new();
        self.retiring_pipelines.retain(|entry| {
            let take = entry.seq <= max_seq;
            if take {
                taken.push(entry.handle);
            }
            !take
        });
        self.remove_retired_meta(&taken);
        taken
    }

    pub(crate) fn settle_aborted_tier2_key(&mut self, key: Tier2Key, failed: bool) {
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
                let has_prior_attempt = queued.promoted_from_tier1
                    || !queued.attempted_candidates.is_empty()
                    || *tier == PipelineTier::Tier2Optimized;
                if has_prior_attempt {
                    *tier2_state = Tier2JobState::Settled;
                    *tier2_template = None;
                } else if failed {
                    *tier2_state = Tier2JobState::Failed;
                    *tier2_template = None;
                } else {
                    *tier2_state = Tier2JobState::Idle;
                }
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

    fn mark_tier2_keys(&mut self, keys: Vec<Tier2Key>, failed: bool) {
        for key in keys {
            self.settle_aborted_tier2_key(key, failed);
        }
    }

    fn finish_completed_tier2_publish(
        &mut self,
        item: &CompletedTier2,
        superseded: PipelineHandle,
        retire_after: Option<SubmissionTicket>,
        direct_promote: bool,
        promoted_from_tier1: bool,
    ) {
        if let Some(meta) = self.pipeline_meta.get(&superseded) {
            let promoted_handle = item.handle;
            self.pipeline_meta
                .modify(|map| map.extend([(promoted_handle, meta)]));
        }
        self.record_handle_mapping(item.handle, item.key);
        self.publish_pipeline(
            item.key.kind,
            item.key.digest,
            PublishedPipeline::Ready {
                handle: item.handle,
                tier: PipelineTier::Tier2Optimized,
                driver_cache_hit: false,
                prewarmed_unclaimed: AtomicBool::new(false),
                async_unclaimed: AtomicBool::new(false),
                needs_observation: AtomicBool::new(false),
                fast_hits: AtomicU64::new(0),
            },
        );
        if direct_promote {
            self.retire_pipeline_handle(superseded, retire_after);
            self.promoted_winners.extend([(
                item.key.digest,
                WinnerRecord {
                    kind: item.key.kind,
                    outcome: WinnerOutcome::Tier2 {
                        strategy: item.strategy,
                        profile: item.profile,
                        build_us: duration_as_micros_u64(item.compile_duration),
                        gpu_exec_ns: None,
                    },
                },
            )]);
            if !promoted_from_tier1 {
                self.stats.tier2_promoted = self.stats.tier2_promoted.saturating_add(1);
            }
        }
        self.stats.tier2_swapped = self.stats.tier2_swapped.saturating_add(1);
        self.sync_tier2_tracking(item.key);
    }

    fn apply_completed_tier2(
        &mut self,
        item: &CompletedTier2,
        retire_after: Option<SubmissionTicket>,
    ) -> Result<bool, PipelineHandle> {
        self.stats.tier2_pending = self.stats.tier2_pending.saturating_sub(1);
        self.cost_model
            .record_tier2_compile(duration_as_nanos_u64(item.compile_duration));

        let supports_timestamps = self.cost_model.supports_timestamps();
        let now = self.tier2_tracking.frame_index;
        let slot_max_gap = match self.pipeline_slot(item.key) {
            Some(PipelineSlot::Ready {
                max_sample_gap_frames,
                ..
            }) => *max_sample_gap_frames,
            Some(PipelineSlot::Failed(_)) | None => 0,
        };
        let expiry_frames = self.tier2_tracking.trial_expiry_frames(slot_max_gap);

        let map = match item.key.kind {
            PipelineCacheKind::Graphics => &mut self.linked_pipelines,
            PipelineCacheKind::Compute => &mut self.compute_pipelines,
        };
        let Some(PipelineSlot::Ready {
            handle,
            tier,
            tier2_state,
            tier2_template,
            ..
        }) = map.get_mut(&item.key.digest)
        else {
            return Err(item.handle);
        };
        let prev_state = mem::replace(tier2_state, Tier2JobState::Settled);
        let Tier2JobState::Queued(mut queued) = prev_state else {
            *tier2_state = prev_state;
            return Err(item.handle);
        };

        let superseded = *handle;
        let superseded_tier = *tier;
        let actual_candidate = Tier2Candidate {
            profile: item.profile,
            strategy: item.strategy,
        };
        let has_gpl_libs = tier2_template
            .as_ref()
            .is_some_and(|tpl| tpl.has_gpl_libraries());
        let direct_promote = !supports_timestamps || queued.is_warm_winner;

        *handle = item.handle;
        *tier = PipelineTier::Tier2Optimized;
        if direct_promote {
            *tier2_state = Tier2JobState::Settled;
            *tier2_template = None;
        } else {
            if !queued.attempted_candidates.contains(&actual_candidate) {
                queued.attempted_candidates.push(actual_candidate);
            }
            let remaining_candidates = if queued.incumbent_candidate.is_none() {
                self.cost_model.followup_candidates(
                    item.key.kind,
                    has_gpl_libs,
                    actual_candidate,
                    item.ir_chars,
                )
            } else {
                queued.remaining_candidates
            };
            *tier2_state = Tier2JobState::Evaluating(Box::new(ActiveTrial {
                candidate: actual_candidate,
                compile_duration: item.compile_duration,
                incumbent_handle: superseded,
                incumbent_tier: superseded_tier,
                incumbent_candidate: queued.incumbent_candidate,
                incumbent_timing: queued.incumbent_timing,
                attempted_candidates: queued.attempted_candidates,
                remaining_candidates,
                trial_timing: PipelineTimingAccumulator::default(),
                promoted_from_tier1: queued.promoted_from_tier1,
                started_frame: now,
                last_sample_frame: now,
                expiry_frames,
            }));
        }

        self.finish_completed_tier2_publish(
            item,
            superseded,
            retire_after,
            direct_promote,
            queued.promoted_from_tier1,
        );
        Ok(direct_promote)
    }

    pub fn apply_worker_drain(
        &mut self,
        drain: WorkerDrain,
        retire_after: Option<SubmissionTicket>,
    ) -> (u64, Vec<PipelineHandle>, bool) {
        self.mark_tier2_keys(drain.failed, true);
        self.mark_tier2_keys(drain.cancelled, false);

        let mut completed_swaps = 0u64;
        let mut discarded = Vec::new();
        let mut winners_updated = false;
        for item in &drain.completed {
            match self.apply_completed_tier2(item, retire_after) {
                Ok(winner_changed) => {
                    completed_swaps = completed_swaps.saturating_add(1);
                    winners_updated |= winner_changed;
                }
                Err(orphan_handle) => discarded.push(orphan_handle),
            }
        }
        (completed_swaps, discarded, winners_updated)
    }

    pub fn take_teardown_handles(&mut self) -> TeardownHandles {
        let mut pipelines: Vec<PipelineHandle> = self
            .retiring_pipelines
            .drain(..)
            .map(|r| r.handle)
            .collect();
        for slot in self
            .linked_pipelines
            .values()
            .chain(self.compute_pipelines.values())
        {
            if let PipelineSlot::Ready {
                handle,
                tier2_state,
                ..
            } = slot
            {
                pipelines.push(*handle);
                if let Some(incumbent) = tier2_state.incumbent_handle() {
                    pipelines.push(incumbent);
                }
            }
        }
        self.linked_pipelines.clear();
        self.compute_pipelines.clear();
        self.handle_to_pipeline.clear();
        self.tier2_tracking.clear();
        self.published_pipelines.clear();
        self.pipeline_meta.clear();
        let libraries: Vec<PipelineLibraryHandle> = [
            &mut self.vertex_input_libs,
            &mut self.pre_raster_libs,
            &mut self.fragment_shader_libs,
            &mut self.fragment_output_libs,
        ]
        .into_iter()
        .flat_map(|m| mem::take(m).into_values())
        .collect();
        let layouts: Vec<PipelineLayoutHandle> =
            mem::take(&mut self.layouts).into_values().collect();
        pipelines.shrink_to_fit();
        TeardownHandles {
            pipelines,
            libraries,
            layouts,
        }
    }
}
