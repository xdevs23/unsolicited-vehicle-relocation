// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::mem;
use std::sync::atomic::{AtomicBool, AtomicU64};

use uvr_gfx_core::{
    ContentDigest, PipelineHandle, PipelineLayoutHandle, PipelineLibraryHandle, PipelineTier,
    SubmissionTicket,
};

use crate::cache::ResolverCache;
use crate::cache_types::{
    PipelineCacheKind, PipelineSlot, PublishedPipeline, RetiredPipeline, TeardownHandles,
    Tier2JobState,
};
use crate::disk_cache::WinnerRecord;
use crate::worker::WorkerDrain;

impl ResolverCache {
    fn remove_retired_meta(&self, handles: &[PipelineHandle]) {
        if !handles.is_empty() {
            self.pipeline_meta
                .modify(|meta| meta.retain(|handle, _| !handles.contains(handle)));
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

    fn mark_tier2_keys(&mut self, keys: Vec<ContentDigest>, next_state: Tier2JobState) {
        for key in keys {
            self.stats.tier2_pending = self.stats.tier2_pending.saturating_sub(1);
            if let Some(PipelineSlot::Ready { tier2_state, .. }) =
                self.linked_pipelines.get_mut(&key)
            {
                *tier2_state = next_state;
            }
        }
    }

    pub fn apply_worker_drain(
        &mut self,
        drain: WorkerDrain,
        retire_after: Option<SubmissionTicket>,
    ) -> (u64, Vec<PipelineHandle>) {
        self.mark_tier2_keys(drain.failed, Tier2JobState::Failed);
        self.mark_tier2_keys(drain.cancelled, Tier2JobState::Idle);

        let mut completed_swaps = 0u64;
        let mut discarded = Vec::new();
        for item in drain.completed {
            self.stats.tier2_pending = self.stats.tier2_pending.saturating_sub(1);
            if let Some(PipelineSlot::Ready {
                handle,
                tier,
                tier2_state,
                ..
            }) = self.linked_pipelines.get_mut(&item.key)
                && *tier != PipelineTier::Tier2Optimized
            {
                let superseded = *handle;
                *handle = item.handle;
                *tier = PipelineTier::Tier2Optimized;
                *tier2_state = Tier2JobState::Promoted;
                if let Some(meta) = self.pipeline_meta.get(&superseded) {
                    let promoted_handle = item.handle;
                    self.pipeline_meta
                        .modify(|map| map.extend([(promoted_handle, meta)]));
                }
                self.publish_pipeline(
                    PipelineCacheKind::Graphics,
                    item.key,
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
                self.next_retirement_seq = self.next_retirement_seq.saturating_add(1);
                self.retiring_pipelines.push(RetiredPipeline {
                    seq: self.next_retirement_seq,
                    handle: superseded,
                    retire_after,
                });
                self.promoted_winners.extend([(
                    item.key,
                    WinnerRecord {
                        strategy: item.strategy,
                        build_us: item.build_us,
                    },
                )]);
                self.stats.tier2_promoted = self.stats.tier2_promoted.saturating_add(1);
                self.stats.tier2_swapped = self.stats.tier2_swapped.saturating_add(1);
                completed_swaps = completed_swaps.saturating_add(1);
            } else {
                discarded.push(item.handle);
            }
        }
        (completed_swaps, discarded)
    }

    pub fn take_teardown_handles(&mut self) -> TeardownHandles {
        let mut pipelines: Vec<PipelineHandle> = self
            .retiring_pipelines
            .drain(..)
            .map(|r| r.handle)
            .chain(
                self.linked_pipelines
                    .values()
                    .chain(self.compute_pipelines.values())
                    .filter_map(|slot| match slot {
                        PipelineSlot::Ready { handle, .. } => Some(*handle),
                        PipelineSlot::Failed(_) => None,
                    }),
            )
            .collect();
        self.linked_pipelines.clear();
        self.compute_pipelines.clear();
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
