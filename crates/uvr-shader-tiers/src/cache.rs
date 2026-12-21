// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};
use std::mem;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use uvr_actor::PublishedMap;
use uvr_gfx_core::{
    ContentDigest, GfxError, PipelineCacheStats, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle, PipelineTier, SubmissionTicket,
};

pub use crate::cache_types::{
    CacheInsertOutcome, CacheLookupOutcome, FrameBoundaryOutcome, LibraryKind, PipelineCacheKind,
    PipelineMetadata, PipelineSlot, PublishedPipeline, ReadyPipelineInsert, RetiredPipeline,
    TeardownHandles, Tier2BuildTemplate, Tier2JobState, WorkerDrainOutcome,
    destroy_teardown_handles, resolved_from_slot,
};
use crate::cache_types::{
    maybe_take_tier2_job, published_entry_for_slot, record_created_pipeline_stat,
};
use crate::compile::{CompiledStageEntry, LiftedStageEntry};
use crate::disk_cache::{StartupCacheData, WinnerRecord};
use crate::observed_cache::{
    ObservedPipelineMap, initial_next_observed_ordinal, record_observed_entry,
};
use crate::worker::WorkerDrain;

pub struct ResolverCache {
    pub lifted_stages: BTreeMap<ContentDigest, LiftedStageEntry>,
    pub compiled_stages: BTreeMap<ContentDigest, CompiledStageEntry>,
    pub layouts: BTreeMap<ContentDigest, PipelineLayoutHandle>,
    pub vertex_input_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub pre_raster_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub fragment_shader_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub fragment_output_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub linked_pipelines: BTreeMap<ContentDigest, PipelineSlot>,
    pub compute_pipelines: BTreeMap<ContentDigest, PipelineSlot>,
    pub published_pipelines: PublishedMap<(PipelineCacheKind, ContentDigest), PublishedPipeline>,
    pub pipeline_meta: PublishedMap<PipelineHandle, PipelineMetadata>,
    pub warm_winners: BTreeMap<ContentDigest, WinnerRecord>,
    pub promoted_winners: BTreeMap<ContentDigest, WinnerRecord>,
    pub observed_pipelines: ObservedPipelineMap,
    pub next_observed_ordinal: u64,
    pub retiring_pipelines: Vec<RetiredPipeline>,
    pub next_retirement_seq: u64,
    pub enable_tier2: bool,
    pub stats: PipelineCacheStats,
}

impl ResolverCache {
    #[must_use]
    pub fn new(gpl_active: bool, enable_tier2: bool, startup: StartupCacheData) -> Self {
        let warm_winners_loaded = u64::try_from(startup.warm_winners.len()).unwrap_or(u64::MAX);
        let promoted_winners = startup.warm_winners.clone();
        let next_observed_ordinal = initial_next_observed_ordinal(&startup.observed_pipelines);
        Self {
            lifted_stages: BTreeMap::new(),
            compiled_stages: BTreeMap::new(),
            layouts: BTreeMap::new(),
            vertex_input_libs: BTreeMap::new(),
            pre_raster_libs: BTreeMap::new(),
            fragment_shader_libs: BTreeMap::new(),
            fragment_output_libs: BTreeMap::new(),
            linked_pipelines: BTreeMap::new(),
            compute_pipelines: BTreeMap::new(),
            published_pipelines: PublishedMap::new(),
            pipeline_meta: PublishedMap::new(),
            warm_winners: startup.warm_winners,
            promoted_winners,
            observed_pipelines: startup.observed_pipelines,
            next_observed_ordinal,
            retiring_pipelines: Vec::new(),
            next_retirement_seq: 0,
            enable_tier2,
            stats: PipelineCacheStats {
                gpl_active,
                disk_cache_loaded_bytes: startup.loaded_vkcache_bytes,
                warm_winners_loaded,
                ..PipelineCacheStats::default()
            },
        }
    }

    fn publish_pipeline(
        &self,
        kind: PipelineCacheKind,
        key: ContentDigest,
        entry: PublishedPipeline,
    ) {
        let published = Arc::new(entry);
        self.published_pipelines
            .modify(|map| map.extend([((kind, key), published)]));
    }

    #[must_use]
    pub fn lookup_library(
        &self,
        kind: LibraryKind,
        key: ContentDigest,
    ) -> Option<PipelineLibraryHandle> {
        let map = match kind {
            LibraryKind::VertexInput => &self.vertex_input_libs,
            LibraryKind::PreRasterization => &self.pre_raster_libs,
            LibraryKind::FragmentShader => &self.fragment_shader_libs,
            LibraryKind::FragmentOutput => &self.fragment_output_libs,
        };
        map.get(&key).copied()
    }

    pub fn insert_library(
        &mut self,
        kind: LibraryKind,
        key: ContentDigest,
        handle: PipelineLibraryHandle,
    ) -> Result<PipelineLibraryHandle, PipelineLibraryHandle> {
        let (map, stat) = match kind {
            LibraryKind::VertexInput => (
                &mut self.vertex_input_libs,
                &mut self.stats.vertex_input_libraries,
            ),
            LibraryKind::PreRasterization => (
                &mut self.pre_raster_libs,
                &mut self.stats.pre_raster_libraries,
            ),
            LibraryKind::FragmentShader => (
                &mut self.fragment_shader_libs,
                &mut self.stats.fragment_shader_libraries,
            ),
            LibraryKind::FragmentOutput => (
                &mut self.fragment_output_libs,
                &mut self.stats.fragment_output_libraries,
            ),
        };
        if let Some(&existing) = map.get(&key) {
            return Err(existing);
        }
        map.extend([(key, handle)]);
        *stat = stat.saturating_add(1);
        Ok(handle)
    }

    pub fn lookup_pipeline(
        &mut self,
        kind: PipelineCacheKind,
        key: ContentDigest,
    ) -> Option<CacheLookupOutcome> {
        let is_warm = kind == PipelineCacheKind::Graphics && self.warm_winners.contains_key(&key);
        let enable_tier2 = self.enable_tier2 && kind == PipelineCacheKind::Graphics;
        let map = match kind {
            PipelineCacheKind::Graphics => &mut self.linked_pipelines,
            PipelineCacheKind::Compute => &mut self.compute_pipelines,
        };
        let slot = map.get_mut(&key)?;
        let (outcome, publish_entry) = match slot {
            PipelineSlot::Ready {
                handle,
                tier,
                touch_count,
                prewarmed,
                prewarm_claimed,
                already_observed,
                ..
            } => {
                *touch_count = touch_count.saturating_add(1);
                if *prewarmed && !*prewarm_claimed {
                    *prewarm_claimed = true;
                    self.stats.prewarm_hits = self.stats.prewarm_hits.saturating_add(1);
                }
                let needs_observation = !*already_observed;
                *already_observed = true;
                if let Some(obs) = self.observed_pipelines.get_mut(&(kind, key)) {
                    obs.hit_count = obs.hit_count.saturating_add(1);
                }
                let resolved = resolved_from_slot(*handle, *tier, true, false);
                self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
                let tier2_job = maybe_take_tier2_job(
                    enable_tier2,
                    is_warm,
                    key,
                    slot,
                    &mut self.stats.tier2_pending,
                );
                let publish_entry = published_entry_for_slot(self.enable_tier2, kind, slot);
                (
                    CacheLookupOutcome {
                        result: Ok(resolved),
                        tier2_job,
                        needs_observation,
                    },
                    publish_entry,
                )
            }
            PipelineSlot::Failed(err) => (
                CacheLookupOutcome {
                    result: Err(err.clone()),
                    tier2_job: None,
                    needs_observation: false,
                },
                None,
            ),
        };
        if let Some(entry) = publish_entry {
            self.publish_pipeline(kind, key, entry);
        }
        Some(outcome)
    }

    pub fn insert_pipeline_ready(
        &mut self,
        kind: PipelineCacheKind,
        key: ContentDigest,
        insert: ReadyPipelineInsert,
    ) -> CacheInsertOutcome {
        if let Some(obs) = &insert.observed {
            record_observed_entry(
                &mut self.observed_pipelines,
                &mut self.next_observed_ordinal,
                kind,
                key,
                &obs.desc,
                obs.variant.as_ref(),
                &obs.stage_digests,
            );
        }
        let is_warm = kind == PipelineCacheKind::Graphics && self.warm_winners.contains_key(&key);
        let enable_tier2 = self.enable_tier2 && kind == PipelineCacheKind::Graphics;
        let map = match kind {
            PipelineCacheKind::Graphics => &mut self.linked_pipelines,
            PipelineCacheKind::Compute => &mut self.compute_pipelines,
        };
        if let Some(existing_slot) = map.get_mut(&key)
            && let PipelineSlot::Ready {
                handle: existing_handle,
                tier: existing_tier,
                touch_count,
                ..
            } = existing_slot
        {
            let resolved = resolved_from_slot(*existing_handle, *existing_tier, true, false);
            if insert.is_prewarm {
                return CacheInsertOutcome::Existing {
                    resolved,
                    tier2_job: None,
                };
            }
            *touch_count = touch_count.saturating_add(1);
            self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
            let tier2_job = maybe_take_tier2_job(
                enable_tier2,
                is_warm,
                key,
                existing_slot,
                &mut self.stats.tier2_pending,
            );
            if let Some(entry) = published_entry_for_slot(self.enable_tier2, kind, existing_slot) {
                self.publish_pipeline(kind, key, entry);
            }
            return CacheInsertOutcome::Existing {
                resolved,
                tier2_job,
            };
        }

        let mut new_slot = PipelineSlot::Ready {
            handle: insert.handle,
            tier: insert.tier,
            touch_count: u64::from(!insert.is_prewarm),
            tier2_state: Tier2JobState::Idle,
            tier2_template: insert.tier2_template,
            prewarmed: insert.is_prewarm,
            prewarm_claimed: false,
            already_observed: insert.already_observed || insert.observed.is_some(),
        };
        let tier2_job = maybe_take_tier2_job(
            enable_tier2,
            is_warm,
            key,
            &mut new_slot,
            &mut self.stats.tier2_pending,
        );
        let publish_entry = published_entry_for_slot(self.enable_tier2, kind, &new_slot);
        map.extend([(key, new_slot)]);
        let handle = insert.handle;
        let metadata = Arc::new(insert.metadata);
        self.pipeline_meta
            .modify(|meta| meta.extend([(handle, metadata)]));
        if let Some(entry) = publish_entry {
            self.publish_pipeline(kind, key, entry);
        }
        record_created_pipeline_stat(&mut self.stats, kind, insert.tier, insert.driver_cache_hit);
        CacheInsertOutcome::Inserted {
            resolved: resolved_from_slot(
                insert.handle,
                insert.tier,
                false,
                insert.driver_cache_hit,
            ),
            tier2_job,
        }
    }

    pub fn record_pipeline_failure(
        &mut self,
        kind: PipelineCacheKind,
        key: ContentDigest,
        err: GfxError,
    ) {
        let map = match kind {
            PipelineCacheKind::Graphics => &mut self.linked_pipelines,
            PipelineCacheKind::Compute => &mut self.compute_pipelines,
        };
        if !map.contains_key(&key) {
            let published = PublishedPipeline::Failed(err.clone());
            map.extend([(key, PipelineSlot::Failed(err))]);
            self.publish_pipeline(kind, key, published);
        }
    }

    pub fn mark_tier2_enqueue_failed(&mut self, key: ContentDigest) {
        self.stats.tier2_pending = self.stats.tier2_pending.saturating_sub(1);
        let publish_entry = if let Some(slot) = self.linked_pipelines.get_mut(&key) {
            if let PipelineSlot::Ready { tier2_state, .. } = slot
                && *tier2_state == Tier2JobState::Queued
            {
                *tier2_state = Tier2JobState::Failed;
            }
            published_entry_for_slot(self.enable_tier2, PipelineCacheKind::Graphics, slot)
        } else {
            None
        };
        if let Some(entry) = publish_entry {
            self.publish_pipeline(PipelineCacheKind::Graphics, key, entry);
        }
    }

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
                        prewarmed_unclaimed: AtomicBool::new(false),
                        needs_observation: AtomicBool::new(false),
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
