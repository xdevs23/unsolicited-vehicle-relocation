// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_actor::PublishedMap;
use uvr_gfx_core::{
    ContentDigest, GfxError, PipelineCacheStats, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle,
};

pub use crate::cache_types::{
    CacheInsertOutcome, CacheLookupOutcome, FrameBoundaryOutcome, LibraryKind, PipelineCacheKind,
    PipelineInsertOrigin, PipelineMetadata, PipelineSlot, PublishedPipeline, ReadyPipelineInsert,
    RetiredPipeline, TeardownHandles, Tier2BuildTemplate, Tier2JobState, WorkerDrainOutcome,
    destroy_teardown_handles, resolved_from_slot,
};
use crate::cache_types::{
    ObservedPipelineInput, maybe_take_tier2_job, published_entry_for_slot,
    record_created_pipeline_stat,
};
use crate::compile::{CompiledStageEntry, LiftedStageEntry};
use crate::disk_cache::{StartupCacheData, WinnerRecord};
use crate::observed_cache::{
    ObservedPipelineMap, initial_next_observed_ordinal, record_observed_entry,
};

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

    pub(crate) fn publish_pipeline(
        &mut self,
        kind: PipelineCacheKind,
        key: ContentDigest,
        entry: PublishedPipeline,
    ) {
        if let Some(existing) = self.published_pipelines.get(&(kind, key))
            && let PublishedPipeline::Ready {
                handle: existing_handle,
                tier: existing_tier,
                prewarmed_unclaimed: existing_prewarm,
                async_unclaimed: existing_async,
                needs_observation: existing_obs,
                fast_hits: existing_hits,
                ..
            } = existing.as_ref()
        {
            if let PublishedPipeline::Ready {
                handle: new_handle,
                tier: new_tier,
                prewarmed_unclaimed: new_prewarm,
                async_unclaimed: new_async,
                needs_observation: new_obs,
                ..
            } = &entry
                && existing_handle == new_handle
                && existing_tier == new_tier
            {
                if !new_prewarm.load(Ordering::Relaxed) {
                    existing_prewarm.store(false, Ordering::Release);
                }
                if !new_async.load(Ordering::Relaxed) {
                    existing_async.store(false, Ordering::Release);
                }
                if !new_obs.load(Ordering::Relaxed) {
                    existing_obs.store(false, Ordering::Release);
                }
                return;
            }
            let delta = existing_hits.swap(0, Ordering::AcqRel);
            if delta > 0
                && let Some(obs_arc) = self.observed_pipelines.get_mut(&(kind, key))
            {
                let obs = Arc::make_mut(obs_arc);
                obs.hit_count = obs.hit_count.saturating_add(delta);
            }
        }
        let published = Arc::new(entry);
        self.published_pipelines
            .modify(|map| map.extend([((kind, key), published)]));
    }

    #[must_use]
    pub fn has_ready_pipeline(&self, kind: PipelineCacheKind, key: ContentDigest) -> bool {
        let map = match kind {
            PipelineCacheKind::Graphics => &self.linked_pipelines,
            PipelineCacheKind::Compute => &self.compute_pipelines,
        };
        matches!(map.get(&key), Some(PipelineSlot::Ready { .. }))
    }

    pub fn record_observed_pipeline(
        &mut self,
        kind: PipelineCacheKind,
        key: ContentDigest,
        obs: &ObservedPipelineInput,
    ) {
        record_observed_entry(
            &mut self.observed_pipelines,
            &mut self.next_observed_ordinal,
            kind,
            key,
            &obs.desc,
            obs.variant.as_ref(),
            &obs.stage_digests,
        );
        let map = match kind {
            PipelineCacheKind::Graphics => &mut self.linked_pipelines,
            PipelineCacheKind::Compute => &mut self.compute_pipelines,
        };
        if let Some(PipelineSlot::Ready {
            already_observed, ..
        }) = map.get_mut(&key)
        {
            *already_observed = true;
        }
    }

    pub fn prune_observed_pipeline(&mut self, kind: PipelineCacheKind, key: ContentDigest) -> bool {
        self.observed_pipelines.remove(&(kind, key)).is_some()
    }

    pub fn snapshot_observed_pipelines(&mut self) -> ObservedPipelineMap {
        for (&(kind, key), obs_arc) in &mut self.observed_pipelines {
            if let Some(published) = self.published_pipelines.get(&(kind, key))
                && let PublishedPipeline::Ready { fast_hits, .. } = published.as_ref()
            {
                let delta = fast_hits.swap(0, Ordering::AcqRel);
                if delta > 0 {
                    let obs = Arc::make_mut(obs_arc);
                    obs.hit_count = obs.hit_count.saturating_add(delta);
                }
            }
        }
        self.observed_pipelines.clone()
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
                driver_cache_hit,
                touch_count,
                prewarmed,
                prewarm_claimed,
                async_unclaimed,
                already_observed,
                ..
            } => {
                *touch_count = touch_count.saturating_add(1);
                if *prewarmed && !*prewarm_claimed {
                    *prewarm_claimed = true;
                    self.stats.prewarm_hits = self.stats.prewarm_hits.saturating_add(1);
                }
                let first_async_claim = *async_unclaimed;
                if first_async_claim {
                    *async_unclaimed = false;
                } else {
                    self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
                }
                let needs_observation = !*already_observed;
                *already_observed = true;
                if let Some(obs_arc) = self.observed_pipelines.get_mut(&(kind, key)) {
                    let obs = Arc::make_mut(obs_arc);
                    obs.hit_count = obs.hit_count.saturating_add(1);
                }
                let resolved = resolved_from_slot(
                    *handle,
                    *tier,
                    !first_async_claim,
                    first_async_claim && *driver_cache_hit,
                );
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
                already_observed,
                ..
            } = existing_slot
        {
            if insert.observed.is_some() {
                *already_observed = true;
            }
            let resolved = resolved_from_slot(*existing_handle, *existing_tier, true, false);
            if insert.origin == PipelineInsertOrigin::Prewarm {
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
            let publish_entry = published_entry_for_slot(self.enable_tier2, kind, existing_slot);
            if let Some(entry) = publish_entry {
                self.publish_pipeline(kind, key, entry);
            }
            return CacheInsertOutcome::Existing {
                resolved,
                tier2_job,
            };
        }

        let is_prewarm = insert.origin == PipelineInsertOrigin::Prewarm;
        let is_async_graphics = insert.origin == PipelineInsertOrigin::AsyncGraphics;
        let mut new_slot = PipelineSlot::Ready {
            handle: insert.handle,
            tier: insert.tier,
            driver_cache_hit: insert.driver_cache_hit,
            touch_count: u64::from(!is_prewarm),
            tier2_state: Tier2JobState::Idle,
            tier2_template: insert.tier2_template,
            prewarmed: is_prewarm,
            prewarm_claimed: false,
            async_unclaimed: is_async_graphics,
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
}
