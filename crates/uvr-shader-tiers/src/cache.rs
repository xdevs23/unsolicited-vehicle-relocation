// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use uvr_actor::PublishedMap;
use uvr_gfx_core::{
    ContentDigest, GfxError, GpuCapabilities, PipelineCacheStats, PipelineHandle,
    PipelineLayoutHandle, PipelineLibraryHandle,
};
use uvr_shader_core::ResourceBinding;

use crate::cache_drain::maybe_take_tier2_job;
pub use crate::cache_types::{
    CacheInsertOutcome, CacheLookupOutcome, FrameBoundaryOutcome, LibraryKind, PipelineCacheKind,
    PipelineInsertOrigin, PipelineMetadata, PipelineSlot, PublishedPipeline, ReadyPipelineInsert,
    RetiredPipeline, TeardownHandles, Tier2JobState, WorkerDrainOutcome, destroy_teardown_handles,
    resolved_from_slot,
};
use crate::cache_types::{
    ObservedPipelineInput, published_entry_for_slot, record_created_pipeline_stat,
};
use crate::compile::{CompiledStageEntry, LiftedStageEntry};
use crate::cost_model::{DeviceCostModel, PipelineTimingAccumulator, Tier2Key};
use crate::disk_cache::{StartupCacheData, WinnerOutcome, WinnerRecord};
use crate::observed_cache::{
    ObservedPipelineMap, initial_next_observed_ordinal, record_observed_entry,
};
use crate::tier2_state::Tier2Tracking;

pub struct ResolverCache {
    pub lifted_stages: BTreeMap<ContentDigest, Arc<LiftedStageEntry>>,
    pub stage_pre_bindings: BTreeMap<ContentDigest, Arc<[ResourceBinding]>>,
    pub compiled_stages: BTreeMap<ContentDigest, Arc<CompiledStageEntry>>,
    pub layouts: BTreeMap<ContentDigest, PipelineLayoutHandle>,
    pub vertex_input_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub pre_raster_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub fragment_shader_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub fragment_output_libs: BTreeMap<ContentDigest, PipelineLibraryHandle>,
    pub linked_pipelines: BTreeMap<ContentDigest, PipelineSlot>,
    pub compute_pipelines: BTreeMap<ContentDigest, PipelineSlot>,
    pub handle_to_pipeline: BTreeMap<PipelineHandle, Tier2Key>,
    pub tier2_tracking: Tier2Tracking,
    pub published_pipelines: PublishedMap<(PipelineCacheKind, ContentDigest), PublishedPipeline>,
    pub pipeline_meta: PublishedMap<PipelineHandle, PipelineMetadata>,
    pub warm_winners: BTreeMap<ContentDigest, WinnerRecord>,
    pub promoted_winners: BTreeMap<ContentDigest, WinnerRecord>,
    pub observed_pipelines: ObservedPipelineMap,
    pub next_observed_ordinal: u64,
    pub retiring_pipelines: Vec<RetiredPipeline>,
    pub next_retirement_seq: u64,
    pub enable_tier2: bool,
    pub cost_model: DeviceCostModel,
    pub stats: PipelineCacheStats,
}

impl ResolverCache {
    #[must_use]
    pub fn new(
        caps: &GpuCapabilities,
        gpl_active: bool,
        enable_tier2: bool,
        startup: StartupCacheData,
    ) -> Self {
        let warm_winners_loaded = u64::try_from(startup.warm_winners.len()).unwrap_or(u64::MAX);
        let promoted_winners = startup.warm_winners.clone();
        let next_observed_ordinal = initial_next_observed_ordinal(&startup.observed_pipelines);
        Self {
            lifted_stages: BTreeMap::new(),
            stage_pre_bindings: BTreeMap::new(),
            compiled_stages: BTreeMap::new(),
            layouts: BTreeMap::new(),
            vertex_input_libs: BTreeMap::new(),
            pre_raster_libs: BTreeMap::new(),
            fragment_shader_libs: BTreeMap::new(),
            fragment_output_libs: BTreeMap::new(),
            linked_pipelines: BTreeMap::new(),
            compute_pipelines: BTreeMap::new(),
            handle_to_pipeline: BTreeMap::new(),
            tier2_tracking: Tier2Tracking::default(),
            published_pipelines: PublishedMap::new(),
            pipeline_meta: PublishedMap::new(),
            warm_winners: startup.warm_winners,
            promoted_winners,
            observed_pipelines: startup.observed_pipelines,
            next_observed_ordinal,
            retiring_pipelines: Vec::new(),
            next_retirement_seq: 0,
            enable_tier2,
            cost_model: DeviceCostModel::new(caps),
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
            if delta > 0 {
                let slot_map = match kind {
                    PipelineCacheKind::Graphics => &mut self.linked_pipelines,
                    PipelineCacheKind::Compute => &mut self.compute_pipelines,
                };
                if let Some(PipelineSlot::Ready { touch_count, .. }) = slot_map.get_mut(&key) {
                    *touch_count = touch_count.saturating_add(delta);
                }
                if let Some(obs_arc) = self.observed_pipelines.get_mut(&(kind, key)) {
                    let obs = Arc::make_mut(obs_arc);
                    obs.hit_count = obs.hit_count.saturating_add(delta);
                }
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
        let keys: Vec<(PipelineCacheKind, ContentDigest)> =
            self.observed_pipelines.keys().copied().collect();
        for (kind, key) in keys {
            self.sync_fast_hits_for(Tier2Key { kind, digest: key });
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
        let tier2_key = Tier2Key { kind, digest: key };
        let warm_winner = self.lookup_warm_winner(kind, key);
        let enable_tier2 = self.enable_tier2;
        let cost_model = &self.cost_model;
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
                    cost_model,
                    warm_winner.as_ref(),
                    tier2_key,
                    slot,
                    &mut self.stats.tier2_pending,
                );
                let publish_entry = published_entry_for_slot(enable_tier2, cost_model, slot);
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
        self.sync_tier2_tracking(tier2_key);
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
        let tier2_key = Tier2Key { kind, digest: key };
        let warm_winner = self.lookup_warm_winner(kind, key);
        let enable_tier2 = self.enable_tier2;
        let cost_model = &self.cost_model;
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
                cost_model,
                warm_winner.as_ref(),
                tier2_key,
                existing_slot,
                &mut self.stats.tier2_pending,
            );
            let publish_entry = published_entry_for_slot(enable_tier2, cost_model, existing_slot);
            if let Some(entry) = publish_entry {
                self.publish_pipeline(kind, key, entry);
            }
            self.sync_tier2_tracking(tier2_key);
            return CacheInsertOutcome::Existing {
                resolved,
                tier2_job,
            };
        }

        self.insert_new_ready_slot(tier2_key, warm_winner.as_ref(), insert)
    }

    fn insert_new_ready_slot(
        &mut self,
        tier2_key: Tier2Key,
        warm_winner: Option<&WinnerRecord>,
        insert: ReadyPipelineInsert,
    ) -> CacheInsertOutcome {
        let kind = tier2_key.kind;
        let key = tier2_key.digest;
        let enable_tier2 = self.enable_tier2;
        let is_prewarm = insert.origin == PipelineInsertOrigin::Prewarm;
        let warm_outcome = warm_winner.map(|winner| &winner.outcome);
        let warm_keep_tier1 = matches!(warm_outcome, Some(WinnerOutcome::KeepTier1 { .. }));
        let first_use_promotes =
            enable_tier2 && is_prewarm && matches!(warm_outcome, Some(WinnerOutcome::Tier2 { .. }));
        let (initial_state, initial_template) = if warm_keep_tier1 {
            (Tier2JobState::Settled, None)
        } else {
            (Tier2JobState::Idle, insert.tier2_template)
        };
        let mut new_slot = PipelineSlot::Ready {
            handle: insert.handle,
            tier: insert.tier,
            driver_cache_hit: insert.driver_cache_hit,
            touch_count: u64::from(!is_prewarm),
            tier1_compile_ns: insert.compile_nanos,
            tier1_timing: PipelineTimingAccumulator::default(),
            last_sample_frame: None,
            max_sample_gap_frames: 0,
            tier2_state: initial_state,
            tier2_template: initial_template,
            prewarmed: is_prewarm,
            prewarm_claimed: false,
            async_unclaimed: insert.origin == PipelineInsertOrigin::AsyncGraphics,
            already_observed: insert.already_observed || insert.observed.is_some(),
        };
        let tier2_job = maybe_take_tier2_job(
            enable_tier2,
            &self.cost_model,
            warm_winner,
            tier2_key,
            &mut new_slot,
            &mut self.stats.tier2_pending,
        );
        let publish_entry = (!first_use_promotes)
            .then(|| published_entry_for_slot(enable_tier2, &self.cost_model, &new_slot))
            .flatten();
        match kind {
            PipelineCacheKind::Graphics => self.linked_pipelines.extend([(key, new_slot)]),
            PipelineCacheKind::Compute => self.compute_pipelines.extend([(key, new_slot)]),
        }
        let handle = insert.handle;
        self.record_handle_mapping(handle, tier2_key);
        self.sync_tier2_tracking(tier2_key);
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

    pub fn mark_tier2_enqueue_failed(&mut self, key: Tier2Key) {
        self.settle_aborted_tier2_key(key, true);
    }
}
