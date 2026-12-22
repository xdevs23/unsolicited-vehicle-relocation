// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::Arc;

use uvr_actor::{AskError, ConsistentReader, Latest};
use uvr_gfx_core::{ContentDigest, GfxError, GraphicsDevice, PipelineCacheIdentity};

use crate::cache_actor::{CacheStore, map_actor_ask_error};
use crate::disk_cache::{
    WinnerRecord, cache_paths_for, cache_serialization_err, digest_non_empty, digest_winners,
    persist_disk_cache,
};
use crate::observed_cache::{
    ObservedPipelineMap, digest_observed_manifest, digest_observed_manifest_with_hits,
    persist_observed_manifest,
};
use crate::stage_cache::{
    StageArtifact, collect_protected_stage_hashes, enforce_storage_budget,
    merge_with_existing_stage_artifact, persist_stage_artifact, sync_stage_cache_dir,
};
use crate::vkcache_shards::{
    VkCacheShardState, cleanup_known_vkcache_shards, compact_vkcache_shards_if_needed,
    persist_pending_vk_deltas,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SnapshotScope {
    StagesOnly,
    Full,
}

impl SnapshotScope {
    pub(crate) const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Full, _) | (_, Self::Full) => Self::Full,
            (Self::StagesOnly, Self::StagesOnly) => Self::StagesOnly,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotWorkerError {
    Actor(AskError),
    Persist(GfxError),
}

impl fmt::Display for SnapshotWorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Actor(err) => write!(f, "snapshot worker actor error: {err}"),
            Self::Persist(err) => write!(f, "snapshot persistence failed: {err}"),
        }
    }
}

impl Error for SnapshotWorkerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Actor(err) => Some(err),
            Self::Persist(err) => Some(err),
        }
    }
}

pub struct PersistedCacheState {
    vkcache: Option<[u8; 32]>,
    vkcache_shards: VkCacheShardState,
    winners: Option<[u8; 32]>,
    observed_structural: Option<[u8; 32]>,
    observed_full: Option<[u8; 32]>,
}

impl PersistedCacheState {
    #[must_use]
    pub fn new(
        vkcache: Option<[u8; 32]>,
        winners: Option<[u8; 32]>,
        observed_structural: Option<[u8; 32]>,
        observed_full: Option<[u8; 32]>,
    ) -> Self {
        Self {
            vkcache,
            vkcache_shards: VkCacheShardState::default(),
            winners,
            observed_structural,
            observed_full,
        }
    }

    #[must_use]
    pub fn with_vkcache_shards(mut self, shards: VkCacheShardState) -> Self {
        self.vkcache_shards = shards;
        self
    }
}

pub struct CacheSnapshotContext {
    pub device: Arc<dyn GraphicsDevice>,
    pub cache_dir: PathBuf,
    pub target_fingerprint: ContentDigest,
    pub persist_state: PersistedCacheState,
    pub pending_vk_deltas: VecDeque<Vec<u8>>,
    pub winners: ConsistentReader<BTreeMap<ContentDigest, WinnerRecord>>,
    pub cache: Arc<CacheStore>,
    pub saved_bytes: Latest<u64>,
}

enum ExportedVkCache {
    Delta,
    Full {
        bytes: Vec<u8>,
        digest: Option<[u8; 32]>,
    },
}

impl CacheSnapshotContext {
    fn persist_pending_stages(
        &self,
        identity: &PipelineCacheIdentity,
        pending_stages: &BTreeMap<ContentDigest, Arc<StageArtifact>>,
        observed: &ObservedPipelineMap,
    ) -> Result<u64, GfxError> {
        let mut saved_bytes = 0u64;
        for artifact in pending_stages.values() {
            let merged = merge_with_existing_stage_artifact(&self.cache_dir, identity, artifact);
            let art_bytes = persist_stage_artifact(&self.cache_dir, identity, &merged, false)?;
            saved_bytes = saved_bytes.saturating_add(art_bytes);
        }
        sync_stage_cache_dir(&self.cache_dir, identity)?;
        let protected = collect_protected_stage_hashes(observed, self.target_fingerprint);
        if let Err(err) = enforce_storage_budget(&self.cache_dir, identity, &protected) {
            eprintln!("uvr-shader-tiers: failed enforcing stage cache storage budget: {err}");
        }
        Ok(saved_bytes)
    }

    fn persist_stages_and_observed(
        &self,
        identity: &PipelineCacheIdentity,
        pending_stages: &BTreeMap<ContentDigest, Arc<StageArtifact>>,
        observed: &ObservedPipelineMap,
        observed_changed: bool,
    ) -> Result<u64, GfxError> {
        let mut saved_bytes = 0u64;
        if !pending_stages.is_empty() {
            let stage_bytes = self.persist_pending_stages(identity, pending_stages, observed)?;
            saved_bytes = saved_bytes.saturating_add(stage_bytes);
        }
        if observed_changed {
            if observed.is_empty() {
                let paths = cache_paths_for(&self.cache_dir, identity);
                if let Err(err) = fs::remove_file(&paths.observed)
                    && err.kind() != ErrorKind::NotFound
                {
                    eprintln!(
                        "uvr-shader-tiers: failed removing emptied observed manifest {}: {err}",
                        paths.observed.display()
                    );
                    return Err(cache_serialization_err());
                }
            } else {
                let obs_bytes = persist_observed_manifest(&self.cache_dir, identity, observed)?;
                saved_bytes = saved_bytes.saturating_add(obs_bytes);
            }
        }
        Ok(saved_bytes)
    }

    pub fn write_stages_only(&mut self) -> Result<u64, GfxError> {
        let pending_stages = self
            .cache
            .take_pending_stage_artifacts()
            .map_err(|err| map_actor_ask_error("cache", err))?;
        match self.device.export_pipeline_cache_delta() {
            Ok(Some(delta)) if !delta.is_empty() => {
                self.pending_vk_deltas.push_back(delta);
            }
            Ok(_) => {}
            Err(err) => {
                self.cache.restore_pending_stage_artifacts(pending_stages);
                return Err(err);
            }
        }
        if pending_stages.is_empty() && self.pending_vk_deltas.is_empty() {
            return Ok(0);
        }
        let identity = self.device.capabilities().pipeline_cache_id;
        let mut saved_bytes = 0u64;
        if !pending_stages.is_empty() {
            let observed = match self.cache.snapshot_observed_pipelines() {
                Ok(obs) => obs,
                Err(err) => {
                    self.cache.restore_pending_stage_artifacts(pending_stages);
                    return Err(map_actor_ask_error("cache", err));
                }
            };
            match self.persist_pending_stages(&identity, &pending_stages, &observed) {
                Ok(bytes) => saved_bytes = saved_bytes.saturating_add(bytes),
                Err(err) => {
                    self.cache.restore_pending_stage_artifacts(pending_stages);
                    return Err(err);
                }
            }
        }
        if !self.pending_vk_deltas.is_empty() {
            let delta_bytes = persist_pending_vk_deltas(
                &self.cache_dir,
                &identity,
                &mut self.pending_vk_deltas,
                &mut self.persist_state.vkcache_shards,
            )?;
            saved_bytes = saved_bytes.saturating_add(delta_bytes);
        }
        Ok(saved_bytes)
    }

    fn export_vk_cache_for_snapshot(&mut self) -> Result<ExportedVkCache, GfxError> {
        if let Some(delta) = self.device.export_pipeline_cache_delta()? {
            if !delta.is_empty() {
                self.pending_vk_deltas.push_back(delta);
            }
            Ok(ExportedVkCache::Delta)
        } else {
            let bytes = self.device.export_pipeline_cache()?;
            let digest = digest_non_empty(&bytes);
            Ok(ExportedVkCache::Full { bytes, digest })
        }
    }

    fn persist_vk_and_winners(
        &mut self,
        identity: &PipelineCacheIdentity,
        exported: &ExportedVkCache,
        winners: &BTreeMap<ContentDigest, WinnerRecord>,
        vk_changed: bool,
        winners_changed: bool,
        flush_hit_counts: bool,
    ) -> Result<u64, GfxError> {
        let mut saved_bytes = 0u64;
        match exported {
            ExportedVkCache::Delta => {
                if winners_changed {
                    let w_bytes = persist_disk_cache(
                        &self.cache_dir,
                        identity,
                        self.target_fingerprint,
                        &[],
                        winners,
                    )?;
                    saved_bytes = saved_bytes.saturating_add(w_bytes);
                }
                let delta_bytes = persist_pending_vk_deltas(
                    &self.cache_dir,
                    identity,
                    &mut self.pending_vk_deltas,
                    &mut self.persist_state.vkcache_shards,
                )?;
                saved_bytes = saved_bytes.saturating_add(delta_bytes);
                if flush_hit_counts {
                    let compact_bytes = compact_vkcache_shards_if_needed(
                        &self.cache_dir,
                        identity,
                        self.device.as_ref(),
                        &mut self.persist_state.vkcache_shards,
                    )?;
                    saved_bytes = saved_bytes.saturating_add(compact_bytes);
                }
            }
            ExportedVkCache::Full { bytes, .. } => {
                if vk_changed || winners_changed {
                    let vk_bytes = persist_disk_cache(
                        &self.cache_dir,
                        identity,
                        self.target_fingerprint,
                        bytes,
                        winners,
                    )?;
                    saved_bytes = saved_bytes.saturating_add(vk_bytes);
                    if !bytes.is_empty()
                        && !self.persist_state.vkcache_shards.known_shards.is_empty()
                    {
                        cleanup_known_vkcache_shards(
                            &self.cache_dir,
                            identity,
                            &mut self.persist_state.vkcache_shards,
                            u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                        );
                    }
                }
            }
        }
        Ok(saved_bytes)
    }

    pub fn write_snapshot(&mut self, flush_hit_counts: bool) -> Result<u64, GfxError> {
        let winners = self.winners.read();
        let observed = self
            .cache
            .snapshot_observed_pipelines()
            .map_err(|err| map_actor_ask_error("cache", err))?;
        let pending_stages = self
            .cache
            .take_pending_stage_artifacts()
            .map_err(|err| map_actor_ask_error("cache", err))?;
        let exported = match self.export_vk_cache_for_snapshot() {
            Ok(exported) => exported,
            Err(err) => {
                self.cache.restore_pending_stage_artifacts(pending_stages);
                return Err(err);
            }
        };

        let winners_digest = digest_winners(&winners);
        let observed_structural = digest_observed_manifest(&observed);
        let observed_full = digest_observed_manifest_with_hits(&observed);
        let winners_changed = winners_digest != self.persist_state.winners;
        let observed_changed = if flush_hit_counts {
            observed_full != self.persist_state.observed_full
        } else {
            observed_structural != self.persist_state.observed_structural
        };
        let (vk_changed, needs_compaction) = match &exported {
            ExportedVkCache::Delta => (
                !self.pending_vk_deltas.is_empty(),
                flush_hit_counts
                    && (!self.persist_state.vkcache_shards.known_shards.is_empty()
                        || !self.pending_vk_deltas.is_empty()),
            ),
            ExportedVkCache::Full { digest, .. } => (*digest != self.persist_state.vkcache, false),
        };
        if !vk_changed
            && !needs_compaction
            && !winners_changed
            && !observed_changed
            && pending_stages.is_empty()
        {
            return Ok(0);
        }

        let identity = self.device.capabilities().pipeline_cache_id;
        let write_result = self
            .persist_stages_and_observed(&identity, &pending_stages, &observed, observed_changed)
            .and_then(|stage_obs_bytes| {
                self.persist_vk_and_winners(
                    &identity,
                    &exported,
                    &winners,
                    vk_changed,
                    winners_changed,
                    flush_hit_counts,
                )
                .map(|vk_win_bytes| stage_obs_bytes.saturating_add(vk_win_bytes))
            });
        let saved_bytes = match write_result {
            Ok(bytes) => bytes,
            Err(err) => {
                self.cache.restore_pending_stage_artifacts(pending_stages);
                return Err(err);
            }
        };
        if let ExportedVkCache::Full {
            digest: Some(digest),
            ..
        } = exported
        {
            self.persist_state.vkcache = Some(digest);
        }
        if winners_digest.is_some() {
            self.persist_state.winners = winners_digest;
        }
        if observed_changed {
            self.persist_state.observed_structural = observed_structural;
            self.persist_state.observed_full = observed_full;
        }
        let non_compaction_work =
            vk_changed || winners_changed || observed_changed || !pending_stages.is_empty();
        if (saved_bytes > 0 || non_compaction_work) && self.saved_bytes.publish(saved_bytes) == 0 {
            eprintln!("uvr-shader-tiers: snapshot saved-bytes version wrapped to zero");
        }
        Ok(saved_bytes)
    }
}
