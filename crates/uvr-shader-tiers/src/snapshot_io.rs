// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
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
    winners: Option<[u8; 32]>,
    observed_structural: Option<[u8; 32]>,
    observed_full: Option<[u8; 32]>,
}

impl PersistedCacheState {
    #[must_use]
    pub const fn new(
        vkcache: Option<[u8; 32]>,
        winners: Option<[u8; 32]>,
        observed_structural: Option<[u8; 32]>,
        observed_full: Option<[u8; 32]>,
    ) -> Self {
        Self {
            vkcache,
            winners,
            observed_structural,
            observed_full,
        }
    }
}

pub struct CacheSnapshotContext {
    pub device: Arc<dyn GraphicsDevice>,
    pub cache_dir: PathBuf,
    pub target_fingerprint: ContentDigest,
    pub persist_state: PersistedCacheState,
    pub winners: ConsistentReader<BTreeMap<ContentDigest, WinnerRecord>>,
    pub cache: Arc<CacheStore>,
    pub saved_bytes: Latest<u64>,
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

    pub fn write_stages_only(&mut self) -> Result<u64, GfxError> {
        let pending_stages = self
            .cache
            .take_pending_stage_artifacts()
            .map_err(|err| map_actor_ask_error("cache", err))?;
        if pending_stages.is_empty() {
            return Ok(0);
        }
        let observed = match self.cache.snapshot_observed_pipelines() {
            Ok(obs) => obs,
            Err(err) => {
                self.cache.restore_pending_stage_artifacts(pending_stages);
                return Err(map_actor_ask_error("cache", err));
            }
        };
        let identity = self.device.capabilities().pipeline_cache_id;
        match self.persist_pending_stages(&identity, &pending_stages, &observed) {
            Ok(bytes) => Ok(bytes),
            Err(err) => {
                self.cache.restore_pending_stage_artifacts(pending_stages);
                Err(err)
            }
        }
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
        let vkcache_bytes = match self.device.export_pipeline_cache() {
            Ok(bytes) => bytes,
            Err(err) => {
                self.cache.restore_pending_stage_artifacts(pending_stages);
                return Err(err);
            }
        };
        let vkcache_digest = digest_non_empty(&vkcache_bytes);
        let winners_digest = digest_winners(&winners);
        let observed_structural = digest_observed_manifest(&observed);
        let observed_full = digest_observed_manifest_with_hits(&observed);
        let vk_changed = vkcache_digest != self.persist_state.vkcache;
        let winners_changed = winners_digest != self.persist_state.winners;
        let observed_changed = if flush_hit_counts {
            observed_full != self.persist_state.observed_full
        } else {
            observed_structural != self.persist_state.observed_structural
        };
        if !vk_changed && !winners_changed && !observed_changed && pending_stages.is_empty() {
            return Ok(0);
        }
        let identity = self.device.capabilities().pipeline_cache_id;
        let result = (|| -> Result<u64, GfxError> {
            let mut saved_bytes = 0u64;
            if !pending_stages.is_empty() {
                let stage_bytes =
                    self.persist_pending_stages(&identity, &pending_stages, &observed)?;
                saved_bytes = saved_bytes.saturating_add(stage_bytes);
            }
            if observed_changed {
                if observed.is_empty() {
                    let paths = cache_paths_for(&self.cache_dir, &identity);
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
                    let obs_bytes =
                        persist_observed_manifest(&self.cache_dir, &identity, &observed)?;
                    saved_bytes = saved_bytes.saturating_add(obs_bytes);
                }
            }
            if vk_changed || winners_changed {
                let vk_bytes = persist_disk_cache(
                    &self.cache_dir,
                    &identity,
                    self.target_fingerprint,
                    &vkcache_bytes,
                    &winners,
                )?;
                saved_bytes = saved_bytes.saturating_add(vk_bytes);
            }
            Ok(saved_bytes)
        })();
        let saved_bytes = match result {
            Ok(bytes) => bytes,
            Err(err) => {
                self.cache.restore_pending_stage_artifacts(pending_stages);
                return Err(err);
            }
        };
        if vkcache_digest.is_some() {
            self.persist_state.vkcache = vkcache_digest;
        }
        if winners_digest.is_some() {
            self.persist_state.winners = winners_digest;
        }
        if observed_changed {
            self.persist_state.observed_structural = observed_structural;
            self.persist_state.observed_full = observed_full;
        }
        if self.saved_bytes.publish(saved_bytes) == 0 {
            eprintln!("uvr-shader-tiers: snapshot saved-bytes version wrapped to zero");
        }
        Ok(saved_bytes)
    }
}
