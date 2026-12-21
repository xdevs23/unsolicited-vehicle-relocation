// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use uvr_actor::ConsistentCell;
use uvr_gfx_core::{ContentDigest, GfxError, PipelineCacheIdentity, ShaderStage};

use crate::bin_io::{BinReader, BinWriter};
use crate::compile::CompiledStageEntry;
use crate::disk_cache::{
    CacheDecodeFailure, cache_paths_for, cache_serialization_err, decode_envelope,
    write_file_atomic,
};
use crate::observed_cache::{ObservedPipelineMap, finish_envelope};
use crate::stage_codec::{decode_compiled_stage, encode_compiled_stage};

const STAGE_ARTIFACT_MAGIC: [u8; 4] = *b"UVRS";
const STAGE_ARTIFACT_VERSION: u32 = 1;
pub const STAGE_COMPILER_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StageArtifactKey {
    pub stage_digest: ContentDigest,
    pub target_fingerprint: ContentDigest,
    pub compiler_version: u32,
}

impl StageArtifactKey {
    #[must_use]
    pub fn content_hash(&self) -> ContentDigest {
        let mut hasher = blake3::Hasher::new();
        let digest = hasher
            .update(b"uvr-stage-artifact-v1")
            .update(self.stage_digest.as_bytes())
            .update(self.target_fingerprint.as_bytes())
            .update(&self.compiler_version.to_le_bytes())
            .finalize();
        ContentDigest::from_bytes(*digest.as_bytes())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistedCompiledVariant {
    pub emitted_key: ContentDigest,
    pub entry: CompiledStageEntry,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageArtifact {
    pub stage: ShaderStage,
    pub stage_digest: ContentDigest,
    pub target_fingerprint: ContentDigest,
    pub compiler_version: u32,
    pub raw_bytecode: Vec<u8>,
    pub compiled_variants: Vec<PersistedCompiledVariant>,
}

impl StageArtifact {
    #[must_use]
    pub const fn key(&self) -> StageArtifactKey {
        StageArtifactKey {
            stage_digest: self.stage_digest,
            target_fingerprint: self.target_fingerprint,
            compiler_version: self.compiler_version,
        }
    }
}

#[must_use]
pub fn stage_artifact_path(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    key: StageArtifactKey,
) -> PathBuf {
    let paths = cache_paths_for(cache_dir, identity);
    paths
        .stages_dir
        .join(format!("{}.stage", key.content_hash()))
}

pub fn encode_stage_artifact(
    identity: &PipelineCacheIdentity,
    artifact: &StageArtifact,
) -> Result<Vec<u8>, GfxError> {
    let mut w = BinWriter::new();
    w.write_u8(artifact.stage.rank());
    w.write_digest(artifact.stage_digest);
    w.write_digest(artifact.target_fingerprint);
    w.write_u32(artifact.compiler_version);
    w.write_bytes(&artifact.raw_bytecode)?;
    w.write_len(artifact.compiled_variants.len())?;
    for variant in &artifact.compiled_variants {
        w.write_digest(variant.emitted_key);
        encode_compiled_stage(&mut w, &variant.entry)?;
    }
    let payload = w.into_vec();
    let payload_len = u32::try_from(payload.len()).map_err(|_| cache_serialization_err())?;
    finish_envelope(
        STAGE_ARTIFACT_MAGIC,
        STAGE_ARTIFACT_VERSION,
        identity,
        payload_len,
        &payload,
    )
}

pub fn decode_stage_artifact(
    expected_identity: &PipelineCacheIdentity,
    expected_key: StageArtifactKey,
    raw: &[u8],
) -> Result<StageArtifact, CacheDecodeFailure> {
    let (payload_len, body) = decode_envelope(
        STAGE_ARTIFACT_MAGIC,
        STAGE_ARTIFACT_VERSION,
        expected_identity,
        raw,
    )?;
    let expected_len =
        usize::try_from(payload_len).map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
    if body.len() != expected_len {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }
    let mut r = BinReader::new(body);
    let stage = ShaderStage::from_rank(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let stage_digest = r.read_digest()?;
    let target_fingerprint = r.read_digest()?;
    let compiler_version = r.read_u32()?;
    if target_fingerprint != expected_key.target_fingerprint
        || compiler_version != expected_key.compiler_version
    {
        return Err(CacheDecodeFailure::IdentityMismatch);
    }
    if stage_digest != expected_key.stage_digest {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }
    let raw_bytecode = r.read_bytes()?;
    let variant_count = r.read_len()?;
    let mut compiled_variants = Vec::new();
    for _ in 0..variant_count {
        let emitted_key = r.read_digest()?;
        let entry = decode_compiled_stage(&mut r)?;
        compiled_variants.push(PersistedCompiledVariant { emitted_key, entry });
    }
    if !r.is_empty() {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }
    Ok(StageArtifact {
        stage,
        stage_digest,
        target_fingerprint,
        compiler_version,
        raw_bytecode,
        compiled_variants,
    })
}

#[must_use]
pub fn load_stage_artifact(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    key: StageArtifactKey,
) -> Option<StageArtifact> {
    let path = stage_artifact_path(cache_dir, identity, key);
    match fs::read(&path) {
        Ok(raw) => match decode_stage_artifact(identity, key, &raw) {
            Ok(artifact) => Some(artifact),
            Err(reason) => {
                eprintln!(
                    "uvr-shader-tiers: rejecting stage artifact {}: {reason}",
                    path.display()
                );
                None
            }
        },
        Err(err) if err.kind() == ErrorKind::NotFound => None,
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed reading stage artifact {}: {err}",
                path.display()
            );
            None
        }
    }
}

pub fn persist_stage_artifact(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    artifact: &StageArtifact,
) -> Result<u64, GfxError> {
    let path = stage_artifact_path(cache_dir, identity, artifact.key());
    let encoded = encode_stage_artifact(identity, artifact)?;
    write_file_atomic(&path, &encoded).map_err(|err| {
        eprintln!(
            "uvr-shader-tiers: failed persisting stage artifact {}: {err}",
            path.display()
        );
        cache_serialization_err()
    })?;
    Ok(u64::try_from(encoded.len()).unwrap_or(u64::MAX))
}

#[must_use]
pub const fn derive_storage_budget_bytes(avail_bytes: u64, current_cache_bytes: u64) -> u64 {
    avail_bytes.saturating_add(current_cache_bytes) >> 4
}

fn file_size_or_zero(path: &Path) -> u64 {
    fs::metadata(path).map_or(0, |meta| meta.len())
}

struct StageFileCandidate {
    path: PathBuf,
    name: String,
    size: u64,
    modified: SystemTime,
    protected: bool,
}

pub fn prune_stage_cache_to_budget(
    stages_dir: &Path,
    protected_hashes: &BTreeSet<ContentDigest>,
    non_stage_cache_bytes: u64,
    budget_bytes: u64,
) -> io::Result<u64> {
    let entries = match fs::read_dir(stages_dir) {
        Ok(iter) => iter,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(err),
    };
    let protected_names: BTreeSet<String> = protected_hashes
        .iter()
        .map(|hash| format!("{hash}.stage"))
        .collect();
    let mut candidates = Vec::new();
    let mut total_bytes = non_stage_cache_bytes;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("stage") {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let size = meta.len();
        let name = entry.file_name().to_string_lossy().into_owned();
        let modified = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        let protected = protected_names.contains(&name);
        total_bytes = total_bytes.saturating_add(size);
        candidates.push(StageFileCandidate {
            path,
            name,
            size,
            modified,
            protected,
        });
    }
    if total_bytes <= budget_bytes {
        return Ok(0);
    }
    candidates.sort_by(|a, b| {
        a.protected
            .cmp(&b.protected)
            .then_with(|| a.modified.cmp(&b.modified))
            .then_with(|| a.name.cmp(&b.name))
    });
    let mut reclaimed = 0u64;
    for candidate in candidates {
        if total_bytes <= budget_bytes {
            break;
        }
        match fs::remove_file(&candidate.path) {
            Ok(()) => {
                total_bytes = total_bytes.saturating_sub(candidate.size);
                reclaimed = reclaimed.saturating_add(candidate.size);
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }
    Ok(reclaimed)
}

pub fn enforce_storage_budget(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    protected_hashes: &BTreeSet<ContentDigest>,
) -> io::Result<u64> {
    let paths = cache_paths_for(cache_dir, identity);
    if !paths.stages_dir.exists() {
        return Ok(0);
    }
    let stat = rustix::fs::statvfs(cache_dir).map_err(io::Error::from)?;
    let avail_bytes = stat.f_bavail.saturating_mul(stat.f_frsize);
    let non_stage_bytes = file_size_or_zero(&paths.vkcache)
        .saturating_add(file_size_or_zero(&paths.winners))
        .saturating_add(file_size_or_zero(&paths.observed));
    let mut stage_bytes = 0u64;
    for entry in fs::read_dir(&paths.stages_dir)?.flatten() {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("stage")
            && let Ok(meta) = entry.metadata()
            && meta.is_file()
        {
            stage_bytes = stage_bytes.saturating_add(meta.len());
        }
    }
    let current_total = non_stage_bytes.saturating_add(stage_bytes);
    let budget = derive_storage_budget_bytes(avail_bytes, current_total);
    prune_stage_cache_to_budget(&paths.stages_dir, protected_hashes, non_stage_bytes, budget)
}

fn merge_variants(dst: &mut Vec<PersistedCompiledVariant>, incoming: &[PersistedCompiledVariant]) {
    for variant in incoming {
        if !dst.iter().any(|cur| cur.emitted_key == variant.emitted_key) {
            dst.push(variant.clone());
        }
    }
}

pub fn record_pending_stage_artifact(
    pending: &ConsistentCell<BTreeMap<ContentDigest, StageArtifact>>,
    artifact: &StageArtifact,
) {
    pending.modify(|current| {
        let mut next = current.clone();
        if let Some(existing) = next.get_mut(&artifact.stage_digest) {
            if existing.raw_bytecode.is_empty() && !artifact.raw_bytecode.is_empty() {
                existing.raw_bytecode.clone_from(&artifact.raw_bytecode);
            }
            merge_variants(&mut existing.compiled_variants, &artifact.compiled_variants);
        } else {
            next.extend([(artifact.stage_digest, artifact.clone())]);
        }
        (next, ())
    });
}

#[must_use]
pub fn merge_with_existing_stage_artifact(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    incoming: &StageArtifact,
) -> StageArtifact {
    let Some(mut existing) = load_stage_artifact(cache_dir, identity, incoming.key()) else {
        return incoming.clone();
    };
    if existing.raw_bytecode.is_empty() && !incoming.raw_bytecode.is_empty() {
        existing.raw_bytecode.clone_from(&incoming.raw_bytecode);
    }
    merge_variants(&mut existing.compiled_variants, &incoming.compiled_variants);
    existing
}

#[must_use]
pub fn collect_protected_stage_hashes(
    observed: &ObservedPipelineMap,
    target_fingerprint: ContentDigest,
) -> BTreeSet<ContentDigest> {
    let mut hashes = BTreeSet::new();
    for entry in observed.values() {
        for &(_, stage_digest) in entry.stage_digests.iter().chain(&entry.desc.stage_digests) {
            let key = StageArtifactKey {
                stage_digest,
                target_fingerprint,
                compiler_version: STAGE_COMPILER_VERSION,
            };
            hashes.extend([key.content_hash()]);
        }
    }
    hashes
}
