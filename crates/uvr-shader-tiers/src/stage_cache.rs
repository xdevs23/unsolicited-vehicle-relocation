// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use uvr_gfx_core::{ContentDigest, GfxError, PipelineCacheIdentity, ShaderStage, StageBytecodeRef};
use uvr_shader_core::ResourceBinding;

use crate::bin_io::{BinReader, BinWriter};
use crate::cache_actor::CacheStore;
use crate::compile::CompiledStageEntry;
use crate::disk_cache::{
    CacheDecodeFailure, cache_paths_for, cache_serialization_err, decode_envelope, sync_directory,
    write_file_atomic_with_dir_sync,
};
use crate::observed_cache::{ObservedPipelineMap, finish_envelope};
use crate::stage_codec::{
    decode_compiled_stage, decode_pre_remap_bindings, encode_compiled_stage,
    encode_pre_remap_bindings,
};

mod compiler_fingerprint {
    include!(concat!(env!("OUT_DIR"), "/compiler_fingerprint.rs"));
}

const STAGE_ARTIFACT_MAGIC: [u8; 4] = *b"UVRS";
const STAGE_ARTIFACT_VERSION: u32 = 6;

#[must_use]
pub const fn stage_compiler_fingerprint() -> ContentDigest {
    ContentDigest::from_bytes(compiler_fingerprint::STAGE_COMPILER_FINGERPRINT)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StageArtifactKey {
    pub stage_digest: ContentDigest,
    pub target_fingerprint: ContentDigest,
    pub compiler_fingerprint: ContentDigest,
}

impl StageArtifactKey {
    #[must_use]
    pub fn content_hash(&self) -> ContentDigest {
        let mut hasher = blake3::Hasher::new();
        let digest = hasher
            .update(b"uvr-stage-artifact-v6")
            .update(self.stage_digest.as_bytes())
            .update(self.target_fingerprint.as_bytes())
            .update(self.compiler_fingerprint.as_bytes())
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
    pub compiler_fingerprint: ContentDigest,
    pub raw_bytecode: Vec<u8>,
    pub pre_remap_bindings: Vec<(ContentDigest, Vec<ResourceBinding>)>,
    pub compiled_variants: Vec<PersistedCompiledVariant>,
}

impl StageArtifact {
    #[must_use]
    pub const fn key(&self) -> StageArtifactKey {
        StageArtifactKey {
            stage_digest: self.stage_digest,
            target_fingerprint: self.target_fingerprint,
            compiler_fingerprint: self.compiler_fingerprint,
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
    w.write_digest(artifact.compiler_fingerprint);
    w.write_bytes(&artifact.raw_bytecode)?;
    encode_pre_remap_bindings(&mut w, &artifact.pre_remap_bindings)?;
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
    let compiler_fingerprint = r.read_digest()?;
    if target_fingerprint != expected_key.target_fingerprint
        || compiler_fingerprint != expected_key.compiler_fingerprint
    {
        return Err(CacheDecodeFailure::IdentityMismatch);
    }
    if stage_digest != expected_key.stage_digest {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }
    let raw_bytecode = r.read_bytes()?;
    let pre_remap_bindings = decode_pre_remap_bindings(&mut r)?;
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
        compiler_fingerprint,
        raw_bytecode,
        pre_remap_bindings,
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
    sync_parent_dir: bool,
) -> Result<u64, GfxError> {
    let path = stage_artifact_path(cache_dir, identity, artifact.key());
    let encoded = encode_stage_artifact(identity, artifact)?;
    write_file_atomic_with_dir_sync(&path, &encoded, sync_parent_dir).map_err(|err| {
        eprintln!(
            "uvr-shader-tiers: failed persisting stage artifact {}: {err}",
            path.display()
        );
        cache_serialization_err()
    })?;
    Ok(u64::try_from(encoded.len()).unwrap_or(u64::MAX))
}

pub fn sync_stage_cache_dir(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
) -> Result<(), GfxError> {
    let paths = cache_paths_for(cache_dir, identity);
    sync_directory(&paths.stages_dir).map_err(|err| {
        eprintln!(
            "uvr-shader-tiers: failed syncing stage cache dir {}: {err}",
            paths.stages_dir.display()
        );
        cache_serialization_err()
    })
}

fn optional_file_size(path: &Path) -> io::Result<u64> {
    match fs::metadata(path) {
        Ok(meta) => Ok(meta.len()),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(0),
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed reading cache file metadata {}: {err}",
                path.display()
            );
            Err(err)
        }
    }
}

struct StageFileCandidate {
    path: PathBuf,
    name: String,
    size: u64,
    last_used: SystemTime,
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
        let entry = entry_res?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("stage") {
            continue;
        }
        let meta = match entry.metadata() {
            Ok(meta) => meta,
            Err(err) if err.kind() == ErrorKind::NotFound => continue,
            Err(err) => return Err(err),
        };
        if !meta.is_file() {
            continue;
        }
        let size = meta.len();
        total_bytes = total_bytes.saturating_add(size);
        let name = entry.file_name().to_string_lossy().into_owned();
        if protected_names.contains(&name) {
            continue;
        }
        let last_used = meta
            .accessed()
            .ok()
            .or_else(|| meta.modified().ok())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        candidates.push(StageFileCandidate {
            path,
            name,
            size,
            last_used,
        });
    }
    if total_bytes <= budget_bytes {
        return Ok(0);
    }
    candidates.sort_by(|a, b| {
        a.last_used
            .cmp(&b.last_used)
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
    let stat = rustix::fs::statvfs(cache_dir).map_err(io::Error::from)?;
    let avail_bytes = stat.f_bavail.saturating_mul(stat.f_frsize);
    let non_stage_bytes = optional_file_size(&paths.vkcache)?
        .saturating_add(optional_file_size(&paths.winners)?)
        .saturating_add(optional_file_size(&paths.observed)?);
    prune_stage_cache_to_budget(
        &paths.stages_dir,
        protected_hashes,
        non_stage_bytes,
        avail_bytes,
    )
}

fn merge_pre_remap_bindings(
    dst: &mut Vec<(ContentDigest, Vec<ResourceBinding>)>,
    incoming: &[(ContentDigest, Vec<ResourceBinding>)],
) {
    for (stage_key, bindings) in incoming {
        if !dst.iter().any(|(cur_key, _)| cur_key == stage_key) {
            dst.push((*stage_key, bindings.clone()));
        }
    }
}

fn merge_variants(dst: &mut Vec<PersistedCompiledVariant>, incoming: &[PersistedCompiledVariant]) {
    for variant in incoming {
        if !dst.iter().any(|cur| cur.emitted_key == variant.emitted_key) {
            dst.push(variant.clone());
        }
    }
}

pub(crate) fn insert_pending_stage_artifact(
    pending: &mut BTreeMap<ContentDigest, Arc<StageArtifact>>,
    artifact: Arc<StageArtifact>,
) {
    if let Some(existing_arc) = pending.get_mut(&artifact.stage_digest) {
        let existing = Arc::make_mut(existing_arc);
        if existing.raw_bytecode.is_empty() && !artifact.raw_bytecode.is_empty() {
            existing.raw_bytecode.clone_from(&artifact.raw_bytecode);
        }
        merge_pre_remap_bindings(
            &mut existing.pre_remap_bindings,
            &artifact.pre_remap_bindings,
        );
        merge_variants(&mut existing.compiled_variants, &artifact.compiled_variants);
    } else {
        pending.extend([(artifact.stage_digest, artifact)]);
    }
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
    merge_pre_remap_bindings(
        &mut existing.pre_remap_bindings,
        &incoming.pre_remap_bindings,
    );
    merge_variants(&mut existing.compiled_variants, &incoming.compiled_variants);
    existing
}

#[must_use]
pub fn collect_protected_stage_hashes(
    observed: &ObservedPipelineMap,
    target_fingerprint: ContentDigest,
) -> BTreeSet<ContentDigest> {
    let compiler_fingerprint = stage_compiler_fingerprint();
    let mut hashes = BTreeSet::new();
    for entry in observed.values() {
        for &(_, stage_digest) in entry.stage_digests.iter().chain(&entry.desc.stage_digests) {
            let key = StageArtifactKey {
                stage_digest,
                target_fingerprint,
                compiler_fingerprint,
            };
            hashes.extend([key.content_hash()]);
        }
    }
    hashes
}

pub(crate) struct StageRecordContext<'a> {
    pub(crate) cache: &'a CacheStore,
    pub(crate) cache_dir: Option<&'a Path>,
    pub(crate) identity: &'a PipelineCacheIdentity,
    pub(crate) target_fingerprint: ContentDigest,
    pub(crate) persist_stage_artifacts: bool,
}

pub(crate) struct StageArtifactRecord<'a> {
    pub(crate) stage_ref: StageBytecodeRef<'a>,
    pub(crate) stage_key: ContentDigest,
    pub(crate) pre_bindings: &'a [ResourceBinding],
    pub(crate) emitted_key: ContentDigest,
    pub(crate) entry: &'a CompiledStageEntry,
    pub(crate) only_if_missing_on_disk: bool,
}

pub(crate) fn record_stage_artifact_if_needed(
    ctx: &StageRecordContext<'_>,
    record: &StageArtifactRecord<'_>,
) {
    let (true, Some(cache_dir)) = (ctx.persist_stage_artifacts, ctx.cache_dir) else {
        return;
    };
    let compiler_fingerprint = stage_compiler_fingerprint();
    let key = StageArtifactKey {
        stage_digest: record.stage_ref.digest,
        target_fingerprint: ctx.target_fingerprint,
        compiler_fingerprint,
    };
    if record.only_if_missing_on_disk && stage_artifact_path(cache_dir, ctx.identity, key).exists()
    {
        return;
    }
    ctx.cache.record_stage_artifact(StageArtifact {
        stage: record.stage_ref.stage,
        stage_digest: record.stage_ref.digest,
        target_fingerprint: ctx.target_fingerprint,
        compiler_fingerprint,
        raw_bytecode: record.stage_ref.bytes.to_vec(),
        pre_remap_bindings: vec![(record.stage_key, record.pre_bindings.to_vec())],
        compiled_variants: vec![PersistedCompiledVariant {
            emitted_key: record.emitted_key,
            entry: record.entry.clone(),
        }],
    });
}
