// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, GfxError, PipelineCacheIdentity, PipelineKind,
    PipelineStateDescriptor, ShaderStage,
};

use crate::bin_io::{BinReader, BinWriter, decode_draw_variant, encode_draw_variant};
use crate::cache_types::PipelineCacheKind;
use crate::codec::{decode_descriptor, encode_descriptor};
use crate::disk_cache::{
    CacheDecodeFailure, DIGEST_LEN, cache_paths_for, cache_serialization_err, decode_envelope,
    write_envelope_prefix, write_file_atomic,
};
use crate::keys::{compute_pipeline_key, graphics_pipeline_key};

const OBSERVED_MAGIC: [u8; 4] = *b"UVRO";
const OBSERVED_VERSION: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservedPipelineEntry {
    pub desc: PipelineStateDescriptor,
    pub variant: Option<DrawVariantKey>,
    pub stage_digests: Vec<(ShaderStage, ContentDigest)>,
    pub first_seen_ordinal: u64,
    pub hit_count: u64,
}

impl ObservedPipelineEntry {
    pub fn pipeline_key(&self) -> Result<(PipelineCacheKind, ContentDigest), GfxError> {
        match (self.desc.kind, &self.variant) {
            (PipelineKind::Compute, None) => {
                let cs_digest = self
                    .stage_digests
                    .iter()
                    .chain(&self.desc.stage_digests)
                    .find(|(stage, _)| *stage == ShaderStage::Compute)
                    .map(|(_, digest)| *digest)
                    .ok_or_else(cache_serialization_err)?;
                Ok((
                    PipelineCacheKind::Compute,
                    compute_pipeline_key(&self.desc, cs_digest),
                ))
            }
            (PipelineKind::Graphics | PipelineKind::Mesh, Some(variant)) => Ok((
                PipelineCacheKind::Graphics,
                graphics_pipeline_key(&self.desc, variant)?,
            )),
            _ => Err(cache_serialization_err()),
        }
    }
}

pub type ObservedPipelineMap =
    BTreeMap<(PipelineCacheKind, ContentDigest), Arc<ObservedPipelineEntry>>;

#[must_use]
pub fn initial_next_observed_ordinal(observed: &ObservedPipelineMap) -> u64 {
    observed
        .values()
        .map(|entry| entry.first_seen_ordinal)
        .max()
        .map_or(1, |max_ord| max_ord.saturating_add(1))
}

pub fn record_observed_entry(
    observed: &mut ObservedPipelineMap,
    next_ordinal: &mut u64,
    kind: PipelineCacheKind,
    key: ContentDigest,
    desc: &PipelineStateDescriptor,
    variant: Option<&DrawVariantKey>,
    stage_digests: &[(ShaderStage, ContentDigest)],
) {
    if let Some(existing) = observed.get_mut(&(kind, key)) {
        let entry = Arc::make_mut(existing);
        entry.hit_count = entry.hit_count.saturating_add(1);
        return;
    }
    let ordinal = *next_ordinal;
    *next_ordinal = next_ordinal.saturating_add(1);
    let entry = Arc::new(ObservedPipelineEntry {
        desc: desc.clone(),
        variant: variant.cloned(),
        stage_digests: stage_digests.to_vec(),
        first_seen_ordinal: ordinal,
        hit_count: 1,
    });
    observed.extend([((kind, key), entry)]);
}

pub(crate) fn finish_envelope(
    magic: [u8; 4],
    version: u32,
    identity: &PipelineCacheIdentity,
    count_or_len: u32,
    payload: &[u8],
) -> Result<Vec<u8>, GfxError> {
    let total_len = 4usize
        .checked_add(size_of::<u32>() * 5)
        .and_then(|n| n.checked_add(identity.cache_uuid.len()))
        .and_then(|n| n.checked_add(payload.len()))
        .and_then(|n| n.checked_add(DIGEST_LEN))
        .ok_or_else(cache_serialization_err)?;
    let mut buf = Vec::with_capacity(total_len);
    write_envelope_prefix(&mut buf, magic, version, identity, count_or_len);
    buf.extend_from_slice(payload);
    let digest = blake3::hash(&buf);
    buf.extend_from_slice(digest.as_bytes());
    Ok(buf)
}

const fn cache_kind_tag(kind: PipelineCacheKind) -> u8 {
    match kind {
        PipelineCacheKind::Graphics => 0,
        PipelineCacheKind::Compute => 1,
    }
}

const fn cache_kind_from_tag(tag: u8) -> Option<PipelineCacheKind> {
    match tag {
        0 => Some(PipelineCacheKind::Graphics),
        1 => Some(PipelineCacheKind::Compute),
        _ => None,
    }
}

fn encode_observed_entry(
    kind: PipelineCacheKind,
    key: ContentDigest,
    entry: &ObservedPipelineEntry,
) -> Result<Vec<u8>, GfxError> {
    let mut w = BinWriter::new();
    w.write_u8(cache_kind_tag(kind));
    w.write_digest(key);
    encode_descriptor(&mut w, &entry.desc)?;
    match &entry.variant {
        Some(variant) => {
            w.write_u8(1);
            encode_draw_variant(&mut w, variant)?;
        }
        None => w.write_u8(0),
    }
    w.write_len(entry.stage_digests.len())?;
    for &(stage, digest) in &entry.stage_digests {
        w.write_u8(stage.rank());
        w.write_digest(digest);
    }
    w.write_u64(entry.first_seen_ordinal);
    w.write_u64(entry.hit_count);
    Ok(w.into_vec())
}

fn decode_observed_entry(
    raw: &[u8],
) -> Result<(PipelineCacheKind, ContentDigest, ObservedPipelineEntry), CacheDecodeFailure> {
    let mut r = BinReader::new(raw);
    let kind = cache_kind_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let key = r.read_digest()?;
    let desc = decode_descriptor(&mut r)?;
    let variant = match r.read_u8()? {
        0 => None,
        1 => Some(decode_draw_variant(&mut r)?),
        _ => return Err(CacheDecodeFailure::PayloadMalformed),
    };
    let stage_count = r.read_len()?;
    let mut stage_digests = Vec::new();
    for _ in 0..stage_count {
        let stage =
            ShaderStage::from_rank(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
        let digest = r.read_digest()?;
        stage_digests.push((stage, digest));
    }
    let first_seen_ordinal = r.read_u64()?;
    let hit_count = r.read_u64()?;
    if !r.is_empty() {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }
    let entry = ObservedPipelineEntry {
        desc,
        variant,
        stage_digests,
        first_seen_ordinal,
        hit_count,
    };
    let Ok((derived_kind, derived_key)) = entry.pipeline_key() else {
        return Err(CacheDecodeFailure::PayloadMalformed);
    };
    if derived_kind != kind || derived_key != key {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }
    Ok((kind, key, entry))
}

pub fn encode_observed_manifest(
    identity: &PipelineCacheIdentity,
    observed: &ObservedPipelineMap,
) -> Result<Vec<u8>, GfxError> {
    let count = u32::try_from(observed.len()).map_err(|_| cache_serialization_err())?;
    let mut w = BinWriter::new();
    for (&(kind, key), entry) in observed {
        let entry_bytes = encode_observed_entry(kind, key, entry)?;
        w.write_bytes(&entry_bytes)?;
    }
    let payload = w.into_vec();
    finish_envelope(OBSERVED_MAGIC, OBSERVED_VERSION, identity, count, &payload)
}

pub fn decode_observed_manifest(
    expected_identity: &PipelineCacheIdentity,
    raw: &[u8],
) -> Result<ObservedPipelineMap, CacheDecodeFailure> {
    let (count_u32, body) =
        decode_envelope(OBSERVED_MAGIC, OBSERVED_VERSION, expected_identity, raw)?;
    let count = usize::try_from(count_u32).map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
    let mut r = BinReader::new(body);
    let mut out = ObservedPipelineMap::new();
    for idx in 0..count {
        let entry_len = r.read_len()?;
        let entry_slice = r.read_exact(entry_len)?;
        match decode_observed_entry(entry_slice) {
            Ok((kind, key, entry)) => {
                out.extend([((kind, key), Arc::new(entry))]);
            }
            Err(reason) => {
                eprintln!(
                    "uvr-shader-tiers: skipping corrupt observed pipeline entry {idx}: {reason}"
                );
            }
        }
    }
    if !r.is_empty() {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }
    Ok(out)
}

fn feed_observed_structure<'a>(
    mut h: &'a mut blake3::Hasher,
    kind: PipelineCacheKind,
    key: ContentDigest,
    entry: &ObservedPipelineEntry,
) -> &'a mut blake3::Hasher {
    h = h
        .update(&[cache_kind_tag(kind)])
        .update(key.as_bytes())
        .update(&entry.first_seen_ordinal.to_le_bytes())
        .update(entry.desc.pipeline_digest.as_bytes())
        .update(&[u8::from(entry.variant.is_some())]);
    let stage_len = u64::try_from(entry.stage_digests.len()).unwrap_or(u64::MAX);
    h = h.update(&stage_len.to_le_bytes());
    for &(stage, digest) in &entry.stage_digests {
        h = h.update(&[stage.rank()]).update(digest.as_bytes());
    }
    h
}

#[must_use]
pub fn digest_observed_manifest(observed: &ObservedPipelineMap) -> Option<[u8; DIGEST_LEN]> {
    if observed.is_empty() {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    let mut h = &mut hasher;
    for (&(kind, key), entry) in observed {
        h = feed_observed_structure(h, kind, key, entry);
    }
    Some(*h.finalize().as_bytes())
}

#[must_use]
pub fn digest_observed_manifest_with_hits(
    observed: &ObservedPipelineMap,
) -> Option<[u8; DIGEST_LEN]> {
    if observed.is_empty() {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    let mut h = &mut hasher;
    for (&(kind, key), entry) in observed {
        h = feed_observed_structure(h, kind, key, entry).update(&entry.hit_count.to_le_bytes());
    }
    Some(*h.finalize().as_bytes())
}

#[must_use]
pub fn load_observed_manifest(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
) -> ObservedPipelineMap {
    let paths = cache_paths_for(cache_dir, identity);
    match fs::read(&paths.observed) {
        Ok(raw) => match decode_observed_manifest(identity, &raw) {
            Ok(map) => map,
            Err(reason) => {
                eprintln!(
                    "uvr-shader-tiers: rejecting observed pipeline manifest {}: {reason}",
                    paths.observed.display()
                );
                ObservedPipelineMap::new()
            }
        },
        Err(err) if err.kind() == ErrorKind::NotFound => ObservedPipelineMap::new(),
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed reading observed pipeline manifest {}: {err}",
                paths.observed.display()
            );
            ObservedPipelineMap::new()
        }
    }
}

pub fn persist_observed_manifest(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    observed: &ObservedPipelineMap,
) -> Result<u64, GfxError> {
    if observed.is_empty() {
        return Ok(0);
    }
    let paths = cache_paths_for(cache_dir, identity);
    let encoded = encode_observed_manifest(identity, observed)?;
    write_file_atomic(&paths.observed, &encoded).map_err(|err| {
        eprintln!(
            "uvr-shader-tiers: failed persisting observed pipeline manifest {}: {err}",
            paths.observed.display()
        );
        cache_serialization_err()
    })?;
    Ok(u64::try_from(encoded.len()).unwrap_or(u64::MAX))
}
