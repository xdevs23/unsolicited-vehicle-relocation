// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{ContentDigest, GfxError, PipelineCacheIdentity};
use uvr_shader_core::{LoweringProfile, LoweringTarget};

use crate::bin_io::{BinReader, BinWriter, lowering_target_fingerprint};
use crate::cache_types::PipelineCacheKind;
use crate::disk_cache::{
    CacheDecodeFailure, DIGEST_LEN, cache_serialization_err, decode_envelope, write_envelope_prefix,
};
use crate::stage_cache::stage_compiler_fingerprint;

const WINNERS_MAGIC: [u8; 4] = *b"UVR2";
const WINNERS_VERSION: u32 = 4;
const WINNER_RECORD_VERSION: u8 = 1;
const OUTCOME_KEEP_TIER1: u8 = 0;
const OUTCOME_TIER2: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tier2Strategy {
    LinkTimeOptimized,
    Monolithic,
}

impl Tier2Strategy {
    #[must_use]
    pub const fn to_tag(self) -> u8 {
        match self {
            Self::LinkTimeOptimized => 1,
            Self::Monolithic => 2,
        }
    }

    #[must_use]
    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::LinkTimeOptimized),
            2 => Some(Self::Monolithic),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WinnerOutcome {
    KeepTier1 {
        gpu_exec_ns: Option<u64>,
    },
    Tier2 {
        strategy: Tier2Strategy,
        profile: LoweringProfile,
        build_us: u64,
        gpu_exec_ns: Option<u64>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WinnerRecord {
    pub kind: PipelineCacheKind,
    pub outcome: WinnerOutcome,
}

const fn kind_tag(kind: PipelineCacheKind) -> u8 {
    match kind {
        PipelineCacheKind::Graphics => 0,
        PipelineCacheKind::Compute => 1,
    }
}

const fn kind_from_tag(tag: u8) -> Option<PipelineCacheKind> {
    match tag {
        0 => Some(PipelineCacheKind::Graphics),
        1 => Some(PipelineCacheKind::Compute),
        _ => None,
    }
}

fn write_optional_u64(w: &mut BinWriter, value: Option<u64>) {
    match value {
        Some(ns) => {
            w.write_u8(1);
            w.write_u64(ns);
        }
        None => w.write_u8(0),
    }
}

fn read_optional_u64(r: &mut BinReader<'_>) -> Result<Option<u64>, CacheDecodeFailure> {
    match r.read_u8()? {
        0 => Ok(None),
        1 => Ok(Some(r.read_u64()?)),
        _ => Err(CacheDecodeFailure::PayloadMalformed),
    }
}

fn encode_single_winner_record(
    key: ContentDigest,
    record: &WinnerRecord,
) -> Result<Vec<u8>, GfxError> {
    let mut rec = BinWriter::new();
    rec.write_u8(WINNER_RECORD_VERSION);
    rec.write_digest(key);
    rec.write_u8(kind_tag(record.kind));
    match &record.outcome {
        WinnerOutcome::KeepTier1 { gpu_exec_ns } => {
            rec.write_u8(OUTCOME_KEEP_TIER1);
            write_optional_u64(&mut rec, *gpu_exec_ns);
        }
        WinnerOutcome::Tier2 {
            strategy,
            profile,
            build_us,
            gpu_exec_ns,
        } => {
            rec.write_u8(OUTCOME_TIER2);
            rec.write_u8(strategy.to_tag());
            rec.write_u64(*build_us);
            write_optional_u64(&mut rec, *gpu_exec_ns);
            let profile_bytes = profile.sanitized().encode_canonical();
            rec.write_bytes(&profile_bytes)?;
        }
    }
    Ok(rec.into_vec())
}

fn decode_single_winner_record(
    bytes: &[u8],
    expected_target: &LoweringTarget,
) -> Option<(ContentDigest, WinnerRecord)> {
    let mut r = BinReader::new(bytes);
    if r.read_u8().ok()? != WINNER_RECORD_VERSION {
        return None;
    }
    let key = r.read_digest().ok()?;
    let kind = kind_from_tag(r.read_u8().ok()?)?;
    let outcome = match r.read_u8().ok()? {
        OUTCOME_KEEP_TIER1 => {
            let gpu_exec_ns = read_optional_u64(&mut r).ok()?;
            WinnerOutcome::KeepTier1 { gpu_exec_ns }
        }
        OUTCOME_TIER2 => {
            let strategy = Tier2Strategy::from_tag(r.read_u8().ok()?)?;
            let build_us = r.read_u64().ok()?;
            let gpu_exec_ns = read_optional_u64(&mut r).ok()?;
            let profile_bytes = r.read_bytes().ok()?;
            let profile = LoweringProfile::decode_canonical(&profile_bytes).ok()?;
            if profile.target != *expected_target {
                return None;
            }
            WinnerOutcome::Tier2 {
                strategy,
                profile: profile.sanitized(),
                build_us,
                gpu_exec_ns,
            }
        }
        _ => return None,
    };
    if !r.is_empty() {
        return None;
    }
    Some((key, WinnerRecord { kind, outcome }))
}

pub(crate) fn encode_winners_for_compiler(
    identity: &PipelineCacheIdentity,
    compiler_fingerprint: ContentDigest,
    target_fingerprint: ContentDigest,
    winners: &BTreeMap<ContentDigest, WinnerRecord>,
) -> Result<Vec<u8>, GfxError> {
    let count = u32::try_from(winners.len()).map_err(|_| cache_serialization_err())?;
    let mut w = BinWriter::new();
    w.write_digest(compiler_fingerprint);
    w.write_digest(target_fingerprint);
    for (&key, record) in winners {
        let encoded_record = encode_single_winner_record(key, record)?;
        w.write_bytes(&encoded_record)?;
    }
    let payload = w.into_vec();
    wrap_winners_envelope(identity, count, &payload)
}

pub(crate) fn wrap_winners_envelope(
    identity: &PipelineCacheIdentity,
    count: u32,
    payload: &[u8],
) -> Result<Vec<u8>, GfxError> {
    let total_len = 4usize
        .checked_add(size_of::<u32>() * 5)
        .and_then(|n| n.checked_add(identity.cache_uuid.len()))
        .and_then(|n| n.checked_add(payload.len()))
        .and_then(|n| n.checked_add(DIGEST_LEN))
        .ok_or_else(cache_serialization_err)?;
    let mut buf = Vec::with_capacity(total_len);
    write_envelope_prefix(&mut buf, WINNERS_MAGIC, WINNERS_VERSION, identity, count);
    buf.extend_from_slice(payload);
    let digest = blake3::hash(&buf);
    buf.extend_from_slice(digest.as_bytes());
    Ok(buf)
}

pub fn encode_winners(
    identity: &PipelineCacheIdentity,
    target_fingerprint: ContentDigest,
    winners: &BTreeMap<ContentDigest, WinnerRecord>,
) -> Result<Vec<u8>, GfxError> {
    encode_winners_for_compiler(
        identity,
        stage_compiler_fingerprint(),
        target_fingerprint,
        winners,
    )
}

pub fn decode_winners(
    expected_identity: &PipelineCacheIdentity,
    expected_target: &LoweringTarget,
    raw: &[u8],
) -> Result<BTreeMap<ContentDigest, WinnerRecord>, CacheDecodeFailure> {
    let (count_u32, body) =
        decode_envelope(WINNERS_MAGIC, WINNERS_VERSION, expected_identity, raw)?;
    let count = usize::try_from(count_u32).map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
    let mut r = BinReader::new(body);
    let compiler_fingerprint = r.read_digest()?;
    if compiler_fingerprint != stage_compiler_fingerprint() {
        return Err(CacheDecodeFailure::CompilerMismatch);
    }
    let target_fingerprint = r.read_digest()?;
    if target_fingerprint != lowering_target_fingerprint(expected_target) {
        return Err(CacheDecodeFailure::IdentityMismatch);
    }
    let mut out = BTreeMap::new();
    for _ in 0..count {
        let record_bytes = r.read_bytes()?;
        if let Some((key, record)) = decode_single_winner_record(&record_bytes, expected_target) {
            out.extend([(key, record)]);
        }
    }
    if !r.is_empty() {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }
    Ok(out)
}

#[must_use]
pub fn digest_winners(winners: &BTreeMap<ContentDigest, WinnerRecord>) -> Option<[u8; DIGEST_LEN]> {
    if winners.is_empty() {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    let mut h = &mut hasher;
    for (key, record) in winners {
        h = h.update(key.as_bytes()).update(&[kind_tag(record.kind)]);
        match &record.outcome {
            WinnerOutcome::KeepTier1 { gpu_exec_ns } => {
                h = h.update(&[OUTCOME_KEEP_TIER1]);
                match gpu_exec_ns {
                    Some(ns) => h = h.update(&[1]).update(&ns.to_le_bytes()),
                    None => h = h.update(&[0]),
                }
            }
            WinnerOutcome::Tier2 {
                strategy,
                profile,
                build_us,
                gpu_exec_ns,
            } => {
                h = h
                    .update(&[OUTCOME_TIER2, strategy.to_tag()])
                    .update(&build_us.to_le_bytes());
                match gpu_exec_ns {
                    Some(ns) => h = h.update(&[1]).update(&ns.to_le_bytes()),
                    None => h = h.update(&[0]),
                }
                let profile_bytes = profile.sanitized().encode_canonical();
                let len_u64 = u64::try_from(profile_bytes.len()).unwrap_or(u64::MAX);
                h = h.update(&len_u64.to_le_bytes()).update(&profile_bytes);
            }
        }
    }
    Some(*h.finalize().as_bytes())
}
