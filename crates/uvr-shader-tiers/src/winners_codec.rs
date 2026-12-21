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
const WINNERS_VERSION: u32 = 2;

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
pub struct WinnerRecord {
    pub kind: PipelineCacheKind,
    pub strategy: Tier2Strategy,
    pub profile: LoweringProfile,
    pub build_us: u64,
    pub gpu_exec_ns: Option<u64>,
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
        w.write_digest(key);
        w.write_u8(kind_tag(record.kind));
        w.write_u8(record.strategy.to_tag());
        w.write_u64(record.build_us);
        match record.gpu_exec_ns {
            Some(ns) => {
                w.write_u8(1);
                w.write_u64(ns);
            }
            None => w.write_u8(0),
        }
        let profile_bytes = record.profile.sanitized().encode_canonical();
        w.write_bytes(&profile_bytes)?;
    }
    let payload = w.into_vec();
    let total_len = 4usize
        .checked_add(size_of::<u32>() * 5)
        .and_then(|n| n.checked_add(identity.cache_uuid.len()))
        .and_then(|n| n.checked_add(payload.len()))
        .and_then(|n| n.checked_add(DIGEST_LEN))
        .ok_or_else(cache_serialization_err)?;
    let mut buf = Vec::with_capacity(total_len);
    write_envelope_prefix(&mut buf, WINNERS_MAGIC, WINNERS_VERSION, identity, count);
    buf.extend_from_slice(&payload);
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
        let key = r.read_digest()?;
        let kind = kind_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
        let strategy =
            Tier2Strategy::from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
        let build_us = r.read_u64()?;
        let gpu_exec_ns = match r.read_u8()? {
            0 => None,
            1 => Some(r.read_u64()?),
            _ => return Err(CacheDecodeFailure::PayloadMalformed),
        };
        let profile_bytes = r.read_bytes()?;
        let profile = LoweringProfile::decode_canonical(&profile_bytes)
            .map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
        if profile.target != *expected_target {
            return Err(CacheDecodeFailure::IdentityMismatch);
        }
        out.extend([(
            key,
            WinnerRecord {
                kind,
                strategy,
                profile: profile.sanitized(),
                build_us,
                gpu_exec_ns,
            },
        )]);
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
        h = h
            .update(key.as_bytes())
            .update(&[kind_tag(record.kind), record.strategy.to_tag()])
            .update(&record.build_us.to_le_bytes());
        match record.gpu_exec_ns {
            Some(ns) => {
                h = h.update(&[1]).update(&ns.to_le_bytes());
            }
            None => {
                h = h.update(&[0]);
            }
        }
        let profile_bytes = record.profile.sanitized().encode_canonical();
        let len_u64 = u64::try_from(profile_bytes.len()).unwrap_or(u64::MAX);
        h = h.update(&len_u64.to_le_bytes()).update(&profile_bytes);
    }
    Some(*h.finalize().as_bytes())
}
