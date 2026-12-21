// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Write as _};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_gfx_core::{
    ContentDigest, GfxError, GraphicsDevice, PipelineCacheIdentity, PipelineErrorKind,
};

use crate::observed_cache::{ObservedPipelineMap, load_observed_manifest};

const VKCACHE_MAGIC: [u8; 4] = *b"UVRC";
const VKCACHE_VERSION: u32 = 1;
const WINNERS_MAGIC: [u8; 4] = *b"UVR2";
const WINNERS_VERSION: u32 = 1;
pub(crate) const DIGEST_LEN: usize = blake3::OUT_LEN;
const ENTRY_LEN: usize = DIGEST_LEN + size_of::<u8>() + size_of::<u64>();

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn cache_serialization_err() -> GfxError {
    GfxError::PipelineFailed {
        reason: PipelineErrorKind::CacheSerializationFailed,
    }
}

const fn envelope_header_len(uuid_len: usize) -> usize {
    4 + size_of::<u32>() * 5 + uuid_len
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheDecodeFailure {
    Truncated,
    ChecksumMismatch,
    InvalidHeader,
    IdentityMismatch,
    PayloadMalformed,
}

impl fmt::Display for CacheDecodeFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Truncated => "truncated cache envelope",
            Self::ChecksumMismatch => "checksum mismatch",
            Self::InvalidHeader => "invalid cache header or version",
            Self::IdentityMismatch => "device or driver identity mismatch",
            Self::PayloadMalformed => "malformed cache payload",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WinnerRecord {
    pub strategy: Tier2Strategy,
    pub build_us: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachePaths {
    pub vkcache: PathBuf,
    pub winners: PathBuf,
    pub observed: PathBuf,
    pub stages_dir: PathBuf,
}

#[must_use]
pub fn cache_paths_for(cache_dir: &Path, identity: &PipelineCacheIdentity) -> CachePaths {
    let mut uuid_hex = String::with_capacity(identity.cache_uuid.len() * 2);
    for byte in identity.cache_uuid {
        if let Err(err) = write!(&mut uuid_hex, "{byte:02x}") {
            eprintln!("uvr-shader-tiers: failed formatting cache uuid: {err}");
        }
    }
    let stem = format!(
        "{:04x}-{:04x}-{:08x}-{uuid_hex}",
        identity.vendor_id, identity.device_id, identity.driver_version
    );
    CachePaths {
        vkcache: cache_dir.join(format!("{stem}.vkcache")),
        winners: cache_dir.join(format!("{stem}.winners")),
        observed: cache_dir.join(format!("{stem}.observed")),
        stages_dir: cache_dir.join(format!("{stem}.stages")),
    }
}

fn read_u32_le(slice: &[u8]) -> Option<u32> {
    let arr: [u8; size_of::<u32>()] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(slice: &[u8]) -> Option<u64> {
    let arr: [u8; size_of::<u64>()] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

pub(crate) fn write_envelope_prefix(
    buf: &mut Vec<u8>,
    magic: [u8; 4],
    version: u32,
    identity: &PipelineCacheIdentity,
    count_or_len: u32,
) {
    buf.extend_from_slice(&magic);
    buf.extend_from_slice(&version.to_le_bytes());
    buf.extend_from_slice(&identity.vendor_id.to_le_bytes());
    buf.extend_from_slice(&identity.device_id.to_le_bytes());
    buf.extend_from_slice(&identity.driver_version.to_le_bytes());
    buf.extend_from_slice(&identity.cache_uuid);
    buf.extend_from_slice(&count_or_len.to_le_bytes());
}

pub(crate) fn decode_envelope<'a>(
    expected_magic: [u8; 4],
    expected_version: u32,
    expected_identity: &PipelineCacheIdentity,
    raw: &'a [u8],
) -> Result<(u32, &'a [u8]), CacheDecodeFailure> {
    let uuid_len = expected_identity.cache_uuid.len();
    let header_len = envelope_header_len(uuid_len);
    let Some(content_len) = raw.len().checked_sub(DIGEST_LEN) else {
        return Err(CacheDecodeFailure::Truncated);
    };
    if content_len < header_len {
        return Err(CacheDecodeFailure::Truncated);
    }
    let (content, trailing_digest) = raw.split_at(content_len);
    if blake3::hash(content).as_bytes() != trailing_digest {
        return Err(CacheDecodeFailure::ChecksumMismatch);
    }
    if content[0..4] != expected_magic || read_u32_le(&content[4..8]) != Some(expected_version) {
        return Err(CacheDecodeFailure::InvalidHeader);
    }
    let uuid_end = 20 + uuid_len;
    let vendor_id = read_u32_le(&content[8..12]);
    let device_id = read_u32_le(&content[12..16]);
    let driver_version = read_u32_le(&content[16..20]);
    if vendor_id != Some(expected_identity.vendor_id)
        || device_id != Some(expected_identity.device_id)
        || driver_version != Some(expected_identity.driver_version)
        || content[20..uuid_end] != expected_identity.cache_uuid
    {
        return Err(CacheDecodeFailure::IdentityMismatch);
    }
    let count_or_len =
        read_u32_le(&content[uuid_end..header_len]).ok_or(CacheDecodeFailure::InvalidHeader)?;
    Ok((count_or_len, &content[header_len..]))
}

pub fn encode_vkcache(
    identity: &PipelineCacheIdentity,
    payload: &[u8],
) -> Result<Vec<u8>, GfxError> {
    let payload_len = u32::try_from(payload.len()).map_err(|_| cache_serialization_err())?;
    let total_len = envelope_header_len(identity.cache_uuid.len())
        .checked_add(payload.len())
        .and_then(|n| n.checked_add(DIGEST_LEN))
        .ok_or_else(cache_serialization_err)?;
    let mut buf = Vec::with_capacity(total_len);
    write_envelope_prefix(
        &mut buf,
        VKCACHE_MAGIC,
        VKCACHE_VERSION,
        identity,
        payload_len,
    );
    buf.extend_from_slice(payload);
    let digest = blake3::hash(&buf);
    buf.extend_from_slice(digest.as_bytes());
    Ok(buf)
}

pub fn decode_vkcache<'a>(
    expected_identity: &PipelineCacheIdentity,
    raw: &'a [u8],
) -> Result<&'a [u8], CacheDecodeFailure> {
    let (payload_len, body) =
        decode_envelope(VKCACHE_MAGIC, VKCACHE_VERSION, expected_identity, raw)?;
    let expected_len =
        usize::try_from(payload_len).map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
    if body.len() != expected_len {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }
    Ok(body)
}

pub fn encode_winners(
    identity: &PipelineCacheIdentity,
    winners: &BTreeMap<ContentDigest, WinnerRecord>,
) -> Result<Vec<u8>, GfxError> {
    let count = u32::try_from(winners.len()).map_err(|_| cache_serialization_err())?;
    let entries_len = winners
        .len()
        .checked_mul(ENTRY_LEN)
        .ok_or_else(cache_serialization_err)?;
    let total_len = envelope_header_len(identity.cache_uuid.len())
        .checked_add(entries_len)
        .and_then(|n| n.checked_add(DIGEST_LEN))
        .ok_or_else(cache_serialization_err)?;
    let mut buf = Vec::with_capacity(total_len);
    write_envelope_prefix(&mut buf, WINNERS_MAGIC, WINNERS_VERSION, identity, count);
    for (key, record) in winners {
        buf.extend_from_slice(key.as_bytes());
        buf.push(record.strategy.to_tag());
        buf.extend_from_slice(&record.build_us.to_le_bytes());
    }
    let digest = blake3::hash(&buf);
    buf.extend_from_slice(digest.as_bytes());
    Ok(buf)
}

pub fn decode_winners(
    expected_identity: &PipelineCacheIdentity,
    raw: &[u8],
) -> Result<BTreeMap<ContentDigest, WinnerRecord>, CacheDecodeFailure> {
    let (count_u32, entries_slice) =
        decode_envelope(WINNERS_MAGIC, WINNERS_VERSION, expected_identity, raw)?;
    let count = usize::try_from(count_u32).map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
    if count.checked_mul(ENTRY_LEN) != Some(entries_slice.len()) {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }

    let mut out = BTreeMap::new();
    let (chunks, remainder) = entries_slice.as_chunks::<ENTRY_LEN>();
    if !remainder.is_empty() {
        return Err(CacheDecodeFailure::PayloadMalformed);
    }
    let build_us_offset = DIGEST_LEN + size_of::<u8>();
    for chunk in chunks {
        let key_bytes: [u8; DIGEST_LEN] = chunk[0..DIGEST_LEN]
            .try_into()
            .map_err(|_| CacheDecodeFailure::PayloadMalformed)?;
        let strategy = Tier2Strategy::from_tag(chunk[DIGEST_LEN])
            .ok_or(CacheDecodeFailure::PayloadMalformed)?;
        let build_us = read_u64_le(&chunk[build_us_offset..ENTRY_LEN])
            .ok_or(CacheDecodeFailure::PayloadMalformed)?;
        out.extend([(
            ContentDigest::from_bytes(key_bytes),
            WinnerRecord { strategy, build_us },
        )]);
    }
    Ok(out)
}

fn remove_temp_file(tmp_path: &Path) {
    if let Err(rm_err) = fs::remove_file(tmp_path)
        && rm_err.kind() != ErrorKind::NotFound
    {
        eprintln!(
            "uvr-shader-tiers: failed removing temp cache {}: {rm_err}",
            tmp_path.display()
        );
    }
}

fn cleanup_stale_temp_files(cache_dir: &Path) {
    let entries = match fs::read_dir(cache_dir) {
        Ok(iter) => iter,
        Err(err) if err.kind() == ErrorKind::NotFound => return,
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed scanning cache dir {} for stale temp files: {err}",
                cache_dir.display()
            );
            return;
        }
    };
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let path = entry.path();
        if let Some(name) = entry.file_name().to_str()
            && (name.contains(".tmp.")
                || path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp")))
        {
            remove_temp_file(&path);
        }
    }
}

pub(crate) fn sync_directory(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

pub(crate) fn write_file_atomic_with_dir_sync(
    target: &Path,
    data: &[u8],
    sync_parent_dir: bool,
) -> io::Result<()> {
    let parent = target
        .parent()
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "cache target has no parent"))?;
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "invalid cache file name"))?;
    fs::create_dir_all(parent)?;
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_res = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .and_then(|mut file| {
            file.write_all(data)?;
            file.sync_all()
        });
    if let Err(err) = write_res {
        remove_temp_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, target) {
        remove_temp_file(&tmp_path);
        return Err(err);
    }
    if sync_parent_dir {
        sync_directory(parent)?;
    }
    Ok(())
}

pub(crate) fn write_file_atomic(target: &Path, data: &[u8]) -> io::Result<()> {
    write_file_atomic_with_dir_sync(target, data, true)
}

#[must_use]
pub fn digest_non_empty(bytes: &[u8]) -> Option<[u8; DIGEST_LEN]> {
    (!bytes.is_empty()).then(|| *blake3::hash(bytes).as_bytes())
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
            .update(&[record.strategy.to_tag()])
            .update(&record.build_us.to_le_bytes());
    }
    Some(*h.finalize().as_bytes())
}

#[derive(Default)]
pub struct StartupCacheData {
    pub loaded_vkcache_bytes: u64,
    pub loaded_vkcache_digest: Option<[u8; DIGEST_LEN]>,
    pub warm_winners: BTreeMap<ContentDigest, WinnerRecord>,
    pub observed_pipelines: ObservedPipelineMap,
}

pub fn load_startup_cache(cache_dir: &Path, device: &dyn GraphicsDevice) -> StartupCacheData {
    cleanup_stale_temp_files(cache_dir);
    let identity = device.capabilities().pipeline_cache_id;
    let paths = cache_paths_for(cache_dir, &identity);
    cleanup_stale_temp_files(&paths.stages_dir);

    let (loaded_vkcache_bytes, loaded_vkcache_digest) = match fs::read(&paths.vkcache) {
        Ok(raw) => match decode_vkcache(&identity, &raw) {
            Ok(payload) if !payload.is_empty() => match device.import_pipeline_cache(payload) {
                Ok(()) => (
                    u64::try_from(payload.len()).unwrap_or(u64::MAX),
                    digest_non_empty(payload),
                ),
                Err(err) => {
                    eprintln!(
                        "uvr-shader-tiers: ignoring unusable pipeline cache {}: {err}",
                        paths.vkcache.display()
                    );
                    (0, None)
                }
            },
            Ok(_) => (0, None),
            Err(reason) => {
                eprintln!(
                    "uvr-shader-tiers: rejecting pipeline cache {}: {reason}",
                    paths.vkcache.display()
                );
                (0, None)
            }
        },
        Err(err) if err.kind() == ErrorKind::NotFound => (0, None),
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed reading pipeline cache {}: {err}",
                paths.vkcache.display()
            );
            (0, None)
        }
    };

    let warm_winners = match fs::read(&paths.winners) {
        Ok(raw) => match decode_winners(&identity, &raw) {
            Ok(winners) => winners,
            Err(reason) => {
                eprintln!(
                    "uvr-shader-tiers: rejecting winners index {}: {reason}",
                    paths.winners.display()
                );
                BTreeMap::new()
            }
        },
        Err(err) if err.kind() == ErrorKind::NotFound => BTreeMap::new(),
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed reading winners index {}: {err}",
                paths.winners.display()
            );
            BTreeMap::new()
        }
    };

    let observed_pipelines = load_observed_manifest(cache_dir, &identity);

    StartupCacheData {
        loaded_vkcache_bytes,
        loaded_vkcache_digest,
        warm_winners,
        observed_pipelines,
    }
}

pub fn persist_disk_cache(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    vkcache_bytes: &[u8],
    winners: &BTreeMap<ContentDigest, WinnerRecord>,
) -> Result<u64, GfxError> {
    let paths = cache_paths_for(cache_dir, identity);
    let mut persisted_bytes = 0u64;

    if !vkcache_bytes.is_empty() {
        let encoded = encode_vkcache(identity, vkcache_bytes)?;
        write_file_atomic(&paths.vkcache, &encoded).map_err(|err| {
            eprintln!(
                "uvr-shader-tiers: failed persisting pipeline cache {}: {err}",
                paths.vkcache.display()
            );
            cache_serialization_err()
        })?;
        persisted_bytes =
            persisted_bytes.saturating_add(u64::try_from(encoded.len()).unwrap_or(u64::MAX));
    }

    if !winners.is_empty() {
        let encoded = encode_winners(identity, winners)?;
        write_file_atomic(&paths.winners, &encoded).map_err(|err| {
            eprintln!(
                "uvr-shader-tiers: failed persisting winners index {}: {err}",
                paths.winners.display()
            );
            cache_serialization_err()
        })?;
        persisted_bytes =
            persisted_bytes.saturating_add(u64::try_from(encoded.len()).unwrap_or(u64::MAX));
    }

    Ok(persisted_bytes)
}
