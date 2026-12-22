// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use uvr_gfx_core::{GfxError, GraphicsDevice, PipelineCacheIdentity};

use crate::disk_cache::{
    DIGEST_LEN, cache_paths_for, cache_serialization_err, decode_vkcache, digest_non_empty,
    encode_vkcache, sync_directory, write_file_atomic,
};
use crate::disk_cache_prune::remove_file_ignoring_not_found;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VkCacheShardState {
    pub base_bytes: u64,
    pub shard_bytes: u64,
    pub shard_count: usize,
    pub next_shard_seq: u64,
    pub known_shards: Vec<PathBuf>,
}

#[derive(Default)]
pub(crate) struct LoadedVkCacheInfo {
    pub(crate) loaded_bytes: u64,
    pub(crate) loaded_vkcache_digest: Option<[u8; DIGEST_LEN]>,
    pub(crate) shard_state: VkCacheShardState,
}

enum ShardDirListing {
    Listed(Vec<(u64, PathBuf)>),
    NotFound,
    ReadError,
}

enum ShardReadOutcome {
    Valid(Vec<u8>),
    AbsentOrInvalid,
    TransientIoError,
}

fn fallback_non_colliding_seq() -> u64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX / 2));
    (1u64 << 62) | (millis & ((1u64 << 62) - 1))
}

fn format_shard_filename(seq: u64, delta_bytes: &[u8]) -> String {
    let digest = blake3::hash(delta_bytes);
    let bytes = digest.as_bytes();
    let prefix = u64::from_be_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    format!("{seq:016x}-{prefix:016x}.vkshard")
}

fn parse_shard_seq(file_name: &str) -> Option<u64> {
    let stem = file_name.strip_suffix(".vkshard")?;
    let (seq_hex, digest_hex) = stem.split_once('-')?;
    if seq_hex.len() != 16
        || digest_hex.len() != 16
        || !seq_hex.bytes().all(|b| b.is_ascii_hexdigit())
        || !digest_hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return None;
    }
    u64::from_str_radix(seq_hex, 16).ok()
}

fn list_sorted_shard_paths(vkshards_dir: &Path) -> ShardDirListing {
    let entries = match fs::read_dir(vkshards_dir) {
        Ok(iter) => iter,
        Err(err) if err.kind() == ErrorKind::NotFound => return ShardDirListing::NotFound,
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed reading pipeline cache shards dir {}: {err}",
                vkshards_dir.display()
            );
            return ShardDirListing::ReadError;
        }
    };
    let mut found: Vec<(u64, String, PathBuf)> = Vec::new();
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if let Some(seq) = parse_shard_seq(&name) {
            found.push((seq, name, entry.path()));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ShardDirListing::Listed(
        found
            .into_iter()
            .map(|(seq, _, path)| (seq, path))
            .collect(),
    )
}

fn read_shard_payload(path: &Path, identity: &PipelineCacheIdentity) -> ShardReadOutcome {
    match fs::read(path) {
        Ok(raw) => match decode_vkcache(identity, &raw) {
            Ok(payload) if !payload.is_empty() => ShardReadOutcome::Valid(payload.to_vec()),
            Ok(_) => {
                remove_file_ignoring_not_found(path, "empty pipeline cache shard");
                ShardReadOutcome::AbsentOrInvalid
            }
            Err(reason) => {
                eprintln!(
                    "uvr-shader-tiers: rejecting pipeline cache shard {}: {reason}",
                    path.display()
                );
                remove_file_ignoring_not_found(path, "corrupt pipeline cache shard");
                ShardReadOutcome::AbsentOrInvalid
            }
        },
        Err(err) if err.kind() == ErrorKind::NotFound => ShardReadOutcome::AbsentOrInvalid,
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed reading pipeline cache shard {}: {err}",
                path.display()
            );
            ShardReadOutcome::TransientIoError
        }
    }
}

fn read_valid_shards(
    vkshards_dir: &Path,
    identity: &PipelineCacheIdentity,
) -> (Vec<(PathBuf, Vec<u8>)>, u64) {
    let shard_paths = match list_sorted_shard_paths(vkshards_dir) {
        ShardDirListing::Listed(paths) => paths,
        ShardDirListing::NotFound => return (Vec::new(), 0),
        ShardDirListing::ReadError => return (Vec::new(), fallback_non_colliding_seq()),
    };
    let mut valid_shards = Vec::with_capacity(shard_paths.len());
    let mut max_seq: Option<u64> = None;
    for (seq, path) in shard_paths {
        max_seq = Some(max_seq.map_or(seq, |prev| prev.max(seq)));
        if let ShardReadOutcome::Valid(payload) = read_shard_payload(&path, identity) {
            valid_shards.push((path, payload));
        }
    }
    let next_shard_seq = max_seq.map_or(0, |s| s.saturating_add(1));
    (valid_shards, next_shard_seq)
}

fn read_valid_base(vkcache_path: &Path, identity: &PipelineCacheIdentity) -> Option<Vec<u8>> {
    match fs::read(vkcache_path) {
        Ok(raw) => match decode_vkcache(identity, &raw) {
            Ok(payload) if !payload.is_empty() => Some(payload.to_vec()),
            Ok(_) => None,
            Err(reason) => {
                eprintln!(
                    "uvr-shader-tiers: rejecting pipeline cache {}: {reason}",
                    vkcache_path.display()
                );
                remove_file_ignoring_not_found(vkcache_path, "stale pipeline cache");
                None
            }
        },
        Err(err) if err.kind() == ErrorKind::NotFound => None,
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed reading pipeline cache {}: {err}",
                vkcache_path.display()
            );
            None
        }
    }
}

fn build_loaded_vkcache_info(
    base_bytes: u64,
    base_digest: Option<[u8; DIGEST_LEN]>,
    known_shards: Vec<PathBuf>,
    shard_bytes: u64,
    next_shard_seq: u64,
) -> LoadedVkCacheInfo {
    let shard_count = known_shards.len();
    let loaded_vkcache_digest = if shard_count == 0 { base_digest } else { None };
    LoadedVkCacheInfo {
        loaded_bytes: base_bytes.saturating_add(shard_bytes),
        loaded_vkcache_digest,
        shard_state: VkCacheShardState {
            base_bytes,
            shard_bytes,
            shard_count,
            next_shard_seq,
            known_shards,
        },
    }
}

fn fallback_import_individually(
    base_path: &Path,
    base_payload: Option<&[u8]>,
    valid_shards: Vec<(PathBuf, Vec<u8>)>,
    device: &dyn GraphicsDevice,
    next_shard_seq: u64,
) -> LoadedVkCacheInfo {
    let mut base_bytes = 0u64;
    let mut base_digest = None;
    if let Some(payload) = base_payload {
        match device.import_pipeline_cache(payload) {
            Ok(()) => {
                base_bytes = u64::try_from(payload.len()).unwrap_or(u64::MAX);
                base_digest = digest_non_empty(payload);
            }
            Err(err) => {
                eprintln!(
                    "uvr-shader-tiers: ignoring unusable pipeline cache {}: {err}",
                    base_path.display()
                );
                remove_file_ignoring_not_found(base_path, "unusable pipeline cache");
            }
        }
    }
    let mut shard_bytes = 0u64;
    let mut imported_shards = Vec::with_capacity(valid_shards.len());
    for (path, payload) in valid_shards {
        match device.import_pipeline_cache(&payload) {
            Ok(()) => {
                shard_bytes =
                    shard_bytes.saturating_add(u64::try_from(payload.len()).unwrap_or(u64::MAX));
                imported_shards.push(path);
            }
            Err(err) => {
                eprintln!(
                    "uvr-shader-tiers: ignoring unusable pipeline cache shard {}: {err}",
                    path.display()
                );
                remove_file_ignoring_not_found(&path, "unusable pipeline cache shard");
            }
        }
    }
    build_loaded_vkcache_info(
        base_bytes,
        base_digest,
        imported_shards,
        shard_bytes,
        next_shard_seq,
    )
}

pub(crate) fn load_vkcache_and_shards(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    device: &dyn GraphicsDevice,
) -> LoadedVkCacheInfo {
    let paths = cache_paths_for(cache_dir, identity);
    let base_payload = read_valid_base(&paths.vkcache, identity);
    let (valid_shards, next_shard_seq) = read_valid_shards(&paths.vkshards_dir, identity);

    let total_blobs = usize::from(base_payload.is_some()) + valid_shards.len();
    if total_blobs == 0 {
        return build_loaded_vkcache_info(0, None, Vec::new(), 0, next_shard_seq);
    }

    let mut slices: Vec<&[u8]> = Vec::with_capacity(total_blobs);
    if let Some(base) = base_payload.as_deref() {
        slices.push(base);
    }
    for (_, payload) in &valid_shards {
        slices.push(payload.as_slice());
    }

    match device.import_pipeline_cache_batch(&slices) {
        Ok(()) => {
            let base_bytes = base_payload
                .as_ref()
                .map_or(0, |b| u64::try_from(b.len()).unwrap_or(u64::MAX));
            let base_digest = base_payload.as_deref().and_then(digest_non_empty);
            let shard_bytes = valid_shards.iter().fold(0u64, |acc, (_, b)| {
                acc.saturating_add(u64::try_from(b.len()).unwrap_or(u64::MAX))
            });
            let imported_shards = valid_shards.into_iter().map(|(path, _)| path).collect();
            build_loaded_vkcache_info(
                base_bytes,
                base_digest,
                imported_shards,
                shard_bytes,
                next_shard_seq,
            )
        }
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: batch pipeline cache import failed ({err}); falling back to per-file import"
            );
            fallback_import_individually(
                &paths.vkcache,
                base_payload.as_deref(),
                valid_shards,
                device,
                next_shard_seq,
            )
        }
    }
}

fn persist_vkcache_delta_shard(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    seq: u64,
    delta_bytes: &[u8],
) -> Result<(PathBuf, u64), GfxError> {
    debug_assert_ne!(delta_bytes, []);
    let paths = cache_paths_for(cache_dir, identity);
    if !paths.vkshards_dir.is_dir() {
        fs::create_dir_all(&paths.vkshards_dir).map_err(|err| {
            eprintln!(
                "uvr-shader-tiers: failed creating pipeline cache shards dir {}: {err}",
                paths.vkshards_dir.display()
            );
            cache_serialization_err()
        })?;
        sync_directory(cache_dir).map_err(|err| {
            eprintln!(
                "uvr-shader-tiers: failed syncing cache dir {} after creating shards dir: {err}",
                cache_dir.display()
            );
            cache_serialization_err()
        })?;
    }
    let encoded = encode_vkcache(identity, delta_bytes)?;
    let target = paths
        .vkshards_dir
        .join(format_shard_filename(seq, delta_bytes));
    write_file_atomic(&target, &encoded).map_err(|err| {
        eprintln!(
            "uvr-shader-tiers: failed persisting pipeline cache shard {}: {err}",
            target.display()
        );
        cache_serialization_err()
    })?;
    Ok((target, u64::try_from(encoded.len()).unwrap_or(u64::MAX)))
}

pub(crate) fn persist_pending_vk_deltas(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    pending_deltas: &mut VecDeque<Vec<u8>>,
    state: &mut VkCacheShardState,
) -> Result<u64, GfxError> {
    let mut written_total = 0u64;
    while let Some(delta) = pending_deltas.pop_front() {
        if delta.is_empty() {
            continue;
        }
        let seq = state.next_shard_seq;
        let (path, written) = match persist_vkcache_delta_shard(cache_dir, identity, seq, &delta) {
            Ok(res) => res,
            Err(err) => {
                pending_deltas.push_front(delta);
                return Err(err);
            }
        };
        let delta_len = u64::try_from(delta.len()).unwrap_or(u64::MAX);
        state.next_shard_seq = seq.saturating_add(1);
        state.shard_count = state.shard_count.saturating_add(1);
        state.shard_bytes = state.shard_bytes.saturating_add(delta_len);
        state.known_shards.push(path);
        written_total = written_total.saturating_add(written);
    }
    Ok(written_total)
}

fn remove_superseded_shards(vkshards_dir: &Path, shards: &[PathBuf]) {
    for path in shards {
        remove_file_ignoring_not_found(path, "compacted pipeline cache shard");
    }
    if let Err(err) = sync_directory(vkshards_dir)
        && err.kind() != ErrorKind::NotFound
    {
        eprintln!(
            "uvr-shader-tiers: failed syncing shard dir {} after compaction: {err}",
            vkshards_dir.display()
        );
    }
}

pub(crate) fn cleanup_known_vkcache_shards(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    state: &mut VkCacheShardState,
    new_base_bytes: u64,
) {
    let paths = cache_paths_for(cache_dir, identity);
    let superseded = std::mem::take(&mut state.known_shards);
    if !superseded.is_empty() {
        remove_superseded_shards(&paths.vkshards_dir, &superseded);
    }
    state.base_bytes = new_base_bytes;
    state.shard_bytes = 0;
    state.shard_count = 0;
}

fn read_known_shards(
    known_shards: &[PathBuf],
    identity: &PipelineCacheIdentity,
) -> (Vec<(PathBuf, Vec<u8>)>, Vec<PathBuf>) {
    let mut readable = Vec::with_capacity(known_shards.len());
    let mut unreadable = Vec::new();
    for path in known_shards {
        match read_shard_payload(path, identity) {
            ShardReadOutcome::Valid(payload) => readable.push((path.clone(), payload)),
            ShardReadOutcome::AbsentOrInvalid => {}
            ShardReadOutcome::TransientIoError => unreadable.push(path.clone()),
        }
    }
    (readable, unreadable)
}

pub(crate) fn compact_vkcache_shards_if_needed(
    cache_dir: &Path,
    identity: &PipelineCacheIdentity,
    device: &dyn GraphicsDevice,
    state: &mut VkCacheShardState,
) -> Result<u64, GfxError> {
    if state.shard_count == 0 || state.known_shards.is_empty() {
        return Ok(0);
    }
    if state.base_bytes > 0 && state.shard_bytes < state.base_bytes && state.shard_count <= 1 {
        return Ok(0);
    }

    let paths = cache_paths_for(cache_dir, identity);
    if state.base_bytes == 0 || state.shard_bytes >= state.base_bytes {
        let full_bytes = device.export_pipeline_cache()?;
        if full_bytes.is_empty() {
            return Ok(0);
        }
        let encoded = encode_vkcache(identity, &full_bytes)?;
        write_file_atomic(&paths.vkcache, &encoded).map_err(|err| {
            eprintln!(
                "uvr-shader-tiers: failed persisting compacted pipeline cache {}: {err}",
                paths.vkcache.display()
            );
            cache_serialization_err()
        })?;
        cleanup_known_vkcache_shards(
            cache_dir,
            identity,
            state,
            u64::try_from(full_bytes.len()).unwrap_or(u64::MAX),
        );
        return Ok(u64::try_from(encoded.len()).unwrap_or(u64::MAX));
    }

    let (readable_shards, unreadable_shards) = read_known_shards(&state.known_shards, identity);
    if readable_shards.len() <= 1 {
        let mut retained = Vec::with_capacity(readable_shards.len() + unreadable_shards.len());
        let mut retained_bytes = 0u64;
        for (path, payload) in readable_shards {
            retained_bytes =
                retained_bytes.saturating_add(u64::try_from(payload.len()).unwrap_or(u64::MAX));
            retained.push(path);
        }
        retained.extend(unreadable_shards);
        state.shard_count = retained.len();
        if retained.len() <= 1 {
            state.shard_bytes = retained_bytes;
        }
        state.known_shards = retained;
        return Ok(0);
    }

    let payload_slices: Vec<&[u8]> = readable_shards.iter().map(|(_, p)| p.as_slice()).collect();
    let Some(merged) = device.merge_pipeline_cache_blobs(&payload_slices)? else {
        return Ok(0);
    };
    if merged.is_empty() {
        return Ok(0);
    }
    let seq = state.next_shard_seq;
    let (new_path, written) = persist_vkcache_delta_shard(cache_dir, identity, seq, &merged)?;
    state.next_shard_seq = seq.saturating_add(1);
    let superseded: Vec<PathBuf> = readable_shards.into_iter().map(|(path, _)| path).collect();
    remove_superseded_shards(&paths.vkshards_dir, &superseded);
    let mut updated_known = Vec::with_capacity(1 + unreadable_shards.len());
    updated_known.push(new_path);
    updated_known.extend(unreadable_shards);
    state.shard_count = updated_known.len();
    state.shard_bytes = u64::try_from(merged.len()).unwrap_or(u64::MAX);
    state.known_shards = updated_known;
    Ok(written)
}
