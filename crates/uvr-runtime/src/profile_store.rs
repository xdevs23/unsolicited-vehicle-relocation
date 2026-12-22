// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Read as _, Write as _};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_profile_core::{AdaptiveProfileModel, decode_profile, encode_profile};

const KEY_CACHE_MAGIC: [u8; 4] = *b"UVRK";
const KEY_CACHE_VERSION: u32 = 1;
const KEY_CACHE_PAYLOAD_LEN: usize = 4 + 4 + 8 + 8 + 8 + 8 + 8 + 32;
const KEY_CACHE_TOTAL_LEN: usize = KEY_CACHE_PAYLOAD_LEN + blake3::OUT_LEN;
const HASH_READ_CHUNK_BYTES: usize = 64 * 1024;
const MAX_PROFILE_READ_CAP_BYTES: u64 = 256 * 1024 * 1024;
const FALLBACK_PROFILE_READ_CAP_BYTES: u64 = 32 * 1024 * 1024;
const MIN_PROFILE_READ_CAP_BYTES: u64 = 1024 * 1024;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProfilePersistenceConfig {
    pub(crate) profiles_dir: PathBuf,
    pub(crate) exe_path: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExeFingerprint {
    dev: u64,
    ino: u64,
    size: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
}

impl ExeFingerprint {
    fn from_path(path: &Path) -> io::Result<Self> {
        let meta = fs::metadata(path)?;
        Ok(Self {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.len(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
        })
    }
}

fn remove_temp_ignoring_not_found(path: &Path) {
    if let Err(err) = fs::remove_file(path)
        && err.kind() != ErrorKind::NotFound
    {
        eprintln!(
            "uvr-runtime: failed removing temp profile file {}: {err}",
            path.display()
        );
    }
}

pub(crate) fn write_file_atomic_with_dir_sync(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "target path has no parent"))?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "target path has invalid name"))?;
    fs::create_dir_all(parent)?;
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_res = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_all()
        });
    if let Err(err) = write_res {
        remove_temp_ignoring_not_found(&tmp_path);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        remove_temp_ignoring_not_found(&tmp_path);
        return Err(err);
    }
    File::open(parent)?.sync_all()
}

pub(crate) fn available_disk_bytes(path: &Path) -> io::Result<u64> {
    let mut probe = path;
    while !probe.exists() {
        let Some(parent) = probe.parent() else {
            break;
        };
        if parent.as_os_str().is_empty() {
            probe = Path::new(".");
            break;
        }
        probe = parent;
    }
    let stats = rustix::fs::statvfs(probe).map_err(io::Error::from)?;
    let unit = if stats.f_frsize > 0 {
        stats.f_frsize
    } else {
        stats.f_bsize
    };
    Ok(stats.f_bavail.saturating_mul(unit))
}

#[must_use]
pub(crate) fn profiles_dir_from_env() -> Option<PathBuf> {
    env::var_os("UVR_STATE_DIR")
        .filter(|v| !v.is_empty())
        .map(|root| PathBuf::from(root).join("cache").join("profiles"))
}

#[must_use]
pub(crate) fn resolve_game_executable_from(
    game_exe: Option<&OsStr>,
    game_dir: Option<&OsStr>,
) -> Option<PathBuf> {
    let dir_path = game_dir.filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(exe_os) = game_exe.filter(|v| !v.is_empty()) {
        let exe_path = PathBuf::from(exe_os);
        if exe_path.is_absolute() && exe_path.is_file() {
            return Some(exe_path);
        }
        if let Some(dir) = dir_path.as_ref() {
            let joined = dir.join(&exe_path);
            if joined.is_file() {
                return Some(joined);
            }
        }
        if exe_path.is_file() {
            return Some(exe_path);
        }
    }
    if let Some(dir) = dir_path {
        if dir.is_file() {
            return Some(dir);
        }
        if dir.is_dir() {
            for arg in env::args_os().skip(1) {
                let candidate = PathBuf::from(&arg);
                if candidate.is_file() && candidate.starts_with(&dir) {
                    return Some(candidate);
                }
                let joined = dir.join(&arg);
                if joined.is_file() {
                    return Some(joined);
                }
            }
        }
    }
    None
}

#[must_use]
pub(crate) fn resolve_persistence_config() -> Option<ProfilePersistenceConfig> {
    let profiles_dir = profiles_dir_from_env()?;
    let game_exe = env::var_os("UVR_GAME_EXE");
    let game_dir = env::var_os("UVR_GAME_DIR");
    let exe_path = resolve_game_executable_from(game_exe.as_deref(), game_dir.as_deref())?;
    Some(ProfilePersistenceConfig {
        profiles_dir,
        exe_path,
    })
}

fn encode_key_cache(fp: ExeFingerprint, title_key: [u8; 32]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(KEY_CACHE_TOTAL_LEN);
    buf.extend_from_slice(&KEY_CACHE_MAGIC);
    buf.extend_from_slice(&KEY_CACHE_VERSION.to_le_bytes());
    buf.extend_from_slice(&fp.dev.to_le_bytes());
    buf.extend_from_slice(&fp.ino.to_le_bytes());
    buf.extend_from_slice(&fp.size.to_le_bytes());
    buf.extend_from_slice(&fp.mtime_sec.to_le_bytes());
    buf.extend_from_slice(&fp.mtime_nsec.to_le_bytes());
    buf.extend_from_slice(&title_key);
    let checksum = blake3::hash(&buf);
    buf.extend_from_slice(checksum.as_bytes());
    buf
}

fn decode_key_cache_any_fp(raw: &[u8]) -> Option<(ExeFingerprint, [u8; 32])> {
    if raw.len() != KEY_CACHE_TOTAL_LEN {
        return None;
    }
    let (payload, checksum) = raw.split_at(KEY_CACHE_PAYLOAD_LEN);
    if blake3::hash(payload).as_bytes() != checksum {
        return None;
    }
    if payload.get(0..4) != Some(&KEY_CACHE_MAGIC[..]) {
        return None;
    }
    let version = u32::from_le_bytes(payload.get(4..8)?.try_into().ok()?);
    if version != KEY_CACHE_VERSION {
        return None;
    }
    let fp = ExeFingerprint {
        dev: u64::from_le_bytes(payload.get(8..16)?.try_into().ok()?),
        ino: u64::from_le_bytes(payload.get(16..24)?.try_into().ok()?),
        size: u64::from_le_bytes(payload.get(24..32)?.try_into().ok()?),
        mtime_sec: i64::from_le_bytes(payload.get(32..40)?.try_into().ok()?),
        mtime_nsec: i64::from_le_bytes(payload.get(40..48)?.try_into().ok()?),
    };
    let title_key: [u8; 32] = payload.get(48..80)?.try_into().ok()?;
    Some((fp, title_key))
}

fn decode_key_cache(raw: &[u8], expected: ExeFingerprint) -> Option<[u8; 32]> {
    let (fp, key) = decode_key_cache_any_fp(raw)?;
    (fp == expected).then_some(key)
}

fn key_cache_path(profiles_dir: &Path, fp: ExeFingerprint) -> PathBuf {
    profiles_dir.join(format!("exe-{:x}-{:x}.key", fp.dev, fp.ino))
}

fn prune_stale_key_caches(profiles_dir: &Path, keep_path: &Path, active_title_key: &[u8; 32]) {
    let Ok(entries) = fs::read_dir(profiles_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path == keep_path {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("exe-")
            || !path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("key"))
        {
            continue;
        }
        let should_remove = match read_bounded_profile(
            &path,
            u64::try_from(KEY_CACHE_TOTAL_LEN).unwrap_or(u64::MAX),
        ) {
            Ok(Some(raw)) => match decode_key_cache_any_fp(&raw) {
                Some((_, other_key)) => {
                    other_key == *active_title_key
                        || !profile_file_path(profiles_dir, &other_key).is_file()
                }
                None => true,
            },
            Ok(None) | Err(_) => true,
        };
        if should_remove {
            remove_temp_ignoring_not_found(&path);
        }
    }
}

fn hash_file_contents(path: &Path) -> io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut h = &mut hasher;
    let mut buf = vec![0u8; HASH_READ_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h = h.update(&buf[..n]);
    }
    Ok(*h.finalize().as_bytes())
}

pub(crate) fn derive_title_key_for_exe(
    exe_path: &Path,
    profiles_dir: Option<&Path>,
) -> io::Result<[u8; 32]> {
    let fp = ExeFingerprint::from_path(exe_path)?;
    if let Some(dir) = profiles_dir {
        let sidecar = key_cache_path(dir, fp);
        if let Ok(raw) = fs::read(&sidecar)
            && let Some(cached) = decode_key_cache(&raw, fp)
        {
            return Ok(cached);
        }
        let key = hash_file_contents(exe_path)?;
        let encoded = encode_key_cache(fp, key);
        if let Err(err) = write_file_atomic_with_dir_sync(&sidecar, &encoded) {
            eprintln!(
                "uvr-runtime: failed caching title key {}: {err}",
                sidecar.display()
            );
        } else {
            prune_stale_key_caches(dir, &sidecar, &key);
        }
        return Ok(key);
    }
    hash_file_contents(exe_path)
}

#[must_use]
pub(crate) fn title_key_hex(title_key: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in title_key {
        if write!(&mut out, "{byte:02x}").is_err() {
            break;
        }
    }
    out
}

#[must_use]
pub(crate) fn profile_file_path(profiles_dir: &Path, title_key: &[u8; 32]) -> PathBuf {
    profiles_dir.join(format!("{}.bin", title_key_hex(title_key)))
}

#[must_use]
pub(crate) fn max_profile_read_bytes(mem_available_bytes: u64) -> u64 {
    if mem_available_bytes == 0 {
        return FALLBACK_PROFILE_READ_CAP_BYTES;
    }
    (mem_available_bytes / 16).clamp(MIN_PROFILE_READ_CAP_BYTES, MAX_PROFILE_READ_CAP_BYTES)
}

fn read_bounded_profile(path: &Path, max_bytes: u64) -> io::Result<Option<Vec<u8>>> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if meta.len() > max_bytes {
        eprintln!(
            "uvr-runtime: ignoring oversized adaptive profile {} ({} bytes > limit {} bytes)",
            path.display(),
            meta.len(),
            max_bytes
        );
        return Ok(None);
    }
    let cap = usize::try_from(meta.len()).unwrap_or(0);
    let mut raw = Vec::with_capacity(cap);
    let read_limit = max_bytes.saturating_add(1);
    let read_len = file.take(read_limit).read_to_end(&mut raw)?;
    if u64::try_from(read_len).unwrap_or(u64::MAX) > max_bytes {
        eprintln!(
            "uvr-runtime: ignoring growing oversized adaptive profile {}",
            path.display()
        );
        return Ok(None);
    }
    Ok(Some(raw))
}

#[must_use]
pub(crate) fn load_profile_model(
    profiles_dir: &Path,
    title_key: [u8; 32],
    mem_available_bytes: u64,
) -> AdaptiveProfileModel {
    let path = profile_file_path(profiles_dir, &title_key);
    let max_bytes = max_profile_read_bytes(mem_available_bytes);
    match read_bounded_profile(&path, max_bytes) {
        Ok(Some(raw)) => match decode_profile(title_key, &raw) {
            Ok(model) => model,
            Err(err) => {
                eprintln!(
                    "uvr-runtime: ignoring invalid adaptive profile {}: {err}",
                    path.display()
                );
                AdaptiveProfileModel::new(title_key)
            }
        },
        Ok(None) => AdaptiveProfileModel::new(title_key),
        Err(err) if err.kind() == ErrorKind::NotFound => AdaptiveProfileModel::new(title_key),
        Err(err) => {
            eprintln!(
                "uvr-runtime: failed reading adaptive profile {}: {err}",
                path.display()
            );
            AdaptiveProfileModel::new(title_key)
        }
    }
}

pub(crate) fn save_profile_model(
    profiles_dir: &Path,
    model: &AdaptiveProfileModel,
) -> io::Result<usize> {
    fs::create_dir_all(profiles_dir)?;
    let avail = available_disk_bytes(profiles_dir)?;
    let disk_budget = usize::try_from(avail / 16).unwrap_or(usize::MAX);
    let safe_limit = usize::try_from(avail / 2).unwrap_or(usize::MAX);

    let mut encoded = encode_profile(model)
        .map_err(|err| io::Error::other(format!("profile encode failed: {err}")))?;
    if encoded.len() > disk_budget && model.transition_count() > 0 {
        let mut trimmed = model.clone();
        while encoded.len() > disk_budget && trimmed.transition_count() > 0 {
            let next_budget = trimmed.estimated_bytes() / 2;
            if trimmed.evict_to_byte_budget(next_budget) == 0 {
                break;
            }
            encoded = encode_profile(&trimmed)
                .map_err(|err| io::Error::other(format!("profile encode failed: {err}")))?;
        }
    }
    if encoded.len() > safe_limit {
        return Err(io::Error::other(
            "insufficient free disk space for adaptive profile",
        ));
    }
    let path = profile_file_path(profiles_dir, &model.title_key());
    write_file_atomic_with_dir_sync(&path, &encoded)?;
    Ok(encoded.len())
}
