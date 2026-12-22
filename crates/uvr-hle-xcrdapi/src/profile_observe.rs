// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use uvr_profile_core::{Observation, ProfileObserver, ProfileStream};

use crate::status::LateSlot;

pub const FILE_REGION_STREAM_NAME: &str = "file-region";

pub const FILE_REGION_STREAM: ProfileStream = ProfileStream {
    name: FILE_REGION_STREAM_NAME,
    locator_version: 1,
};

#[must_use]
pub(crate) fn encode_file_region_locator(rel_path: &str, offset: u64, len: u64) -> Box<[u8]> {
    let mut out = Vec::with_capacity(16 + rel_path.len());
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(rel_path.as_bytes());
    out.into_boxed_slice()
}

#[must_use]
pub(crate) fn decode_file_region_locator(bytes: &[u8]) -> Option<(&str, u64, u64)> {
    if bytes.len() <= 16 {
        return None;
    }
    let off_arr: [u8; 8] = bytes.get(0..8)?.try_into().ok()?;
    let len_arr: [u8; 8] = bytes.get(8..16)?.try_into().ok()?;
    let rel_path = std::str::from_utf8(bytes.get(16..)?).ok()?;
    if rel_path.is_empty() {
        return None;
    }
    Some((
        rel_path,
        u64::from_le_bytes(off_arr),
        u64::from_le_bytes(len_arr),
    ))
}

#[must_use]
pub(crate) fn resolve_canonical_game_root() -> Option<PathBuf> {
    let raw = env::var_os("UVR_GAME_DIR")
        .filter(|raw| !raw.is_empty())
        .map(PathBuf::from)
        .and_then(|path| {
            if path.is_dir() {
                Some(path)
            } else {
                path.parent().map(Path::to_path_buf)
            }
        })
        .or_else(|| env::current_dir().ok())?;
    fs::canonicalize(raw).ok()
}

#[must_use]
pub(crate) fn relative_path_under_canonical_root(
    host_path: &Path,
    canon_root: &Path,
) -> Option<Arc<str>> {
    let rel = if let Ok(stripped) = host_path.strip_prefix(canon_root) {
        stripped.to_path_buf()
    } else {
        let canon_path = fs::canonicalize(host_path).ok()?;
        canon_path.strip_prefix(canon_root).ok()?.to_path_buf()
    };
    let mut parts = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_str()?;
                if s.is_empty() || s.contains('\0') {
                    return None;
                }
                parts.push(s);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(Arc::from(parts.join("/")))
}

#[must_use]
pub(crate) fn region_align_bytes() -> u64 {
    let page = u64::try_from(rustix::param::page_size())
        .unwrap_or(4096)
        .max(4096);
    page.saturating_mul(16)
}

#[must_use]
pub(crate) fn align_file_region(offset: u64, len: usize) -> Option<(u64, u64)> {
    let len_u64 = u64::try_from(len).ok()?;
    if len_u64 == 0 {
        return None;
    }
    let align = region_align_bytes();
    let aligned_start = (offset / align).saturating_mul(align);
    let end = offset.saturating_add(len_u64);
    let aligned_end = end.div_ceil(align).saturating_mul(align);
    let aligned_len = aligned_end.saturating_sub(aligned_start).max(align);
    Some((aligned_start, aligned_len))
}

#[must_use]
pub(crate) fn file_region_key_from_locator(locator: &[u8]) -> u64 {
    let mut hasher = blake3::Hasher::new();
    let h = hasher.update(b"uvr-file-region-v1").update(locator);
    let digest = h.finalize();
    let b = digest.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

pub(crate) fn emit_file_read_observation(
    slot: &LateSlot<dyn ProfileObserver>,
    rel_path: Option<&str>,
    offset: u64,
    bytes_read: usize,
    submitted_at: Instant,
) {
    let Some(observer) = slot.get() else {
        return;
    };
    let Some(rel_path) = rel_path else {
        return;
    };
    let Some((aligned_offset, aligned_len)) = align_file_region(offset, bytes_read) else {
        return;
    };
    let stall_cost_ns = u64::try_from(submitted_at.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let locator = encode_file_region_locator(rel_path, aligned_offset, aligned_len);
    let key = file_region_key_from_locator(&locator);
    observer.observe(Observation {
        stream: FILE_REGION_STREAM,
        key,
        locator: Some(locator),
        at_ns: 0,
        stall_cost_ns,
        work_bytes: u64::try_from(bytes_read).unwrap_or(u64::MAX),
    });
}
