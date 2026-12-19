// SPDX-License-Identifier: MIT

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice};
use uvr_runtime_core::PhysicalPageStore;

use crate::error::D3D12XError;
use crate::parallel_work::run_indexed_parallel;
use crate::state::ObjectTables;
use crate::uma_read::read_live_uma_bytes;

pub(crate) const BUFFER_SYNC_PAGE_SIZE: u64 = 4096;

pub type PersistentFlushJob = (Arc<dyn GraphicsDevice>, BufferHandle, u64, Vec<u8>);

#[derive(Clone, Copy)]
pub(crate) struct BufferPageDigestCommit {
    pub buffer: BufferHandle,
    pub dirty_generation: u64,
    pub page_idx: u64,
    pub digest: [u8; 32],
}

pub(crate) enum BufferRunData {
    PreRead(Vec<u8>),
    LiveUma { base_addr: u64 },
}

pub(crate) struct BufferPageRun {
    pub start_page: u64,
    pub end_page: u64,
    pub upload: bool,
    pub data: BufferRunData,
}

pub(crate) struct BufferFlushCandidate {
    pub gpu_device: Arc<dyn GraphicsDevice>,
    pub gpu_buffer: BufferHandle,
    pub byte_size: u64,
    pub dirty_generation: u64,
    pub prev_digests: HashMap<u64, [u8; 32]>,
    pub runs: Vec<BufferPageRun>,
}

pub(crate) struct SourceFlushSnapshot {
    pub candidates: Vec<BufferFlushCandidate>,
}

pub(crate) struct ResolvedSourceFlushes {
    pub flushes: Vec<PersistentFlushJob>,
    pub digest_commits: Vec<BufferPageDigestCommit>,
}

pub(crate) fn coalesce_page_ranges(ranges: &mut Vec<(u64, u64)>) {
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut write_idx = 0usize;
    for read_idx in 1..ranges.len() {
        let (start, end) = ranges[read_idx];
        let (_, cur_end) = &mut ranges[write_idx];
        if start <= *cur_end {
            *cur_end = (*cur_end).max(end);
        } else {
            write_idx += 1;
            ranges[write_idx] = (start, end);
        }
    }
    ranges.truncate(write_idx + 1);
}

pub(crate) fn subtract_page_ranges(
    baseline: &[(u64, u64)],
    upload: &[(u64, u64)],
) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut u_idx = 0usize;
    for &(mut b_start, b_end) in baseline {
        while u_idx < upload.len() && upload[u_idx].1 <= b_start {
            u_idx += 1;
        }
        let mut scan = u_idx;
        while scan < upload.len() && b_start < b_end {
            let (u_start, u_end) = upload[scan];
            if u_start >= b_end {
                break;
            }
            if u_start > b_start {
                out.push((b_start, u_start));
            }
            b_start = b_start.max(u_end);
            if u_end >= b_end {
                break;
            }
            scan += 1;
        }
        if b_start < b_end {
            out.push((b_start, b_end));
        }
    }
    out
}

fn range_list_contains(ranges: &[(u64, u64)], page_idx: u64) -> bool {
    let idx = ranges.partition_point(|&(start, _)| start <= page_idx);
    idx > 0 && page_idx < ranges[idx - 1].1
}

pub(crate) fn snapshot_prev_page_digests(
    stored: &HashMap<u64, [u8; 32]>,
    upload_ranges: &[(u64, u64)],
    baseline_ranges: &[(u64, u64)],
) -> HashMap<u64, [u8; 32]> {
    if stored.is_empty() {
        return HashMap::new();
    }
    let requested_pages: u64 = upload_ranges
        .iter()
        .chain(baseline_ranges.iter())
        .map(|&(s, e)| e.saturating_sub(s))
        .fold(0u64, u64::saturating_add);
    let stored_len = u64::try_from(stored.len()).unwrap_or(u64::MAX);
    let mut prev = HashMap::new();
    if stored_len <= requested_pages {
        for (&page_idx, &digest) in stored {
            if range_list_contains(upload_ranges, page_idx)
                || range_list_contains(baseline_ranges, page_idx)
            {
                prev.extend([(page_idx, digest)]);
            }
        }
    } else {
        for &(start, end) in upload_ranges.iter().chain(baseline_ranges.iter()) {
            for page_idx in start..end {
                if let Some(&digest) = stored.get(&page_idx) {
                    prev.extend([(page_idx, digest)]);
                }
            }
        }
    }
    prev
}

fn resolve_single_buffer(
    cand: &BufferFlushCandidate,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<(Vec<PersistentFlushJob>, Vec<BufferPageDigestCommit>), D3D12XError> {
    let mut flushes = Vec::new();
    let mut commits = Vec::new();
    for run in &cand.runs {
        let aligned_start = run.start_page * BUFFER_SYNC_PAGE_SIZE;
        let aligned_end = run
            .end_page
            .saturating_mul(BUFFER_SYNC_PAGE_SIZE)
            .min(cand.byte_size);
        let bytes: Cow<'_, [u8]> = match &run.data {
            BufferRunData::PreRead(pre) => Cow::Borrowed(pre.as_slice()),
            BufferRunData::LiveUma { base_addr } => {
                let src_addr = base_addr
                    .checked_add(aligned_start)
                    .ok_or(D3D12XError::InvalidArgument)?;
                let len = usize::try_from(aligned_end - aligned_start)
                    .map_err(|_| D3D12XError::OutOfMemory)?;
                let Some(live) = read_live_uma_bytes(src_addr, len, page_store)? else {
                    continue;
                };
                Cow::Owned(live)
            }
        };
        let mut active_span: Option<(u64, usize, usize)> = None;
        for page_idx in run.start_page..run.end_page {
            let page_start = page_idx * BUFFER_SYNC_PAGE_SIZE;
            let page_end = (page_start + BUFFER_SYNC_PAGE_SIZE).min(cand.byte_size);
            let rel_start = usize::try_from(page_start - aligned_start)
                .map_err(|_| D3D12XError::OutOfMemory)?;
            let rel_end =
                usize::try_from(page_end - aligned_start).map_err(|_| D3D12XError::OutOfMemory)?;
            let Some(page_slice) = bytes.get(rel_start..rel_end) else {
                break;
            };
            let digest = *blake3::hash(page_slice).as_bytes();
            if cand.prev_digests.get(&page_idx) == Some(&digest) {
                if let Some((span_off, span_lo, span_hi)) = active_span.take() {
                    flushes.push((
                        Arc::clone(&cand.gpu_device),
                        cand.gpu_buffer,
                        span_off,
                        bytes[span_lo..span_hi].to_vec(),
                    ));
                }
                continue;
            }
            commits.push(BufferPageDigestCommit {
                buffer: cand.gpu_buffer,
                dirty_generation: cand.dirty_generation,
                page_idx,
                digest,
            });
            if run.upload {
                match active_span.as_mut() {
                    Some((_, _, span_hi)) => *span_hi = rel_end,
                    None => active_span = Some((page_start, rel_start, rel_end)),
                }
            }
        }
        if let Some((span_off, span_lo, span_hi)) = active_span {
            flushes.push((
                Arc::clone(&cand.gpu_device),
                cand.gpu_buffer,
                span_off,
                bytes[span_lo..span_hi].to_vec(),
            ));
        }
    }
    Ok((flushes, commits))
}

pub(crate) fn resolve_source_flushes(
    snapshot: &SourceFlushSnapshot,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<ResolvedSourceFlushes, D3D12XError> {
    let resolved = run_indexed_parallel(&snapshot.candidates, |cand| {
        resolve_single_buffer(cand, page_store)
    })?;
    let mut flushes = Vec::new();
    let mut digest_commits = Vec::new();
    for (buf_flushes, buf_commits) in resolved {
        flushes.extend(buf_flushes);
        digest_commits.extend(buf_commits);
    }
    Ok(ResolvedSourceFlushes {
        flushes,
        digest_commits,
    })
}

pub(crate) fn commit_uma_buffer_digests(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &[BufferPageDigestCommit],
) {
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    for commit in commits {
        if !dev.buffer_refcounts.contains_key(&commit.buffer) {
            continue;
        }
        let sync = dev.buffer_sync.entry(commit.buffer).or_default();
        if sync.dirty_generation == commit.dirty_generation {
            sync.page_digests.extend([(commit.page_idx, commit.digest)]);
        }
    }
}

pub(crate) fn bump_buffer_dirty_generation(
    tables: &mut ObjectTables,
    dev_handle: u64,
    buf: BufferHandle,
) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        let sync = dev.buffer_sync.entry(buf).or_default();
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
    }
}
