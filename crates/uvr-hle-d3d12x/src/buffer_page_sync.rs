// SPDX-License-Identifier: MIT

#[path = "buffer_page_sync_collect.rs"]
mod collect;
#[path = "buffer_page_sync_resolve.rs"]
mod resolve;

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice};
use uvr_runtime_core::{PhysicalPageStore, UmaUploadSource};

use self::collect::{ArmedCandidateTrack, CollectedSyncWork, collect_sync_chunks};
use self::resolve::{ResolvedChunk, adjacent_flush_bytes, resolve_chunk};
use crate::buffer_dirty_track::{
    ArmedPageSpan, BufferArmedCommit, BufferSyncCommits, UmaDirtyTracker, is_page_remapped_since,
    overlaps_sorted, update_armed_spans, update_remapped_spans,
};
use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel, worker_count};
use crate::state::{BufferSyncState, ObjectTables, evict_map_key};
use crate::uma_read::LiveUmaSource;
use crate::uma_upload_metrics::FlushAttribution;

pub(crate) const BUFFER_SYNC_PAGE_LEN: usize = 4096;
pub(crate) const BUFFER_SYNC_PAGE_SIZE: u64 = BUFFER_SYNC_PAGE_LEN as u64;
const SMALL_SYNC_INLINE_PAGE_THRESHOLD: u64 = 64;

pub type PersistentFlushJob = (
    Arc<dyn GraphicsDevice>,
    BufferHandle,
    u64,
    Vec<u8>,
    FlushAttribution,
);

#[derive(Clone, Copy)]
pub(crate) struct BufferPageDigestCommit {
    pub buffer: BufferHandle,
    pub dirty_generation: u64,
    pub remap_seq: u64,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlushSourceKind {
    Resource,
    ProbedRawSpan,
}

impl FlushSourceKind {
    pub(crate) const fn upload_source(self) -> UmaUploadSource {
        match self {
            Self::Resource => UmaUploadSource::Buffers,
            Self::ProbedRawSpan => UmaUploadSource::HeapSpans,
        }
    }
}

pub(crate) struct BufferFlushCandidate {
    pub gpu_device: Arc<dyn GraphicsDevice>,
    pub gpu_buffer: BufferHandle,
    pub byte_size: u64,
    pub source_kind: FlushSourceKind,
    pub dirty_generation: u64,
    pub remap_seq: u64,
    pub prev_digests: Option<Arc<HashMap<u64, [u8; 32]>>>,
    pub armed_runs: Option<Arc<Vec<ArmedPageSpan>>>,
    pub runs: Vec<BufferPageRun>,
}

pub(crate) struct SourceFlushSnapshot {
    pub candidates: Vec<BufferFlushCandidate>,
    pub dirty_tracker: Option<Arc<UmaDirtyTracker>>,
}

pub(crate) struct ResolvedSourceFlushes {
    pub flushes: Vec<PersistentFlushJob>,
    pub digest_commits: Vec<BufferPageDigestCommit>,
    pub armed_commits: Vec<BufferArmedCommit>,
}

#[derive(Clone, Copy)]
enum ChunkSource<'a> {
    PreRead {
        run_start_page: u64,
        bytes: &'a [u8],
    },
    LiveUma {
        base_addr: u64,
        source: LiveUmaSource,
    },
}

struct BufferSyncChunk<'a> {
    cand: &'a BufferFlushCandidate,
    upload: bool,
    start_page: u64,
    end_page: u64,
    arm_slot: Option<usize>,
    source: ChunkSource<'a>,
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

fn merge_flush_job(flushes: &mut Vec<PersistentFlushJob>, job: PersistentFlushJob) {
    let (gpu_device, gpu_buffer, offset, mut data, attribution) = job;
    if let Some(last_bytes) = adjacent_flush_bytes(flushes, gpu_buffer, offset) {
        last_bytes.append(&mut data);
        return;
    }
    flushes.push((gpu_device, gpu_buffer, offset, data, attribution));
}

fn finalize_armed_commits(tracks: Vec<ArmedCandidateTrack>) -> Vec<BufferArmedCommit> {
    let mut out = Vec::with_capacity(tracks.len());
    for mut track in tracks {
        if track.dirty_pages.is_empty() {
            out.push(track.commit);
            continue;
        }
        coalesce_page_ranges(&mut track.read_pages);
        let unread_dirty = subtract_page_ranges(&track.dirty_pages, &track.read_pages);
        if unread_dirty.is_empty() {
            out.push(track.commit);
            continue;
        }
        let committed = subtract_page_ranges(
            &[(track.commit.start_page, track.commit.end_page)],
            &unread_dirty,
        );
        for (start_page, end_page) in committed {
            if end_page > start_page {
                out.push(BufferArmedCommit {
                    start_page,
                    end_page,
                    ..track.commit
                });
            }
        }
    }
    out
}

fn coalesce_chunk_flushes(
    resolved: Vec<ResolvedChunk>,
    mut armed_tracks: Vec<ArmedCandidateTrack>,
) -> ResolvedSourceFlushes {
    let mut flushes = Vec::new();
    let mut digest_commits = Vec::new();
    for chunk in resolved {
        if let Some(slot) = chunk.arm_slot {
            armed_tracks[slot].read_pages.extend(chunk.read_pages);
        }
        for job in chunk.flushes {
            merge_flush_job(&mut flushes, job);
        }
        digest_commits.extend(chunk.commits);
    }
    ResolvedSourceFlushes {
        flushes,
        digest_commits,
        armed_commits: finalize_armed_commits(armed_tracks),
    }
}

pub(crate) fn resolve_source_flushes(
    snapshot: &SourceFlushSnapshot,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<ResolvedSourceFlushes, D3D12XError> {
    let CollectedSyncWork {
        chunks,
        armed_tracks,
    } = collect_sync_chunks(
        &snapshot.candidates,
        snapshot.dirty_tracker.as_deref(),
        page_store,
        worker_count(),
        SMALL_SYNC_INLINE_PAGE_THRESHOLD,
    )?;
    if chunks.is_empty() {
        return Ok(ResolvedSourceFlushes {
            flushes: Vec::new(),
            digest_commits: Vec::new(),
            armed_commits: finalize_armed_commits(armed_tracks),
        });
    }
    let batch_max_bytes = resolve::detect_live_uma_batch_max_bytes();
    let total_pages: u64 = chunks
        .iter()
        .map(|chunk| chunk.end_page.saturating_sub(chunk.start_page))
        .sum();
    let resolved = if chunks.len() <= 1 || total_pages < SMALL_SYNC_INLINE_PAGE_THRESHOLD {
        chunks
            .iter()
            .map(|chunk| resolve_chunk(chunk, page_store, batch_max_bytes))
            .collect::<Result<Vec<_>, _>>()?
    } else {
        run_indexed_parallel(&chunks, |chunk| {
            resolve_chunk(chunk, page_store, batch_max_bytes)
        })?
    };
    Ok(coalesce_chunk_flushes(resolved, armed_tracks))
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
        if sync.dirty_generation != commit.dirty_generation {
            continue;
        }
        if sync.remap_seq != commit.remap_seq
            && is_page_remapped_since(&sync.remapped_runs, commit.page_idx, commit.remap_seq)
        {
            continue;
        }
        Arc::make_mut(&mut sync.page_digests).extend([(commit.page_idx, commit.digest)]);
    }
}

pub(crate) fn commit_uma_buffer_sync(
    tables: &mut ObjectTables,
    dev_handle: u64,
    commits: &BufferSyncCommits,
) {
    if !commits.digests.is_empty() {
        commit_uma_buffer_digests(tables, dev_handle, &commits.digests);
    }
    if commits.armed.is_empty() {
        return;
    }
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    for commit in &commits.armed {
        if !dev.buffer_refcounts.contains_key(&commit.buffer) {
            continue;
        }
        let sync = dev.buffer_sync.entry(commit.buffer).or_default();
        if sync.dirty_generation == commit.dirty_generation {
            update_armed_spans(
                Arc::make_mut(&mut sync.armed_runs),
                commit.start_page,
                commit.end_page,
                commit.synced_epoch,
            );
        }
    }
}

fn page_is_armed(armed: &[ArmedPageSpan], page_idx: u64) -> bool {
    let idx = armed.partition_point(|span| span.end_page <= page_idx);
    armed
        .get(idx)
        .is_some_and(|span| span.start_page <= page_idx)
}

fn evict_armed_gpu_written_digests(sync: &mut BufferSyncState, page_ranges: &[(u64, u64)]) {
    if sync.page_digests.is_empty() || sync.armed_runs.is_empty() {
        return;
    }
    let armed = sync.armed_runs.as_slice();
    let digest_len = u64::try_from(sync.page_digests.len()).unwrap_or(u64::MAX);
    let total_pages: u64 = page_ranges
        .iter()
        .fold(0u64, |acc, &(s, e)| acc.saturating_add(e.saturating_sub(s)));
    if total_pages <= digest_len {
        let has_any = page_ranges.iter().any(|&(s, e)| {
            (s..e).any(|page| page_is_armed(armed, page) && sync.page_digests.contains_key(&page))
        });
        if has_any {
            let digests = Arc::make_mut(&mut sync.page_digests);
            for &(s, e) in page_ranges {
                for page in s..e {
                    if page_is_armed(armed, page) {
                        evict_map_key(digests, &page);
                    }
                }
            }
        }
    } else {
        let has_any = sync.page_digests.keys().any(|&page| {
            page_is_armed(armed, page) && overlaps_sorted(page_ranges, page, page.saturating_add(1))
        });
        if has_any {
            let digests = Arc::make_mut(&mut sync.page_digests);
            digests.retain(|&page, _| {
                !(page_is_armed(armed, page)
                    && overlaps_sorted(page_ranges, page, page.saturating_add(1)))
            });
        }
    }
}

pub(crate) fn record_gpu_written_buffer_pages(
    tables: &mut ObjectTables,
    dev_handle: u64,
    buf: BufferHandle,
    page_ranges: &[(u64, u64)],
) {
    if page_ranges.is_empty() {
        return;
    }
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    let sync = dev.buffer_sync.entry(buf).or_default();
    evict_armed_gpu_written_digests(sync, page_ranges);
    if let Some(next_seq) = sync.remap_seq.checked_add(1) {
        sync.remap_seq = next_seq;
        update_remapped_spans(&mut sync.remapped_runs, page_ranges, next_seq);
    } else {
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
        sync.remap_seq = 0;
        sync.remapped_runs.clear();
        Arc::make_mut(&mut sync.armed_runs).clear();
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
        sync.remapped_runs.clear();
        Arc::make_mut(&mut sync.armed_runs).clear();
    }
}

#[cfg(test)]
#[path = "tests_buffer_page_sync.rs"]
mod tests;
