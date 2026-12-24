// SPDX-License-Identifier: MIT

#[path = "buffer_page_sync_collect.rs"]
mod collect;
#[path = "buffer_page_sync_commit.rs"]
mod commit;
#[path = "buffer_page_sync_resolve.rs"]
mod resolve;

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice};
use uvr_runtime_core::{SubmitStage, UmaUploadSource};

use self::collect::{ArmedCandidateTrack, CollectedSyncWork, collect_sync_chunks};
pub(crate) use self::commit::{
    bump_buffer_dirty_generation, commit_uma_buffer_sync_with_store,
    record_gpu_written_buffer_pages_with_store,
};
#[cfg(test)]
pub(crate) use self::commit::{
    commit_uma_buffer_digests, commit_uma_buffer_sync, record_gpu_written_buffer_pages,
};
use self::resolve::{ResolvedChunk, adjacent_flush_slot, resolve_chunk};
use crate::buffer_dirty_track::{ArmedPageSpan, BufferArmedCommit, UmaDirtyTracker};
use crate::buffer_sync_state::BufferUnreadableCommit;
use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel, worker_count};
use crate::uma_read::LiveUmaSource;
use crate::uma_readability::LiveUmaReadabilityMap;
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
    pub global_va_write_epoch: u64,
    pub page_idx: u64,
    pub digest: [u8; 32],
    pub uploaded: bool,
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
    pub global_va_write_epoch: u64,
    pub prev_digests: Option<Arc<HashMap<u64, [u8; 32]>>>,
    pub armed_runs: Option<Arc<Vec<ArmedPageSpan>>>,
    pub diverged_pages: Vec<(u64, u64)>,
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
    pub unreadable_commits: Vec<BufferUnreadableCommit>,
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
    confirmed_cpu_write: bool,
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
    if let Some((last_bytes, last_attr)) = adjacent_flush_slot(flushes, gpu_buffer, offset) {
        match (last_attr, attribution) {
            (FlushAttribution::HeapSpan(acc), FlushAttribution::HeapSpan(next)) => {
                acc.add_assign(next);
                last_bytes.append(&mut data);
                return;
            }
            (FlushAttribution::Source(a), FlushAttribution::Source(b)) if *a == b => {
                last_bytes.append(&mut data);
                return;
            }
            _ => {}
        }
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
    unreadable_commits: Vec<BufferUnreadableCommit>,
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
        unreadable_commits,
    }
}

pub(crate) fn resolve_source_flushes(
    snapshot: &SourceFlushSnapshot,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<ResolvedSourceFlushes, D3D12XError> {
    let CollectedSyncWork {
        chunks,
        armed_tracks,
        unreadable_commits,
    } = collect_sync_chunks(
        &snapshot.candidates,
        snapshot.dirty_tracker.as_deref(),
        readability,
        worker_count(),
        SMALL_SYNC_INLINE_PAGE_THRESHOLD,
    )?;
    readability.profile().time(SubmitStage::ReadHash, || {
        let resolved = resolve_chunks(&chunks, readability)?;
        let (unique, uploaded) = uploaded_page_counts(&chunks, &resolved);
        readability
            .profile()
            .detail()
            .count_uploaded_pages(unique, uploaded);
        Ok(coalesce_chunk_flushes(
            resolved,
            armed_tracks,
            unreadable_commits,
        ))
    })
}

fn uploaded_page_counts(chunks: &[BufferSyncChunk<'_>], resolved: &[ResolvedChunk]) -> (u64, u64) {
    let mut dirty_va_pages = Vec::new();
    let mut uploaded = 0u64;
    for (chunk, outcome) in chunks.iter().zip(resolved) {
        let ChunkSource::LiveUma { base_addr, .. } = chunk.source else {
            continue;
        };
        let base_page = base_addr / BUFFER_SYNC_PAGE_SIZE;
        for &(start_page, end_page) in &outcome.read_pages {
            if end_page > start_page {
                dirty_va_pages.push((
                    base_page.saturating_add(start_page),
                    base_page.saturating_add(end_page),
                ));
            }
        }
        uploaded += u64::try_from(
            outcome
                .commits
                .iter()
                .filter(|commit| commit.uploaded)
                .count(),
        )
        .unwrap_or(u64::MAX);
    }
    coalesce_page_ranges(&mut dirty_va_pages);
    let unique = dirty_va_pages
        .iter()
        .map(|&(start, end)| end.saturating_sub(start))
        .sum();
    (unique, uploaded)
}

fn resolve_chunks(
    chunks: &[BufferSyncChunk<'_>],
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<Vec<ResolvedChunk>, D3D12XError> {
    if chunks.is_empty() {
        return Ok(Vec::new());
    }
    let batch_max_bytes = resolve::detect_live_uma_batch_max_bytes();
    let resolve_one = |chunk: &BufferSyncChunk<'_>| {
        resolve_chunk(chunk, readability.page_store(), batch_max_bytes)
    };
    let total_pages: u64 = chunks
        .iter()
        .map(|chunk| chunk.end_page.saturating_sub(chunk.start_page))
        .sum();
    if chunks.len() <= 1 || total_pages < SMALL_SYNC_INLINE_PAGE_THRESHOLD {
        chunks.iter().map(resolve_one).collect()
    } else {
        run_indexed_parallel(chunks, resolve_one)
    }
}

#[cfg(test)]
#[path = "tests_buffer_page_sync.rs"]
mod tests;
