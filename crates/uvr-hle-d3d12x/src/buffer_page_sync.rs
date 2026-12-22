// SPDX-License-Identifier: MIT

#[path = "buffer_page_sync_resolve.rs"]
mod resolve;

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice};
use uvr_runtime_core::PhysicalPageStore;

use self::resolve::{ResolvedChunk, adjacent_flush_bytes, resolve_chunk};
use crate::buffer_dirty_track::{
    ArmedPageSpan, BufferArmedCommit, BufferSyncCommits, PlannedSubRun, UmaDirtyTracker,
    plan_live_uma_sub_runs, update_armed_spans,
};
use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel, run_indexed_parallel_with_workers, worker_count};
use crate::state::ObjectTables;
use crate::uma_read::{LiveUmaSource, probe_live_uma_region};

pub(crate) const BUFFER_SYNC_PAGE_LEN: usize = 4096;
pub(crate) const BUFFER_SYNC_PAGE_SIZE: u64 = BUFFER_SYNC_PAGE_LEN as u64;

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
    let (gpu_device, gpu_buffer, offset, mut data) = job;
    if let Some(last_bytes) = adjacent_flush_bytes(flushes, gpu_buffer, offset) {
        last_bytes.append(&mut data);
        return;
    }
    flushes.push((gpu_device, gpu_buffer, offset, data));
}

struct PendingRunSlice<'a> {
    cand: &'a BufferFlushCandidate,
    start_page: u64,
    end_page: u64,
    upload: bool,
    run_pages: u64,
    arm_slot: Option<usize>,
}

struct LiveProbeRequest {
    run_slot: usize,
    arm_slot: Option<usize>,
    base_addr: u64,
    src_addr: u64,
    len: usize,
}

struct ArmedCandidateTrack {
    commit: BufferArmedCommit,
    all_pages_ok: bool,
}

struct SyncChunkCollector<'a> {
    pending_runs: Vec<PendingRunSlice<'a>>,
    run_sources: Vec<Option<ChunkSource<'a>>>,
    live_probes: Vec<LiveProbeRequest>,
    armed_tracks: Vec<ArmedCandidateTrack>,
}

impl<'a> SyncChunkCollector<'a> {
    const fn new() -> Self {
        Self {
            pending_runs: Vec::new(),
            run_sources: Vec::new(),
            live_probes: Vec::new(),
            armed_tracks: Vec::new(),
        }
    }

    fn push_pre_read(
        &mut self,
        cand: &'a BufferFlushCandidate,
        run: &'a BufferPageRun,
        pre: &'a [u8],
    ) {
        let run_pages = run.end_page.saturating_sub(run.start_page);
        self.pending_runs.push(PendingRunSlice {
            cand,
            start_page: run.start_page,
            end_page: run.end_page,
            upload: run.upload,
            run_pages,
            arm_slot: None,
        });
        self.run_sources.push(Some(ChunkSource::PreRead {
            run_start_page: run.start_page,
            bytes: pre,
        }));
    }

    fn push_live_slice(
        &mut self,
        cand: &'a BufferFlushCandidate,
        base_addr: u64,
        page_range: (u64, u64),
        upload: bool,
        arm_slot: Option<usize>,
    ) -> Result<(), D3D12XError> {
        let (start_page, end_page) = page_range;
        let run_pages = end_page.saturating_sub(start_page);
        if run_pages == 0 {
            return Ok(());
        }
        let aligned_start = start_page
            .checked_mul(BUFFER_SYNC_PAGE_SIZE)
            .ok_or(D3D12XError::InvalidArgument)?;
        let aligned_end = end_page
            .saturating_mul(BUFFER_SYNC_PAGE_SIZE)
            .min(cand.byte_size);
        let Some(len_u64) = aligned_end.checked_sub(aligned_start) else {
            if let Some(slot) = arm_slot {
                self.armed_tracks[slot].all_pages_ok = false;
            }
            return Ok(());
        };
        let len = usize::try_from(len_u64).map_err(|_| D3D12XError::OutOfMemory)?;
        if len == 0 {
            if let Some(slot) = arm_slot {
                self.armed_tracks[slot].all_pages_ok = false;
            }
            return Ok(());
        }
        let src_addr = base_addr
            .checked_add(aligned_start)
            .ok_or(D3D12XError::InvalidArgument)?;
        let run_slot = self.pending_runs.len();
        self.pending_runs.push(PendingRunSlice {
            cand,
            start_page,
            end_page,
            upload,
            run_pages,
            arm_slot,
        });
        self.run_sources.push(None);
        self.live_probes.push(LiveProbeRequest {
            run_slot,
            arm_slot,
            base_addr,
            src_addr,
            len,
        });
        Ok(())
    }

    fn finish(
        mut self,
        page_store: Option<&dyn PhysicalPageStore>,
        workers: NonZeroUsize,
    ) -> Result<(Vec<BufferSyncChunk<'a>>, Vec<ArmedCandidateTrack>), D3D12XError> {
        if !self.live_probes.is_empty() {
            let probed = run_indexed_parallel_with_workers(&self.live_probes, workers, |req| {
                probe_live_uma_region(req.src_addr, req.len, page_store)
            })?;
            for (req, live_source) in self.live_probes.iter().zip(probed) {
                if let Some(source) = live_source {
                    self.run_sources[req.run_slot] = Some(ChunkSource::LiveUma {
                        base_addr: req.base_addr,
                        source,
                    });
                } else if let Some(arm_slot) = req.arm_slot {
                    self.armed_tracks[arm_slot].all_pages_ok = false;
                }
            }
        }

        let mut active_runs = Vec::with_capacity(self.pending_runs.len());
        let mut total_pages = 0u64;
        for (slice, source) in self.pending_runs.into_iter().zip(self.run_sources) {
            if let Some(source) = source {
                total_pages = total_pages.saturating_add(slice.run_pages);
                active_runs.push((slice, source));
            }
        }
        if total_pages == 0 {
            return Ok((Vec::new(), self.armed_tracks));
        }
        let workers_u64 = u64::try_from(workers.get()).unwrap_or(1);
        let chunk_pages = total_pages.div_ceil(workers_u64);
        let mut chunks = Vec::with_capacity(active_runs.len().max(workers.get()));
        for (slice, source) in active_runs {
            let mut page = slice.start_page;
            while page < slice.end_page {
                let end = page.saturating_add(chunk_pages).min(slice.end_page);
                chunks.push(BufferSyncChunk {
                    cand: slice.cand,
                    upload: slice.upload,
                    start_page: page,
                    end_page: end,
                    arm_slot: slice.arm_slot,
                    source,
                });
                page = end;
            }
        }
        Ok((chunks, self.armed_tracks))
    }
}

fn collect_sync_chunks<'a>(
    candidates: &'a [BufferFlushCandidate],
    dirty_tracker: Option<&UmaDirtyTracker>,
    page_store: Option<&dyn PhysicalPageStore>,
    workers: NonZeroUsize,
) -> Result<(Vec<BufferSyncChunk<'a>>, Vec<ArmedCandidateTrack>), D3D12XError> {
    let use_dirty_plan = dirty_tracker.is_some_and(UmaDirtyTracker::is_available);
    let planned_live: HashMap<(usize, usize), Vec<PlannedSubRun>> = if use_dirty_plan {
        plan_live_uma_sub_runs(candidates, dirty_tracker, page_store)?
    } else {
        HashMap::new()
    };

    let mut collector = SyncChunkCollector::new();
    for (cand_idx, cand) in candidates.iter().enumerate() {
        for (run_idx, run) in cand.runs.iter().enumerate() {
            if run.end_page <= run.start_page {
                continue;
            }
            match &run.data {
                BufferRunData::PreRead(pre) => collector.push_pre_read(cand, run, pre.as_slice()),
                BufferRunData::LiveUma { base_addr } => {
                    if let Some(sub_runs) = planned_live.get(&(cand_idx, run_idx)) {
                        for sub in sub_runs {
                            let arm_slot = sub.armed_commit.map(|commit| {
                                let slot = collector.armed_tracks.len();
                                collector.armed_tracks.push(ArmedCandidateTrack {
                                    commit,
                                    all_pages_ok: true,
                                });
                                slot
                            });
                            for &dirty_range in &sub.dirty_pages {
                                collector.push_live_slice(
                                    cand,
                                    *base_addr,
                                    dirty_range,
                                    run.upload,
                                    arm_slot,
                                )?;
                            }
                        }
                    } else {
                        collector.push_live_slice(
                            cand,
                            *base_addr,
                            (run.start_page, run.end_page),
                            run.upload,
                            None,
                        )?;
                    }
                }
            }
        }
    }
    collector.finish(page_store, workers)
}

fn finalize_armed_commits(tracks: Vec<ArmedCandidateTrack>) -> Vec<BufferArmedCommit> {
    tracks
        .into_iter()
        .filter_map(|track| track.all_pages_ok.then_some(track.commit))
        .collect()
}

fn coalesce_chunk_flushes(
    resolved: Vec<ResolvedChunk>,
    mut armed_tracks: Vec<ArmedCandidateTrack>,
) -> ResolvedSourceFlushes {
    let mut flushes = Vec::new();
    let mut digest_commits = Vec::new();
    for chunk in resolved {
        if !chunk.all_pages_read
            && let Some(slot) = chunk.arm_slot
        {
            armed_tracks[slot].all_pages_ok = false;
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
    let (chunks, armed_tracks) = collect_sync_chunks(
        &snapshot.candidates,
        snapshot.dirty_tracker.as_deref(),
        page_store,
        worker_count(),
    )?;
    if chunks.is_empty() {
        return Ok(ResolvedSourceFlushes {
            flushes: Vec::new(),
            digest_commits: Vec::new(),
            armed_commits: finalize_armed_commits(armed_tracks),
        });
    }
    let batch_max_bytes = resolve::detect_live_uma_batch_max_bytes();
    let vma_map = uvr_guest_mem::ReadableVmaMap::snapshot_current_process();
    let resolved = run_indexed_parallel(&chunks, |chunk| {
        resolve_chunk(chunk, page_store, vma_map.as_ref(), batch_max_bytes)
    })?;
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
        if sync.dirty_generation == commit.dirty_generation {
            Arc::make_mut(&mut sync.page_digests).extend([(commit.page_idx, commit.digest)]);
        }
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

pub(crate) fn bump_buffer_dirty_generation(
    tables: &mut ObjectTables,
    dev_handle: u64,
    buf: BufferHandle,
) {
    if let Some(dev) = tables.devices.get_mut(&dev_handle) {
        let sync = dev.buffer_sync.entry(buf).or_default();
        sync.dirty_generation = sync.dirty_generation.wrapping_add(1);
        Arc::make_mut(&mut sync.armed_runs).clear();
    }
}

#[cfg(test)]
#[path = "tests_buffer_page_sync.rs"]
mod tests;
