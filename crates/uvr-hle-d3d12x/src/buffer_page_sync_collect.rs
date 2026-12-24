// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroUsize;

use uvr_guest_mem::ReadableVmaMap;
use uvr_runtime_core::SubmitStage;

use super::{
    BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun, BufferRunData, BufferSyncChunk,
    ChunkSource, FlushSourceKind,
};
use crate::buffer_dirty_track::{
    BufferArmedCommit, PlannedSubRun, UmaDirtyTracker, plan_live_uma_sub_runs,
};
use crate::buffer_sync_state::BufferUnreadableCommit;
use crate::error::D3D12XError;
use crate::parallel_work::run_indexed_parallel_with_workers;
use crate::submit_profile::SubmitProfile;
use crate::uma_readability::LiveUmaReadabilityMap;
use crate::uma_readable_run::{ReadableRun, probe_readable_runs, probe_whole_run};

struct PendingRunSlice<'a> {
    cand: &'a BufferFlushCandidate,
    start_page: u64,
    end_page: u64,
    upload: bool,
    confirmed_cpu_write: bool,
    run_pages: u64,
    arm_slot: Option<usize>,
}

struct LiveProbeRequest {
    run_slot: usize,
    base_addr: u64,
    src_addr: u64,
    len: usize,
    source_kind: FlushSourceKind,
}

impl LiveProbeRequest {
    fn probe(
        &self,
        readability: &LiveUmaReadabilityMap<'_>,
    ) -> Result<Vec<ReadableRun>, D3D12XError> {
        match self.source_kind {
            FlushSourceKind::Resource => Ok(probe_whole_run(self.src_addr, self.len, readability)?
                .into_iter()
                .collect()),
            FlushSourceKind::ProbedRawSpan => {
                probe_readable_runs(self.src_addr, self.len, readability)
            }
        }
    }
}

fn probe_live_requests(
    requests: &[LiveProbeRequest],
    readability: &LiveUmaReadabilityMap<'_>,
    workers: NonZeroUsize,
    min_parallel_pages: u64,
) -> Result<Vec<Vec<ReadableRun>>, D3D12XError> {
    let min_parallel_probes = usize::try_from(min_parallel_pages).unwrap_or(usize::MAX);
    if workers.get() <= 1 || requests.len() < min_parallel_probes {
        return requests.iter().map(|req| req.probe(readability)).collect();
    }
    let results = run_indexed_parallel_with_workers(requests, workers, |req| {
        let snap_before = SubmitProfile::local_stage_nanos(SubmitStage::ReadabilitySnapshot);
        let runs = req.probe(readability)?;
        let snap_delta = SubmitProfile::local_stage_nanos(SubmitStage::ReadabilitySnapshot)
            .saturating_sub(snap_before);
        Ok((runs, snap_delta))
    })?;
    let mut out = Vec::with_capacity(results.len());
    let mut worker_snap_nanos = 0u64;
    for (runs, snap_delta) in results {
        out.push(runs);
        worker_snap_nanos = worker_snap_nanos.saturating_add(snap_delta);
    }
    SubmitProfile::add_local_excluded_nanos(SubmitStage::ReadabilitySnapshot, worker_snap_nanos);
    Ok(out)
}

fn push_unreadable_pages(
    commits: &mut Vec<BufferUnreadableCommit>,
    slice: &PendingRunSlice<'_>,
    base_addr: u64,
    runs: &[ReadableRun],
    map_version: u64,
    reserved: &ReadableVmaMap,
) {
    let Some(cand_va_end) = base_addr.checked_add(slice.cand.byte_size) else {
        return;
    };
    let mut push = |start_page: u64, end_page: u64| {
        if end_page <= start_page {
            return;
        }
        let Some(hole_va_start) = start_page
            .checked_mul(BUFFER_SYNC_PAGE_SIZE)
            .and_then(|off| base_addr.checked_add(off))
        else {
            return;
        };
        let hole_va_end = end_page
            .saturating_mul(BUFFER_SYNC_PAGE_SIZE)
            .min(slice.cand.byte_size)
            .saturating_add(base_addr);
        if hole_va_end <= hole_va_start {
            return;
        }
        for (s, e) in reserved.readable_subranges(hole_va_start, hole_va_end - hole_va_start) {
            let owned_start = (s - base_addr)
                .div_ceil(BUFFER_SYNC_PAGE_SIZE)
                .max(start_page);
            let owned_end = if e == cand_va_end {
                end_page
            } else {
                ((e - base_addr) / BUFFER_SYNC_PAGE_SIZE).min(end_page)
            };
            if owned_end > owned_start {
                commits.push(BufferUnreadableCommit {
                    buffer: slice.cand.gpu_buffer,
                    map_version,
                    start_page: owned_start,
                    end_page: owned_end,
                });
            }
        }
    };
    let mut cursor = slice.start_page;
    for run in runs {
        let run_start = slice.start_page + run.skipped_pages;
        push(cursor, run_start);
        cursor = run_start + run.pages;
    }
    push(cursor, slice.end_page);
}

pub(super) struct ArmedCandidateTrack {
    pub commit: BufferArmedCommit,
    pub dirty_pages: Vec<(u64, u64)>,
    pub read_pages: Vec<(u64, u64)>,
}

pub(super) struct CollectedSyncWork<'a> {
    pub chunks: Vec<BufferSyncChunk<'a>>,
    pub armed_tracks: Vec<ArmedCandidateTrack>,
    pub unreadable_commits: Vec<BufferUnreadableCommit>,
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
            confirmed_cpu_write: false,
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
        confirmed_cpu_write: bool,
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
            return Ok(());
        };
        let len = usize::try_from(len_u64).map_err(|_| D3D12XError::OutOfMemory)?;
        if len == 0 {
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
            confirmed_cpu_write,
            run_pages,
            arm_slot,
        });
        self.run_sources.push(None);
        self.live_probes.push(LiveProbeRequest {
            run_slot,
            base_addr,
            src_addr,
            len,
            source_kind: cand.source_kind,
        });
        Ok(())
    }

    fn finish(
        self,
        readability: &LiveUmaReadabilityMap<'_>,
        workers: NonZeroUsize,
        min_parallel_pages: u64,
    ) -> Result<CollectedSyncWork<'a>, D3D12XError> {
        let mut active_runs = Vec::with_capacity(self.pending_runs.len());
        let mut total_pages = 0u64;
        let mut unreadable_commits = Vec::new();
        for (slice, source) in self.pending_runs.iter().zip(&self.run_sources) {
            if let Some(source) = *source {
                total_pages = total_pages.saturating_add(slice.run_pages);
                active_runs.push((
                    PendingRunSlice {
                        cand: slice.cand,
                        start_page: slice.start_page,
                        end_page: slice.end_page,
                        upload: slice.upload,
                        confirmed_cpu_write: slice.confirmed_cpu_write,
                        run_pages: slice.run_pages,
                        arm_slot: slice.arm_slot,
                    },
                    source,
                ));
            }
        }
        if !self.live_probes.is_empty() {
            let probed = readability.profile().time_excluding(
                SubmitStage::Probe,
                &[SubmitStage::ReadabilitySnapshot],
                || probe_live_requests(&self.live_probes, readability, workers, min_parallel_pages),
            )?;
            for (req, runs) in self.live_probes.iter().zip(probed) {
                let base_slice = &self.pending_runs[req.run_slot];
                if let (Some(map_version), Some(reserved), FlushSourceKind::ProbedRawSpan) = (
                    readability.map_version(),
                    readability.page_store_reserved_map(),
                    req.source_kind,
                ) {
                    push_unreadable_pages(
                        &mut unreadable_commits,
                        base_slice,
                        req.base_addr,
                        &runs,
                        map_version,
                        reserved,
                    );
                }
                for ReadableRun {
                    source,
                    skipped_pages,
                    pages,
                } in runs
                {
                    let start_page = base_slice.start_page + skipped_pages;
                    let end_page = start_page + pages;
                    total_pages = total_pages.saturating_add(pages);
                    active_runs.push((
                        PendingRunSlice {
                            cand: base_slice.cand,
                            start_page,
                            end_page,
                            upload: base_slice.upload,
                            confirmed_cpu_write: base_slice.confirmed_cpu_write,
                            run_pages: pages,
                            arm_slot: base_slice.arm_slot,
                        },
                        ChunkSource::LiveUma {
                            base_addr: req.base_addr,
                            source,
                        },
                    ));
                }
            }
        }
        let chunks = split_runs_into_chunks(active_runs, total_pages, workers, min_parallel_pages);
        Ok(CollectedSyncWork {
            chunks,
            armed_tracks: self.armed_tracks,
            unreadable_commits,
        })
    }
}

fn split_runs_into_chunks<'a>(
    active_runs: Vec<(PendingRunSlice<'a>, ChunkSource<'a>)>,
    total_pages: u64,
    workers: NonZeroUsize,
    min_parallel_pages: u64,
) -> Vec<BufferSyncChunk<'a>> {
    if total_pages == 0 {
        return Vec::new();
    }
    let effective_workers = if total_pages < min_parallel_pages {
        1u64
    } else {
        u64::try_from(workers.get()).unwrap_or(1)
    };
    let chunk_pages = total_pages.div_ceil(effective_workers);
    let cap = if total_pages < min_parallel_pages {
        active_runs.len()
    } else {
        active_runs.len().max(workers.get())
    };
    let mut chunks = Vec::with_capacity(cap);
    for (slice, source) in active_runs {
        let mut page = slice.start_page;
        while page < slice.end_page {
            let end = page.saturating_add(chunk_pages).min(slice.end_page);
            chunks.push(BufferSyncChunk {
                cand: slice.cand,
                upload: slice.upload,
                confirmed_cpu_write: slice.confirmed_cpu_write,
                start_page: page,
                end_page: end,
                arm_slot: slice.arm_slot,
                source,
            });
            page = end;
        }
    }
    chunks
}

pub(super) fn collect_sync_chunks<'a>(
    candidates: &'a [BufferFlushCandidate],
    dirty_tracker: Option<&UmaDirtyTracker>,
    readability: &LiveUmaReadabilityMap<'_>,
    workers: NonZeroUsize,
    min_parallel_pages: u64,
) -> Result<CollectedSyncWork<'a>, D3D12XError> {
    let use_dirty_plan = dirty_tracker.is_some_and(UmaDirtyTracker::is_available);
    let planned_live: HashMap<(usize, usize), Vec<PlannedSubRun>> = if use_dirty_plan {
        readability.profile().time(SubmitStage::DirtyPlan, || {
            plan_live_uma_sub_runs(candidates, dirty_tracker, readability.page_store())
        })?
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
                                    dirty_pages: sub.dirty_pages.clone(),
                                    read_pages: Vec::new(),
                                });
                                slot
                            });
                            for &dirty_range in &sub.dirty_pages {
                                collector.push_live_slice(
                                    cand,
                                    *base_addr,
                                    dirty_range,
                                    run.upload,
                                    sub.confirmed_cpu_write,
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
                            false,
                            None,
                        )?;
                    }
                }
            }
        }
    }
    collector.finish(readability, workers, min_parallel_pages)
}
