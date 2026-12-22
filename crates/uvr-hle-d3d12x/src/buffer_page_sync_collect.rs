// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroUsize;

use uvr_runtime_core::PhysicalPageStore;

use super::{
    BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun, BufferRunData, BufferSyncChunk,
    ChunkSource,
};
use crate::buffer_dirty_track::{
    BufferArmedCommit, PlannedSubRun, UmaDirtyTracker, plan_live_uma_sub_runs,
};
use crate::error::D3D12XError;
use crate::parallel_work::run_indexed_parallel_with_workers;
use crate::uma_read::{
    LiveUmaReadabilityMap, probe_live_uma_region, probe_live_uma_source_with_map,
};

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
    base_addr: u64,
    src_addr: u64,
    len: usize,
}

pub(super) struct ArmedCandidateTrack {
    pub commit: BufferArmedCommit,
    pub dirty_pages: Vec<(u64, u64)>,
    pub read_pages: Vec<(u64, u64)>,
}

pub(super) struct CollectedSyncWork<'a> {
    pub chunks: Vec<BufferSyncChunk<'a>>,
    pub armed_tracks: Vec<ArmedCandidateTrack>,
    pub readability: Option<LiveUmaReadabilityMap>,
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
        readability: Option<&LiveUmaReadabilityMap>,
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
        if let Some(map) = readability.filter(|r| r.page_store_map().is_some()) {
            let Some(source) = probe_live_uma_source_with_map(src_addr, len, map)? else {
                return Ok(());
            };
            self.pending_runs.push(PendingRunSlice {
                cand,
                start_page,
                end_page,
                upload,
                run_pages,
                arm_slot,
            });
            self.run_sources
                .push(Some(ChunkSource::LiveUma { base_addr, source }));
            return Ok(());
        }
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
        min_parallel_pages: u64,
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

fn has_dirty_live_uma(
    candidates: &[BufferFlushCandidate],
    planned_live: &HashMap<(usize, usize), Vec<PlannedSubRun>>,
) -> bool {
    for (cand_idx, cand) in candidates.iter().enumerate() {
        for (run_idx, run) in cand.runs.iter().enumerate() {
            if run.end_page <= run.start_page {
                continue;
            }
            if !matches!(run.data, BufferRunData::LiveUma { .. }) {
                continue;
            }
            if let Some(sub_runs) = planned_live.get(&(cand_idx, run_idx)) {
                if sub_runs.iter().any(|sub| !sub.dirty_pages.is_empty()) {
                    return true;
                }
            } else {
                return true;
            }
        }
    }
    false
}

pub(super) fn collect_sync_chunks<'a>(
    candidates: &'a [BufferFlushCandidate],
    dirty_tracker: Option<&UmaDirtyTracker>,
    page_store: Option<&dyn PhysicalPageStore>,
    workers: NonZeroUsize,
    min_parallel_pages: u64,
) -> Result<CollectedSyncWork<'a>, D3D12XError> {
    let use_dirty_plan = dirty_tracker.is_some_and(UmaDirtyTracker::is_available);
    let planned_live: HashMap<(usize, usize), Vec<PlannedSubRun>> = if use_dirty_plan {
        plan_live_uma_sub_runs(candidates, dirty_tracker, page_store)?
    } else {
        HashMap::new()
    };
    let readability = if has_dirty_live_uma(candidates, &planned_live) {
        Some(LiveUmaReadabilityMap::snapshot(page_store)?)
    } else {
        None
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
                                    arm_slot,
                                    readability.as_ref(),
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
                            readability.as_ref(),
                        )?;
                    }
                }
            }
        }
    }
    let (chunks, armed_tracks) = collector.finish(page_store, workers, min_parallel_pages)?;
    Ok(CollectedSyncWork {
        chunks,
        armed_tracks,
        readability,
    })
}
