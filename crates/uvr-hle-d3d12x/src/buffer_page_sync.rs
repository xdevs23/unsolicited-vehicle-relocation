// SPDX-License-Identifier: MIT

#[path = "buffer_page_sync_resolve.rs"]
mod resolve;

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice};
use uvr_runtime_core::PhysicalPageStore;

use self::resolve::{adjacent_flush_bytes, resolve_chunk};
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
    pub runs: Vec<BufferPageRun>,
}

pub(crate) struct SourceFlushSnapshot {
    pub candidates: Vec<BufferFlushCandidate>,
}

pub(crate) struct ResolvedSourceFlushes {
    pub flushes: Vec<PersistentFlushJob>,
    pub digest_commits: Vec<BufferPageDigestCommit>,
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

struct LiveProbeRequest {
    run_slot: usize,
    base_addr: u64,
    src_addr: u64,
    len: usize,
}

fn collect_sync_chunks<'a>(
    candidates: &'a [BufferFlushCandidate],
    page_store: Option<&dyn PhysicalPageStore>,
    workers: NonZeroUsize,
) -> Result<Vec<BufferSyncChunk<'a>>, D3D12XError> {
    let mut pending_runs = Vec::new();
    let mut run_sources = Vec::new();
    let mut live_probes = Vec::new();
    for cand in candidates {
        for run in &cand.runs {
            let run_pages = run.end_page.saturating_sub(run.start_page);
            if run_pages == 0 {
                continue;
            }
            match &run.data {
                BufferRunData::PreRead(pre) => {
                    pending_runs.push((cand, run, run_pages));
                    run_sources.push(Some(ChunkSource::PreRead {
                        run_start_page: run.start_page,
                        bytes: pre.as_slice(),
                    }));
                }
                BufferRunData::LiveUma { base_addr } => {
                    let aligned_start = run
                        .start_page
                        .checked_mul(BUFFER_SYNC_PAGE_SIZE)
                        .ok_or(D3D12XError::InvalidArgument)?;
                    let aligned_end = run
                        .end_page
                        .saturating_mul(BUFFER_SYNC_PAGE_SIZE)
                        .min(cand.byte_size);
                    let Some(len_u64) = aligned_end.checked_sub(aligned_start) else {
                        continue;
                    };
                    let len = usize::try_from(len_u64).map_err(|_| D3D12XError::OutOfMemory)?;
                    if len == 0 {
                        continue;
                    }
                    let src_addr = base_addr
                        .checked_add(aligned_start)
                        .ok_or(D3D12XError::InvalidArgument)?;
                    let run_slot = pending_runs.len();
                    pending_runs.push((cand, run, run_pages));
                    run_sources.push(None);
                    live_probes.push(LiveProbeRequest {
                        run_slot,
                        base_addr: *base_addr,
                        src_addr,
                        len,
                    });
                }
            }
        }
    }
    if !live_probes.is_empty() {
        let probed = run_indexed_parallel_with_workers(&live_probes, workers, |req| {
            probe_live_uma_region(req.src_addr, req.len, page_store)
        })?;
        for (req, live_source) in live_probes.iter().zip(probed) {
            if let Some(source) = live_source {
                run_sources[req.run_slot] = Some(ChunkSource::LiveUma {
                    base_addr: req.base_addr,
                    source,
                });
            }
        }
    }
    let mut active_runs = Vec::with_capacity(pending_runs.len());
    let mut total_pages = 0u64;
    for ((cand, run, run_pages), source) in pending_runs.into_iter().zip(run_sources) {
        if let Some(source) = source {
            total_pages = total_pages.saturating_add(run_pages);
            active_runs.push((cand, run, source));
        }
    }
    if total_pages == 0 {
        return Ok(Vec::new());
    }
    let workers_u64 = u64::try_from(workers.get()).unwrap_or(1);
    let chunk_pages = total_pages.div_ceil(workers_u64);
    let mut chunks = Vec::with_capacity(active_runs.len().max(workers.get()));
    for (cand, run, source) in active_runs {
        let mut page = run.start_page;
        while page < run.end_page {
            let end = page.saturating_add(chunk_pages).min(run.end_page);
            chunks.push(BufferSyncChunk {
                cand,
                upload: run.upload,
                start_page: page,
                end_page: end,
                source,
            });
            page = end;
        }
    }
    Ok(chunks)
}

fn coalesce_chunk_flushes(
    resolved: Vec<(Vec<PersistentFlushJob>, Vec<BufferPageDigestCommit>)>,
) -> ResolvedSourceFlushes {
    let mut flushes = Vec::new();
    let mut digest_commits = Vec::new();
    for (chunk_flushes, chunk_commits) in resolved {
        for job in chunk_flushes {
            merge_flush_job(&mut flushes, job);
        }
        digest_commits.extend(chunk_commits);
    }
    ResolvedSourceFlushes {
        flushes,
        digest_commits,
    }
}

pub(crate) fn resolve_source_flushes(
    snapshot: &SourceFlushSnapshot,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<ResolvedSourceFlushes, D3D12XError> {
    let chunks = collect_sync_chunks(&snapshot.candidates, page_store, worker_count())?;
    let batch_max_bytes = resolve::detect_live_uma_batch_max_bytes();
    let vma_map = uvr_guest_mem::ReadableVmaMap::snapshot_current_process();
    let resolved = run_indexed_parallel(&chunks, |chunk| {
        resolve_chunk(chunk, page_store, vma_map.as_ref(), batch_max_bytes)
    })?;
    Ok(coalesce_chunk_flushes(resolved))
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

#[cfg(test)]
#[path = "tests_buffer_page_sync.rs"]
mod tests;
