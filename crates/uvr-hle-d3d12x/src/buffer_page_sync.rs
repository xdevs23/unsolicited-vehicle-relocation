// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice};
use uvr_runtime_core::PhysicalPageStore;

use crate::error::D3D12XError;
use crate::parallel_work::{run_indexed_parallel, worker_count};
use crate::state::ObjectTables;
use crate::uma_read::{LiveUmaSource, probe_live_uma_region, read_live_uma_page};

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

fn adjacent_flush_bytes(
    flushes: &mut [PersistentFlushJob],
    gpu_buffer: BufferHandle,
    offset: u64,
) -> Option<&mut Vec<u8>> {
    let (_, last_buf, last_off, last_bytes) = flushes.last_mut()?;
    let last_end = u64::try_from(last_bytes.len())
        .ok()
        .and_then(|len| last_off.checked_add(len))?;
    (*last_buf == gpu_buffer && last_end == offset).then_some(last_bytes)
}

fn append_flush_span(
    flushes: &mut Vec<PersistentFlushJob>,
    gpu_device: &Arc<dyn GraphicsDevice>,
    gpu_buffer: BufferHandle,
    offset: u64,
    data: &[u8],
) {
    if let Some(last_bytes) = adjacent_flush_bytes(flushes, gpu_buffer, offset) {
        last_bytes.extend_from_slice(data);
        return;
    }
    flushes.push((Arc::clone(gpu_device), gpu_buffer, offset, data.to_vec()));
}

fn merge_flush_job(flushes: &mut Vec<PersistentFlushJob>, job: PersistentFlushJob) {
    let (gpu_device, gpu_buffer, offset, mut data) = job;
    if let Some(last_bytes) = adjacent_flush_bytes(flushes, gpu_buffer, offset) {
        last_bytes.append(&mut data);
        return;
    }
    flushes.push((gpu_device, gpu_buffer, offset, data));
}

fn process_page_bytes(
    cand: &BufferFlushCandidate,
    upload: bool,
    page_idx: u64,
    page_start: u64,
    page_slice: &[u8],
    flushes: &mut Vec<PersistentFlushJob>,
    commits: &mut Vec<BufferPageDigestCommit>,
) {
    let digest = *blake3::hash(page_slice).as_bytes();
    if cand
        .prev_digests
        .as_ref()
        .and_then(|map| map.get(&page_idx))
        == Some(&digest)
    {
        return;
    }
    commits.push(BufferPageDigestCommit {
        buffer: cand.gpu_buffer,
        dirty_generation: cand.dirty_generation,
        page_idx,
        digest,
    });
    if upload {
        append_flush_span(
            flushes,
            &cand.gpu_device,
            cand.gpu_buffer,
            page_start,
            page_slice,
        );
    }
}

fn resolve_pre_read_chunk(
    chunk: &BufferSyncChunk<'_>,
    run_start_page: u64,
    bytes: &[u8],
    flushes: &mut Vec<PersistentFlushJob>,
    commits: &mut Vec<BufferPageDigestCommit>,
) -> Result<(), D3D12XError> {
    let run_start_byte = run_start_page
        .checked_mul(BUFFER_SYNC_PAGE_SIZE)
        .ok_or(D3D12XError::InvalidArgument)?;
    for page_idx in chunk.start_page..chunk.end_page {
        let page_start = page_idx
            .checked_mul(BUFFER_SYNC_PAGE_SIZE)
            .ok_or(D3D12XError::InvalidArgument)?;
        let page_end = page_start
            .saturating_add(BUFFER_SYNC_PAGE_SIZE)
            .min(chunk.cand.byte_size);
        if page_end <= page_start {
            break;
        }
        let rel_start =
            usize::try_from(page_start - run_start_byte).map_err(|_| D3D12XError::OutOfMemory)?;
        let rel_end = usize::try_from(page_end - run_start_byte)
            .map_err(|_| D3D12XError::OutOfMemory)?
            .min(bytes.len());
        let Some(page_slice) = bytes.get(rel_start..rel_end) else {
            break;
        };
        if page_slice.is_empty() {
            break;
        }
        process_page_bytes(
            chunk.cand,
            chunk.upload,
            page_idx,
            page_start,
            page_slice,
            flushes,
            commits,
        );
    }
    Ok(())
}

fn resolve_live_uma_chunk(
    chunk: &BufferSyncChunk<'_>,
    base_addr: u64,
    source: LiveUmaSource,
    page_store: Option<&dyn PhysicalPageStore>,
    flushes: &mut Vec<PersistentFlushJob>,
    commits: &mut Vec<BufferPageDigestCommit>,
) -> Result<(), D3D12XError> {
    let mut page_buf = [0u8; BUFFER_SYNC_PAGE_LEN];
    for page_idx in chunk.start_page..chunk.end_page {
        let page_start = page_idx
            .checked_mul(BUFFER_SYNC_PAGE_SIZE)
            .ok_or(D3D12XError::InvalidArgument)?;
        let page_end = page_start
            .saturating_add(BUFFER_SYNC_PAGE_SIZE)
            .min(chunk.cand.byte_size);
        let Some(page_len_u64) = page_end.checked_sub(page_start) else {
            break;
        };
        if page_len_u64 == 0 {
            break;
        }
        let page_len = usize::try_from(page_len_u64).map_err(|_| D3D12XError::OutOfMemory)?;
        let Some(page_slice) = page_buf.get_mut(..page_len) else {
            break;
        };
        let src_addr = base_addr
            .checked_add(page_start)
            .ok_or(D3D12XError::InvalidArgument)?;
        if read_live_uma_page(source, src_addr, page_slice, page_store)? {
            process_page_bytes(
                chunk.cand,
                chunk.upload,
                page_idx,
                page_start,
                page_slice,
                flushes,
                commits,
            );
        }
    }
    Ok(())
}

fn resolve_chunk(
    chunk: &BufferSyncChunk<'_>,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<(Vec<PersistentFlushJob>, Vec<BufferPageDigestCommit>), D3D12XError> {
    let mut flushes = Vec::new();
    let mut commits = Vec::new();
    match chunk.source {
        ChunkSource::PreRead {
            run_start_page,
            bytes,
        } => {
            resolve_pre_read_chunk(chunk, run_start_page, bytes, &mut flushes, &mut commits)?;
        }
        ChunkSource::LiveUma { base_addr, source } => {
            resolve_live_uma_chunk(
                chunk,
                base_addr,
                source,
                page_store,
                &mut flushes,
                &mut commits,
            )?;
        }
    }
    Ok((flushes, commits))
}

fn collect_sync_chunks<'a>(
    candidates: &'a [BufferFlushCandidate],
    page_store: Option<&dyn PhysicalPageStore>,
    workers: NonZeroUsize,
) -> Result<Vec<BufferSyncChunk<'a>>, D3D12XError> {
    let mut active_runs = Vec::new();
    let mut total_pages = 0u64;
    for cand in candidates {
        for run in &cand.runs {
            let run_pages = run.end_page.saturating_sub(run.start_page);
            if run_pages == 0 {
                continue;
            }
            let source = match &run.data {
                BufferRunData::PreRead(pre) => ChunkSource::PreRead {
                    run_start_page: run.start_page,
                    bytes: pre.as_slice(),
                },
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
                    let src_addr = base_addr
                        .checked_add(aligned_start)
                        .ok_or(D3D12XError::InvalidArgument)?;
                    let Some(live_source) = probe_live_uma_region(src_addr, len, page_store)?
                    else {
                        continue;
                    };
                    ChunkSource::LiveUma {
                        base_addr: *base_addr,
                        source: live_source,
                    }
                }
            };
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
    let resolved = run_indexed_parallel(&chunks, |chunk| resolve_chunk(chunk, page_store))?;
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
