// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::OnceInit;
use uvr_gfx_core::{BufferHandle, GraphicsDevice};
use uvr_runtime_core::PhysicalPageStore;

use super::{
    BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageDigestCommit, BufferSyncChunk,
    ChunkSource, PersistentFlushJob,
};
use crate::error::D3D12XError;
use crate::uma_read::{
    LiveUmaBatchRead, LiveUmaReadabilityMap, LiveUmaSource, read_live_uma_batch, read_live_uma_page,
};

static LIVE_UMA_BATCH_MAX_BYTES: OnceInit<u64> = OnceInit::new();

fn parse_sysfs_cache_bytes(text: &str) -> Option<u64> {
    let trimmed = text.trim();
    let (digits, mult) = if let Some(s) = trimmed.strip_suffix('K') {
        (s, 1024u64)
    } else if let Some(s) = trimmed.strip_suffix('M') {
        (s, 1024u64 * 1024)
    } else if let Some(s) = trimmed.strip_suffix('G') {
        (s, 1024u64 * 1024 * 1024)
    } else {
        (trimmed, 1u64)
    };
    digits.parse::<u64>().ok()?.checked_mul(mult)
}

pub(super) fn detect_live_uma_batch_max_bytes() -> u64 {
    *LIVE_UMA_BATCH_MAX_BYTES.get_or_init(|| {
        let raw = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index2/size")
            .ok()
            .and_then(|s| parse_sysfs_cache_bytes(&s))
            .unwrap_or(BUFFER_SYNC_PAGE_SIZE);
        let pages = (raw / BUFFER_SYNC_PAGE_SIZE).max(1);
        pages.saturating_mul(BUFFER_SYNC_PAGE_SIZE)
    })
}

pub(super) struct ResolvedChunk {
    pub flushes: Vec<PersistentFlushJob>,
    pub commits: Vec<BufferPageDigestCommit>,
    pub arm_slot: Option<usize>,
    pub read_pages: Vec<(u64, u64)>,
}

struct ChunkOutputBuf {
    flushes: Vec<PersistentFlushJob>,
    commits: Vec<BufferPageDigestCommit>,
    read_pages: Vec<(u64, u64)>,
}

impl ChunkOutputBuf {
    const fn new() -> Self {
        Self {
            flushes: Vec::new(),
            commits: Vec::new(),
            read_pages: Vec::new(),
        }
    }

    fn push_read_range(&mut self, start_page: u64, end_page: u64) {
        if end_page <= start_page {
            return;
        }
        if let Some((_, last_end)) = self.read_pages.last_mut()
            && start_page <= *last_end
        {
            *last_end = (*last_end).max(end_page);
            return;
        }
        self.read_pages.push((start_page, end_page));
    }
}

pub(super) fn adjacent_flush_bytes(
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

fn process_page_bytes(
    cand: &BufferFlushCandidate,
    upload: bool,
    page_idx: u64,
    page_start: u64,
    page_slice: &[u8],
    out: &mut ChunkOutputBuf,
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
    out.commits.push(BufferPageDigestCommit {
        buffer: cand.gpu_buffer,
        dirty_generation: cand.dirty_generation,
        page_idx,
        digest,
    });
    if upload {
        append_flush_span(
            &mut out.flushes,
            &cand.gpu_device,
            cand.gpu_buffer,
            page_start,
            page_slice,
        );
    }
}

fn process_buffered_pages(
    chunk: &BufferSyncChunk<'_>,
    page_range: (u64, u64),
    buf_start_byte: u64,
    bytes: &[u8],
    out: &mut ChunkOutputBuf,
) -> Result<(), D3D12XError> {
    let (start_page, end_page) = page_range;
    let mut last_read_end = start_page;
    for page_idx in start_page..end_page {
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
            usize::try_from(page_start - buf_start_byte).map_err(|_| D3D12XError::OutOfMemory)?;
        let rel_end = usize::try_from(page_end - buf_start_byte)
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
            out,
        );
        last_read_end = page_idx + 1;
    }
    out.push_read_range(start_page, last_read_end);
    Ok(())
}

#[derive(Clone, Copy)]
struct LiveUmaReaderCtx<'a> {
    source: LiveUmaSource,
    page_store: Option<&'a dyn PhysicalPageStore>,
    readability: Option<&'a LiveUmaReadabilityMap>,
}

fn page_readable_in_map(reader: LiveUmaReaderCtx<'_>, src_addr: u64, page_len_u64: u64) -> bool {
    let Some(readability) = reader.readability else {
        return true;
    };
    match reader.source {
        LiveUmaSource::HostProcess => readability
            .host_vma_map()
            .is_none_or(|map| map.contains_range(src_addr, page_len_u64)),
        LiveUmaSource::PageStore => readability
            .page_store_map()
            .is_none_or(|map| map.overlaps_range(src_addr, page_len_u64)),
    }
}

fn resolve_live_uma_pages_fallback(
    chunk: &BufferSyncChunk<'_>,
    base_addr: u64,
    reader: LiveUmaReaderCtx<'_>,
    page_range: (u64, u64),
    page_buf: &mut [u8],
    out: &mut ChunkOutputBuf,
) -> Result<(), D3D12XError> {
    let (start_page, end_page) = page_range;
    for page_idx in start_page..end_page {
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
        if !page_readable_in_map(reader, src_addr, page_len_u64) {
            continue;
        }
        if read_live_uma_page(reader.source, src_addr, page_slice, reader.page_store)? {
            process_page_bytes(
                chunk.cand,
                chunk.upload,
                page_idx,
                page_start,
                page_slice,
                out,
            );
            out.push_read_range(page_idx, page_idx + 1);
        }
    }
    Ok(())
}

fn resolve_live_uma_batch(
    chunk: &BufferSyncChunk<'_>,
    base_addr: u64,
    reader: LiveUmaReaderCtx<'_>,
    batch_pages: (u64, u64),
    batch_buf: &mut [u8],
    out: &mut ChunkOutputBuf,
) -> Result<bool, D3D12XError> {
    let (batch_start_page, batch_end_page) = batch_pages;
    let batch_start_byte = batch_start_page
        .checked_mul(BUFFER_SYNC_PAGE_SIZE)
        .ok_or(D3D12XError::InvalidArgument)?;
    let batch_end_byte = batch_end_page
        .saturating_mul(BUFFER_SYNC_PAGE_SIZE)
        .min(chunk.cand.byte_size);
    let Some(batch_len_u64) = batch_end_byte.checked_sub(batch_start_byte) else {
        return Ok(false);
    };
    if batch_len_u64 == 0 {
        return Ok(false);
    }
    let batch_len = usize::try_from(batch_len_u64).map_err(|_| D3D12XError::OutOfMemory)?;
    let Some(batch_slice) = batch_buf.get_mut(..batch_len) else {
        return Ok(false);
    };
    let batch_addr = base_addr
        .checked_add(batch_start_byte)
        .ok_or(D3D12XError::InvalidArgument)?;
    if reader.source == LiveUmaSource::HostProcess
        && let Some(vma_map) = reader
            .readability
            .and_then(LiveUmaReadabilityMap::host_vma_map)
        && !vma_map.contains_range(batch_addr, batch_len_u64)
    {
        if vma_map.overlaps_range(batch_addr, batch_len_u64)
            && batch_end_page - batch_start_page > 1
        {
            resolve_live_uma_pages_fallback(chunk, base_addr, reader, batch_pages, batch_buf, out)?;
        }
        return Ok(true);
    }
    if reader.source == LiveUmaSource::PageStore
        && reader
            .readability
            .and_then(LiveUmaReadabilityMap::page_store_map)
            .is_some_and(|ps_map| !ps_map.overlaps_range(batch_addr, batch_len_u64))
    {
        batch_slice.fill(0);
        process_buffered_pages(chunk, batch_pages, batch_start_byte, batch_slice, out)?;
        return Ok(true);
    }
    match read_live_uma_batch(reader.source, batch_addr, batch_slice, reader.page_store)? {
        LiveUmaBatchRead::Complete => {
            process_buffered_pages(chunk, batch_pages, batch_start_byte, batch_slice, out)?;
        }
        LiveUmaBatchRead::FallbackPerPage => {
            if batch_end_page - batch_start_page > 1 {
                resolve_live_uma_pages_fallback(
                    chunk,
                    base_addr,
                    reader,
                    batch_pages,
                    batch_buf,
                    out,
                )?;
            }
        }
        LiveUmaBatchRead::Unreadable => {}
    }
    Ok(true)
}

fn resolve_live_uma_chunk(
    chunk: &BufferSyncChunk<'_>,
    base_addr: u64,
    reader: LiveUmaReaderCtx<'_>,
    batch_max_bytes: u64,
    out: &mut ChunkOutputBuf,
) -> Result<(), D3D12XError> {
    let chunk_start_byte = chunk
        .start_page
        .checked_mul(BUFFER_SYNC_PAGE_SIZE)
        .ok_or(D3D12XError::InvalidArgument)?;
    let chunk_end_byte = chunk
        .end_page
        .saturating_mul(BUFFER_SYNC_PAGE_SIZE)
        .min(chunk.cand.byte_size);
    let Some(chunk_len_u64) = chunk_end_byte.checked_sub(chunk_start_byte) else {
        return Ok(());
    };
    if chunk_len_u64 == 0 {
        return Ok(());
    }
    let batch_max_pages = (batch_max_bytes / BUFFER_SYNC_PAGE_SIZE).max(1);
    let buf_cap = usize::try_from(chunk_len_u64.min(batch_max_bytes))
        .map_err(|_| D3D12XError::OutOfMemory)?;
    let mut batch_buf = Vec::new();
    batch_buf
        .try_reserve_exact(buf_cap)
        .map_err(|_| D3D12XError::OutOfMemory)?;
    batch_buf.resize(buf_cap, 0);

    let mut batch_start_page = chunk.start_page;
    while batch_start_page < chunk.end_page {
        let batch_end_page = batch_start_page
            .saturating_add(batch_max_pages)
            .min(chunk.end_page);
        if !resolve_live_uma_batch(
            chunk,
            base_addr,
            reader,
            (batch_start_page, batch_end_page),
            &mut batch_buf,
            out,
        )? {
            break;
        }
        batch_start_page = batch_end_page;
    }
    Ok(())
}

pub(super) fn resolve_chunk(
    chunk: &BufferSyncChunk<'_>,
    page_store: Option<&dyn PhysicalPageStore>,
    readability: Option<&LiveUmaReadabilityMap>,
    batch_max_bytes: u64,
) -> Result<ResolvedChunk, D3D12XError> {
    let mut out = ChunkOutputBuf::new();
    match chunk.source {
        ChunkSource::PreRead {
            run_start_page,
            bytes,
        } => {
            let run_start_byte = run_start_page
                .checked_mul(BUFFER_SYNC_PAGE_SIZE)
                .ok_or(D3D12XError::InvalidArgument)?;
            process_buffered_pages(
                chunk,
                (chunk.start_page, chunk.end_page),
                run_start_byte,
                bytes,
                &mut out,
            )?;
        }
        ChunkSource::LiveUma { base_addr, source } => {
            let reader = LiveUmaReaderCtx {
                source,
                page_store,
                readability,
            };
            resolve_live_uma_chunk(chunk, base_addr, reader, batch_max_bytes, &mut out)?;
        }
    }
    Ok(ResolvedChunk {
        flushes: out.flushes,
        commits: out.commits,
        arm_slot: chunk.arm_slot,
        read_pages: out.read_pages,
    })
}
