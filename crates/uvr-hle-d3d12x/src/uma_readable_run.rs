// SPDX-License-Identifier: MIT

use uvr_guest_mem::{GuestMemError, ReadableVmaMap, validate_range};
use uvr_runtime_core::PhysicalPageStore;

use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::error::D3D12XError;
use crate::uma_read::{LiveUmaSource, map_page_store_read_err, probe_live_uma_region};
use crate::uma_readability::LiveUmaReadabilityMap;

pub(crate) fn probe_page_store_range(
    store: &dyn PhysicalPageStore,
    addr: u64,
    len: usize,
) -> Result<Option<bool>, D3D12XError> {
    let Some(last_addr) = u64::try_from(len - 1)
        .ok()
        .and_then(|off| addr.checked_add(off))
    else {
        return Ok(Some(false));
    };
    let mut probe = [0u8; 1];
    if !store
        .read_virtual_range(addr, &mut probe)
        .map_err(|err| map_page_store_read_err(addr, &err))?
    {
        return Ok(None);
    }
    let mut cursor = addr.saturating_add(BUFFER_SYNC_PAGE_SIZE);
    while cursor < last_addr {
        if !store
            .read_virtual_range(cursor, &mut probe)
            .map_err(|err| map_page_store_read_err(cursor, &err))?
        {
            return Ok(Some(false));
        }
        let Some(next) = cursor.checked_add(BUFFER_SYNC_PAGE_SIZE) else {
            break;
        };
        cursor = next;
    }
    if last_addr != addr
        && !store
            .read_virtual_range(last_addr, &mut probe)
            .map_err(|err| map_page_store_read_err(last_addr, &err))?
    {
        return Ok(Some(false));
    }
    Ok(Some(true))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReadableRun {
    pub(crate) source: LiveUmaSource,
    pub(crate) skipped_pages: u64,
    pub(crate) pages: u64,
}

fn page_count_of(len: usize) -> Result<u64, D3D12XError> {
    u64::try_from(len)
        .map(|len| len.div_ceil(BUFFER_SYNC_PAGE_SIZE))
        .map_err(|_| D3D12XError::OutOfMemory)
}

fn push_run(out: &mut Vec<ReadableRun>, source: LiveUmaSource, skipped_pages: u64, pages: u64) {
    if pages == 0 {
        return;
    }
    if let Some(last) = out.last_mut()
        && last.source == source
        && last.skipped_pages.saturating_add(last.pages) == skipped_pages
    {
        last.pages = last.pages.saturating_add(pages);
        return;
    }
    out.push(ReadableRun {
        source,
        skipped_pages,
        pages,
    });
}

#[derive(Clone, Copy)]
struct RunBounds {
    base_addr: u64,
    total_end: u64,
    page_count: u64,
}

fn append_vma_runs(
    map: &ReadableVmaMap,
    bounds: RunBounds,
    sub_range: (u64, u64),
    source: LiveUmaSource,
    out: &mut Vec<ReadableRun>,
) {
    let (sub_start, sub_end) = sub_range;
    if sub_end <= sub_start {
        return;
    }
    for (s, e) in map.readable_subranges(sub_start, sub_end - sub_start) {
        let first_page = (s - bounds.base_addr).div_ceil(BUFFER_SYNC_PAGE_SIZE);
        let last_page_excl = if e == bounds.total_end {
            bounds.page_count
        } else {
            (e - bounds.base_addr) / BUFFER_SYNC_PAGE_SIZE
        };
        if last_page_excl > first_page {
            push_run(out, source, first_page, last_page_excl - first_page);
        }
    }
}

fn scan_host_gap_pages(
    base_addr: u64,
    total_end: u64,
    first_page: u64,
    end_page: u64,
    out: &mut Vec<ReadableRun>,
) -> Result<(), D3D12XError> {
    for page in first_page..end_page {
        let p_start = base_addr
            .checked_add(
                page.checked_mul(BUFFER_SYNC_PAGE_SIZE)
                    .ok_or(D3D12XError::InvalidArgument)?,
            )
            .ok_or(D3D12XError::InvalidArgument)?;
        let p_end = p_start.saturating_add(BUFFER_SYNC_PAGE_SIZE).min(total_end);
        let p_len =
            usize::try_from(p_end.saturating_sub(p_start)).map_err(|_| D3D12XError::OutOfMemory)?;
        if let Some(source) = probe_live_uma_region(p_start, p_len, None)? {
            push_run(out, source, page, 1);
        }
    }
    Ok(())
}

fn append_host_runs(
    readability: &LiveUmaReadabilityMap<'_>,
    bounds: RunBounds,
    first_page: u64,
    end_page: u64,
    out: &mut Vec<ReadableRun>,
) -> Result<(), D3D12XError> {
    let page_addr = |page: u64| {
        bounds
            .base_addr
            .saturating_add(page.saturating_mul(BUFFER_SYNC_PAGE_SIZE))
            .min(bounds.total_end)
    };
    let candidates = if end_page > first_page {
        readability.host_candidate_subranges(page_addr(first_page), page_addr(end_page))?
    } else {
        Vec::new()
    };
    if candidates.is_empty() {
        return Ok(());
    }
    let Some(host_map) = readability.host_vma_map() else {
        return scan_host_gap_pages(
            bounds.base_addr,
            bounds.total_end,
            first_page,
            end_page,
            out,
        );
    };
    for candidate in candidates {
        append_vma_runs(host_map, bounds, candidate, LiveUmaSource::HostProcess, out);
    }
    Ok(())
}

fn probe_runs_with_page_store_map(
    page_store_map: &ReadableVmaMap,
    readability: &LiveUmaReadabilityMap<'_>,
    bounds: RunBounds,
) -> Result<Vec<ReadableRun>, D3D12XError> {
    let mut page_store_runs = Vec::new();
    append_vma_runs(
        page_store_map,
        bounds,
        (bounds.base_addr, bounds.total_end),
        LiveUmaSource::PageStore,
        &mut page_store_runs,
    );
    let mut combined = Vec::with_capacity(page_store_runs.len());
    let mut cursor_page = 0u64;
    for run in page_store_runs {
        append_host_runs(
            readability,
            bounds,
            cursor_page,
            run.skipped_pages,
            &mut combined,
        )?;
        push_run(&mut combined, run.source, run.skipped_pages, run.pages);
        cursor_page = run.skipped_pages.saturating_add(run.pages);
    }
    append_host_runs(
        readability,
        bounds,
        cursor_page,
        bounds.page_count,
        &mut combined,
    )?;
    Ok(combined)
}

fn probe_runs_with_page_store_reads(
    store: &dyn PhysicalPageStore,
    readability: &LiveUmaReadabilityMap<'_>,
    bounds: RunBounds,
) -> Result<Vec<ReadableRun>, D3D12XError> {
    let mut runs = Vec::new();
    for page in 0..bounds.page_count {
        let start = page
            .checked_mul(BUFFER_SYNC_PAGE_SIZE)
            .and_then(|offset| bounds.base_addr.checked_add(offset))
            .ok_or(D3D12XError::InvalidArgument)?;
        let end = start
            .saturating_add(BUFFER_SYNC_PAGE_SIZE)
            .min(bounds.total_end);
        let len = usize::try_from(end - start).map_err(|_| D3D12XError::OutOfMemory)?;
        match probe_page_store_range(store, start, len)? {
            Some(true) => push_run(&mut runs, LiveUmaSource::PageStore, page, 1),
            Some(false) => {}
            None => append_host_runs(readability, bounds, page, page + 1, &mut runs)?,
        }
    }
    Ok(runs)
}

pub(crate) fn probe_whole_run(
    addr: u64,
    len: usize,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<Option<ReadableRun>, D3D12XError> {
    let pages = page_count_of(len)?;
    let last_addr = u64::try_from(len)
        .ok()
        .and_then(|len| addr.checked_add(len.checked_sub(1)?));
    let source = match (readability.page_store_map(), last_addr) {
        (Some(mapped), Some(last_addr)) if mapped.contains_range(addr, 1) => mapped
            .contains_range(last_addr, 1)
            .then_some(LiveUmaSource::PageStore),
        (Some(_), _) => probe_live_uma_region(addr, len, None)?,
        (None, _) => probe_live_uma_region(addr, len, readability.page_store())?,
    };
    Ok(source.map(|source| ReadableRun {
        source,
        skipped_pages: 0,
        pages,
    }))
}

pub(crate) fn probe_readable_runs(
    addr: u64,
    len: usize,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<Vec<ReadableRun>, D3D12XError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if let Err(err) = validate_range(addr, len) {
        return match err {
            GuestMemError::UnreadableMemory => Ok(Vec::new()),
            other => Err(D3D12XError::from(other)),
        };
    }
    let page_count = page_count_of(len)?;
    let len_u64 = u64::try_from(len).map_err(|_| D3D12XError::OutOfMemory)?;
    let Some(total_end) = addr.checked_add(len_u64) else {
        return Ok(Vec::new());
    };
    let bounds = RunBounds {
        base_addr: addr,
        total_end,
        page_count,
    };
    if let Some(page_store_map) = readability.page_store_map() {
        return probe_runs_with_page_store_map(page_store_map, readability, bounds);
    }
    if let Some(store) = readability.page_store() {
        return probe_runs_with_page_store_reads(store, readability, bounds);
    }
    let mut runs = Vec::new();
    append_host_runs(readability, bounds, 0, page_count, &mut runs)?;
    Ok(runs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReadableByteRun {
    pub(crate) source: LiveUmaSource,
    pub(crate) start_offset: usize,
    pub(crate) len: usize,
}

pub(crate) fn probe_readable_byte_runs(
    addr: u64,
    len: usize,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<Vec<ReadableByteRun>, D3D12XError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if let Err(err) = validate_range(addr, len) {
        return match err {
            GuestMemError::UnreadableMemory => Ok(Vec::new()),
            other => Err(D3D12XError::from(other)),
        };
    }
    let page_mask = BUFFER_SYNC_PAGE_SIZE - 1;
    let aligned_start = addr & !page_mask;
    let lead = usize::try_from(addr - aligned_start).map_err(|_| D3D12XError::InvalidArgument)?;
    let aligned_len = lead.checked_add(len).ok_or(D3D12XError::OutOfMemory)?;
    let page_runs = probe_readable_runs(aligned_start, aligned_len, readability)?;
    let mut byte_runs = Vec::with_capacity(page_runs.len());
    for run in page_runs {
        let run_start = run
            .skipped_pages
            .checked_mul(BUFFER_SYNC_PAGE_SIZE)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or(D3D12XError::OutOfMemory)?;
        let run_bytes = run
            .pages
            .checked_mul(BUFFER_SYNC_PAGE_SIZE)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or(D3D12XError::OutOfMemory)?;
        let run_end = run_start.saturating_add(run_bytes).min(aligned_len);
        let clamped_start = run_start.max(lead);
        let clamped_end = run_end.min(aligned_len);
        if clamped_end > clamped_start {
            byte_runs.push(ReadableByteRun {
                source: run.source,
                start_offset: clamped_start - lead,
                len: clamped_end - clamped_start,
            });
        }
    }
    Ok(byte_runs)
}

pub(crate) fn has_any_readable_uma_page(
    addr: u64,
    len: usize,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<bool, D3D12XError> {
    if len == 0 {
        return Ok(false);
    }
    if let Err(err) = validate_range(addr, len) {
        return match err {
            GuestMemError::UnreadableMemory => Ok(false),
            other => Err(D3D12XError::from(other)),
        };
    }
    let len_u64 = u64::try_from(len).map_err(|_| D3D12XError::OutOfMemory)?;
    let Some(end) = addr.checked_add(len_u64) else {
        return Ok(false);
    };
    if let Some(page_store_map) = readability.page_store_map() {
        if !page_store_map.readable_subranges(addr, len_u64).is_empty() {
            return Ok(true);
        }
        let host_candidates = readability.host_candidate_subranges(addr, end)?;
        if host_candidates.is_empty() {
            return Ok(false);
        }
        if let Some(host_map) = readability.host_vma_map() {
            return Ok(host_candidates
                .iter()
                .any(|&(s, e)| !host_map.readable_subranges(s, e - s).is_empty()));
        }
    } else if readability.page_store().is_none()
        && let Some(host_map) = readability.host_vma_map()
    {
        return Ok(!host_map.readable_subranges(addr, len_u64).is_empty());
    }
    Ok(!probe_readable_byte_runs(addr, len, readability)?.is_empty())
}

#[cfg(test)]
#[path = "tests_uma_readable_run.rs"]
mod tests;
