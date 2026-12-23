// SPDX-License-Identifier: MIT

use uvr_guest_mem::{GuestMemError, ReadableVmaMap, validate_range};
use uvr_runtime_core::PhysicalPageStore;

use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::error::D3D12XError;
use crate::uma_read::{LiveUmaSource, map_page_store_read_err, probe_live_uma_region};

const PAGE_STORE_SNAPSHOT_MIN_PAGES: u64 = 64;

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

fn probe_runs_with_ps_map(
    addr: u64,
    len_u64: u64,
    end: u64,
    page_count: u64,
    ps_map: &ReadableVmaMap,
    host_map: Option<&ReadableVmaMap>,
) -> Result<Vec<ReadableRun>, D3D12XError> {
    if ps_map.contains_range(addr, len_u64) {
        return Ok(vec![ReadableRun {
            source: LiveUmaSource::PageStore,
            skipped_pages: 0,
            pages: page_count,
        }]);
    }
    let bounds = RunBounds {
        base_addr: addr,
        total_end: end,
        page_count,
    };
    let mut ps_runs = Vec::new();
    append_vma_runs(
        ps_map,
        bounds,
        (addr, end),
        LiveUmaSource::PageStore,
        &mut ps_runs,
    );
    let mut combined = Vec::with_capacity(ps_runs.len());
    let mut cursor_page = 0u64;
    for run in ps_runs {
        if run.skipped_pages > cursor_page {
            let gap_start = addr.saturating_add(cursor_page.saturating_mul(BUFFER_SYNC_PAGE_SIZE));
            let gap_end = addr
                .saturating_add(run.skipped_pages.saturating_mul(BUFFER_SYNC_PAGE_SIZE))
                .min(end);
            if let Some(hmap) = host_map {
                append_vma_runs(
                    hmap,
                    bounds,
                    (gap_start, gap_end),
                    LiveUmaSource::HostProcess,
                    &mut combined,
                );
            } else {
                scan_host_gap_pages(addr, end, cursor_page, run.skipped_pages, &mut combined)?;
            }
        }
        push_run(&mut combined, run.source, run.skipped_pages, run.pages);
        cursor_page = run.skipped_pages.saturating_add(run.pages);
    }
    if cursor_page < page_count {
        let gap_start = addr.saturating_add(cursor_page.saturating_mul(BUFFER_SYNC_PAGE_SIZE));
        if let Some(hmap) = host_map {
            append_vma_runs(
                hmap,
                bounds,
                (gap_start, end),
                LiveUmaSource::HostProcess,
                &mut combined,
            );
        } else {
            scan_host_gap_pages(addr, end, cursor_page, page_count, &mut combined)?;
        }
    }
    Ok(combined)
}

fn scan_pages_individually(
    addr: u64,
    end: u64,
    page_count: u64,
    page_store: Option<&dyn PhysicalPageStore>,
    host_map: Option<&ReadableVmaMap>,
) -> Result<Vec<ReadableRun>, D3D12XError> {
    let mut runs = Vec::new();
    for page in 0..page_count {
        let p_start = addr
            .checked_add(
                page.checked_mul(BUFFER_SYNC_PAGE_SIZE)
                    .ok_or(D3D12XError::InvalidArgument)?,
            )
            .ok_or(D3D12XError::InvalidArgument)?;
        let p_end = p_start.saturating_add(BUFFER_SYNC_PAGE_SIZE).min(end);
        let p_len_u64 = p_end.saturating_sub(p_start);
        if p_len_u64 == 0 {
            continue;
        }
        let p_len = usize::try_from(p_len_u64).map_err(|_| D3D12XError::OutOfMemory)?;
        let ps_hit = if let Some(store) = page_store {
            probe_page_store_range(store, p_start, p_len)?
        } else {
            None
        };
        let source = match ps_hit {
            Some(true) => Some(LiveUmaSource::PageStore),
            Some(false) => None,
            None => match host_map {
                Some(hmap) => hmap
                    .contains_range(p_start, p_len_u64)
                    .then_some(LiveUmaSource::HostProcess),
                None => probe_live_uma_region(p_start, p_len, None)?,
            },
        };
        if let Some(src) = source {
            push_run(&mut runs, src, page, 1);
        }
    }
    Ok(runs)
}

pub(crate) fn probe_whole_run(
    addr: u64,
    len: usize,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Option<ReadableRun>, D3D12XError> {
    let pages = page_count_of(len)?;
    Ok(
        probe_live_uma_region(addr, len, page_store)?.map(|source| ReadableRun {
            source,
            skipped_pages: 0,
            pages,
        }),
    )
}

pub(crate) fn probe_readable_runs(
    addr: u64,
    len: usize,
    page_store: Option<&dyn PhysicalPageStore>,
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
    if page_count == 1 {
        return Ok(probe_live_uma_region(addr, len, page_store)?
            .map(|source| ReadableRun {
                source,
                skipped_pages: 0,
                pages: 1,
            })
            .into_iter()
            .collect());
    }
    let len_u64 = u64::try_from(len).map_err(|_| D3D12XError::OutOfMemory)?;
    let Some(end) = addr.checked_add(len_u64) else {
        return Ok(Vec::new());
    };
    let host_map = ReadableVmaMap::snapshot_current_process();
    if page_store.is_none() {
        if let Some(hmap) = host_map.as_ref() {
            let bounds = RunBounds {
                base_addr: addr,
                total_end: end,
                page_count,
            };
            let mut runs = Vec::new();
            append_vma_runs(
                hmap,
                bounds,
                (addr, end),
                LiveUmaSource::HostProcess,
                &mut runs,
            );
            return Ok(runs);
        }
        return scan_pages_individually(addr, end, page_count, None, None);
    }
    if page_count > PAGE_STORE_SNAPSHOT_MIN_PAGES
        && let Some(store) = page_store
        && let Some(intervals) = store
            .snapshot_mapped_virtual_ranges()
            .map_err(|_| D3D12XError::RuntimeFault)?
    {
        let ps_map = ReadableVmaMap::from_intervals(intervals);
        return probe_runs_with_ps_map(addr, len_u64, end, page_count, &ps_map, host_map.as_ref());
    }
    scan_pages_individually(addr, end, page_count, page_store, host_map.as_ref())
}

#[cfg(test)]
#[path = "tests_uma_readable_run.rs"]
mod tests;
