// SPDX-License-Identifier: MIT

use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE};
use crate::error::D3D12XError;
use crate::uma_read::{
    LiveUmaBatchRead, LiveUmaSource, read_live_uma_batch, read_live_uma_bytes, read_live_uma_page,
};
use crate::uma_readability::LiveUmaReadabilityMap;
use crate::uma_readable_run::probe_readable_byte_runs;

fn offset_va(addr: u64, offset: usize) -> Result<u64, D3D12XError> {
    u64::try_from(offset)
        .ok()
        .and_then(|offset| addr.checked_add(offset))
        .ok_or(D3D12XError::InvalidArgument)
}

fn read_run_by_page(
    source: LiveUmaSource,
    addr: u64,
    dst: &mut [u8],
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<bool, D3D12XError> {
    let mut has_resident = false;
    let mut cursor_va = addr;
    let mut remaining = dst;
    while !remaining.is_empty() {
        let page_offset = usize::try_from(cursor_va & (BUFFER_SYNC_PAGE_SIZE - 1)).unwrap_or(0);
        let chunk_len = remaining.len().min(BUFFER_SYNC_PAGE_LEN - page_offset);
        let (chunk, tail) = remaining.split_at_mut(chunk_len);
        if read_live_uma_page(source, cursor_va, chunk, readability.page_store())? {
            has_resident = true;
        } else {
            chunk.fill(0);
        }
        cursor_va = offset_va(cursor_va, chunk_len)?;
        remaining = tail;
    }
    Ok(has_resident)
}

pub(crate) fn read_resident_uma_bytes(
    addr: u64,
    len: usize,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<Option<Vec<u8>>, D3D12XError> {
    if let Some(whole) = read_live_uma_bytes(addr, len, readability.page_store())? {
        return Ok(Some(whole));
    }
    let runs = probe_readable_byte_runs(addr, len, readability)?;
    if runs.is_empty() {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| D3D12XError::OutOfMemory)?;
    bytes.resize(len, 0);
    let mut has_resident = false;
    for run in runs {
        let start = run.start_offset;
        let end = start.saturating_add(run.len).min(len);
        if start >= end {
            continue;
        }
        let run_va = offset_va(addr, start)?;
        let dst = &mut bytes[start..end];
        has_resident |=
            match read_live_uma_batch(run.source, run_va, dst, readability.page_store())? {
                LiveUmaBatchRead::Complete => true,
                LiveUmaBatchRead::FallbackPerPage | LiveUmaBatchRead::Unreadable => {
                    read_run_by_page(run.source, run_va, dst, readability)?
                }
            };
    }
    Ok(has_resident.then_some(bytes))
}

#[cfg(test)]
#[path = "tests_uma_partial_read.rs"]
mod tests;
