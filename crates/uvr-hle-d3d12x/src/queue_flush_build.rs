// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, GraphicsDevice};

use crate::buffer_dirty_track::overlaps_sorted;
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun, BufferRunData, FlushSourceKind,
    coalesce_page_ranges, subtract_page_ranges,
};
use crate::buffer_sync_state::{BufferSyncState, intersect_diverged_with_ranges};
use crate::error::D3D12XError;
use crate::state::ObjectTables;

pub(super) enum PendingSyncSource {
    Resource(u64),
    RawUmaSpan(u64),
}

pub(super) struct SyncTarget {
    pub(super) source: PendingSyncSource,
    pub(super) gpu_device: Arc<dyn GraphicsDevice>,
    pub(super) gpu_buffer: BufferHandle,
    pub(super) byte_size: u64,
}

pub(super) struct PendingBufferSync {
    pub(super) target: SyncTarget,
    pub(super) upload_pages: Vec<(u64, u64)>,
    pub(super) baseline_pages: Vec<(u64, u64)>,
}

fn resolve_run_data(
    tables: &ObjectTables,
    source: &PendingSyncSource,
    aligned_start: u64,
    aligned_end: u64,
) -> Result<Option<BufferRunData>, D3D12XError> {
    match *source {
        PendingSyncSource::RawUmaSpan(base_addr) => Ok(Some(BufferRunData::LiveUma { base_addr })),
        PendingSyncSource::Resource(res_handle) => {
            let Some(res) = tables.resources.get(&res_handle) else {
                return Ok(None);
            };
            if res.map_count > 0
                && let Some(backing) = res.cpu_backing.as_ref()
            {
                let start =
                    usize::try_from(aligned_start).map_err(|_| D3D12XError::InvalidArgument)?;
                let len = usize::try_from(aligned_end - aligned_start)
                    .map_err(|_| D3D12XError::OutOfMemory)?;
                return Ok(backing.read_at(start, len).map(BufferRunData::PreRead));
            }
            if res.is_uma_backed && res.cpu_backing.is_none() && res.gpu_va != 0 {
                return Ok(Some(BufferRunData::LiveUma {
                    base_addr: res.gpu_va,
                }));
            }
            Ok(None)
        }
    }
}

fn unbaselined_diverged_pages(
    upload_pages: &[(u64, u64)],
    sync: &BufferSyncState,
) -> Vec<(u64, u64)> {
    if upload_pages.is_empty() || sync.gpu_diverged_pages.is_empty() {
        return Vec::new();
    }
    let diverged = intersect_diverged_with_ranges(upload_pages, &sync.gpu_diverged_pages);
    if diverged.is_empty() || sync.page_digests.is_empty() {
        return diverged;
    }
    let total_pages: u64 = diverged.iter().fold(0u64, |acc, &(start, end)| {
        acc.saturating_add(end.saturating_sub(start))
    });
    let digest_count = u64::try_from(sync.page_digests.len()).unwrap_or(u64::MAX);
    if total_pages <= digest_count {
        let mut out = Vec::new();
        for &(start, end) in &diverged {
            for page in start..end {
                if !sync.page_digests.contains_key(&page) {
                    match out.last_mut() {
                        Some((_, last_end)) if *last_end == page => *last_end += 1,
                        _ => out.push((page, page + 1)),
                    }
                }
            }
        }
        out
    } else {
        let mut baselined: Vec<(u64, u64)> = sync
            .page_digests
            .keys()
            .copied()
            .filter(|&page| overlaps_sorted(&diverged, page, page.saturating_add(1)))
            .map(|page| (page, page + 1))
            .collect();
        coalesce_page_ranges(&mut baselined);
        subtract_page_ranges(&diverged, &baselined)
    }
}

pub(super) fn build_flush_candidates(
    tables: &ObjectTables,
    dev_handle: u64,
    pending: Vec<PendingBufferSync>,
    map_version: Option<u64>,
) -> Result<Vec<BufferFlushCandidate>, D3D12XError> {
    let mut candidates = Vec::with_capacity(pending.len());
    let dev = tables.devices.get(&dev_handle);
    let dev_sync = dev.map(|d| &d.buffer_sync);
    let global_va_write_epoch = dev.map_or(0, |d| d.global_va_write_epoch);
    for mut item in pending {
        coalesce_page_ranges(&mut item.upload_pages);
        coalesce_page_ranges(&mut item.baseline_pages);
        let sync = dev_sync.and_then(|map| map.get(&item.target.gpu_buffer));
        if let (PendingSyncSource::RawUmaSpan(_), Some(sync)) = (&item.target.source, sync) {
            let holes = sync.unreadable.confirmed_at(map_version);
            if !holes.is_empty() {
                item.upload_pages = subtract_page_ranges(&item.upload_pages, holes);
                item.baseline_pages = subtract_page_ranges(&item.baseline_pages, holes);
            }
            let baseline_diverged = unbaselined_diverged_pages(&item.upload_pages, sync);
            if !baseline_diverged.is_empty() {
                item.upload_pages = subtract_page_ranges(&item.upload_pages, &baseline_diverged);
                item.baseline_pages.extend(baseline_diverged);
                coalesce_page_ranges(&mut item.baseline_pages);
            }
        }
        let baseline_only = subtract_page_ranges(&item.baseline_pages, &item.upload_pages);
        let mut runs = Vec::with_capacity(item.upload_pages.len() + baseline_only.len());
        for ((start_page, end_page), upload) in item
            .upload_pages
            .into_iter()
            .map(|r| (r, true))
            .chain(baseline_only.into_iter().map(|r| (r, false)))
        {
            let aligned_start = start_page
                .checked_mul(BUFFER_SYNC_PAGE_SIZE)
                .ok_or(D3D12XError::InvalidArgument)?;
            let aligned_end = end_page
                .saturating_mul(BUFFER_SYNC_PAGE_SIZE)
                .min(item.target.byte_size);
            if aligned_end <= aligned_start {
                continue;
            }
            let Some(data) =
                resolve_run_data(tables, &item.target.source, aligned_start, aligned_end)?
            else {
                continue;
            };
            runs.push(BufferPageRun {
                start_page,
                end_page,
                upload,
                data,
            });
        }
        if !runs.is_empty() {
            let mut diverged_pages: Vec<(u64, u64)> = sync.map_or_else(Vec::new, |s| {
                s.gpu_diverged_pages
                    .iter()
                    .filter(|r| r.definite)
                    .map(|r| (r.start_page, r.end_page))
                    .collect()
            });
            coalesce_page_ranges(&mut diverged_pages);
            candidates.push(BufferFlushCandidate {
                gpu_device: item.target.gpu_device,
                gpu_buffer: item.target.gpu_buffer,
                byte_size: item.target.byte_size,
                source_kind: match item.target.source {
                    PendingSyncSource::Resource(_) => FlushSourceKind::Resource,
                    PendingSyncSource::RawUmaSpan(_) => FlushSourceKind::ProbedRawSpan,
                },
                dirty_generation: sync.map_or(0, |s| s.dirty_generation),
                remap_seq: sync.map_or(0, |s| s.remap_seq),
                global_va_write_epoch,
                prev_digests: sync.map(|s| Arc::clone(&s.page_digests)),
                armed_runs: sync.map(|s| Arc::clone(&s.armed_runs)),
                diverged_pages,
                runs,
            });
        }
    }
    Ok(candidates)
}
