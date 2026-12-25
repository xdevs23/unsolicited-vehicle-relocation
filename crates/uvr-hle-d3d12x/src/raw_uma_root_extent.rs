// SPDX-License-Identifier: MIT

use uvr_guest_mem::ReadableVmaMap;

use super::{ROOT_VIEW_WINDOW_BYTES, TILE_BYTES};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::va_map::GpuVaMap;

pub(crate) const MAX_ROOT_VIEW_EXTENT_BYTES: u64 = 16 * TILE_BYTES;
pub(crate) const ROOT_VIEW_MIN_HEADROOM_BYTES: u64 = 4 * TILE_BYTES;

#[must_use]
pub(crate) fn desired_root_view_bytes(
    gpu_va: u64,
    mapped: Option<&ReadableVmaMap>,
    va_map: Option<&GpuVaMap>,
) -> u64 {
    let Some(mapped) = mapped else {
        return ROOT_VIEW_WINDOW_BYTES;
    };
    let mut mapped_len = mapped
        .readable_subranges(gpu_va, MAX_ROOT_VIEW_EXTENT_BYTES)
        .first()
        .filter(|&&(run_start, _)| run_start == gpu_va)
        .map_or(0, |&(_, run_end)| run_end - gpu_va);
    if mapped_len > ROOT_VIEW_WINDOW_BYTES
        && let Some(next_base) =
            va_map.and_then(|map| map.next_base_after(gpu_va, gpu_va.saturating_add(mapped_len)))
    {
        mapped_len = mapped_len.min(next_base - gpu_va);
    }
    mapped_len.clamp(ROOT_VIEW_WINDOW_BYTES, MAX_ROOT_VIEW_EXTENT_BYTES)
}

#[must_use]
pub(crate) fn root_view_min_headroom_bytes(
    gpu_va: u64,
    mapped: Option<&ReadableVmaMap>,
    va_map: Option<&GpuVaMap>,
) -> u64 {
    desired_root_view_bytes(gpu_va, mapped, va_map).min(ROOT_VIEW_MIN_HEADROOM_BYTES)
}

#[must_use]
pub(crate) fn root_view_alloc_range(
    gpu_va: u64,
    mapped: Option<&ReadableVmaMap>,
    va_map: Option<&GpuVaMap>,
) -> (u64, u64) {
    let desired_after = desired_root_view_bytes(gpu_va, mapped, va_map);
    let page_start = (gpu_va & !(BUFFER_SYNC_PAGE_SIZE - 1)).max(BUFFER_SYNC_PAGE_SIZE);
    let tile_start = gpu_va - gpu_va % TILE_BYTES;
    let can_anchor_tile = tile_start > 0
        && tile_start < gpu_va
        && mapped.is_some_and(|map| {
            map.readable_subranges(tile_start, gpu_va - tile_start)
                .first()
                .is_some_and(|&(s, e)| s == tile_start && e >= gpu_va)
        })
        && va_map.is_none_or(|map| !map.has_overlap(tile_start, gpu_va));
    let span_start = if can_anchor_tile {
        tile_start
    } else {
        page_start
    };
    let raw_end = gpu_va.saturating_add(desired_after);
    let max_end = span_start.saturating_add(MAX_ROOT_VIEW_EXTENT_BYTES);
    let span_end = raw_end
        .min(max_end)
        .max(gpu_va.saturating_add(ROOT_VIEW_WINDOW_BYTES));
    (span_start, span_end - span_start)
}
