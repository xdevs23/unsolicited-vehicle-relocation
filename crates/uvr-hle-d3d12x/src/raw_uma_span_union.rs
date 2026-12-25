// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use super::pool::{RawUmaHeapBufferPool, align_slice_to_pages};
use crate::buffer_dirty_track::overlaps_sorted;
use crate::buffer_page_sync::coalesce_page_ranges;
use crate::error::D3D12XError;
use crate::raw_uma_bindings::ROOT_VIEW_WINDOW_BYTES;
use crate::uma_readability::{LiveUmaReadabilityMap, probe_live_uma_ranges};
use crate::va_map::GpuVaMap;

const BOUND_TILE_BYTES: u64 = ROOT_VIEW_WINDOW_BYTES * 16;

fn initial_search_range(
    gpu_va: u64,
    size: u64,
    allow_tile: bool,
    max_buffer_size: u64,
) -> Option<(u64, u64)> {
    if allow_tile
        && size > 0
        && size <= ROOT_VIEW_WINDOW_BYTES
        && BOUND_TILE_BYTES <= max_buffer_size
    {
        let tile_start = gpu_va - gpu_va % BOUND_TILE_BYTES;
        if let Some(tile_end) = tile_start.checked_add(BOUND_TILE_BYTES)
            && tile_start > 0
            && gpu_va.checked_add(size).is_some_and(|end| end <= tile_end)
        {
            return Some((tile_start, tile_end));
        }
    }
    align_slice_to_pages(gpu_va, size)
}

pub(super) struct OverlapContext {
    pub overlap_spans: Vec<(u64, u64)>,
    pub va_map_obstacles: Vec<(u64, u64)>,
}

pub(super) fn collect_overlap_context(
    pool: &RawUmaHeapBufferPool,
    va_map: &GpuVaMap,
    uncovered_slices: &BTreeSet<(u64, u64)>,
    bound_slices: &[(u64, u64)],
    max_buffer_size: u64,
) -> OverlapContext {
    if pool.is_empty() {
        return OverlapContext {
            overlap_spans: Vec::new(),
            va_map_obstacles: Vec::new(),
        };
    }
    let mut overlap_spans = Vec::new();
    let mut query_windows = Vec::new();
    let mut visit_slice = |gpu_va: u64, size: u64, allow_tile: bool| {
        let Some((mut w_start, mut w_end)) =
            initial_search_range(gpu_va, size, allow_tile, max_buffer_size)
        else {
            return;
        };
        let mut found_any = false;
        loop {
            let mut next_start = w_start;
            let mut next_end = w_end;
            pool.for_each_overlapping(w_start, w_end, |span| {
                let s = span.base_va;
                let e = span.base_va.saturating_add(span.byte_size);
                overlap_spans.push((s, e));
                found_any = true;
                let cand_start = next_start.min(s);
                let cand_end = next_end.max(e);
                if cand_end - cand_start <= max_buffer_size {
                    next_start = cand_start;
                    next_end = cand_end;
                }
            });
            if next_start == w_start && next_end == w_end {
                break;
            }
            w_start = next_start;
            w_end = next_end;
        }
        if found_any {
            query_windows.push((w_start, w_end));
        }
    };
    for &(gpu_va, size) in uncovered_slices {
        visit_slice(gpu_va, size, false);
    }
    for &(gpu_va, size) in bound_slices {
        visit_slice(gpu_va, size, true);
    }
    if overlap_spans.is_empty() {
        return OverlapContext {
            overlap_spans: Vec::new(),
            va_map_obstacles: Vec::new(),
        };
    }
    overlap_spans.sort_unstable();
    overlap_spans.dedup();
    coalesce_page_ranges(&mut query_windows);
    let mut va_map_obstacles = Vec::new();
    for (w_start, w_end) in query_windows {
        va_map.for_each_overlapping(w_start, w_end, |entry| {
            let end = entry.base_va.saturating_add(entry.size);
            if end > entry.base_va {
                va_map_obstacles.push((entry.base_va, end));
            }
        });
    }
    coalesce_page_ranges(&mut va_map_obstacles);
    OverlapContext {
        overlap_spans,
        va_map_obstacles,
    }
}

fn is_wing_readable(
    start: u64,
    end: u64,
    max_probe_bytes: u64,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<bool, D3D12XError> {
    if end <= start {
        return Ok(true);
    }
    if let Some(mapped) = readability.page_store_map() {
        return Ok(mapped
            .readable_subranges(start, end - start)
            .first()
            .is_some_and(|&(s, e)| s == start && e >= end));
    }
    let chunk_max = max_probe_bytes.max(1);
    let mut chunks = Vec::new();
    let mut cursor = start;
    while cursor < end {
        let next = cursor.saturating_add(chunk_max).min(end);
        let Ok(len) = usize::try_from(next - cursor) else {
            return Ok(false);
        };
        chunks.push((cursor, len));
        cursor = next;
    }
    let flags = probe_live_uma_ranges(&chunks, readability, |&range| range)?;
    Ok(flags.into_iter().all(|ok| ok))
}

fn can_expand_to(
    cur: (u64, u64),
    cand: (u64, u64),
    va_map_obstacles: &[(u64, u64)],
    max_buffer_size: u64,
    max_probe_bytes: u64,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<bool, D3D12XError> {
    let (cur_start, cur_end) = cur;
    let (cand_start, cand_end) = cand;
    let Some(total_len) = cand_end.checked_sub(cand_start) else {
        return Ok(false);
    };
    if total_len > max_buffer_size || usize::try_from(total_len).is_err() {
        return Ok(false);
    }
    if cand_start < cur_start {
        if overlaps_sorted(va_map_obstacles, cand_start, cur_start) {
            return Ok(false);
        }
        if !is_wing_readable(cand_start, cur_start, max_probe_bytes, readability)? {
            return Ok(false);
        }
    }
    if cand_end > cur_end {
        if overlaps_sorted(va_map_obstacles, cur_end, cand_end) {
            return Ok(false);
        }
        if !is_wing_readable(cur_end, cand_end, max_probe_bytes, readability)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn expand_one_span(
    start: u64,
    end: u64,
    overlap_spans: &[(u64, u64)],
    va_map_obstacles: &[(u64, u64)],
    max_buffer_size: u64,
    max_probe_bytes: u64,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<(u64, u64), D3D12XError> {
    let mut cur_start = start;
    let mut cur_end = end;
    loop {
        let mut partial: Vec<(u64, u64)> = overlap_spans
            .iter()
            .copied()
            .filter(|&(s, e)| s < cur_end && e > cur_start && (s < cur_start || e > cur_end))
            .collect();
        if partial.is_empty() {
            break;
        }
        let full_start = partial
            .iter()
            .map(|&(s, _)| s)
            .min()
            .unwrap_or(cur_start)
            .min(cur_start);
        let full_end = partial
            .iter()
            .map(|&(_, e)| e)
            .max()
            .unwrap_or(cur_end)
            .max(cur_end);
        if can_expand_to(
            (cur_start, cur_end),
            (full_start, full_end),
            va_map_obstacles,
            max_buffer_size,
            max_probe_bytes,
            readability,
        )? {
            cur_start = full_start;
            cur_end = full_end;
            continue;
        }
        partial.sort_unstable_by_key(|&(s, e)| {
            cur_start
                .saturating_sub(s)
                .saturating_add(e.saturating_sub(cur_end))
        });
        let mut absorbed_any = false;
        for (s, e) in partial {
            let cand_start = cur_start.min(s);
            let cand_end = cur_end.max(e);
            if can_expand_to(
                (cur_start, cur_end),
                (cand_start, cand_end),
                va_map_obstacles,
                max_buffer_size,
                max_probe_bytes,
                readability,
            )? {
                cur_start = cand_start;
                cur_end = cand_end;
                absorbed_any = true;
            }
        }
        if !absorbed_any {
            break;
        }
    }
    Ok((cur_start, cur_end))
}

pub(super) fn expand_planned_partial_overlaps(
    planned: &mut Vec<(u64, u64, bool)>,
    overlap_spans: &[(u64, u64)],
    va_map_obstacles: &[(u64, u64)],
    max_buffer_size: u64,
    max_probe_bytes: u64,
    readability: &LiveUmaReadabilityMap<'_>,
) -> Result<(), D3D12XError> {
    if planned.is_empty() || overlap_spans.is_empty() {
        return Ok(());
    }
    for (base, size, _) in planned.iter_mut() {
        let end = base.saturating_add(*size);
        let (new_start, new_end) = expand_one_span(
            *base,
            end,
            overlap_spans,
            va_map_obstacles,
            max_buffer_size,
            max_probe_bytes,
            readability,
        )?;
        *base = new_start;
        *size = new_end - new_start;
    }
    planned.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut merged: Vec<(u64, u64, bool)> = Vec::with_capacity(planned.len());
    for (base, size, in_heap) in std::mem::take(planned) {
        let end = base.saturating_add(size);
        if let Some((prev_base, prev_size, prev_heap)) = merged.last_mut() {
            let prev_end = prev_base.saturating_add(*prev_size);
            if base < prev_end {
                let union_end = prev_end.max(end);
                if union_end - *prev_base <= max_buffer_size {
                    *prev_size = union_end - *prev_base;
                    *prev_heap = *prev_heap || in_heap;
                    continue;
                }
            }
        }
        merged.push((base, size, in_heap));
    }
    *planned = merged;
    Ok(())
}
