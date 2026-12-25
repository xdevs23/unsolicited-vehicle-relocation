// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};

use uvr_gfx_core::{BufferHandle, GraphicsDevice};

use super::spans::{
    GlobalVaSpan, GlobalVaSpanPriority, MIN_GLOBAL_VA_SPAN_BYTES, normalize_global_va_spans,
};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::state::DeviceState;
use crate::uma_mirror::UmaStagingPrep;

const LIVE_RAW_SPAN_TIER: u8 = 4;
const LIVE_BOUND_RAW_SPAN_TIER: u8 = 5;
const LIVE_POSSIBLE_GPU_WRITTEN_RAW_SPAN_TIER: u8 = 6;
const LIVE_DEFINITE_GPU_WRITTEN_RAW_SPAN_TIER: u8 = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LiveSpanRank {
    Resident(Reverse<u64>),
    BoundInSubmit { insert_order: u64 },
    PossibleGpuWritten { write_seq: u64, insert_order: u64 },
    DefiniteGpuWritten { write_seq: u64, insert_order: u64 },
}

impl LiveSpanRank {
    const fn tier(self) -> u8 {
        match self {
            Self::Resident(_) => LIVE_RAW_SPAN_TIER,
            Self::BoundInSubmit { .. } => LIVE_BOUND_RAW_SPAN_TIER,
            Self::PossibleGpuWritten { .. } => LIVE_POSSIBLE_GPU_WRITTEN_RAW_SPAN_TIER,
            Self::DefiniteGpuWritten { .. } => LIVE_DEFINITE_GPU_WRITTEN_RAW_SPAN_TIER,
        }
    }
}

struct LiveSweepItem {
    start: u64,
    end: u64,
    host_delta: u64,
    rank: LiveSpanRank,
}

fn push_staging_span(
    spans: &mut Vec<GlobalVaSpan>,
    staging_bda: u64,
    guest_va: u64,
    staging_offset: u64,
    byte_len: u64,
    tier: u8,
) {
    if guest_va == 0 || byte_len < MIN_GLOBAL_VA_SPAN_BYTES {
        return;
    }
    let (Some(guest_end), Some(host_addr)) = (
        guest_va.checked_add(byte_len),
        staging_bda.checked_add(staging_offset),
    ) else {
        return;
    };
    let host_delta = host_addr.wrapping_sub(guest_va);
    if !host_delta.is_multiple_of(4) {
        return;
    }
    spans.push(GlobalVaSpan {
        guest_start: guest_va,
        guest_end,
        host_delta,
        priority: GlobalVaSpanPriority::Staging(tier),
    });
}

fn push_coalesced_live_span(
    spans: &mut Vec<GlobalVaSpan>,
    guest_start: u64,
    guest_end: u64,
    host_delta: u64,
    tier: u8,
) {
    if guest_start == 0 || guest_end.saturating_sub(guest_start) < MIN_GLOBAL_VA_SPAN_BYTES {
        return;
    }
    let priority = GlobalVaSpanPriority::Staging(tier);
    if let Some(prev) = spans.last_mut()
        && prev.guest_end == guest_start
        && prev.host_delta == host_delta
        && prev.priority == priority
    {
        prev.guest_end = guest_end;
        return;
    }
    spans.push(GlobalVaSpan {
        guest_start,
        guest_end,
        host_delta,
        priority,
    });
}

fn resolve_buffer_bda(
    cache: &mut HashMap<BufferHandle, u64>,
    gpu_dev: &dyn GraphicsDevice,
    buf: BufferHandle,
) -> Option<u64> {
    match cache.entry(buf) {
        Entry::Occupied(entry) => Some(*entry.get()),
        Entry::Vacant(slot) => {
            let bda = gpu_dev.buffer_device_address(buf).ok()?;
            Some(*slot.insert(bda))
        }
    }
}

pub(super) fn ensure_cached_base_entries(
    dev: &mut DeviceState,
    gpu_dev: &dyn GraphicsDevice,
) -> u64 {
    let va_gen = dev.va_map.generation();
    if dev.global_va_table.cached_base_entries(va_gen).is_some() {
        return va_gen;
    }
    let mut spans = Vec::new();
    for (entry, is_committed) in dev.va_map.all_entries() {
        let Some(buf) = entry.buffer else {
            continue;
        };
        if entry.base_va == 0 || entry.size < MIN_GLOBAL_VA_SPAN_BYTES {
            continue;
        }
        let Some(guest_end) = entry.base_va.checked_add(entry.size) else {
            continue;
        };
        let Some(host_bda) = resolve_buffer_bda(&mut dev.buffer_bda_cache, gpu_dev, buf) else {
            continue;
        };
        let host_delta = host_bda.wrapping_sub(entry.base_va);
        if !host_delta.is_multiple_of(4) {
            continue;
        }
        spans.push(GlobalVaSpan {
            guest_start: entry.base_va,
            guest_end,
            host_delta,
            priority: GlobalVaSpanPriority::VaMap {
                is_committed,
                base_va: entry.base_va,
                resource_handle: entry.resource_handle,
            },
        });
    }
    let base_entries = normalize_global_va_spans(&spans);
    dev.global_va_table
        .set_cached_base_entries(va_gen, base_entries);
    va_gen
}

pub(super) fn collect_staging_global_va_spans(
    dev: &mut DeviceState,
    gpu_dev: &dyn GraphicsDevice,
    active_staging: Option<BufferHandle>,
    uma_prep: Option<&UmaStagingPrep>,
    pooled_raw_uma: &PooledRawUmaBindings,
) -> Vec<GlobalVaSpan> {
    let mut spans = collect_live_raw_uma_spans(dev, gpu_dev, pooled_raw_uma);
    for (tier, (span, guest_va, size)) in pooled_raw_uma
        .buffer_slices()
        .map(|slice| (1, slice))
        .chain(pooled_raw_uma.root_view_slices().map(|slice| (2, slice)))
    {
        if let Some(span_bda) = resolve_buffer_bda(&mut dev.buffer_bda_cache, gpu_dev, span.buffer)
        {
            let offset = guest_va - span.base_va;
            push_staging_span(&mut spans, span_bda, guest_va, offset, size, tier);
        }
    }
    if let (Some(staging_buf), Some(prep)) = (active_staging, uma_prep)
        && let Some(staging_bda) =
            resolve_buffer_bda(&mut dev.buffer_bda_cache, gpu_dev, staging_buf)
    {
        for (&(guest_va, size), &staging_off) in &prep.packed.offsets {
            push_staging_span(&mut spans, staging_bda, guest_va, staging_off, size, 1);
        }
        for (&guest_va, &(staging_off, len)) in &prep.packed.root_view_offsets {
            push_staging_span(&mut spans, staging_bda, guest_va, staging_off, len, 2);
        }
        for (&guest_va, &(staging_off, len)) in &prep.packed.global_va_raw_offsets {
            push_staging_span(&mut spans, staging_bda, guest_va, staging_off, len, 3);
        }
    }
    spans
}

fn push_bound_sweep_items(
    dev: &mut DeviceState,
    gpu_dev: &dyn GraphicsDevice,
    pooled_raw_uma: &PooledRawUmaBindings,
    order_by_buf: &HashMap<BufferHandle, u64>,
    items: &mut Vec<LiveSweepItem>,
) {
    for (span, guest_va, size) in pooled_raw_uma
        .buffer_slices()
        .chain(pooled_raw_uma.root_view_slices())
    {
        if guest_va == 0 || size < MIN_GLOBAL_VA_SPAN_BYTES {
            continue;
        }
        let Some(end) = guest_va.checked_add(size) else {
            continue;
        };
        let Some(span_bda) = resolve_buffer_bda(&mut dev.buffer_bda_cache, gpu_dev, span.buffer)
        else {
            continue;
        };
        let host_delta = span_bda.wrapping_sub(span.base_va);
        if !host_delta.is_multiple_of(4) {
            continue;
        }
        let insert_order = order_by_buf.get(&span.buffer).copied().unwrap_or(u64::MAX);
        items.push(LiveSweepItem {
            start: guest_va,
            end,
            host_delta,
            rank: LiveSpanRank::BoundInSubmit { insert_order },
        });
    }
}

fn collect_live_sweep_items(
    dev: &mut DeviceState,
    gpu_dev: &dyn GraphicsDevice,
    pooled_raw_uma: &PooledRawUmaBindings,
) -> Vec<LiveSweepItem> {
    let raw_spans: Vec<(u64, u64, BufferHandle, u64)> = dev
        .raw_uma_heap_buffers
        .spans_with_order()
        .map(|(span, order)| (span.base_va, span.byte_size, span.buffer, order))
        .collect();
    let order_by_buf: HashMap<BufferHandle, u64> = raw_spans
        .iter()
        .map(|&(_, _, buffer, order)| (buffer, order))
        .collect();
    let mut items = Vec::with_capacity(raw_spans.len());
    for (base_va, byte_size, buffer, insert_order) in raw_spans {
        if base_va == 0 || byte_size < MIN_GLOBAL_VA_SPAN_BYTES {
            continue;
        }
        let Some(span_end) = base_va.checked_add(byte_size) else {
            continue;
        };
        let Some(span_bda) = resolve_buffer_bda(&mut dev.buffer_bda_cache, gpu_dev, buffer) else {
            continue;
        };
        let host_delta = span_bda.wrapping_sub(base_va);
        if !host_delta.is_multiple_of(4) {
            continue;
        }
        items.push(LiveSweepItem {
            start: base_va,
            end: span_end,
            host_delta,
            rank: LiveSpanRank::Resident(Reverse(insert_order)),
        });
        if let Some(sync) = dev.buffer_sync.get(&buffer) {
            for range in &sync.gpu_diverged_pages {
                let Some(start_off) = range.start_page.checked_mul(BUFFER_SYNC_PAGE_SIZE) else {
                    continue;
                };
                let start = base_va.saturating_add(start_off).min(span_end);
                let end = base_va
                    .saturating_add(range.end_page.saturating_mul(BUFFER_SYNC_PAGE_SIZE))
                    .min(span_end);
                if end > start {
                    let rank = if range.definite {
                        LiveSpanRank::DefiniteGpuWritten {
                            write_seq: range.write_seq,
                            insert_order,
                        }
                    } else {
                        LiveSpanRank::PossibleGpuWritten {
                            write_seq: range.write_seq,
                            insert_order,
                        }
                    };
                    items.push(LiveSweepItem {
                        start,
                        end,
                        host_delta,
                        rank,
                    });
                }
            }
        }
    }
    push_bound_sweep_items(dev, gpu_dev, pooled_raw_uma, &order_by_buf, &mut items);
    items
}

fn collect_live_raw_uma_spans(
    dev: &mut DeviceState,
    gpu_dev: &dyn GraphicsDevice,
    pooled_raw_uma: &PooledRawUmaBindings,
) -> Vec<GlobalVaSpan> {
    let items = collect_live_sweep_items(dev, gpu_dev, pooled_raw_uma);
    if items.is_empty() {
        return Vec::new();
    }
    let mut events = Vec::with_capacity(items.len() * 2);
    for (idx, item) in items.iter().enumerate() {
        events.push((item.start, true, idx));
        events.push((item.end, false, idx));
    }
    events.sort_unstable_by_key(|&(coord, ..)| coord);

    let mut active: BTreeSet<(LiveSpanRank, usize)> = BTreeSet::new();
    let mut spans = Vec::with_capacity(items.len());
    let mut prev_coord = events[0].0;
    let mut event_idx = 0usize;
    while event_idx < events.len() {
        let coord = events[event_idx].0;
        if coord > prev_coord
            && let Some(&(_, top_idx)) = active.last()
        {
            let top = &items[top_idx];
            push_coalesced_live_span(
                &mut spans,
                prev_coord,
                coord,
                top.host_delta,
                top.rank.tier(),
            );
        }
        while event_idx < events.len() && events[event_idx].0 == coord {
            let (_, is_add, idx) = events[event_idx];
            let key = (items[idx].rank, idx);
            if is_add {
                active.extend([key]);
            } else {
                let removed = active.remove(&key);
                debug_assert!(removed);
            }
            event_idx += 1;
        }
        prev_coord = coord;
    }
    spans
}

#[cfg(test)]
#[path = "tests_bvh_reaudit.rs"]
mod bvh_reaudit_tests;
#[cfg(test)]
#[path = "tests_heap_guest_addr_mutants.rs"]
mod heap_guest_addr_mutant_tests;
