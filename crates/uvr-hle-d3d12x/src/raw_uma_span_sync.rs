// SPDX-License-Identifier: MIT

use std::collections::{BTreeSet, HashMap};

use uvr_gfx_core::BufferHandle;

use super::pool::{OverlappingSpanMeta, RawUmaHeapSpan, align_slice_to_pages};
use super::replace::transfer_segment_sync;
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, coalesce_page_ranges, subtract_page_ranges};
use crate::buffer_sync_state::BufferSyncState;
use crate::global_va_table::recorded_ops_use_global_va_table;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::resource_heap_sync::collect_resource_heap_handles;
use crate::state::{ObjectTables, RecordedCmdOp};

#[derive(Clone, Copy)]
pub(super) struct DivergedCopyCandidate {
    pub start_va: u64,
    pub end_va: u64,
    pub src_span: RawUmaHeapSpan,
    pub definite: bool,
    pub write_seq: u64,
    pub insert_order: u64,
    pub global_va_epoch: u64,
}

impl DivergedCopyCandidate {
    const fn rank(self, prefer_dst: Option<BufferHandle>) -> (u64, bool, bool, u64) {
        let is_dst = match prefer_dst {
            Some(dst) => self.src_span.buffer.get() == dst.get(),
            None => false,
        };
        (self.write_seq, self.definite, is_dst, self.insert_order)
    }
}

pub(super) struct WinningCopySegment {
    pub start_va: u64,
    pub end_va: u64,
    pub src_span: RawUmaHeapSpan,
    pub definite: bool,
    pub write_seq: u64,
    pub global_va_epoch: u64,
}

fn push_global_va_candidates(
    meta: &OverlappingSpanMeta,
    sync: Option<&BufferSyncState>,
    dev_global_va_write_epoch: u64,
    dev_global_va_write_seq: u64,
    range_start: u64,
    range_end: u64,
    candidates: &mut Vec<DivergedCopyCandidate>,
) {
    let (eff_epoch, eff_seq) = if dev_global_va_write_epoch > meta.created_global_va_epoch {
        (
            dev_global_va_write_epoch,
            dev_global_va_write_seq
                .max(dev_global_va_write_epoch)
                .max(1),
        )
    } else if let Some(s) = sync
        && s.global_va_write_epoch > 0
    {
        (
            s.global_va_write_epoch,
            s.global_va_write_seq.max(s.global_va_write_epoch).max(1),
        )
    } else {
        return;
    };
    let old_span = meta.span;
    let old_end = old_span.base_va.saturating_add(old_span.byte_size);
    let ov_start = old_span.base_va.max(range_start);
    let ov_end = old_end.min(range_end);
    if ov_end <= ov_start {
        return;
    }
    let start_page = (ov_start - old_span.base_va) / BUFFER_SYNC_PAGE_SIZE;
    let end_page = (ov_end - old_span.base_va).div_ceil(BUFFER_SYNC_PAGE_SIZE);
    let mut pages = vec![(start_page, end_page)];
    if !meta.unmapped.is_empty() {
        let mut unmapped_pages = Vec::with_capacity(meta.unmapped.len());
        for &(u_s, u_e) in &meta.unmapped {
            let cs = u_s.max(old_span.base_va);
            let ce = u_e.min(old_end);
            if ce > cs {
                unmapped_pages.push((
                    (cs - old_span.base_va) / BUFFER_SYNC_PAGE_SIZE,
                    (ce - old_span.base_va).div_ceil(BUFFER_SYNC_PAGE_SIZE),
                ));
            }
        }
        coalesce_page_ranges(&mut unmapped_pages);
        pages = subtract_page_ranges(&pages, &unmapped_pages);
    }
    if let Some(s) = sync
        && s.global_va_clean_epoch >= eff_epoch
        && eff_epoch != u64::MAX
        && !s.global_va_clean_pages.is_empty()
    {
        pages = subtract_page_ranges(&pages, &s.global_va_clean_pages);
    }
    for (p_start, p_end) in pages {
        let Some(rel_start) = p_start.checked_mul(BUFFER_SYNC_PAGE_SIZE) else {
            continue;
        };
        let rel_end = p_end.saturating_mul(BUFFER_SYNC_PAGE_SIZE);
        let va_start = old_span.base_va.saturating_add(rel_start).max(range_start);
        let va_end = old_span
            .base_va
            .saturating_add(rel_end)
            .min(old_end)
            .min(range_end);
        if va_end > va_start {
            candidates.push(DivergedCopyCandidate {
                start_va: va_start,
                end_va: va_end,
                src_span: old_span,
                definite: false,
                write_seq: eff_seq,
                insert_order: meta.insert_order,
                global_va_epoch: eff_epoch,
            });
        }
    }
}

pub(super) fn collect_diverged_candidates(
    buffer_sync: &HashMap<BufferHandle, BufferSyncState>,
    overlapping: &[OverlappingSpanMeta],
    dev_global_va_write_epoch: u64,
    dev_global_va_write_seq: u64,
    new_start: u64,
    new_end: u64,
) -> Vec<DivergedCopyCandidate> {
    let mut candidates = Vec::new();
    for meta in overlapping {
        let old_span = meta.span;
        let sync = buffer_sync.get(&old_span.buffer);
        if let Some(sync) = sync {
            let old_end = old_span.base_va.saturating_add(old_span.byte_size);
            for range in &sync.gpu_diverged_pages {
                let Some(rel_start) = range.start_page.checked_mul(BUFFER_SYNC_PAGE_SIZE) else {
                    continue;
                };
                let rel_end = range.end_page.saturating_mul(BUFFER_SYNC_PAGE_SIZE);
                let va_start = old_span.base_va.saturating_add(rel_start).max(new_start);
                let va_end = old_span
                    .base_va
                    .saturating_add(rel_end)
                    .min(old_end)
                    .min(new_end);
                if va_end > va_start {
                    candidates.push(DivergedCopyCandidate {
                        start_va: va_start,
                        end_va: va_end,
                        src_span: old_span,
                        definite: range.definite,
                        write_seq: range.write_seq,
                        insert_order: meta.insert_order,
                        global_va_epoch: 0,
                    });
                }
            }
        }
        push_global_va_candidates(
            meta,
            sync,
            dev_global_va_write_epoch,
            dev_global_va_write_seq,
            new_start,
            new_end,
            &mut candidates,
        );
    }
    candidates
}

pub(super) fn resolve_winning_segments(
    candidates: &[DivergedCopyCandidate],
    prefer_dst: Option<BufferHandle>,
) -> Vec<WinningCopySegment> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut events = Vec::with_capacity(candidates.len() * 2);
    for (idx, item) in candidates.iter().enumerate() {
        events.push((item.start_va, true, idx));
        events.push((item.end_va, false, idx));
    }
    events.sort_unstable_by_key(|&(va, ..)| va);
    let mut active: BTreeSet<((u64, bool, bool, u64), usize)> = BTreeSet::new();
    let mut out: Vec<WinningCopySegment> = Vec::new();
    let mut prev_va = events[0].0;
    let mut idx = 0usize;
    while idx < events.len() {
        let va = events[idx].0;
        if va > prev_va
            && let Some(&(_, top_idx)) = active.last()
        {
            let top = candidates[top_idx];
            if let Some(last) = out.last_mut()
                && last.end_va == prev_va
                && last.src_span.buffer == top.src_span.buffer
                && last.definite == top.definite
                && last.write_seq == top.write_seq
                && last.global_va_epoch == top.global_va_epoch
            {
                last.end_va = va;
            } else {
                out.push(WinningCopySegment {
                    start_va: prev_va,
                    end_va: va,
                    src_span: top.src_span,
                    definite: top.definite,
                    write_seq: top.write_seq,
                    global_va_epoch: top.global_va_epoch,
                });
            }
        }
        while idx < events.len() && events[idx].0 == va {
            let (_, is_add, item_idx) = events[idx];
            let key = (candidates[item_idx].rank(prefer_dst), item_idx);
            if is_add {
                active.extend([key]);
            } else {
                let removed = active.remove(&key);
                debug_assert!(removed);
            }
            idx += 1;
        }
        prev_va = va;
    }
    out
}

pub(crate) fn sync_overlapping_bound_spans(
    tables: &mut ObjectTables,
    dev_handle: u64,
    pooled_raw_uma: &PooledRawUmaBindings,
    recorded_ops: &[RecordedCmdOp],
) {
    let has_overlaps = tables
        .devices
        .get(&dev_handle)
        .is_some_and(|dev| dev.raw_uma_heap_buffers.has_overlapping_spans());
    if !has_overlaps {
        return;
    }
    let uses_resource_heaps =
        !collect_resource_heap_handles(tables, dev_handle, recorded_ops).is_empty();
    let uses_global_va = recorded_ops_use_global_va_table(tables, dev_handle, recorded_ops);
    let Some(dev) = tables.devices.get_mut(&dev_handle) else {
        return;
    };
    let mut by_dst: HashMap<BufferHandle, (RawUmaHeapSpan, Vec<(u64, u64)>)> = HashMap::new();
    let mut push_target = |span: RawUmaHeapSpan, gpu_va: u64, size: u64| {
        let Some((p_start, p_end)) = align_slice_to_pages(gpu_va, size) else {
            return;
        };
        let span_end = span.base_va.saturating_add(span.byte_size);
        let cs = p_start.max(span.base_va);
        let ce = p_end.min(span_end);
        if ce > cs {
            by_dst
                .entry(span.buffer)
                .or_insert_with(|| (span, Vec::new()))
                .1
                .push((cs, ce));
        }
    };
    for (span, gpu_va, size) in pooled_raw_uma
        .buffer_slices()
        .chain(pooled_raw_uma.root_view_slices())
    {
        push_target(span, gpu_va, size);
    }
    if uses_resource_heaps {
        for &span in dev.raw_uma_heap_buffers.resource_heap_spans() {
            push_target(span, span.base_va, span.byte_size);
        }
    }
    if uses_global_va {
        for &span in dev.raw_uma_heap_buffers.spans() {
            push_target(span, span.base_va, span.byte_size);
        }
    }
    if by_dst.is_empty() {
        return;
    }
    let mut targets: Vec<(RawUmaHeapSpan, Vec<(u64, u64)>)> = by_dst.into_values().collect();
    targets.sort_unstable_by_key(|(span, _)| (span.base_va, span.buffer.get()));
    for (dst_span, mut ranges) in targets {
        coalesce_page_ranges(&mut ranges);
        for (va_start, va_end) in ranges {
            let overlapping = dev.raw_uma_heap_buffers.overlapping_meta(va_start, va_end);
            if overlapping.len() <= 1 {
                continue;
            }
            let candidates = collect_diverged_candidates(
                &dev.buffer_sync,
                &overlapping,
                dev.global_va_write_epoch,
                dev.global_va_write_seq,
                va_start,
                va_end,
            );
            let mut segments = resolve_winning_segments(&candidates, Some(dst_span.buffer));
            segments.retain(|seg| seg.src_span.buffer != dst_span.buffer);
            if segments.is_empty() {
                continue;
            }
            let (copies, max_write_seq) =
                transfer_segment_sync(&mut dev.buffer_sync, dst_span, &segments, false);
            if max_write_seq > 0 {
                dev.raw_uma_heap_buffers
                    .note_gpu_write_seq(dst_span.buffer, max_write_seq);
            }
            dev.raw_uma_heap_buffers.push_pending_span_copies(copies);
        }
    }
}
