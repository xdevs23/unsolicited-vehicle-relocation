// SPDX-License-Identifier: MIT

#[path = "raw_uma_heap_evict.rs"]
mod evict;
#[path = "raw_uma_pending_copies.rs"]
mod pending;

use std::collections::{BTreeMap, HashMap};

use uvr_gfx_core::{BufferHandle, GpuCapabilities};

pub(crate) use self::evict::{BoundSpanCap, EvictionCacheKey, RawSpanActivity};
use crate::buffer_dirty_track::overlaps_sorted;
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, coalesce_page_ranges};
use crate::raw_uma_heap_buffers::PendingSpanCopy;
use crate::uma_image_chunks::uma_image_chunk_budget_bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct RawUmaHeapSpan {
    pub base_va: u64,
    pub byte_size: u64,
    pub buffer: BufferHandle,
}

#[derive(Clone)]
pub(crate) struct OverlappingSpanMeta {
    pub span: RawUmaHeapSpan,
    pub insert_order: u64,
    pub in_resource_heap: bool,
    pub created_global_va_epoch: u64,
    pub unmapped: Vec<(u64, u64)>,
}

struct PooledSpan {
    insert_order: u64,
    gpu_write_seq: u64,
    created_global_va_epoch: u64,
    last_used_submit: u64,
    last_used_frame: u64,
    in_resource_heap: bool,
    unmapped: Vec<(u64, u64)>,
    span: RawUmaHeapSpan,
}

impl PooledSpan {
    const fn end(&self) -> u64 {
        self.span.base_va.saturating_add(self.span.byte_size)
    }

    const fn covers(&self, start: u64, end: u64) -> bool {
        start >= self.span.base_va && end <= self.end()
    }

    const fn cover_rank(&self) -> (u64, u64) {
        if self.gpu_write_seq > 0 {
            (self.gpu_write_seq, self.insert_order)
        } else {
            (0, u64::MAX - self.insert_order)
        }
    }
}

#[derive(Clone, Copy)]
enum SpanLocator {
    Primary(u64),
    Extra((u64, u64)),
}

#[derive(Default)]
pub(crate) struct RawUmaHeapBufferPool {
    spans: BTreeMap<u64, PooledSpan>,
    extra_spans: BTreeMap<(u64, u64), PooledSpan>,
    by_buffer: HashMap<BufferHandle, RawUmaHeapSpan>,
    max_extra_span_bytes: u64,
    next_insert_order: u64,
    submit_gen: u64,
    frame: u64,
    bound_only_bytes: u64,
    resident_bytes: u64,
    activity: RawSpanActivity,
    heap_bound_frames: HashMap<u64, u64>,
    span_epoch: u64,
    eviction_state_epoch: u64,
    fruitless_eviction: Option<(EvictionCacheKey, Option<u64>)>,
    pending_span_copies: Vec<PendingSpanCopy>,
    deferred_retired_buffers: Vec<BufferHandle>,
}

impl RawUmaHeapBufferPool {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.spans.is_empty() && self.extra_spans.is_empty()
    }

    #[must_use]
    pub(crate) fn has_overlapping_spans(&self) -> bool {
        !self.extra_spans.is_empty()
    }

    #[must_use]
    pub(crate) const fn bound_only_bytes(&self) -> u64 {
        self.bound_only_bytes
    }

    pub(crate) fn advance_submit_gen(&mut self) {
        self.submit_gen = self.submit_gen.saturating_add(1);
    }

    pub(crate) fn advance_frame(&mut self) {
        self.frame = self.frame.saturating_add(1);
        self.fruitless_eviction = None;
    }

    pub(crate) fn note_eviction_state_changed(&mut self) {
        self.eviction_state_epoch = self.eviction_state_epoch.wrapping_add(1);
        self.fruitless_eviction = None;
    }

    #[must_use]
    pub(crate) const fn frame(&self) -> u64 {
        self.frame
    }

    #[must_use]
    pub(crate) const fn span_epoch(&self) -> u64 {
        self.span_epoch
    }

    #[must_use]
    pub(crate) const fn eviction_state_epoch(&self) -> u64 {
        self.eviction_state_epoch
    }

    fn extra_spans_reaching(&self, start: u64, end: u64) -> impl Iterator<Item = &PooledSpan> {
        let max_bytes = self.max_extra_span_bytes;
        self.extra_spans
            .range(..(end, 0))
            .rev()
            .map(|(_, pooled)| pooled)
            .take_while(move |pooled| pooled.span.base_va.saturating_add(max_bytes) > start)
            .filter(move |pooled| pooled.end() > start)
    }

    fn find_covering_locator(&self, gpu_va: u64, size: u64) -> Option<SpanLocator> {
        if gpu_va == 0 || size == 0 {
            return None;
        }
        let end = gpu_va.checked_add(size)?;
        let primary = self
            .spans
            .range(..=gpu_va)
            .next_back()
            .filter(|(_, pooled)| pooled.covers(gpu_va, end))
            .map(|(&k, pooled)| (pooled.cover_rank(), SpanLocator::Primary(k)));
        let max_bytes = self.max_extra_span_bytes;
        let extra = self
            .extra_spans
            .range(..(end, 0))
            .rev()
            .take_while(|(_, pooled)| pooled.span.base_va.saturating_add(max_bytes) > gpu_va)
            .filter(|(_, pooled)| pooled.covers(gpu_va, end))
            .map(|(&k, pooled)| (pooled.cover_rank(), SpanLocator::Extra(k)));
        primary
            .into_iter()
            .chain(extra)
            .max_by_key(|&(rank, _)| rank)
            .map(|(_, loc)| loc)
    }

    fn get_mut_by_locator(&mut self, loc: SpanLocator) -> Option<&mut PooledSpan> {
        match loc {
            SpanLocator::Primary(k) => self.spans.get_mut(&k),
            SpanLocator::Extra(k) => self.extra_spans.get_mut(&k),
        }
    }

    #[must_use]
    pub(crate) fn resolve_span(&self, gpu_va: u64, size: u64) -> Option<RawUmaHeapSpan> {
        if gpu_va == 0 || size == 0 {
            return None;
        }
        let end = gpu_va.checked_add(size)?;
        self.spans
            .range(..=gpu_va)
            .next_back()
            .map(|(_, pooled)| pooled)
            .into_iter()
            .chain(self.extra_spans_reaching(gpu_va, end))
            .filter(|pooled| pooled.covers(gpu_va, end))
            .max_by_key(|pooled| pooled.cover_rank())
            .map(|pooled| pooled.span)
    }

    pub(crate) fn resolve_and_touch_span(
        &mut self,
        gpu_va: u64,
        size: u64,
    ) -> Option<RawUmaHeapSpan> {
        let loc = self.find_covering_locator(gpu_va, size)?;
        let (submit_gen, frame) = (self.submit_gen, self.frame);
        let pooled = self.get_mut_by_locator(loc)?;
        pooled.last_used_submit = submit_gen;
        pooled.last_used_frame = frame;
        Some(pooled.span)
    }

    pub(crate) fn mark_in_resource_heap(
        &mut self,
        gpu_va: u64,
        size: u64,
    ) -> Option<(BufferHandle, u64)> {
        let loc = self.find_covering_locator(gpu_va, size)?;
        let (was_bound_only, span) = {
            let pooled = self.get_mut_by_locator(loc)?;
            let was = !pooled.in_resource_heap;
            pooled.in_resource_heap = true;
            (was, pooled.span)
        };
        if was_bound_only {
            self.bound_only_bytes = self.bound_only_bytes.saturating_sub(span.byte_size);
            self.span_epoch = self.span_epoch.wrapping_add(1);
            self.fruitless_eviction = None;
        }
        Some((span.buffer, gpu_va - span.base_va))
    }

    #[must_use]
    pub(crate) fn span_by_buffer(&self, buffer: BufferHandle) -> Option<RawUmaHeapSpan> {
        self.by_buffer.get(&buffer).copied()
    }

    #[must_use]
    pub(crate) fn resolve(&self, gpu_va: u64, size: u64) -> Option<(BufferHandle, u64)> {
        self.resolve_span(gpu_va, size)
            .map(|span| (span.buffer, gpu_va - span.base_va))
    }

    #[must_use]
    pub(crate) fn overlaps_any(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        self.spans
            .range(..end)
            .next_back()
            .is_some_and(|(_, pooled)| pooled.end() > start)
    }

    pub(crate) fn try_insert_with_kind(
        &mut self,
        span: RawUmaHeapSpan,
        in_resource_heap: bool,
    ) -> bool {
        self.try_insert_with_kind_at_epoch(span, in_resource_heap, 0)
    }

    pub(crate) fn try_insert_with_kind_at_epoch(
        &mut self,
        span: RawUmaHeapSpan,
        in_resource_heap: bool,
        created_global_va_epoch: u64,
    ) -> bool {
        if span.base_va == 0
            || !span.base_va.is_multiple_of(BUFFER_SYNC_PAGE_SIZE)
            || span.byte_size == 0
        {
            return false;
        }
        let Some(end) = span.base_va.checked_add(span.byte_size) else {
            return false;
        };
        if self.resolve(span.base_va, span.byte_size).is_some() {
            return false;
        }
        let insert_order = self.next_insert_order;
        self.next_insert_order += 1;
        let pooled = PooledSpan {
            insert_order,
            gpu_write_seq: 0,
            created_global_va_epoch,
            last_used_submit: self.submit_gen,
            last_used_frame: self.frame,
            in_resource_heap,
            unmapped: Vec::new(),
            span,
        };
        self.resident_bytes = self.resident_bytes.saturating_add(span.byte_size);
        self.activity.created += 1;
        self.span_epoch = self.span_epoch.wrapping_add(1);
        self.fruitless_eviction = None;
        if !in_resource_heap {
            self.bound_only_bytes = self.bound_only_bytes.saturating_add(span.byte_size);
        }
        if self.overlaps_any(span.base_va, end) {
            self.max_extra_span_bytes = self.max_extra_span_bytes.max(span.byte_size);
            self.extra_spans
                .extend([((span.base_va, insert_order), pooled)]);
        } else {
            self.spans.extend([(span.base_va, pooled)]);
        }
        self.by_buffer.extend([(span.buffer, span)]);
        true
    }

    fn recompute_max_extra_span_bytes(&mut self) {
        self.max_extra_span_bytes = self
            .extra_spans
            .values()
            .map(|pooled| pooled.span.byte_size)
            .max()
            .unwrap_or(0);
    }

    pub(crate) fn for_each_overlapping(
        &self,
        start: u64,
        end: u64,
        mut visit: impl FnMut(&RawUmaHeapSpan),
    ) {
        if start >= end {
            return;
        }
        if let Some((_, pooled)) = self.spans.range(..start).next_back()
            && pooled.end() > start
        {
            visit(&pooled.span);
        }
        for (_, pooled) in self.spans.range(start..end) {
            visit(&pooled.span);
        }
        for pooled in self.extra_spans_reaching(start, end) {
            visit(&pooled.span);
        }
    }

    pub(crate) fn spans(&self) -> impl Iterator<Item = &RawUmaHeapSpan> {
        self.spans
            .values()
            .chain(self.extra_spans.values())
            .map(|pooled| &pooled.span)
    }

    pub(crate) fn spans_with_order(&self) -> impl Iterator<Item = (&RawUmaHeapSpan, u64)> {
        self.spans
            .values()
            .chain(self.extra_spans.values())
            .map(|pooled| (&pooled.span, pooled.insert_order))
    }

    pub(crate) fn resource_heap_spans(&self) -> impl Iterator<Item = &RawUmaHeapSpan> {
        self.spans
            .values()
            .chain(self.extra_spans.values())
            .filter(|pooled| pooled.in_resource_heap)
            .map(|pooled| &pooled.span)
    }

    #[must_use]
    pub(crate) fn existing_intervals(&self) -> Vec<(u64, u64)> {
        let mut intervals: Vec<(u64, u64)> = self
            .spans()
            .map(|s| (s.base_va, s.base_va.saturating_add(s.byte_size)))
            .collect();
        coalesce_page_ranges(&mut intervals);
        intervals
    }

    pub(crate) fn take_all_buffers(&mut self) -> Vec<BufferHandle> {
        self.bound_only_bytes = 0;
        self.resident_bytes = 0;
        self.max_extra_span_bytes = 0;
        self.span_epoch = self.span_epoch.wrapping_add(1);
        self.fruitless_eviction = None;
        self.by_buffer.clear();
        self.pending_span_copies.clear();
        let retired = std::mem::take(&mut self.deferred_retired_buffers);
        std::mem::take(&mut self.spans)
            .into_values()
            .chain(std::mem::take(&mut self.extra_spans).into_values())
            .map(|pooled| pooled.span.buffer)
            .chain(retired)
            .collect()
    }
}

#[must_use]
pub(crate) fn align_slice_to_pages(gpu_va: u64, size: u64) -> Option<(u64, u64)> {
    if gpu_va == 0 || size == 0 {
        return None;
    }
    let page_mask = BUFFER_SYNC_PAGE_SIZE - 1;
    let page_start = gpu_va & !page_mask;
    if page_start == 0 {
        return None;
    }
    let raw_end = gpu_va.checked_add(size)?;
    let page_end = raw_end.checked_next_multiple_of(BUFFER_SYNC_PAGE_SIZE)?;
    (page_end > page_start).then_some((page_start, page_end))
}

#[must_use]
pub(crate) fn raw_uma_span_limits(caps: &GpuCapabilities) -> (u64, u64) {
    let max_alloc = caps.limits.max_memory_allocation_size;
    let max_buf = caps
        .limits
        .max_buffer_size
        .unwrap_or(max_alloc)
        .min(max_alloc);
    let max_storage = u64::from(caps.limits.max_storage_buffer_range);
    let raw_budget = uma_image_chunk_budget_bytes(caps)
        .min(max_storage)
        .min(max_buf);
    let aligned_budget = (raw_budget & !(BUFFER_SYNC_PAGE_SIZE - 1)).max(BUFFER_SYNC_PAGE_SIZE);
    (aligned_budget.min(max_buf), max_buf)
}

#[must_use]
pub(crate) fn plan_raw_uma_heap_spans(
    mut readable: Vec<(u64, u64)>,
    existing_intervals: &[(u64, u64)],
    max_span_bytes: u64,
    max_buffer_size: u64,
) -> Vec<(u64, u64)> {
    if readable.is_empty() {
        return Vec::new();
    }
    readable.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut planned: Vec<(u64, u64)> = Vec::new();
    let mut cur: Option<(u64, u64, bool)> = None;
    for (page_start, page_end) in readable {
        if page_end <= page_start || page_end - page_start > max_buffer_size {
            continue;
        }
        let next_overlaps = overlaps_sorted(existing_intervals, page_start, page_end);
        match cur {
            None => {
                cur = Some((page_start, page_end, next_overlaps));
            }
            Some((cur_start, cur_end, cur_overlaps)) => {
                if page_end <= cur_end {
                    continue;
                }
                let can_merge = page_end - cur_start <= max_span_bytes
                    && (page_start < cur_end
                        || (page_start == cur_end && cur_overlaps == next_overlaps));
                if can_merge {
                    cur = Some((cur_start, page_end, cur_overlaps || next_overlaps));
                } else {
                    planned.push((cur_start, cur_end - cur_start));
                    cur = Some((page_start, page_end, next_overlaps));
                }
            }
        }
    }
    if let Some((cur_start, cur_end, _)) = cur {
        planned.push((cur_start, cur_end - cur_start));
    }
    planned
}

#[cfg(test)]
#[path = "tests_raw_uma_heap_pool.rs"]
mod tests;
