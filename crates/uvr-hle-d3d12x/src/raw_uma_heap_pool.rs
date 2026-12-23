// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{BufferHandle, GpuCapabilities};

use crate::buffer_dirty_track::overlaps_sorted;
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, coalesce_page_ranges};
use crate::uma_image_chunks::uma_image_chunk_budget_bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawUmaHeapSpan {
    pub base_va: u64,
    pub byte_size: u64,
    pub buffer: BufferHandle,
}

#[derive(Clone, Copy)]
struct PooledSpan {
    insert_order: u64,
    last_used_submit: u64,
    in_resource_heap: bool,
    span: RawUmaHeapSpan,
}

impl PooledSpan {
    const fn end(&self) -> u64 {
        self.span.base_va.saturating_add(self.span.byte_size)
    }

    const fn covers(&self, start: u64, end: u64) -> bool {
        start >= self.span.base_va && end <= self.end()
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
    max_extra_span_bytes: u64,
    next_insert_order: u64,
    submit_gen: u64,
    bound_only_bytes: u64,
}

impl RawUmaHeapBufferPool {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.spans.is_empty() && self.extra_spans.is_empty()
    }

    #[must_use]
    pub(crate) const fn bound_only_bytes(&self) -> u64 {
        self.bound_only_bytes
    }

    pub(crate) fn advance_submit_gen(&mut self) {
        self.submit_gen = self.submit_gen.saturating_add(1);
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
            .map(|(&k, pooled)| (pooled.insert_order, SpanLocator::Primary(k)));
        let max_bytes = self.max_extra_span_bytes;
        let extra = self
            .extra_spans
            .range(..(end, 0))
            .rev()
            .take_while(|(_, pooled)| pooled.span.base_va.saturating_add(max_bytes) > gpu_va)
            .filter(|(_, pooled)| pooled.covers(gpu_va, end))
            .map(|(&k, pooled)| (pooled.insert_order, SpanLocator::Extra(k)));
        primary
            .into_iter()
            .chain(extra)
            .min_by_key(|&(order, _)| order)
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
            .min_by_key(|pooled| pooled.insert_order)
            .map(|pooled| pooled.span)
    }

    pub(crate) fn resolve_and_touch_span(
        &mut self,
        gpu_va: u64,
        size: u64,
    ) -> Option<RawUmaHeapSpan> {
        let loc = self.find_covering_locator(gpu_va, size)?;
        let submit_gen = self.submit_gen;
        let pooled = self.get_mut_by_locator(loc)?;
        pooled.last_used_submit = submit_gen;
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
        }
        Some((span.buffer, gpu_va - span.base_va))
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
            last_used_submit: self.submit_gen,
            in_resource_heap,
            span,
        };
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

    pub(crate) fn remove_bound_only_overlapping(
        &mut self,
        sorted_ranges: &[(u64, u64)],
    ) -> Vec<BufferHandle> {
        if sorted_ranges.is_empty() || self.bound_only_bytes == 0 {
            return Vec::new();
        }
        let mut removed = Vec::new();
        let mut removed_bytes = 0u64;
        self.spans.retain(|_, pooled| {
            if !pooled.in_resource_heap
                && overlaps_sorted(sorted_ranges, pooled.span.base_va, pooled.end())
            {
                removed.push(pooled.span.buffer);
                removed_bytes = removed_bytes.saturating_add(pooled.span.byte_size);
                false
            } else {
                true
            }
        });
        let extra_before = self.extra_spans.len();
        self.extra_spans.retain(|_, pooled| {
            if !pooled.in_resource_heap
                && overlaps_sorted(sorted_ranges, pooled.span.base_va, pooled.end())
            {
                removed.push(pooled.span.buffer);
                removed_bytes = removed_bytes.saturating_add(pooled.span.byte_size);
                false
            } else {
                true
            }
        });
        if self.extra_spans.len() != extra_before {
            self.recompute_max_extra_span_bytes();
        }
        self.bound_only_bytes = self.bound_only_bytes.saturating_sub(removed_bytes);
        removed
    }

    pub(crate) fn evict_lru_bound_only(&mut self, max_bytes: u64) -> Vec<BufferHandle> {
        if self.bound_only_bytes <= max_bytes {
            return Vec::new();
        }
        let current_gen = self.submit_gen;
        let mut victims: Vec<(u64, u64, SpanLocator)> = self
            .spans
            .iter()
            .filter(|(_, p)| !p.in_resource_heap && p.last_used_submit < current_gen)
            .map(|(&k, p)| (p.last_used_submit, p.insert_order, SpanLocator::Primary(k)))
            .chain(
                self.extra_spans
                    .iter()
                    .filter(|(_, p)| !p.in_resource_heap && p.last_used_submit < current_gen)
                    .map(|(&k, p)| (p.last_used_submit, p.insert_order, SpanLocator::Extra(k))),
            )
            .collect();
        if victims.is_empty() {
            return Vec::new();
        }
        victims.sort_unstable_by_key(|&(used, order, _)| (used, order));
        let mut evicted = Vec::new();
        let mut removed_extra = false;
        for (_, _, loc) in victims {
            if self.bound_only_bytes <= max_bytes {
                break;
            }
            let removed = match loc {
                SpanLocator::Primary(k) => self.spans.remove(&k),
                SpanLocator::Extra(k) => {
                    removed_extra = true;
                    self.extra_spans.remove(&k)
                }
            };
            if let Some(pooled) = removed {
                self.bound_only_bytes = self.bound_only_bytes.saturating_sub(pooled.span.byte_size);
                evicted.push(pooled.span.buffer);
            }
        }
        if removed_extra {
            self.recompute_max_extra_span_bytes();
        }
        evicted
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
        self.max_extra_span_bytes = 0;
        std::mem::take(&mut self.spans)
            .into_values()
            .chain(std::mem::take(&mut self.extra_spans).into_values())
            .map(|pooled| pooled.span.buffer)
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
