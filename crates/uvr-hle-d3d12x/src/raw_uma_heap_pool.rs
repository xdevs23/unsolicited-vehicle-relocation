// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{BufferHandle, GpuCapabilities};

use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, coalesce_page_ranges};
use crate::uma_image_chunks::uma_image_chunk_budget_bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawUmaHeapSpan {
    pub base_va: u64,
    pub byte_size: u64,
    pub buffer: BufferHandle,
}

#[derive(Default)]
pub(crate) struct RawUmaHeapBufferPool {
    spans: BTreeMap<u64, RawUmaHeapSpan>,
    extra_spans: Vec<RawUmaHeapSpan>,
}

impl RawUmaHeapBufferPool {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.spans.is_empty() && self.extra_spans.is_empty()
    }

    #[must_use]
    pub(crate) fn resolve(&self, gpu_va: u64, size: u64) -> Option<(BufferHandle, u64)> {
        if gpu_va == 0 || size == 0 {
            return None;
        }
        let end = gpu_va.checked_add(size)?;
        if let Some((_, span)) = self.spans.range(..=gpu_va).next_back()
            && let Some(span_end) = span.base_va.checked_add(span.byte_size)
            && gpu_va >= span.base_va
            && end <= span_end
        {
            return Some((span.buffer, gpu_va - span.base_va));
        }
        for span in &self.extra_spans {
            if gpu_va >= span.base_va
                && span
                    .base_va
                    .checked_add(span.byte_size)
                    .is_some_and(|span_end| end <= span_end)
            {
                return Some((span.buffer, gpu_va - span.base_va));
            }
        }
        None
    }

    #[must_use]
    pub(crate) fn overlaps_any(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        self.spans
            .range(..end)
            .next_back()
            .is_some_and(|(_, span)| span.base_va.saturating_add(span.byte_size) > start)
    }

    pub(crate) fn try_insert(&mut self, span: RawUmaHeapSpan) -> bool {
        if span.base_va == 0
            || !span.base_va.is_multiple_of(BUFFER_SYNC_PAGE_SIZE)
            || span.byte_size == 0
        {
            return false;
        }
        let Some(end) = span.base_va.checked_add(span.byte_size) else {
            return false;
        };
        if !self.overlaps_any(span.base_va, end) {
            self.spans.extend([(span.base_va, span)]);
            return true;
        }
        if self.resolve(span.base_va, span.byte_size).is_some() {
            return false;
        }
        self.extra_spans.push(span);
        true
    }

    pub(crate) fn spans(&self) -> impl Iterator<Item = &RawUmaHeapSpan> {
        self.spans.values().chain(self.extra_spans.iter())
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
        std::mem::take(&mut self.spans)
            .into_values()
            .chain(std::mem::take(&mut self.extra_spans))
            .map(|span| span.buffer)
            .collect()
    }
}

#[must_use]
pub(crate) fn intervals_overlap_any(existing: &[(u64, u64)], start: u64, end: u64) -> bool {
    if start >= end {
        return false;
    }
    let idx = existing.partition_point(|&(base, _)| base < end);
    idx > 0 && existing[idx - 1].1 > start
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
pub(crate) fn coalesce_page_spans(
    readable_page_ranges: &mut [(u64, u64)],
    existing: &[(u64, u64)],
    max_span_bytes: u64,
    max_buffer_size: u64,
) -> Vec<(u64, u64)> {
    if readable_page_ranges.is_empty() {
        return Vec::new();
    }
    readable_page_ranges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut planned: Vec<(u64, u64)> = Vec::new();
    let mut cur: Option<(u64, u64)> = None;
    for &(page_start, page_end) in readable_page_ranges.iter() {
        if page_end <= page_start
            || page_end - page_start > max_buffer_size
            || intervals_overlap_any(existing, page_start, page_end)
        {
            continue;
        }
        match cur {
            None => {
                cur = Some((page_start, page_end));
            }
            Some((cur_start, cur_end)) => {
                if page_end <= cur_end {
                    continue;
                }
                let new_end = cur_end.max(page_end);
                if page_start <= cur_end
                    && new_end - cur_start <= max_span_bytes
                    && !intervals_overlap_any(existing, cur_start, new_end)
                {
                    cur = Some((cur_start, new_end));
                } else {
                    planned.push((cur_start, cur_end - cur_start));
                    cur = Some((page_start, page_end));
                }
            }
        }
    }
    if let Some((cur_start, cur_end)) = cur {
        planned.push((cur_start, cur_end - cur_start));
    }
    planned
}
