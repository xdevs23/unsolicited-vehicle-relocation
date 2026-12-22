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
    pub(crate) fn resolve_span(&self, gpu_va: u64, size: u64) -> Option<RawUmaHeapSpan> {
        if gpu_va == 0 || size == 0 {
            return None;
        }
        let end = gpu_va.checked_add(size)?;
        if let Some((_, span)) = self.spans.range(..=gpu_va).next_back()
            && let Some(span_end) = span.base_va.checked_add(span.byte_size)
            && gpu_va >= span.base_va
            && end <= span_end
        {
            return Some(*span);
        }
        for span in &self.extra_spans {
            if gpu_va >= span.base_va
                && span
                    .base_va
                    .checked_add(span.byte_size)
                    .is_some_and(|span_end| end <= span_end)
            {
                return Some(*span);
            }
        }
        None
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
        if self.resolve(span.base_va, span.byte_size).is_some() {
            return false;
        }
        if !self.overlaps_any(span.base_va, end) {
            self.spans.extend([(span.base_va, span)]);
            return true;
        }
        self.extra_spans.push(span);
        true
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
        if let Some((_, span)) = self.spans.range(..start).next_back()
            && span.base_va.saturating_add(span.byte_size) > start
        {
            visit(span);
        }
        for (_, span) in self.spans.range(start..end) {
            visit(span);
        }
        for span in &self.extra_spans {
            if span.base_va < end && span.base_va.saturating_add(span.byte_size) > start {
                visit(span);
            }
        }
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
mod tests {
    use std::num::NonZeroU64;

    use super::{
        RawUmaHeapBufferPool, RawUmaHeapSpan, align_slice_to_pages, overlaps_sorted,
        plan_raw_uma_heap_spans,
    };
    use uvr_gfx_core::BufferHandle;

    fn test_buf(raw: u64) -> BufferHandle {
        let Some(nz) = NonZeroU64::new(raw) else {
            panic!("non-zero buffer handle required");
        };
        BufferHandle::new(nz)
    }

    #[test]
    fn align_splits_budget_preserves_oversized_and_separates_adjacent_existing_overlap() {
        assert_eq!(
            align_slice_to_pages(0x10_100, 256),
            Some((0x10_000, 0x11_000))
        );
        assert_eq!(
            align_slice_to_pages(0x10_F00, 512),
            Some((0x10_000, 0x12_000))
        );
        assert_eq!(
            align_slice_to_pages(0x10_000, 4096),
            Some((0x10_000, 0x11_000))
        );
        assert_eq!(align_slice_to_pages(0x500, 64), None);

        let existing = vec![(0x30_000, 0x32_000)];
        let ranges = vec![
            (0x10_000, 0x11_000),
            (0x11_000, 0x12_000),
            (0x12_000, 0x13_000),
            (0x13_000, 0x14_000),
            (0x2F_000, 0x31_000),
            (0x40_000, 0x45_000),
            (0x41_000, 0x42_000),
            (0x45_000, 0x46_000),
        ];
        let planned = plan_raw_uma_heap_spans(ranges, &existing, 0x2000, 0x10_0000);
        assert_eq!(
            planned,
            vec![
                (0x10_000, 0x2000),
                (0x12_000, 0x2000),
                (0x2F_000, 0x2000),
                (0x40_000, 0x5000),
                (0x45_000, 0x1000),
            ]
        );
    }

    #[test]
    fn overlapping_slices_stay_within_max_span_bytes_and_single_large_slice_stays_intact() {
        let max_span_bytes = 0x3000u64;
        let max_buffer_size = 0x10_0000u64;
        let ranges = vec![
            (0x10_000, 0x12_000),
            (0x11_000, 0x13_000),
            (0x12_000, 0x14_000),
            (0x13_000, 0x15_000),
            (0x40_000, 0x46_000),
            (0x41_000, 0x43_000),
            (0x45_000, 0x47_000),
            (0x60_000, 0x61_000),
            (0x60_000, 0x65_000),
            (0x200_000, 0x301_000),
        ];
        let planned = plan_raw_uma_heap_spans(ranges, &[], max_span_bytes, max_buffer_size);
        assert_eq!(
            planned,
            vec![
                (0x10_000, 0x3000),
                (0x12_000, 0x3000),
                (0x40_000, 0x6000),
                (0x45_000, 0x2000),
                (0x60_000, 0x5000),
            ]
        );
    }

    #[test]
    fn existing_intervals_includes_and_coalesces_extra_spans() {
        let mut pool = RawUmaHeapBufferPool::default();
        let span = |base_va, byte_size, raw| RawUmaHeapSpan {
            base_va,
            byte_size,
            buffer: test_buf(raw),
        };
        assert!(pool.try_insert(span(0x10_000, 0x4000, 1)));
        assert!(pool.try_insert(span(0x13_000, 0x3000, 2)));
        assert!(pool.try_insert(span(0x12_000, 0x6000, 3)));
        assert!(pool.try_insert(span(0x30_000, 0x2000, 4)));
        assert!(pool.try_insert(span(0x2F_000, 0x3000, 5)));

        let existing = pool.existing_intervals();
        assert_eq!(existing, vec![(0x10_000, 0x18_000), (0x2F_000, 0x32_000)]);
        assert!(overlaps_sorted(&existing, 0x16_000, 0x19_000));
        assert!(overlaps_sorted(&existing, 0x2E_000, 0x30_000));
        assert!(!overlaps_sorted(&existing, 0x18_000, 0x2F_000));
    }
}
