// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use uvr_gfx_core::BufferHandle;

use super::{OverlappingSpanMeta, PooledSpan, RawUmaHeapBufferPool, RawUmaHeapSpan, SpanLocator};
use crate::buffer_dirty_track::intersect_sorted_ranges;
use crate::buffer_page_sync::{coalesce_page_ranges, subtract_page_ranges};
use crate::queue_page_mappings::PageMappingEvent;

pub(super) const RECENT_FRAME_WINDOW: u64 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BoundSpanCap {
    KeepRecentFrames {
        soft_cap_bytes: u64,
        vram_share_bytes: u64,
    },
    KeepCurrentSubmit,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RawSpanActivity {
    pub(crate) created: u64,
    pub(crate) evicted_lru: u64,
    pub(crate) evicted_unmap: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EvictionCacheKey {
    pub(crate) frame: u64,
    pub(crate) span_epoch: u64,
    pub(crate) eviction_state_epoch: u64,
    pub(crate) heap_topology_epoch: u64,
}

impl PooledSpan {
    fn is_recent(&self, frame: u64) -> bool {
        frame.saturating_sub(self.last_used_frame) < RECENT_FRAME_WINDOW
    }

    fn apply_mapping_event(&mut self, event: PageMappingEvent) {
        let bounds = [(self.span.base_va, self.end())];
        match event {
            PageMappingEvent::Unmapped(start, end) => {
                let overlap = intersect_sorted_ranges(&[(start, end)], &bounds);
                if !overlap.is_empty() {
                    self.unmapped.extend(overlap);
                    coalesce_page_ranges(&mut self.unmapped);
                }
            }
            PageMappingEvent::Mapped(start, end) => {
                if !self.unmapped.is_empty() {
                    self.unmapped = subtract_page_ranges(&self.unmapped, &[(start, end)]);
                }
            }
        }
    }

    fn is_fully_unmapped(&self) -> bool {
        self.unmapped == [(self.span.base_va, self.end())]
    }
}

impl RawUmaHeapBufferPool {
    pub(crate) fn take_activity(&mut self) -> RawSpanActivity {
        std::mem::take(&mut self.activity)
    }

    #[must_use]
    pub(crate) const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    fn located_spans(&self) -> impl Iterator<Item = (SpanLocator, &PooledSpan)> {
        self.spans
            .iter()
            .map(|(&key, pooled)| (SpanLocator::Primary(key), pooled))
            .chain(
                self.extra_spans
                    .iter()
                    .map(|(&key, pooled)| (SpanLocator::Extra(key), pooled)),
            )
    }

    pub(crate) fn note_heap_bound(&mut self, heap_handle: u64) -> bool {
        let frame = self.frame;
        let len_before = self.heap_bound_frames.len();
        self.heap_bound_frames
            .retain(|_, bound| frame.saturating_sub(*bound) < RECENT_FRAME_WINDOW);
        let pruned = self.heap_bound_frames.len() != len_before;
        let prev = self.heap_bound_frames.insert(heap_handle, frame);
        pruned || prev != Some(frame)
    }

    #[must_use]
    pub(crate) fn is_heap_recently_bound(&self, heap_handle: u64) -> bool {
        self.heap_bound_frames
            .get(&heap_handle)
            .is_some_and(|&bound| self.frame.saturating_sub(bound) < RECENT_FRAME_WINDOW)
    }

    #[must_use]
    pub(crate) fn largest_enclosing_span(&self, inner: &RawUmaHeapSpan) -> Option<RawUmaHeapSpan> {
        let end = inner.base_va.saturating_add(inner.byte_size);
        self.spans
            .range(..=inner.base_va)
            .next_back()
            .map(|(_, pooled)| pooled)
            .into_iter()
            .chain(self.extra_spans_reaching(inner.base_va, end))
            .filter(|pooled| {
                pooled.covers(inner.base_va, end) && pooled.span.byte_size > inner.byte_size
            })
            .max_by_key(|pooled| (pooled.span.byte_size, pooled.insert_order))
            .map(|pooled| pooled.span)
    }

    #[must_use]
    pub(crate) fn is_fruitless_eviction_cached(&self, key: EvictionCacheKey) -> bool {
        matches!(
            self.fruitless_eviction,
            Some((cached_key, blocked_submit))
                if cached_key == key
                    && blocked_submit.is_none_or(|blocked| self.submit_gen <= blocked)
        )
    }

    pub(crate) fn record_fruitless_eviction(
        &mut self,
        key: EvictionCacheKey,
        blocked_by_current_submit: bool,
    ) {
        let blocked = blocked_by_current_submit.then_some(self.submit_gen);
        self.fruitless_eviction = Some((key, blocked));
    }

    pub(crate) fn evict_unreferenced_heap_spans(
        &mut self,
        referenced: &HashSet<BufferHandle>,
        target_bytes: u64,
        mut can_evict: impl FnMut(BufferHandle) -> bool,
    ) -> (Vec<BufferHandle>, bool) {
        let submit_gen = self.submit_gen;
        let mut blocked_by_current_submit = false;
        let mut victims: Vec<(u64, u64, u64, SpanLocator)> = Vec::new();
        for (locator, pooled) in self.located_spans() {
            if !pooled.in_resource_heap
                || referenced.contains(&pooled.span.buffer)
                || !can_evict(pooled.span.buffer)
            {
                continue;
            }
            if pooled.last_used_submit >= submit_gen {
                blocked_by_current_submit = true;
                continue;
            }
            victims.push((
                pooled.last_used_submit,
                pooled.insert_order,
                pooled.span.byte_size,
                locator,
            ));
        }
        victims.sort_unstable_by_key(|&(used, order, ..)| (used, order));
        let mut remaining = self.resident_bytes;
        let mut evicted = Vec::new();
        for (_, _, bytes, locator) in victims {
            if remaining <= target_bytes {
                break;
            }
            remaining = remaining.saturating_sub(bytes);
            evicted.push(locator);
        }
        let mut removed = self.remove_spans(&evicted);
        self.activity.evicted_lru += u64::try_from(removed.len()).unwrap_or(u64::MAX);
        removed.extend(self.prune_pending_copies_for(&removed));
        (removed, blocked_by_current_submit)
    }

    fn remove_spans(&mut self, locators: &[SpanLocator]) -> Vec<BufferHandle> {
        let mut removed = Vec::with_capacity(locators.len());
        let extra_before = self.extra_spans.len();
        for &locator in locators {
            let pooled = match locator {
                SpanLocator::Primary(key) => self.spans.remove(&key),
                SpanLocator::Extra(key) => self.extra_spans.remove(&key),
            };
            if let Some(pooled) = pooled {
                let bytes = pooled.span.byte_size;
                if !pooled.in_resource_heap {
                    self.bound_only_bytes = self.bound_only_bytes.saturating_sub(bytes);
                }
                self.resident_bytes = self.resident_bytes.saturating_sub(bytes);
                crate::state::evict_map_key(&mut self.by_buffer, &pooled.span.buffer);
                removed.push(pooled.span.buffer);
            }
        }
        if !removed.is_empty() {
            self.span_epoch = self.span_epoch.wrapping_add(1);
            self.fruitless_eviction = None;
        }
        if self.extra_spans.len() != extra_before {
            self.recompute_max_extra_span_bytes();
        }
        removed
    }

    pub(crate) fn note_remapped(&mut self, events: &[PageMappingEvent]) -> Vec<BufferHandle> {
        if self.is_empty() || events.is_empty() {
            return Vec::new();
        }
        for &event in events {
            let (start, end) = event.range();
            if end <= start {
                continue;
            }
            if let Some((_, pooled)) = self.spans.range_mut(..start).next_back()
                && pooled.end() > start
            {
                pooled.apply_mapping_event(event);
            }
            for (_, pooled) in self.spans.range_mut(start..end) {
                pooled.apply_mapping_event(event);
            }
            let max_bytes = self.max_extra_span_bytes;
            for (_, pooled) in self.extra_spans.range_mut(..(end, 0)).rev() {
                if pooled.span.base_va.saturating_add(max_bytes) <= start {
                    break;
                }
                if pooled.end() > start {
                    pooled.apply_mapping_event(event);
                }
            }
        }
        let gone: Vec<SpanLocator> = self
            .located_spans()
            .filter(|(_, pooled)| pooled.is_fully_unmapped())
            .map(|(locator, _)| locator)
            .collect();
        let mut removed = self.remove_spans(&gone);
        self.activity.evicted_unmap += u64::try_from(removed.len()).unwrap_or(u64::MAX);
        removed.extend(self.prune_pending_copies_for(&removed));
        removed
    }

    pub(crate) fn evict_lru_bound_only(
        &mut self,
        cap: BoundSpanCap,
        mut is_pinned: impl FnMut(BufferHandle) -> bool,
    ) -> Vec<BufferHandle> {
        let (submit_gen, frame) = (self.submit_gen, self.frame);
        let min_target = match cap {
            BoundSpanCap::KeepRecentFrames {
                soft_cap_bytes,
                vram_share_bytes,
            } => soft_cap_bytes.min(vram_share_bytes),
            BoundSpanCap::KeepCurrentSubmit => 0,
        };
        if self.bound_only_bytes <= min_target {
            return Vec::new();
        }
        let mut pinned_bytes = 0u64;
        let mut victims: Vec<(bool, u64, u64, u64, SpanLocator)> = Vec::new();
        for (locator, pooled) in self.located_spans() {
            if pooled.in_resource_heap {
                continue;
            }
            if is_pinned(pooled.span.buffer) {
                pinned_bytes = pinned_bytes.saturating_add(pooled.span.byte_size);
                continue;
            }
            if pooled.last_used_submit < submit_gen {
                victims.push((
                    pooled.is_recent(frame),
                    pooled.last_used_submit,
                    pooled.insert_order,
                    pooled.span.byte_size,
                    locator,
                ));
            }
        }
        let unpinned_bytes = self.bound_only_bytes.saturating_sub(pinned_bytes);
        if unpinned_bytes <= min_target {
            return Vec::new();
        }
        victims.sort_unstable_by_key(|&(recent, used, order, ..)| (recent, used, order));
        let mut remaining = unpinned_bytes;
        let mut evicted = Vec::new();
        for (recent, _, _, bytes, locator) in victims {
            let cap_for_span = match cap {
                BoundSpanCap::KeepCurrentSubmit => 0,
                BoundSpanCap::KeepRecentFrames {
                    soft_cap_bytes,
                    vram_share_bytes,
                } => {
                    if recent {
                        vram_share_bytes
                    } else {
                        soft_cap_bytes.min(vram_share_bytes)
                    }
                }
            };
            if remaining > cap_for_span {
                remaining = remaining.saturating_sub(bytes);
                evicted.push(locator);
            }
        }
        let mut removed = self.remove_spans(&evicted);
        self.activity.evicted_lru += u64::try_from(removed.len()).unwrap_or(u64::MAX);
        removed.extend(self.prune_pending_copies_for(&removed));
        removed
    }

    pub(crate) fn note_gpu_write_seq(&mut self, buffer: BufferHandle, write_seq: u64) {
        if write_seq == 0 {
            return;
        }
        let Some(span) = self.by_buffer.get(&buffer).copied() else {
            return;
        };
        if let Some(pooled) = self.spans.get_mut(&span.base_va)
            && pooled.span.buffer == buffer
        {
            pooled.gpu_write_seq = pooled.gpu_write_seq.max(write_seq);
            return;
        }
        for (_, pooled) in self
            .extra_spans
            .range_mut((span.base_va, 0)..=(span.base_va, u64::MAX))
        {
            if pooled.span.buffer == buffer {
                pooled.gpu_write_seq = pooled.gpu_write_seq.max(write_seq);
                return;
            }
        }
    }

    pub(crate) fn sync_gpu_write_seq(&mut self, buffer: BufferHandle, write_seq: u64) {
        let Some(span) = self.by_buffer.get(&buffer).copied() else {
            return;
        };
        if let Some(pooled) = self.spans.get_mut(&span.base_va)
            && pooled.span.buffer == buffer
        {
            pooled.gpu_write_seq = write_seq;
            return;
        }
        for (_, pooled) in self
            .extra_spans
            .range_mut((span.base_va, 0)..=(span.base_va, u64::MAX))
        {
            if pooled.span.buffer == buffer {
                pooled.gpu_write_seq = write_seq;
                return;
            }
        }
    }

    #[must_use]
    pub(crate) fn overlapping_meta(&self, start: u64, end: u64) -> Vec<OverlappingSpanMeta> {
        if start >= end {
            return Vec::new();
        }
        let to_meta = |pooled: &PooledSpan| OverlappingSpanMeta {
            span: pooled.span,
            insert_order: pooled.insert_order,
            in_resource_heap: pooled.in_resource_heap,
            created_global_va_epoch: pooled.created_global_va_epoch,
            unmapped: pooled.unmapped.clone(),
        };
        let mut out = Vec::new();
        if let Some((_, pooled)) = self.spans.range(..start).next_back()
            && pooled.end() > start
        {
            out.push(to_meta(pooled));
        }
        for (_, pooled) in self.spans.range(start..end) {
            out.push(to_meta(pooled));
        }
        for pooled in self.extra_spans_reaching(start, end) {
            out.push(to_meta(pooled));
        }
        out
    }

    pub(crate) fn remove_by_buffers(&mut self, buffers: &[BufferHandle]) -> Vec<BufferHandle> {
        let mut locators = Vec::with_capacity(buffers.len());
        for &buffer in buffers {
            let Some(span) = self.by_buffer.get(&buffer).copied() else {
                continue;
            };
            if self
                .spans
                .get(&span.base_va)
                .is_some_and(|pooled| pooled.span.buffer == buffer)
            {
                locators.push(SpanLocator::Primary(span.base_va));
                continue;
            }
            if let Some((&key, _)) = self
                .extra_spans
                .range((span.base_va, 0)..=(span.base_va, u64::MAX))
                .find(|(_, pooled)| pooled.span.buffer == buffer)
            {
                locators.push(SpanLocator::Extra(key));
            }
        }
        self.remove_spans(&locators)
    }
}

#[cfg(test)]
#[path = "tests_raw_uma_heap_evict.rs"]
mod tests;
