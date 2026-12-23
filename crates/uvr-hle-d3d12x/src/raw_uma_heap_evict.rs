// SPDX-License-Identifier: MIT

use uvr_gfx_core::BufferHandle;

use super::{PooledSpan, RawUmaHeapBufferPool, SpanLocator};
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

    fn remove_bound_only(&mut self, locators: &[SpanLocator]) -> Vec<BufferHandle> {
        let mut removed = Vec::with_capacity(locators.len());
        let extra_before = self.extra_spans.len();
        for &locator in locators {
            let pooled = match locator {
                SpanLocator::Primary(key) => self.spans.remove(&key),
                SpanLocator::Extra(key) => self.extra_spans.remove(&key),
            };
            if let Some(pooled) = pooled {
                let bytes = pooled.span.byte_size;
                self.bound_only_bytes = self.bound_only_bytes.saturating_sub(bytes);
                self.resident_bytes = self.resident_bytes.saturating_sub(bytes);
                removed.push(pooled.span.buffer);
            }
        }
        if self.extra_spans.len() != extra_before {
            self.recompute_max_extra_span_bytes();
        }
        removed
    }

    pub(crate) fn note_remapped(&mut self, events: &[PageMappingEvent]) -> Vec<BufferHandle> {
        if self.bound_only_bytes == 0 || events.is_empty() {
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
            .filter(|(_, pooled)| !pooled.in_resource_heap && pooled.is_fully_unmapped())
            .map(|(locator, _)| locator)
            .collect();
        let removed = self.remove_bound_only(&gone);
        self.activity.evicted_unmap += u64::try_from(removed.len()).unwrap_or(u64::MAX);
        removed
    }

    pub(crate) fn evict_lru_bound_only(&mut self, cap: BoundSpanCap) -> Vec<BufferHandle> {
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
        let mut victims: Vec<(bool, u64, u64, u64, SpanLocator)> = self
            .located_spans()
            .filter(|(_, pooled)| !pooled.in_resource_heap && pooled.last_used_submit < submit_gen)
            .map(|(locator, pooled)| {
                (
                    pooled.is_recent(frame),
                    pooled.last_used_submit,
                    pooled.insert_order,
                    pooled.span.byte_size,
                    locator,
                )
            })
            .collect();
        victims.sort_unstable_by_key(|&(recent, used, order, ..)| (recent, used, order));
        let mut remaining = self.bound_only_bytes;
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
        let removed = self.remove_bound_only(&evicted);
        self.activity.evicted_lru += u64::try_from(removed.len()).unwrap_or(u64::MAX);
        removed
    }
}

#[cfg(test)]
#[path = "tests_raw_uma_heap_evict.rs"]
mod tests;
