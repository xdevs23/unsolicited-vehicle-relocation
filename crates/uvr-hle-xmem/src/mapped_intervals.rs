// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_actor::PersistentMap;

use crate::arena::VirtualRegion;

pub(crate) type SharedRanges = Arc<[(u64, u64)]>;

struct IntervalSet {
    intervals: PersistentMap<u64, u64>,
    published: Option<SharedRanges>,
}

impl IntervalSet {
    const fn new() -> Self {
        Self {
            intervals: PersistentMap::new(),
            published: None,
        }
    }

    fn last_starting_at_or_before(&self, address: u64) -> Option<(u64, u64)> {
        self.intervals
            .range_from_floor(&address)
            .next()
            .filter(|&(&start, _)| start <= address)
            .map(|(&start, &end)| (start, end))
    }

    fn take_first_starting_within(&mut self, first: u64, last: u64) -> Option<(u64, u64)> {
        let start = self
            .intervals
            .range_from_floor(&first)
            .find(|&(&start, _)| start >= first)
            .filter(|&(&start, _)| start <= last)
            .map(|(&start, _)| start)?;
        let end = self.intervals.remove(&start)?;
        Some((start, end))
    }

    fn insert(&mut self, start: u64, end: u64) -> bool {
        if end <= start {
            return false;
        }
        let mut merged_start = start;
        let mut merged_end = end;
        if let Some((prev_start, prev_end)) = self.last_starting_at_or_before(start)
            && prev_end >= start
        {
            if prev_end >= end {
                return false;
            }
            merged_start = prev_start;
        }
        while let Some((_, absorbed_end)) =
            self.take_first_starting_within(merged_start, merged_end)
        {
            merged_end = merged_end.max(absorbed_end);
        }
        self.intervals.extend([(merged_start, merged_end)]);
        self.published = None;
        true
    }

    fn remove(&mut self, start: u64, end: u64) -> bool {
        if end <= start {
            return false;
        }
        let mut changed = false;
        if let Some((prev_start, prev_end)) = self.last_starting_at_or_before(start)
            && prev_start < start
            && prev_end > start
        {
            self.intervals.extend([(prev_start, start)]);
            if prev_end > end {
                self.intervals.extend([(end, prev_end)]);
            }
            changed = true;
        }
        while let Some((_, removed_end)) = self.take_first_starting_within(start, end - 1) {
            if removed_end > end {
                self.intervals.extend([(end, removed_end)]);
            }
            changed = true;
        }
        if changed {
            self.published = None;
        }
        changed
    }

    fn clear(&mut self) -> bool {
        if self.intervals.is_empty() {
            return false;
        }
        self.intervals.clear();
        self.published = None;
        true
    }

    fn snapshot(&mut self) -> SharedRanges {
        let intervals = &self.intervals;
        Arc::clone(self.published.get_or_insert_with(|| {
            intervals
                .iter()
                .map(|(&start, &end)| (start, end))
                .collect()
        }))
    }

    fn clone_persistent(&self) -> PersistentMap<u64, u64> {
        self.intervals.clone()
    }
}

pub(crate) struct MappedIntervalMap {
    mapped: IntervalSet,
    reserved: IntervalSet,
    version: u64,
}

impl MappedIntervalMap {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            mapped: IntervalSet::new(),
            reserved: IntervalSet::new(),
            version: 1,
        }
    }

    fn mark_changed(&mut self) {
        self.version = self.version.saturating_add(1);
    }

    pub(crate) fn insert(&mut self, start: u64, end: u64) {
        if self.mapped.insert(start, end) {
            self.mark_changed();
        }
    }

    pub(crate) fn remove(&mut self, start: u64, end: u64) {
        if self.mapped.remove(start, end) {
            self.mark_changed();
        }
    }

    pub(crate) fn insert_reserved(&mut self, start: u64, end: u64) {
        if self.reserved.insert(start, end) {
            self.mark_changed();
        }
    }

    pub(crate) fn remove_reserved(&mut self, start: u64, end: u64) {
        if self.reserved.remove(start, end) {
            self.mark_changed();
        }
    }

    pub(crate) fn clear(&mut self) {
        let mapped_changed = self.mapped.clear();
        let reserved_changed = self.reserved.clear();
        if mapped_changed || reserved_changed {
            self.mark_changed();
        }
    }

    pub(crate) fn mapped_persistent(&self) -> PersistentMap<u64, u64> {
        self.mapped.clone_persistent()
    }

    pub(crate) fn snapshot(&mut self) -> (u64, SharedRanges, SharedRanges) {
        (
            self.version,
            self.mapped.snapshot(),
            self.reserved.snapshot(),
        )
    }

    pub(crate) fn refresh_region_pages(
        &mut self,
        region: &VirtualRegion,
        start_idx: usize,
        end_idx: usize,
    ) {
        let mut idx = start_idx;
        while idx < end_idx {
            let readable = region.pages[idx].is_page_store_readable();
            let mut run_end = idx + 1;
            while run_end < end_idx && region.pages[run_end].is_page_store_readable() == readable {
                run_end += 1;
            }
            if let (Some(start), Some(end)) = (region.page_va(idx), region.page_va(run_end)) {
                if readable {
                    self.insert(start, end);
                } else {
                    self.remove(start, end);
                }
            }
            idx = run_end;
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::MappedIntervalMap;

    #[test]
    fn mapped_persistent_does_not_rebuild_published_interval_slices() {
        let mut intervals = MappedIntervalMap::new();
        intervals.insert_reserved(0x1000_0000, 0x2000_0000);
        intervals.insert(0x1000_0000, 0x1001_0000);
        assert!(intervals.mapped.published.is_none());
        assert!(intervals.reserved.published.is_none());

        let cloned = intervals.mapped_persistent();
        assert_eq!(cloned.get(&0x1000_0000), Some(&0x1001_0000));
        assert!(intervals.mapped.published.is_none());
        assert!(intervals.reserved.published.is_none());
    }
}
