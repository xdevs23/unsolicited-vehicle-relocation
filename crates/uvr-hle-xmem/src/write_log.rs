// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::arena::{PageState, XMemArena};

const EXTERNAL_WRITE_LOG_CAPACITY: usize = 65_536;

pub(crate) fn coalesce_va_ranges(ranges: &mut Vec<(u64, u64)>) {
    ranges.retain(|&(start, end)| end > start);
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut write_idx = 0usize;
    for read_idx in 1..ranges.len() {
        let (start, end) = ranges[read_idx];
        let (_, cur_end) = &mut ranges[write_idx];
        if start <= *cur_end {
            *cur_end = (*cur_end).max(end);
        } else {
            write_idx += 1;
            ranges[write_idx] = (start, end);
        }
    }
    ranges.truncate(write_idx + 1);
}

pub(crate) struct ExternalWriteLog {
    cursor: u64,
    min_retained_cursor: u64,
    folded_up_to_cursor: u64,
    entries: VecDeque<(u64, u64, u64)>,
    open_batches: usize,
    batched_ranges: Vec<(u64, u64)>,
}

impl ExternalWriteLog {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            cursor: 0,
            min_retained_cursor: 0,
            folded_up_to_cursor: 0,
            entries: VecDeque::new(),
            open_batches: 0,
            batched_ranges: Vec::new(),
        }
    }

    #[must_use]
    pub(crate) const fn cursor(&self) -> u64 {
        self.cursor
    }

    pub(crate) const fn begin_batch(&mut self) {
        self.open_batches = self.open_batches.saturating_add(1);
    }

    pub(crate) fn finish_batch(&mut self) {
        self.open_batches = self.open_batches.saturating_sub(1);
        if self.open_batches == 0 {
            let ranges = std::mem::take(&mut self.batched_ranges);
            self.append_coalesced(ranges);
        }
    }

    pub(crate) fn record_ranges(&mut self, raw_ranges: &[(u64, u64)]) {
        if self.open_batches > 0 {
            self.batched_ranges.extend_from_slice(raw_ranges);
        } else {
            self.append_coalesced(raw_ranges.to_vec());
        }
    }

    fn append_coalesced(&mut self, mut merged: Vec<(u64, u64)>) {
        coalesce_va_ranges(&mut merged);
        if merged.is_empty() {
            return;
        }
        let next_cursor = self.cursor.wrapping_add(1);
        if next_cursor == 0 {
            self.entries.clear();
            self.cursor = 1;
            self.min_retained_cursor = 1;
            self.folded_up_to_cursor = 1;
            return;
        }
        let previous_cursor = self.cursor;
        self.cursor = next_cursor;
        if self.entries.len().saturating_add(merged.len()) > EXTERNAL_WRITE_LOG_CAPACITY {
            self.fold_entries_into_cursor(previous_cursor);
            if self.entries.len() > EXTERNAL_WRITE_LOG_CAPACITY / 2 {
                self.evict_oldest_cursor();
            }
        }
        self.entries.extend(
            merged
                .into_iter()
                .map(|(start, end)| (next_cursor, start, end)),
        );
        while self.entries.len() > EXTERNAL_WRITE_LOG_CAPACITY {
            self.evict_oldest_cursor();
        }
    }

    fn fold_entries_into_cursor(&mut self, cursor: u64) {
        self.folded_up_to_cursor = self.folded_up_to_cursor.max(cursor);
        let mut folded: Vec<(u64, u64)> = self
            .entries
            .drain(..)
            .map(|(_, start, end)| (start, end))
            .collect();
        coalesce_va_ranges(&mut folded);
        self.entries
            .extend(folded.into_iter().map(|(start, end)| (cursor, start, end)));
    }

    fn evict_oldest_cursor(&mut self) {
        let Some(&(evicted_cursor, _, _)) = self.entries.front() else {
            return;
        };
        self.min_retained_cursor = self.min_retained_cursor.max(evicted_cursor);
        let evicted = self
            .entries
            .partition_point(|&(cursor, _, _)| cursor <= evicted_cursor);
        drop(self.entries.drain(..evicted));
    }

    #[must_use]
    pub(crate) fn ranges_since(&self, since_cursor: u64) -> (u64, Option<Vec<(u64, u64)>>) {
        self.ranges_between(since_cursor, self.cursor)
    }

    #[must_use]
    pub(crate) fn ranges_between(
        &self,
        since_cursor: u64,
        up_to_cursor: u64,
    ) -> (u64, Option<Vec<(u64, u64)>>) {
        if up_to_cursor > self.cursor || since_cursor > self.cursor {
            return (up_to_cursor.min(self.cursor), None);
        }
        if since_cursor >= up_to_cursor {
            return (up_to_cursor, Some(Vec::new()));
        }
        if since_cursor < self.min_retained_cursor || up_to_cursor < self.folded_up_to_cursor {
            return (up_to_cursor, None);
        }
        let first_newer = self
            .entries
            .partition_point(|&(entry_cursor, _, _)| entry_cursor <= since_cursor);
        let end_idx = self
            .entries
            .partition_point(|&(entry_cursor, _, _)| entry_cursor <= up_to_cursor);
        let mut ranges: Vec<(u64, u64)> = self
            .entries
            .range(first_newer..end_idx)
            .map(|&(_, start, end)| (start, end))
            .collect();
        coalesce_va_ranges(&mut ranges);
        (up_to_cursor, Some(ranges))
    }
}

pub(crate) struct MappedPfnIndex {
    pfn_to_vas: BTreeMap<u64, Vec<(u64, u64)>>,
    aliased_pfns: BTreeSet<u64>,
    aliased_gen: u64,
    cached_aliased_ranges: Option<Vec<(u64, u64)>>,
}

impl MappedPfnIndex {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            pfn_to_vas: BTreeMap::new(),
            aliased_pfns: BTreeSet::new(),
            aliased_gen: 1,
            cached_aliased_ranges: None,
        }
    }

    fn bump_aliased_gen(&mut self) {
        self.aliased_gen = self.aliased_gen.wrapping_add(1).max(1);
        self.cached_aliased_ranges = None;
    }

    #[must_use]
    pub(crate) fn has_aliases(&self) -> bool {
        !self.aliased_pfns.is_empty()
    }

    pub(crate) fn add(&mut self, pfn: u64, page_va: u64, step: u64) -> Option<Vec<(u64, u64)>> {
        let mut step_changed_on_aliased = false;
        let mut aliased_ranges = None;
        {
            let list = self.pfn_to_vas.entry(pfn).or_default();
            if let Some(existing) = list.iter_mut().find(|(va, _)| *va == page_va) {
                if existing.1 != step {
                    existing.1 = step;
                    step_changed_on_aliased = list.len() > 1;
                }
            } else {
                let prev_len = list.len();
                list.push((page_va, step));
                if prev_len == 1 {
                    let inserted = self.aliased_pfns.insert(pfn);
                    debug_assert!(inserted);
                }
                if prev_len >= 1 {
                    let ranges = list
                        .iter()
                        .filter_map(|&(va, s)| va.checked_add(s).map(|end| (va, end)))
                        .collect();
                    aliased_ranges = Some(ranges);
                }
            }
        }
        if step_changed_on_aliased || aliased_ranges.is_some() {
            self.bump_aliased_gen();
        }
        aliased_ranges
    }

    pub(crate) fn remove(&mut self, pfn: u64, page_va: u64) -> Option<Vec<(u64, u64)>> {
        let mut removed_from_aliased = false;
        let remaining_if_was_aliased = {
            let list = self.pfn_to_vas.get_mut(&pfn)?;
            let was_aliased = list.len() > 1;
            let prev_len = list.len();
            list.retain(|&(va, _)| va != page_va);
            if list.len() == prev_len {
                return None;
            }
            let remaining = if was_aliased {
                removed_from_aliased = true;
                let ranges = list
                    .iter()
                    .filter_map(|&(va, s)| va.checked_add(s).map(|end| (va, end)))
                    .collect();
                Some(ranges)
            } else {
                None
            };
            let now_aliased = list.len() > 1;
            let is_empty = list.is_empty();
            if !now_aliased && was_aliased {
                let removed_alias = self.aliased_pfns.remove(&pfn);
                debug_assert!(removed_alias);
            }
            if is_empty {
                let removed = self.pfn_to_vas.remove(&pfn);
                debug_assert!(removed.is_some());
            }
            remaining
        };
        if removed_from_aliased {
            self.bump_aliased_gen();
        }
        remaining_if_was_aliased
    }

    pub(crate) fn clear(&mut self) {
        self.pfn_to_vas.clear();
        self.aliased_pfns.clear();
        self.bump_aliased_gen();
    }

    #[must_use]
    pub(crate) fn vas_for(&self, pfn: u64) -> &[(u64, u64)] {
        self.pfn_to_vas.get(&pfn).map_or(&[], Vec::as_slice)
    }

    fn compute_aliased_virtual_ranges(&self) -> Vec<(u64, u64)> {
        if self.aliased_pfns.is_empty() {
            return Vec::new();
        }
        let mut ranges = Vec::new();
        for &pfn in &self.aliased_pfns {
            if let Some(list) = self.pfn_to_vas.get(&pfn) {
                for &(va, step) in list {
                    if let Some(end) = va.checked_add(step) {
                        ranges.push((va, end));
                    }
                }
            }
        }
        coalesce_va_ranges(&mut ranges);
        ranges
    }

    #[must_use]
    pub(crate) fn aliased_virtual_ranges(&self) -> Vec<(u64, u64)> {
        if let Some(cached) = &self.cached_aliased_ranges {
            return cached.clone();
        }
        self.compute_aliased_virtual_ranges()
    }

    #[must_use]
    pub(crate) fn aliased_virtual_ranges_versioned(
        &mut self,
        since_gen: u64,
    ) -> (u64, Option<Vec<(u64, u64)>>) {
        if since_gen == self.aliased_gen && since_gen != 0 {
            return (self.aliased_gen, None);
        }
        let ranges = if let Some(cached) = &self.cached_aliased_ranges {
            cached.clone()
        } else {
            let computed = self.compute_aliased_virtual_ranges();
            self.cached_aliased_ranges = Some(computed.clone());
            computed
        };
        (self.aliased_gen, Some(ranges))
    }
}

impl XMemArena {
    pub(crate) fn track_mapped_pfn(&mut self, pfn: u64, page_va: u64, step: u64) {
        if let Some(aliased) = self.mapped_pfn_index.add(pfn, page_va, step) {
            self.external_write_log.record_ranges(&aliased);
        }
        if let Some(target) = self.slabs.io_target_for_mapped(pfn) {
            self.file_pages.track(page_va, step, target);
        }
    }

    pub(crate) fn untrack_mapped_pfn(&mut self, pfn: u64, page_va: u64) {
        if let Some(remaining) = self.mapped_pfn_index.remove(pfn, page_va) {
            self.external_write_log.record_ranges(&remaining);
        }
        self.file_pages.untrack(page_va);
    }

    pub(crate) fn update_mapped_pfn_index(
        &mut self,
        page_va: u64,
        step: u64,
        previous: PageState,
        next: PageState,
    ) {
        if let PageState::MappedPhysical { pfn: old_pfn, .. } = previous {
            self.untrack_mapped_pfn(old_pfn, page_va);
        }
        if let PageState::MappedPhysical { pfn: new_pfn, .. } = next {
            self.track_mapped_pfn(new_pfn, page_va, step);
        }
    }

    pub(crate) fn with_write_log_batch<T>(&mut self, update: impl FnOnce(&mut Self) -> T) -> T {
        self.external_write_log.begin_batch();
        let outcome = update(self);
        self.external_write_log.finish_batch();
        outcome
    }

    pub(crate) fn record_virtual_write_ranges(&mut self, ranges: &[(u64, u64)]) {
        self.external_write_log.record_ranges(ranges);
    }

    pub(crate) fn record_physical_page_writes(
        &mut self,
        pfns: &[u64],
        first_page_offset: usize,
        byte_len: usize,
    ) {
        if byte_len == 0 || pfns.is_empty() {
            return;
        }
        let tile_bytes = crate::abi::PageGranule::Size64KiB.bytes();
        let Ok(page_bytes) = usize::try_from(tile_bytes) else {
            return;
        };
        let mut cursor = 0usize;
        let mut written_ranges = Vec::new();
        for (idx, &pfn) in pfns.iter().enumerate() {
            if cursor >= byte_len {
                break;
            }
            let in_page_offset = if idx == 0 { first_page_offset } else { 0 };
            let Some(page_avail) = page_bytes.checked_sub(in_page_offset) else {
                break;
            };
            let chunk_len = page_avail.min(byte_len - cursor);
            if let Some((base_pfn, sub_offset)) = self.slabs.locate_pfn_tile(pfn)
                && chunk_len > 0
                && let Ok(in_page_u64) = u64::try_from(in_page_offset)
                && let Ok(chunk_u64) = u64::try_from(chunk_len)
                && let Some(rel_off) = sub_offset.checked_add(in_page_u64)
            {
                for &(page_va, _) in self.mapped_pfn_index.vas_for(base_pfn) {
                    if let Some(va_start) = page_va.checked_add(rel_off)
                        && let Some(va_end) = va_start.checked_add(chunk_u64)
                    {
                        written_ranges.push((va_start, va_end));
                    }
                }
            }
            cursor += chunk_len;
        }
        self.external_write_log.record_ranges(&written_ranges);
    }

    #[must_use]
    pub(crate) fn written_virtual_ranges_since(
        &self,
        cursor: u64,
    ) -> (u64, Option<Vec<(u64, u64)>>) {
        self.external_write_log.ranges_since(cursor)
    }

    #[must_use]
    pub(crate) fn written_virtual_ranges_between(
        &self,
        since_cursor: u64,
        up_to_cursor: u64,
    ) -> (u64, Option<Vec<(u64, u64)>>) {
        self.external_write_log
            .ranges_between(since_cursor, up_to_cursor)
    }

    #[must_use]
    pub(crate) fn aliased_virtual_ranges(&self) -> Vec<(u64, u64)> {
        self.mapped_pfn_index.aliased_virtual_ranges()
    }

    #[must_use]
    pub(crate) fn aliased_virtual_ranges_versioned(
        &mut self,
        since_gen: u64,
    ) -> (u64, Option<Vec<(u64, u64)>>) {
        self.mapped_pfn_index
            .aliased_virtual_ranges_versioned(since_gen)
    }

    #[must_use]
    pub(crate) fn expand_aliased_dirty_ranges(
        &self,
        dirty_va_ranges: &[(u64, u64)],
    ) -> Vec<(u64, u64)> {
        if !self.mapped_pfn_index.has_aliases() || dirty_va_ranges.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &(start, end) in dirty_va_ranges {
            if end <= start {
                continue;
            }
            let scan_from = self
                .regions
                .range(..=start)
                .next_back()
                .and_then(|(&base, region)| (region.end() > start).then_some(base))
                .unwrap_or(start);
            for (_, region) in self.regions.range(scan_from..end) {
                let base = region.base();
                let reg_end = region.end();
                let ov_start = start.max(base);
                let ov_end = end.min(reg_end);
                if ov_end <= ov_start || region.step_bytes == 0 {
                    continue;
                }
                let step = region.step_bytes;
                let Ok(first_idx) = usize::try_from((ov_start - base) / step) else {
                    continue;
                };
                let end_idx = usize::try_from((ov_end - base).div_ceil(step))
                    .unwrap_or(region.pages.len())
                    .min(region.pages.len());
                for page in &region.pages[first_idx.min(end_idx)..end_idx] {
                    if let PageState::MappedPhysical { pfn, .. } = *page {
                        let vas = self.mapped_pfn_index.vas_for(pfn);
                        if vas.len() > 1 {
                            for &(va, va_step) in vas {
                                if let Some(va_end) = va.checked_add(va_step) {
                                    out.push((va, va_end));
                                }
                            }
                        }
                    }
                }
            }
        }
        coalesce_va_ranges(&mut out);
        out
    }
}

#[cfg(test)]
#[path = "write_log_tests.rs"]
mod tests;
