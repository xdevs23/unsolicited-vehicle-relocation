// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::arena::{PageState, XMemArena};

const EXTERNAL_WRITE_LOG_CAPACITY: usize = 8192;

fn coalesce_va_ranges(ranges: &mut Vec<(u64, u64)>) {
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
    entries: VecDeque<(u64, u64, u64)>,
}

impl ExternalWriteLog {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            cursor: 0,
            min_retained_cursor: 0,
            entries: VecDeque::new(),
        }
    }

    pub(crate) fn record_ranges(&mut self, raw_ranges: &[(u64, u64)]) {
        let mut merged = raw_ranges.to_vec();
        coalesce_va_ranges(&mut merged);
        if merged.is_empty() {
            return;
        }
        let next_cursor = self.cursor.wrapping_add(1);
        if next_cursor == 0 {
            self.entries.clear();
            self.cursor = 1;
            self.min_retained_cursor = 1;
            return;
        }
        self.cursor = next_cursor;
        for (start, end) in merged {
            if self.entries.len() >= EXTERNAL_WRITE_LOG_CAPACITY
                && let Some((evicted_cursor, _, _)) = self.entries.pop_front()
            {
                self.min_retained_cursor = self.min_retained_cursor.max(evicted_cursor);
            }
            self.entries.push_back((next_cursor, start, end));
        }
    }

    #[must_use]
    pub(crate) fn ranges_since(&self, since_cursor: u64) -> (u64, Option<Vec<(u64, u64)>>) {
        if since_cursor == self.cursor {
            return (self.cursor, Some(Vec::new()));
        }
        if since_cursor > self.cursor || since_cursor < self.min_retained_cursor {
            return (self.cursor, None);
        }
        let mut ranges = Vec::new();
        for &(entry_cursor, start, end) in &self.entries {
            if entry_cursor > since_cursor {
                ranges.push((start, end));
            }
        }
        coalesce_va_ranges(&mut ranges);
        (self.cursor, Some(ranges))
    }
}

pub(crate) struct MappedPfnIndex {
    pfn_to_vas: BTreeMap<u64, Vec<(u64, u64)>>,
    aliased_pfns: BTreeSet<u64>,
}

impl MappedPfnIndex {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            pfn_to_vas: BTreeMap::new(),
            aliased_pfns: BTreeSet::new(),
        }
    }

    pub(crate) fn add(&mut self, pfn: u64, page_va: u64, step: u64) -> Option<Vec<(u64, u64)>> {
        let list = self.pfn_to_vas.entry(pfn).or_default();
        if let Some(existing) = list.iter_mut().find(|(va, _)| *va == page_va) {
            existing.1 = step;
            return None;
        }
        let prev_len = list.len();
        list.push((page_va, step));
        if prev_len == 1 {
            let inserted = self.aliased_pfns.insert(pfn);
            debug_assert!(inserted);
            let ranges = list
                .iter()
                .filter_map(|&(va, s)| va.checked_add(s).map(|end| (va, end)))
                .collect();
            return Some(ranges);
        }
        None
    }

    pub(crate) fn remove(&mut self, pfn: u64, page_va: u64) -> Option<Vec<(u64, u64)>> {
        let list = self.pfn_to_vas.get_mut(&pfn)?;
        let was_aliased = list.len() > 1;
        list.retain(|&(va, _)| va != page_va);
        let remaining_if_was_aliased = if was_aliased {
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
        remaining_if_was_aliased
    }

    pub(crate) fn clear(&mut self) {
        self.pfn_to_vas.clear();
        self.aliased_pfns.clear();
    }

    #[must_use]
    pub(crate) fn vas_for(&self, pfn: u64) -> &[(u64, u64)] {
        self.pfn_to_vas.get(&pfn).map_or(&[], Vec::as_slice)
    }

    #[must_use]
    pub(crate) fn aliased_virtual_ranges(&self) -> Vec<(u64, u64)> {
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
}

impl XMemArena {
    pub(crate) fn track_mapped_pfn(&mut self, pfn: u64, page_va: u64, step: u64) {
        if let Some(aliased) = self.mapped_pfn_index.add(pfn, page_va, step) {
            self.external_write_log.record_ranges(&aliased);
        }
    }

    pub(crate) fn untrack_mapped_pfn(&mut self, pfn: u64, page_va: u64) {
        if let Some(remaining) = self.mapped_pfn_index.remove(pfn, page_va) {
            self.external_write_log.record_ranges(&remaining);
        }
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
    pub(crate) fn aliased_virtual_ranges(&self) -> Vec<(u64, u64)> {
        self.mapped_pfn_index.aliased_virtual_ranges()
    }
}
