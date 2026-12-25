// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::buffer_dirty_track::overlaps_sorted;
use crate::buffer_page_sync::coalesce_page_ranges;
use crate::state::evict_map_key;

pub(crate) type PageDigest = [u8; 32];
pub(crate) type PageDigestMap = HashMap<u64, PageDigest>;

#[derive(Debug, Default)]
struct PageRunSet {
    end_by_start: BTreeMap<u64, u64>,
}

impl PageRunSet {
    fn insert(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let mut merged = (start, end);
        if let Some((&prev_start, &prev_end)) = self.end_by_start.range(..=start).next_back()
            && prev_end >= start
        {
            if prev_end >= end {
                return;
            }
            merged.0 = prev_start;
        }
        while let Some((&next_start, _)) = self
            .end_by_start
            .range(merged.0.saturating_add(1)..=merged.1)
            .next()
        {
            if let Some(next_end) = self.end_by_start.remove(&next_start) {
                merged.1 = merged.1.max(next_end);
            }
        }
        self.end_by_start.extend([merged]);
    }

    fn remove(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        if let Some((&prev_start, &prev_end)) = self.end_by_start.range(..start).next_back()
            && prev_end > start
        {
            self.end_by_start.extend([(prev_start, start)]);
            if prev_end > end {
                self.end_by_start.extend([(end, prev_end)]);
            }
        }
        while let Some((&run_start, _)) = self.end_by_start.range(start..end).next() {
            if let Some(run_end) = self.end_by_start.remove(&run_start)
                && run_end > end
            {
                self.end_by_start.extend([(end, run_end)]);
            }
        }
    }

    fn push_gaps(&self, start: u64, end: u64, gaps: &mut Vec<(u64, u64)>) {
        let mut cursor = self
            .end_by_start
            .range(..=start)
            .next_back()
            .map_or(start, |(_, &run_end)| run_end.max(start));
        if cursor >= end {
            return;
        }
        for (&run_start, &run_end) in self.end_by_start.range(cursor..end) {
            if run_start > cursor {
                gaps.push((cursor, run_start));
            }
            cursor = run_end;
        }
        if cursor < end {
            gaps.push((cursor, end));
        }
    }
}

#[derive(Debug, Default)]
pub struct PageDigestTable {
    digests: Arc<PageDigestMap>,
    digested_runs: PageRunSet,
}

impl PageDigestTable {
    #[must_use]
    pub(crate) fn shared(&self) -> Arc<PageDigestMap> {
        Arc::clone(&self.digests)
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.digests.is_empty()
    }

    #[must_use]
    pub(crate) fn get(&self, page: u64) -> Option<PageDigest> {
        self.digests.get(&page).copied()
    }

    pub(crate) fn extend(&mut self, entries: impl IntoIterator<Item = (u64, PageDigest)>) {
        let mut entries = entries.into_iter().peekable();
        if entries.peek().is_none() {
            return;
        }
        let digests = Arc::make_mut(&mut self.digests);
        let mut run: Option<(u64, u64)> = None;
        for (page, digest) in entries {
            digests.extend([(page, digest)]);
            match &mut run {
                Some((_, end)) if *end == page => *end += 1,
                _ => {
                    if let Some((start, end)) = run.replace((page, page.saturating_add(1))) {
                        self.digested_runs.insert(start, end);
                    }
                }
            }
        }
        if let Some((start, end)) = run {
            self.digested_runs.insert(start, end);
        }
    }

    pub(crate) fn evict_page(&mut self, page: u64) {
        if self.digests.contains_key(&page) {
            evict_map_key(Arc::make_mut(&mut self.digests), &page);
            self.digested_runs.remove(page, page.saturating_add(1));
        }
    }

    pub(crate) fn evict_ranges(&mut self, page_ranges: &[(u64, u64)]) {
        if self.digests.is_empty() || page_ranges.is_empty() {
            return;
        }
        let mut normalized: Vec<(u64, u64)> = page_ranges
            .iter()
            .copied()
            .filter(|&(start, end)| start < end)
            .collect();
        if normalized.is_empty() {
            return;
        }
        coalesce_page_ranges(&mut normalized);
        let total_pages: u64 = normalized.iter().fold(0u64, |total, &(start, end)| {
            total.saturating_add(end - start)
        });
        let digest_count = u64::try_from(self.digests.len()).unwrap_or(u64::MAX);
        let evicted: Vec<u64> = if total_pages <= digest_count {
            normalized
                .iter()
                .flat_map(|&(start, end)| start..end)
                .filter(|page| self.digests.contains_key(page))
                .collect()
        } else {
            self.digests
                .keys()
                .copied()
                .filter(|&page| overlaps_sorted(&normalized, page, page.saturating_add(1)))
                .collect()
        };
        if evicted.is_empty() {
            return;
        }
        let digests = Arc::make_mut(&mut self.digests);
        for page in &evicted {
            evict_map_key(digests, page);
        }
        for &(start, end) in &normalized {
            self.digested_runs.remove(start, end);
        }
    }

    #[must_use]
    pub(crate) fn undigested_within(&self, page_ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let mut gaps = Vec::new();
        for &(start, end) in page_ranges {
            self.digested_runs.push_gaps(start, end, &mut gaps);
        }
        gaps
    }
}

#[cfg(test)]
#[path = "tests_page_digest_table.rs"]
mod tests;
