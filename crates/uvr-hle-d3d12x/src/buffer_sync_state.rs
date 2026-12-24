// SPDX-License-Identifier: MIT

#[path = "buffer_diverged_pages.rs"]
mod diverged;

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::BufferHandle;

pub(crate) use self::diverged::{
    DivergedPageRange, intersect_diverged_with_ranges, merge_diverged_ranges,
    snapshot_missing_guest_digests, subtract_diverged_ranges,
};
use crate::buffer_dirty_track::{
    ArmedPageSpan, RemappedPageSpan, is_page_remapped_since, overlaps_sorted,
    punch_out_armed_spans, update_remapped_spans,
};
use crate::buffer_page_sync::{BufferPageDigestCommit, coalesce_page_ranges, subtract_page_ranges};
use crate::state::evict_map_key;

type PageDigests = HashMap<u64, [u8; 32]>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BufferUnreadableCommit {
    pub(crate) buffer: BufferHandle,
    pub(crate) map_version: u64,
    pub(crate) start_page: u64,
    pub(crate) end_page: u64,
}

#[derive(Default)]
pub struct UnreadablePages {
    map_version: u64,
    pages: Vec<(u64, u64)>,
}

impl UnreadablePages {
    #[must_use]
    pub(crate) fn confirmed_at(&self, map_version: Option<u64>) -> &[(u64, u64)] {
        if map_version == Some(self.map_version) {
            &self.pages
        } else {
            &[]
        }
    }

    pub(crate) fn confirm(&mut self, map_version: u64, pages: impl Iterator<Item = (u64, u64)>) {
        if map_version < self.map_version {
            return;
        }
        if map_version > self.map_version {
            self.map_version = map_version;
            self.pages.clear();
        }
        self.pages.extend(pages);
        coalesce_page_ranges(&mut self.pages);
    }
}

#[derive(Default)]
pub struct BufferSyncState {
    pub dirty_generation: u64,
    pub remap_seq: u64,
    pub remapped_runs: Vec<RemappedPageSpan>,
    pub page_digests: Arc<PageDigests>,
    pub armed_runs: Arc<Vec<ArmedPageSpan>>,
    pub gpu_diverged_pages: Vec<DivergedPageRange>,
    pub global_va_clean_epoch: u64,
    pub global_va_clean_pages: Vec<(u64, u64)>,
    pub unreadable: UnreadablePages,
}

fn forget_pages(pages: &mut Vec<(u64, u64)>, forgotten: &[(u64, u64)]) {
    if !pages.is_empty() && !forgotten.is_empty() {
        *pages = subtract_page_ranges(pages, forgotten);
    }
}

fn evict_page_digests(digests: &mut Arc<PageDigests>, page_ranges: &[(u64, u64)]) {
    if digests.is_empty() || page_ranges.is_empty() {
        return;
    }
    let total_pages: u64 = page_ranges.iter().fold(0u64, |total, &(start, end)| {
        total.saturating_add(end.saturating_sub(start))
    });
    let digest_count = u64::try_from(digests.len()).unwrap_or(u64::MAX);
    let evicted: Vec<u64> = if total_pages <= digest_count {
        page_ranges
            .iter()
            .flat_map(|&(start, end)| start..end)
            .filter(|page| digests.contains_key(page))
            .collect()
    } else {
        digests
            .keys()
            .copied()
            .filter(|&page| overlaps_sorted(page_ranges, page, page.saturating_add(1)))
            .collect()
    };
    if !evicted.is_empty() {
        let digests = Arc::make_mut(digests);
        for page in &evicted {
            evict_map_key(digests, page);
        }
    }
}

impl BufferSyncState {
    fn advance_remap_seq(&mut self, page_ranges: &[(u64, u64)]) {
        if let Some(next_seq) = self.remap_seq.checked_add(1) {
            self.remap_seq = next_seq;
            update_remapped_spans(&mut self.remapped_runs, page_ranges, next_seq);
        } else {
            self.dirty_generation = self.dirty_generation.wrapping_add(1);
            self.remap_seq = 0;
            self.remapped_runs.clear();
            Arc::make_mut(&mut self.armed_runs).clear();
        }
    }

    pub(crate) fn invalidate_remapped_pages(
        &mut self,
        mapped: &[(u64, u64)],
        unmapped: &[(u64, u64)],
        dirty_tracker_active: bool,
        global_va_write_epoch: u64,
    ) {
        let mut remapped = [mapped, unmapped].concat();
        if remapped.is_empty() {
            return;
        }
        coalesce_page_ranges(&mut remapped);
        let diverged = intersect_diverged_with_ranges(&remapped, &self.gpu_diverged_pages);
        let global_va_diverged = if global_va_write_epoch == 0 {
            Vec::new()
        } else if self.global_va_clean_epoch < global_va_write_epoch
            || global_va_write_epoch == u64::MAX
        {
            remapped.clone()
        } else {
            subtract_page_ranges(&remapped, &self.global_va_clean_pages)
        };
        evict_page_digests(&mut self.page_digests, unmapped);
        evict_page_digests(&mut self.page_digests, &diverged);
        evict_page_digests(&mut self.page_digests, &global_va_diverged);
        subtract_diverged_ranges(&mut self.gpu_diverged_pages, &diverged);
        forget_pages(&mut self.global_va_clean_pages, unmapped);
        forget_pages(&mut self.unreadable.pages, &remapped);
        if !dirty_tracker_active
            && self
                .armed_runs
                .iter()
                .any(|armed| overlaps_sorted(&remapped, armed.start_page, armed.end_page))
        {
            punch_out_armed_spans(Arc::make_mut(&mut self.armed_runs), &remapped);
        }
        self.advance_remap_seq(&remapped);
    }

    pub(crate) fn record_gpu_written_pages(
        &mut self,
        page_ranges: &[(u64, u64)],
        write_seq: u64,
        missing_digests: &[(u64, [u8; 32])],
    ) {
        if !missing_digests.is_empty() {
            Arc::make_mut(&mut self.page_digests).extend(missing_digests.iter().copied());
        }
        self.mark_diverged_at(page_ranges, write_seq, true);
        self.advance_remap_seq(page_ranges);
    }

    pub(crate) fn commit_digest(&mut self, commit: &BufferPageDigestCommit) {
        let overtaken = self.dirty_generation != commit.dirty_generation
            || (self.remap_seq != commit.remap_seq
                && is_page_remapped_since(&self.remapped_runs, commit.page_idx, commit.remap_seq));
        if !overtaken {
            Arc::make_mut(&mut self.page_digests).extend([(commit.page_idx, commit.digest)]);
        } else if self.page_digests.contains_key(&commit.page_idx) {
            evict_map_key(Arc::make_mut(&mut self.page_digests), &commit.page_idx);
        }
    }

    pub(crate) fn mark_uploaded(
        &mut self,
        page_ranges: &[(u64, u64)],
        snapshot_global_va_epoch: u64,
    ) {
        subtract_diverged_ranges(&mut self.gpu_diverged_pages, page_ranges);
        if snapshot_global_va_epoch == 0 || page_ranges.is_empty() {
            return;
        }
        if snapshot_global_va_epoch > self.global_va_clean_epoch {
            self.global_va_clean_epoch = snapshot_global_va_epoch;
            self.global_va_clean_pages = page_ranges.to_vec();
        } else if snapshot_global_va_epoch == self.global_va_clean_epoch {
            self.global_va_clean_pages.extend_from_slice(page_ranges);
            coalesce_page_ranges(&mut self.global_va_clean_pages);
        }
    }

    pub(crate) fn mark_diverged(&mut self, page_ranges: &[(u64, u64)]) {
        merge_diverged_ranges(&mut self.gpu_diverged_pages, page_ranges, 0, false);
        forget_pages(&mut self.global_va_clean_pages, page_ranges);
    }

    pub(crate) fn mark_diverged_at(
        &mut self,
        page_ranges: &[(u64, u64)],
        write_seq: u64,
        definite: bool,
    ) {
        merge_diverged_ranges(
            &mut self.gpu_diverged_pages,
            page_ranges,
            write_seq,
            definite,
        );
        forget_pages(&mut self.global_va_clean_pages, page_ranges);
    }
}

#[cfg(test)]
#[path = "tests_uma_unreadable_holes.rs"]
mod hole_tests;
#[cfg(test)]
#[path = "tests_buffer_remap_digests.rs"]
mod remap_digest_tests;
