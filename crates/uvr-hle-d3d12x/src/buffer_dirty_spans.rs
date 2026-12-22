// SPDX-License-Identifier: MIT

use std::cmp::Ordering;

use uvr_gfx_core::BufferHandle;

use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, BufferPageDigestCommit, coalesce_page_ranges,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArmedPageSpan {
    pub start_page: u64,
    pub end_page: u64,
    pub synced_epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferArmedCommit {
    pub buffer: BufferHandle,
    pub dirty_generation: u64,
    pub start_page: u64,
    pub end_page: u64,
    pub synced_epoch: u64,
}

#[derive(Default)]
pub(crate) struct BufferSyncCommits {
    pub digests: Vec<BufferPageDigestCommit>,
    pub armed: Vec<BufferArmedCommit>,
}

impl BufferSyncCommits {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.digests.is_empty() && self.armed.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RunCoverage {
    Unarmed {
        start_page: u64,
        end_page: u64,
    },
    Armed {
        start_page: u64,
        end_page: u64,
        synced_epoch: u64,
    },
}

pub(crate) fn update_armed_spans(
    spans: &mut Vec<ArmedPageSpan>,
    start_page: u64,
    end_page: u64,
    synced_epoch: u64,
) {
    if end_page <= start_page {
        return;
    }
    let mut updated = Vec::with_capacity(spans.len() + 2);
    let mut inserted = false;
    let push_merged = |out: &mut Vec<ArmedPageSpan>, next: ArmedPageSpan| {
        if next.end_page <= next.start_page {
            return;
        }
        if let Some(last) = out.last_mut()
            && last.end_page == next.start_page
            && last.synced_epoch == next.synced_epoch
        {
            last.end_page = next.end_page;
            return;
        }
        out.push(next);
    };
    let new_span = ArmedPageSpan {
        start_page,
        end_page,
        synced_epoch,
    };
    for &span in spans.iter() {
        if span.end_page <= start_page {
            push_merged(&mut updated, span);
            continue;
        }
        if span.start_page >= end_page {
            if !inserted {
                push_merged(&mut updated, new_span);
                inserted = true;
            }
            push_merged(&mut updated, span);
            continue;
        }
        if span.start_page < start_page {
            push_merged(
                &mut updated,
                ArmedPageSpan {
                    start_page: span.start_page,
                    end_page: start_page,
                    synced_epoch: span.synced_epoch,
                },
            );
        }
        if !inserted {
            push_merged(&mut updated, new_span);
            inserted = true;
        }
        if span.end_page > end_page {
            push_merged(
                &mut updated,
                ArmedPageSpan {
                    start_page: end_page,
                    end_page: span.end_page,
                    synced_epoch: span.synced_epoch,
                },
            );
        }
    }
    if !inserted {
        push_merged(&mut updated, new_span);
    }
    *spans = updated;
}

pub(crate) fn split_run_by_armed(
    run_start: u64,
    run_end: u64,
    armed: &[ArmedPageSpan],
) -> Vec<RunCoverage> {
    if run_end <= run_start {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cursor = run_start;
    for &span in armed {
        if span.end_page <= cursor {
            continue;
        }
        if span.start_page >= run_end {
            break;
        }
        if span.start_page > cursor {
            out.push(RunCoverage::Unarmed {
                start_page: cursor,
                end_page: span.start_page,
            });
            cursor = span.start_page;
        }
        let cov_end = span.end_page.min(run_end);
        if cov_end > cursor {
            out.push(RunCoverage::Armed {
                start_page: cursor,
                end_page: cov_end,
                synced_epoch: span.synced_epoch,
            });
            cursor = cov_end;
        }
        if cursor >= run_end {
            break;
        }
    }
    if cursor < run_end {
        out.push(RunCoverage::Unarmed {
            start_page: cursor,
            end_page: run_end,
        });
    }
    out
}

pub(super) fn normalize_va_ranges(ranges: &mut Vec<(u64, u64)>) {
    ranges.retain(|&(s, e)| e > s);
    coalesce_page_ranges(ranges);
}

pub(super) fn intersect_sorted_ranges(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let (Some(&first_a), Some(&first_b)) = (a.first(), b.first()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut i = a.partition_point(|&(_, e)| e <= first_b.0);
    let mut j = b.partition_point(|&(_, e)| e <= first_a.0);
    while i < a.len() && j < b.len() {
        let (a_start, a_end) = a[i];
        let (b_start, b_end) = b[j];
        let ov_start = a_start.max(b_start);
        let ov_end = a_end.min(b_end);
        if ov_end > ov_start {
            out.push((ov_start, ov_end));
        }
        match a_end.cmp(&b_end) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out
}

pub(super) fn overlaps_sorted(sorted: &[(u64, u64)], start: u64, end: u64) -> bool {
    if start >= end {
        return false;
    }
    let idx = sorted.partition_point(|&(s, _)| s < end);
    idx > 0 && sorted[idx - 1].1 > start
}

pub(super) fn push_sorted_va_overlaps(
    out: &mut Vec<(u64, u64)>,
    sorted: &[(u64, u64)],
    start_va: u64,
    end_va: u64,
) {
    if end_va <= start_va || sorted.is_empty() {
        return;
    }
    let idx = sorted.partition_point(|&(_, e)| e <= start_va);
    for &(s, e) in &sorted[idx..] {
        if s >= end_va {
            break;
        }
        let ov_start = s.max(start_va);
        let ov_end = e.min(end_va);
        if ov_end > ov_start {
            out.push((ov_start, ov_end));
        }
    }
}

pub(super) fn push_sorted_overlaps(
    out: &mut Vec<(u64, u64)>,
    sorted: &[(u64, u64)],
    base_addr: u64,
    va_bounds: (u64, u64),
    page_bounds: (u64, u64),
) {
    let (va_start, va_end) = va_bounds;
    if va_end <= va_start || sorted.is_empty() {
        return;
    }
    let (start_page, end_page) = page_bounds;
    let idx = sorted.partition_point(|&(_, e)| e <= va_start);
    for &(s, e) in &sorted[idx..] {
        if s >= va_end {
            break;
        }
        let ov_start = s.max(va_start);
        let ov_end = e.min(va_end);
        if ov_end <= ov_start {
            continue;
        }
        let rel_start = ov_start - base_addr;
        let rel_end = ov_end - base_addr;
        let p_start = (rel_start / BUFFER_SYNC_PAGE_SIZE).max(start_page);
        let p_end = rel_end.div_ceil(BUFFER_SYNC_PAGE_SIZE).min(end_page);
        if p_end > p_start {
            out.push((p_start, p_end));
        }
    }
}

pub(super) fn sub_run_va_bounds(
    base_addr: u64,
    byte_size: u64,
    start_page: u64,
    end_page: u64,
) -> Option<(u64, u64)> {
    let aligned_start = start_page.checked_mul(BUFFER_SYNC_PAGE_SIZE)?;
    let aligned_end = end_page
        .saturating_mul(BUFFER_SYNC_PAGE_SIZE)
        .min(byte_size);
    if aligned_end <= aligned_start {
        return None;
    }
    let va_start = base_addr.checked_add(aligned_start)?;
    let va_end = base_addr.checked_add(aligned_end)?;
    Some((va_start, va_end))
}

pub(super) fn collect_dirty_pages_for_sub_run(
    log: &super::DirtyTrackLogState,
    synced_epoch: u64,
    base_addr: u64,
    va_bounds: (u64, u64),
    page_bounds: (u64, u64),
    aliased_ranges: &[(u64, u64)],
) -> Vec<(u64, u64)> {
    let mut dirty = Vec::new();
    for entry in log.epochs.iter().rev() {
        if entry.epoch <= synced_epoch {
            break;
        }
        push_sorted_overlaps(&mut dirty, &entry.ranges, base_addr, va_bounds, page_bounds);
    }
    push_sorted_overlaps(
        &mut dirty,
        aliased_ranges,
        base_addr,
        va_bounds,
        page_bounds,
    );
    coalesce_page_ranges(&mut dirty);
    dirty
}
