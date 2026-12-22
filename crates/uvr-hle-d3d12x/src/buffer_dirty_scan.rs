// SPDX-License-Identifier: MIT

use uvr_guest_mem::PageDirtyTracker;

const MAX_SCAN_CLUSTER_GAP_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SCAN_WINDOW_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanWindowOutcome {
    CleanSingleCall,
    SplitResolved,
}

fn has_split_in_gap(splits: &[u64], gap_start: u64, gap_end: u64) -> bool {
    if gap_end <= gap_start || splits.is_empty() {
        return false;
    }
    let idx = splits.partition_point(|&p| p < gap_start);
    splits.get(idx).is_some_and(|&p| p < gap_end)
}

fn scan_va_window(
    page_tracker: &PageDirtyTracker,
    slice: &[(u64, u64)],
    scanned_dirty: &mut Vec<(u64, u64)>,
    fallback_vas: &mut Vec<(u64, u64)>,
    discovered_splits: &mut Vec<u64>,
) -> ScanWindowOutcome {
    let (Some(&(win_start, _)), Some(&(_, win_end))) = (slice.first(), slice.last()) else {
        return ScanWindowOutcome::CleanSingleCall;
    };
    let span = win_end.saturating_sub(win_start);
    let (dirty, ok) = page_tracker.scan_dirty_and_rearm_partial(win_start, span);
    scanned_dirty.extend(dirty);
    if ok {
        return ScanWindowOutcome::CleanSingleCall;
    }
    if slice.len() == 1 {
        let aligned =
            PageDirtyTracker::align_page_range(win_start, span).unwrap_or((win_start, win_end));
        fallback_vas.push(aligned);
        return ScanWindowOutcome::SplitResolved;
    }
    let mid = slice.len() / 2;
    let left_outcome = scan_va_window(
        page_tracker,
        &slice[..mid],
        scanned_dirty,
        fallback_vas,
        discovered_splits,
    );
    let right_outcome = scan_va_window(
        page_tracker,
        &slice[mid..],
        scanned_dirty,
        fallback_vas,
        discovered_splits,
    );
    if left_outcome == ScanWindowOutcome::CleanSingleCall
        && right_outcome == ScanWindowOutcome::CleanSingleCall
    {
        let gap_start = slice[mid - 1].1;
        let gap_end = slice[mid].0;
        if gap_end > gap_start {
            discovered_splits.push(gap_start + (gap_end - gap_start) / 2);
        }
    }
    ScanWindowOutcome::SplitResolved
}

pub(super) fn scan_va_clusters(
    page_tracker: &PageDirtyTracker,
    scan_vas: &[(u64, u64)],
    cached_splits: &[u64],
    scanned_dirty: &mut Vec<(u64, u64)>,
    fallback_vas: &mut Vec<(u64, u64)>,
) -> Vec<u64> {
    let mut discovered_splits = Vec::new();
    let mut cluster_start = 0usize;
    while cluster_start < scan_vas.len() {
        let base_va = scan_vas[cluster_start].0;
        let mut cluster_end = cluster_start + 1;
        while cluster_end < scan_vas.len() {
            let prev_end = scan_vas[cluster_end - 1].1;
            let (next_start, next_end) = scan_vas[cluster_end];
            let gap = next_start.saturating_sub(prev_end);
            let span = next_end.saturating_sub(base_va);
            if gap > MAX_SCAN_CLUSTER_GAP_BYTES
                || span > MAX_SCAN_WINDOW_BYTES
                || has_split_in_gap(cached_splits, prev_end, next_start)
            {
                break;
            }
            cluster_end += 1;
        }
        let mut cluster_splits = Vec::new();
        if scan_va_window(
            page_tracker,
            &scan_vas[cluster_start..cluster_end],
            scanned_dirty,
            fallback_vas,
            &mut cluster_splits,
        ) == ScanWindowOutcome::SplitResolved
        {
            discovered_splits.extend(cluster_splits);
        }
        cluster_start = cluster_end;
    }
    discovered_splits
}
