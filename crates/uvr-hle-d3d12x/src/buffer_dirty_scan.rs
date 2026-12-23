// SPDX-License-Identifier: MIT

use uvr_actor::fork_join_indexed;
use uvr_guest_mem::PageDirtyTracker;
use uvr_runtime_core::WrittenVirtualRanges;

use super::alias::{
    AliasSync, ResolvedAliasMode, apply_alias_expand_result, apply_alias_sync,
    collect_and_rearm_alias_dirty, subtract_va_ranges,
};
use super::spans::{overlaps_sorted, push_sorted_va_overlaps};
use super::{DirtyTrackLogState, DirtyVaRangeScan};
use crate::buffer_page_sync::coalesce_page_ranges;
use crate::parallel_work::worker_count;

const MAX_SCAN_CLUSTER_GAP_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SCAN_WINDOW_BYTES: u64 = 256 * 1024 * 1024;
const MIN_PARALLEL_SCAN_CLUSTERS: usize = 16;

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

struct ClusterScanResult {
    dirty: Vec<(u64, u64)>,
    fallbacks: Vec<(u64, u64)>,
    splits: Vec<u64>,
}

fn partition_scan_clusters<'a>(
    scan_vas: &'a [(u64, u64)],
    cached_splits: &[u64],
) -> Vec<&'a [(u64, u64)]> {
    let mut clusters = Vec::new();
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
        clusters.push(&scan_vas[cluster_start..cluster_end]);
        cluster_start = cluster_end;
    }
    clusters
}

fn scan_cluster(page_tracker: &PageDirtyTracker, cluster: &[(u64, u64)]) -> ClusterScanResult {
    let mut dirty = Vec::new();
    let mut fallbacks = Vec::new();
    let mut cluster_splits = Vec::new();
    let splits = if scan_va_window(
        page_tracker,
        cluster,
        &mut dirty,
        &mut fallbacks,
        &mut cluster_splits,
    ) == ScanWindowOutcome::SplitResolved
    {
        cluster_splits
    } else {
        Vec::new()
    };
    ClusterScanResult {
        dirty,
        fallbacks,
        splits,
    }
}

fn scan_clusters_sequential(
    page_tracker: &PageDirtyTracker,
    clusters: &[&[(u64, u64)]],
    scanned_dirty: &mut Vec<(u64, u64)>,
    fallback_vas: &mut Vec<(u64, u64)>,
) -> Vec<u64> {
    let mut discovered_splits = Vec::new();
    for &cluster in clusters {
        let mut cluster_splits = Vec::new();
        if scan_va_window(
            page_tracker,
            cluster,
            scanned_dirty,
            fallback_vas,
            &mut cluster_splits,
        ) == ScanWindowOutcome::SplitResolved
        {
            discovered_splits.extend(cluster_splits);
        }
    }
    discovered_splits
}

pub(super) fn scan_va_clusters(
    page_tracker: &PageDirtyTracker,
    scan_vas: &[(u64, u64)],
    cached_splits: &[u64],
    scanned_dirty: &mut Vec<(u64, u64)>,
    fallback_vas: &mut Vec<(u64, u64)>,
) -> Vec<u64> {
    let clusters = partition_scan_clusters(scan_vas, cached_splits);
    let workers = worker_count();
    if clusters.len() < MIN_PARALLEL_SCAN_CLUSTERS || workers.get() <= 1 {
        return scan_clusters_sequential(page_tracker, &clusters, scanned_dirty, fallback_vas);
    }
    match fork_join_indexed(clusters.len(), workers, |idx| {
        scan_cluster(page_tracker, clusters[idx])
    }) {
        Ok(results) => {
            let mut discovered_splits = Vec::new();
            for mut result in results {
                scanned_dirty.append(&mut result.dirty);
                fallback_vas.append(&mut result.fallbacks);
                discovered_splits.append(&mut result.splits);
            }
            discovered_splits
        }
        Err(err) => {
            eprintln!(
                "uvr-hle-d3d12x: parallel dirty scan spawn failed, running sequentially: {err}"
            );
            scan_clusters_sequential(page_tracker, &clusters, scanned_dirty, fallback_vas)
        }
    }
}

pub(super) enum ScanVaRangeStep {
    Ready(Option<DirtyVaRangeScan>),
    NeedsAliasExpand {
        expand_id: u64,
        dirty_alias_vas: Vec<(u64, u64)>,
        heap_scan_failed: bool,
        end_va: u64,
    },
}

fn collect_va_range_scan(
    log: &DirtyTrackLogState,
    start_va: u64,
    end_va: u64,
    since_epoch: u64,
    aliased_ranges: Option<&[(u64, u64)]>,
) -> Option<DirtyVaRangeScan> {
    if since_epoch < log.min_retained_epoch || since_epoch > log.current_epoch {
        return None;
    }
    let current_epoch = log.current_epoch;
    let mut overlapping = Vec::new();
    if since_epoch < current_epoch {
        for entry in log.epochs.iter().rev() {
            if entry.epoch <= since_epoch {
                break;
            }
            push_sorted_va_overlaps(&mut overlapping, &entry.ranges, start_va, end_va);
        }
    }
    match aliased_ranges {
        None => overlapping.push((start_va, end_va)),
        Some(aliased) => {
            push_sorted_va_overlaps(&mut overlapping, aliased, start_va, end_va);
        }
    }
    coalesce_page_ranges(&mut overlapping);
    Some((current_epoch, overlapping))
}

pub(super) fn scan_va_range_since_start(
    page_tracker: &PageDirtyTracker,
    log: &mut DirtyTrackLogState,
    start_va: u64,
    byte_len: u64,
    since_epoch: u64,
    xmem_sync: Option<WrittenVirtualRanges>,
    alias_sync: AliasSync,
) -> ScanVaRangeStep {
    log.apply_xmem_sync(xmem_sync);
    let Some(aligned) = PageDirtyTracker::align_page_range(start_va, byte_len) else {
        return ScanVaRangeStep::Ready(None);
    };
    let Some(end_va) = start_va.checked_add(byte_len) else {
        return ScanVaRangeStep::Ready(None);
    };
    let alias_mode = apply_alias_sync(page_tracker, log, alias_sync);
    let (heap_dirty, heap_scan_failed) = if let Some(dirty) = log
        .telemetry
        .time_scan(|| page_tracker.scan_dirty_and_rearm(start_va, byte_len))
    {
        log.record_ranges(&dirty);
        (dirty, false)
    } else {
        log.record_ranges(&[aligned]);
        (vec![aligned], true)
    };
    match alias_mode {
        ResolvedAliasMode::Legacy(aliased_ranges) => {
            if heap_scan_failed {
                return ScanVaRangeStep::Ready(None);
            }
            ScanVaRangeStep::Ready(collect_va_range_scan(
                log,
                start_va,
                end_va,
                since_epoch,
                aliased_ranges.as_deref(),
            ))
        }
        ResolvedAliasMode::FallbackAll => {
            if heap_scan_failed {
                return ScanVaRangeStep::Ready(None);
            }
            ScanVaRangeStep::Ready(collect_va_range_scan(
                log,
                start_va,
                end_va,
                since_epoch,
                Some(&log.alias.unarmed_alias_ranges),
            ))
        }
        ResolvedAliasMode::Tracked { newly_added } => {
            let heap_overlaps_alias =
                overlaps_sorted(&log.alias.armed_alias_ranges, aligned.0, aligned.1)
                    || overlaps_sorted(&log.alias.unarmed_alias_ranges, aligned.0, aligned.1);
            let mut scanned_dirty = heap_dirty;
            let mut fallback_vas = Vec::new();
            if heap_overlaps_alias && !log.alias.armed_alias_ranges.is_empty() {
                let alias_scan_vas = subtract_va_ranges(&log.alias.armed_alias_ranges, &[aligned]);
                if !alias_scan_vas.is_empty() {
                    let mut alias_scanned = Vec::new();
                    let discovered_splits = log.telemetry.time_scan(|| {
                        scan_va_clusters(
                            page_tracker,
                            &alias_scan_vas,
                            &log.non_wp_split_vas,
                            &mut alias_scanned,
                            &mut fallback_vas,
                        )
                    });
                    for split_va in discovered_splits {
                        log.record_non_wp_split(split_va);
                    }
                    coalesce_page_ranges(&mut fallback_vas);
                    log.record_ranges(&alias_scanned);
                    log.record_ranges(&fallback_vas);
                    scanned_dirty.extend(alias_scanned);
                }
            }
            let dirty_alias_vas = collect_and_rearm_alias_dirty(
                page_tracker,
                log,
                newly_added,
                &scanned_dirty,
                &fallback_vas,
                heap_overlaps_alias,
            );
            if !dirty_alias_vas.is_empty() {
                let expand_id = log.alias.register_pending_expand(dirty_alias_vas.clone());
                return ScanVaRangeStep::NeedsAliasExpand {
                    expand_id,
                    dirty_alias_vas,
                    heap_scan_failed,
                    end_va,
                };
            }
            if heap_scan_failed {
                return ScanVaRangeStep::Ready(None);
            }
            ScanVaRangeStep::Ready(collect_va_range_scan(
                log,
                start_va,
                end_va,
                since_epoch,
                Some(&log.alias.unarmed_alias_ranges),
            ))
        }
    }
}

pub(super) fn scan_va_range_since_finish(
    log: &mut DirtyTrackLogState,
    start_va: u64,
    end_va: u64,
    since_epoch: u64,
    expand_id: u64,
    expanded: Option<Vec<(u64, u64)>>,
    heap_scan_failed: bool,
) -> Option<DirtyVaRangeScan> {
    apply_alias_expand_result(log, expand_id, expanded);
    if heap_scan_failed {
        return None;
    }
    collect_va_range_scan(
        log,
        start_va,
        end_va,
        since_epoch,
        Some(&log.alias.unarmed_alias_ranges),
    )
}
