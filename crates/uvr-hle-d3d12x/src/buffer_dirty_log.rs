// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use uvr_runtime_core::WrittenVirtualRanges;

use super::alias::AliasTrackState;
use super::spans::{intersect_sorted_ranges, normalize_va_ranges, overlaps_sorted};
use crate::buffer_page_sync::coalesce_page_ranges;

const DIRTY_VA_LOG_MAX_INTERVALS: usize = 262_144;
pub(super) const DIRTY_VA_LOG_MAX_EPOCHS: usize = 4096;
const MAX_NON_WP_SPLIT_VAS: usize = 32_768;

#[derive(Default)]
pub(crate) struct DirtyTrackTelemetry {
    log_evictions: AtomicU64,
    scan_nanos: AtomicU64,
    epoch_walk_nanos: AtomicU64,
}

fn add_elapsed(counter: &AtomicU64, started: Instant) {
    let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let earlier = counter.fetch_add(nanos, Ordering::Relaxed);
    debug_assert!(earlier <= u64::MAX - nanos);
}

impl DirtyTrackTelemetry {
    pub(crate) fn take_log_evictions(&self) -> u64 {
        self.log_evictions.swap(0, Ordering::Relaxed)
    }

    pub(crate) fn take_scan_time(&self) -> Duration {
        Duration::from_nanos(self.scan_nanos.swap(0, Ordering::Relaxed))
    }

    pub(crate) fn take_epoch_walk_time(&self) -> Duration {
        Duration::from_nanos(self.epoch_walk_nanos.swap(0, Ordering::Relaxed))
    }

    pub(super) fn time_scan<T>(&self, scan: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let outcome = scan();
        add_elapsed(&self.scan_nanos, started);
        outcome
    }

    pub(super) fn time_epoch_walk<T>(&self, walk: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let outcome = walk();
        add_elapsed(&self.epoch_walk_nanos, started);
        outcome
    }
}

pub(super) struct DirtyEpochEntry {
    pub(super) epoch: u64,
    pub(super) ranges: Vec<(u64, u64)>,
}

#[derive(Default)]
pub(super) struct DirtyTrackLogState {
    pub(super) xmem_cursor: u64,
    pub(super) current_epoch: u64,
    pub(super) min_retained_epoch: u64,
    pub(super) telemetry: Arc<DirtyTrackTelemetry>,
    pub(super) epochs: VecDeque<DirtyEpochEntry>,
    pub(super) total_intervals: usize,
    pub(super) armed_os_ranges: Vec<(u64, u64)>,
    pub(super) non_wp_split_vas: Vec<u64>,
    pub(super) alias: AliasTrackState,
}

fn filter_coalesced_ranges(raw_ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut ranges = raw_ranges.to_vec();
    normalize_va_ranges(&mut ranges);
    ranges
}

impl DirtyTrackLogState {
    pub(super) fn reporting_to(telemetry: Arc<DirtyTrackTelemetry>) -> Self {
        Self {
            telemetry,
            ..Self::default()
        }
    }

    pub(super) fn record_coalesced_ranges(&mut self, merged: Vec<(u64, u64)>) {
        if merged.is_empty() {
            return;
        }
        let next_epoch = self.current_epoch.wrapping_add(1);
        if next_epoch == 0 {
            self.epochs.clear();
            self.total_intervals = 0;
            self.current_epoch = 1;
            self.min_retained_epoch = 1;
            return;
        }
        self.current_epoch = next_epoch;
        self.total_intervals = self.total_intervals.saturating_add(merged.len());
        self.epochs.push_back(DirtyEpochEntry {
            epoch: next_epoch,
            ranges: merged,
        });
        while self.total_intervals > DIRTY_VA_LOG_MAX_INTERVALS
            || self.epochs.len() > DIRTY_VA_LOG_MAX_EPOCHS
        {
            let Some(evicted) = self.epochs.pop_front() else {
                break;
            };
            self.total_intervals = self.total_intervals.saturating_sub(evicted.ranges.len());
            self.min_retained_epoch = self.min_retained_epoch.max(evicted.epoch);
            let earlier = self.telemetry.log_evictions.fetch_add(1, Ordering::Relaxed);
            debug_assert!(earlier < u64::MAX);
        }
    }

    pub(super) fn prune_non_wp_split_vas(&mut self, ranges: &[(u64, u64)]) {
        if ranges.is_empty() || self.non_wp_split_vas.is_empty() {
            return;
        }
        self.non_wp_split_vas
            .retain(|&va| !overlaps_sorted(ranges, va, va.saturating_add(1)));
    }

    pub(super) fn record_ranges(&mut self, raw_ranges: &[(u64, u64)]) {
        let merged = filter_coalesced_ranges(raw_ranges);
        self.record_coalesced_ranges(merged);
    }

    pub(super) fn record_armed_ranges(&mut self, raw_ranges: &[(u64, u64)]) {
        let coalesced = filter_coalesced_ranges(raw_ranges);
        if coalesced.is_empty() {
            return;
        }
        let overlap = intersect_sorted_ranges(&coalesced, &self.armed_os_ranges);
        let armed_grew = overlap != coalesced;
        if !overlap.is_empty() {
            self.record_coalesced_ranges(overlap);
        }
        self.prune_non_wp_split_vas(&coalesced);
        if armed_grew {
            self.armed_os_ranges.extend(coalesced);
            coalesce_page_ranges(&mut self.armed_os_ranges);
        }
    }

    pub(super) fn record_non_wp_split(&mut self, split_va: u64) {
        if let Err(idx) = self.non_wp_split_vas.binary_search(&split_va) {
            if self.non_wp_split_vas.len() >= MAX_NON_WP_SPLIT_VAS {
                self.non_wp_split_vas.clear();
                self.non_wp_split_vas.push(split_va);
            } else {
                self.non_wp_split_vas.insert(idx, split_va);
            }
        }
    }

    pub(super) fn record_overflow(&mut self) {
        let next_epoch = self.current_epoch.wrapping_add(1).max(1);
        self.current_epoch = next_epoch;
        self.min_retained_epoch = next_epoch;
        self.epochs.clear();
        self.total_intervals = 0;
        self.non_wp_split_vas.clear();
    }

    pub(super) fn apply_xmem_sync(&mut self, sync: Option<WrittenVirtualRanges>) {
        let Some((new_cursor, maybe_ranges)) = sync else {
            return;
        };
        match maybe_ranges {
            None => {
                if new_cursor > self.xmem_cursor {
                    self.xmem_cursor = new_cursor;
                }
                self.record_overflow();
            }
            Some(ranges) => {
                if new_cursor < self.xmem_cursor {
                    return;
                }
                self.xmem_cursor = new_cursor;
                if !ranges.is_empty() {
                    self.record_ranges(&ranges);
                }
            }
        }
    }
}
