// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use uvr_runtime_core::UmaUploadSource;

use crate::monitor_metrics::add_counter;

#[derive(Default)]
pub(crate) struct UmaCounters {
    raw_staging: AtomicU64,
    heap_spans: AtomicU64,
    buffers: AtomicU64,
    images: AtomicU64,
    root_views: AtomicU64,
    lookup_tables: AtomicU64,
    dirty_log_overflows: AtomicU64,
    page_dirty_tracker_active: AtomicU64,
}

impl UmaCounters {
    pub(crate) fn record_source_bytes(&self, source: UmaUploadSource, bytes: u64) {
        let counter = match source {
            UmaUploadSource::RawStaging => &self.raw_staging,
            UmaUploadSource::HeapSpans => &self.heap_spans,
            UmaUploadSource::Buffers => &self.buffers,
            UmaUploadSource::Images => &self.images,
            UmaUploadSource::RootViews => &self.root_views,
            UmaUploadSource::LookupTables => &self.lookup_tables,
        };
        add_counter(counter, bytes);
    }

    pub(crate) fn record_dirty_log_overflows(&self, count: u64) {
        add_counter(&self.dirty_log_overflows, count);
    }

    pub(crate) fn set_page_dirty_tracker_active(&self, active: u64) {
        self.page_dirty_tracker_active
            .store(active.min(1), Ordering::Relaxed);
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> UmaTotals {
        UmaTotals {
            uma_bytes_raw_staging: self.raw_staging.load(Ordering::Relaxed),
            uma_bytes_heap_spans: self.heap_spans.load(Ordering::Relaxed),
            uma_bytes_buffers: self.buffers.load(Ordering::Relaxed),
            uma_bytes_images: self.images.load(Ordering::Relaxed),
            uma_bytes_root_views: self.root_views.load(Ordering::Relaxed),
            uma_bytes_lookup_tables: self.lookup_tables.load(Ordering::Relaxed),
            dirty_log_overflows: self.dirty_log_overflows.load(Ordering::Relaxed),
            page_dirty_tracker_active: self.page_dirty_tracker_active.load(Ordering::Relaxed) != 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct UmaTotals {
    pub(crate) uma_bytes_raw_staging: u64,
    pub(crate) uma_bytes_heap_spans: u64,
    pub(crate) uma_bytes_buffers: u64,
    pub(crate) uma_bytes_images: u64,
    pub(crate) uma_bytes_root_views: u64,
    pub(crate) uma_bytes_lookup_tables: u64,
    pub(crate) dirty_log_overflows: u64,
    pub(crate) page_dirty_tracker_active: bool,
}

#[cfg(test)]
mod tests {
    use uvr_runtime_core::{DxMetricKind, UmaUploadSource};

    use crate::monitor_metrics::DxCounters;

    #[test]
    fn upload_bytes_are_reported_per_source_beside_the_total() {
        let counters = DxCounters::default();
        for (source, bytes) in [
            (UmaUploadSource::RawStaging, 1),
            (UmaUploadSource::HeapSpans, 20),
            (UmaUploadSource::Buffers, 300),
            (UmaUploadSource::Images, 4_000),
            (UmaUploadSource::RootViews, 50_000),
            (UmaUploadSource::LookupTables, 600_000),
        ] {
            counters.record(DxMetricKind::UmaSourceBytes(source), bytes);
            counters.record(DxMetricKind::UmaUploadBytes, bytes);
        }
        counters.record(DxMetricKind::DirtyLogOverflow, 2);
        counters.record(DxMetricKind::PageDirtyTrackerActive, 1);

        let json = match serde_json::to_value(counters.snapshot()) {
            Ok(json) => json,
            Err(err) => panic!("totals must serialize: {err}"),
        };
        for (key, expected) in [
            ("uma_upload_bytes", 654_321),
            ("uma_bytes_raw_staging", 1),
            ("uma_bytes_heap_spans", 20),
            ("uma_bytes_buffers", 300),
            ("uma_bytes_images", 4_000),
            ("uma_bytes_root_views", 50_000),
            ("uma_bytes_lookup_tables", 600_000),
            ("dirty_log_overflows", 2),
        ] {
            assert_eq!(json[key], expected, "{key}");
        }
        assert_eq!(json["page_dirty_tracker_active"], true);

        counters.record(DxMetricKind::PageDirtyTrackerActive, 0);
        assert!(!counters.snapshot().uma.page_dirty_tracker_active);
    }
}
