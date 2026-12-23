// SPDX-License-Identifier: MIT

use uvr_runtime_core::{DxMetricKind, PhysicalPageStore, UmaSyncCounter, UmaUploadSource};

use crate::buffer_dirty_track::UmaDirtyTracker;
use crate::state::D3D12XInner;
use crate::submit_profile::record_nonzero;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SubmitStagingBytes {
    pub(crate) raw_slices: u64,
    pub(crate) root_views: u64,
    pub(crate) images: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeapSpanUploadBytes {
    pub no_digest: u64,
    pub content_changed: u64,
}

impl HeapSpanUploadBytes {
    pub const fn add_assign(&mut self, other: Self) {
        self.no_digest = self.no_digest.saturating_add(other.no_digest);
        self.content_changed = self.content_changed.saturating_add(other.content_changed);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlushAttribution {
    Source(UmaUploadSource),
    HeapSpan(HeapSpanUploadBytes),
    SubmitStaging(SubmitStagingBytes),
}

#[derive(Default)]
pub(crate) struct UmaUploadTally {
    uploads: u64,
    bytes: u64,
    heap_spans: u64,
    heap_span_bytes: HeapSpanUploadBytes,
    buffers: u64,
    lookup_tables: u64,
    staging: SubmitStagingBytes,
}

impl UmaUploadTally {
    pub(crate) const fn add(&mut self, attribution: FlushAttribution, bytes: u64) {
        self.uploads = self.uploads.saturating_add(1);
        self.bytes = self.bytes.saturating_add(bytes);
        let counter = match attribution {
            FlushAttribution::Source(source) => match source {
                UmaUploadSource::RawStaging => &mut self.staging.raw_slices,
                UmaUploadSource::RootViews => &mut self.staging.root_views,
                UmaUploadSource::Images => &mut self.staging.images,
                UmaUploadSource::HeapSpans => &mut self.heap_spans,
                UmaUploadSource::Buffers => &mut self.buffers,
                UmaUploadSource::LookupTables => &mut self.lookup_tables,
            },
            FlushAttribution::HeapSpan(breakdown) => {
                self.heap_spans = self.heap_spans.saturating_add(bytes);
                let no_digest = if breakdown.no_digest < bytes {
                    breakdown.no_digest
                } else {
                    bytes
                };
                let content_changed = bytes.saturating_sub(no_digest);
                self.heap_span_bytes.no_digest =
                    self.heap_span_bytes.no_digest.saturating_add(no_digest);
                self.heap_span_bytes.content_changed = self
                    .heap_span_bytes
                    .content_changed
                    .saturating_add(content_changed);
                return;
            }
            FlushAttribution::SubmitStaging(staged) => {
                self.staging.root_views = self.staging.root_views.saturating_add(staged.root_views);
                self.staging.images = self.staging.images.saturating_add(staged.images);
                self.staging.raw_slices = self.staging.raw_slices.saturating_add(staged.raw_slices);
                return;
            }
        };
        *counter = counter.saturating_add(bytes);
    }

    pub(crate) fn record(&self, inner: &D3D12XInner) {
        if self.uploads == 0 {
            return;
        }
        inner.record_dx_metric(DxMetricKind::UmaUpload, self.uploads);
        inner.record_dx_metric(DxMetricKind::UmaUploadBytes, self.bytes);
        for (source, bytes) in [
            (UmaUploadSource::RawStaging, self.staging.raw_slices),
            (UmaUploadSource::RootViews, self.staging.root_views),
            (UmaUploadSource::Images, self.staging.images),
            (UmaUploadSource::HeapSpans, self.heap_spans),
            (UmaUploadSource::Buffers, self.buffers),
            (UmaUploadSource::LookupTables, self.lookup_tables),
        ] {
            if bytes > 0 {
                inner.record_dx_metric(DxMetricKind::UmaSourceBytes(source), bytes);
            }
        }
        record_nonzero(
            inner,
            DxMetricKind::UmaSync(UmaSyncCounter::HeapSpanBytesNoDigest),
            self.heap_span_bytes.no_digest,
        );
        record_nonzero(
            inner,
            DxMetricKind::UmaSync(UmaSyncCounter::HeapSpanBytesContentChanged),
            self.heap_span_bytes.content_changed,
        );
    }
}

pub(crate) fn record_uma_upload(inner: &D3D12XInner, source: UmaUploadSource, bytes: u64) {
    let mut tally = UmaUploadTally::default();
    tally.add(FlushAttribution::Source(source), bytes);
    tally.record(inner);
}

pub(crate) fn record_dirty_tracker_state(
    inner: &D3D12XInner,
    tracker: Option<&UmaDirtyTracker>,
    page_store: Option<&dyn PhysicalPageStore>,
) {
    let active = tracker.is_some_and(UmaDirtyTracker::is_available);
    inner.record_dx_metric(DxMetricKind::PageDirtyTrackerActive, u64::from(active));
    let overflows = tracker.map_or(0, UmaDirtyTracker::take_write_log_overflows);
    record_nonzero(inner, DxMetricKind::DirtyLogOverflow, overflows);
    record_nonzero(
        inner,
        DxMetricKind::UmaSync(UmaSyncCounter::DirtyLogEvictions),
        tracker.map_or(0, UmaDirtyTracker::take_dirty_log_evictions),
    );
    record_nonzero(
        inner,
        DxMetricKind::UmaSync(UmaSyncCounter::RemapSamePfnSkippedPages),
        page_store.map_or(0, PhysicalPageStore::take_same_pfn_skipped_pages),
    );
}

#[cfg(test)]
#[path = "tests_uma_upload_metrics.rs"]
mod tests;
