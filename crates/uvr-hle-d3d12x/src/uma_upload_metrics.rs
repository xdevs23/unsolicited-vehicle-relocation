// SPDX-License-Identifier: MIT

use uvr_runtime_core::{DxMetricKind, UmaUploadSource};

use crate::buffer_dirty_track::UmaDirtyTracker;
use crate::state::D3D12XInner;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SubmitStagingBytes {
    pub(crate) raw_slices: u64,
    pub(crate) root_views: u64,
    pub(crate) images: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlushAttribution {
    Source(UmaUploadSource),
    SubmitStaging(SubmitStagingBytes),
}

#[derive(Default)]
pub(crate) struct UmaUploadTally {
    uploads: u64,
    bytes: u64,
    heap_spans: u64,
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
    }
}

pub(crate) fn record_uma_upload(inner: &D3D12XInner, source: UmaUploadSource, bytes: u64) {
    let mut tally = UmaUploadTally::default();
    tally.add(FlushAttribution::Source(source), bytes);
    tally.record(inner);
}

pub(crate) fn record_dirty_tracker_state(inner: &D3D12XInner, tracker: Option<&UmaDirtyTracker>) {
    let active = tracker.is_some_and(UmaDirtyTracker::is_available);
    inner.record_dx_metric(DxMetricKind::PageDirtyTrackerActive, u64::from(active));
    let overflows = tracker.map_or(0, UmaDirtyTracker::take_write_log_overflows);
    if overflows > 0 {
        inner.record_dx_metric(DxMetricKind::DirtyLogOverflow, overflows);
    }
}

#[cfg(test)]
#[path = "tests_uma_upload_metrics.rs"]
mod tests;
