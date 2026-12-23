// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use uvr_runtime_core::{SubmitStage, UmaSyncCounter};

use crate::monitor_metrics::add_counter;
use crate::monitor_submit_detail::{SubmitDetailCounters, SubmitDetailTotals};

#[derive(Default)]
pub(crate) struct SubmitCounters {
    materialize: AtomicU64,
    readability_snapshot: AtomicU64,
    dirty_plan: AtomicU64,
    probe: AtomicU64,
    read_hash: AtomicU64,
    upload: AtomicU64,
    translate: AtomicU64,
    gpu_submit: AtomicU64,
    commit: AtomicU64,
    xmem_snapshots: AtomicU64,
    proc_maps_snapshots: AtomicU64,
    dirty_log_evictions: AtomicU64,
    remap_same_pfn_skipped_pages: AtomicU64,
    heap_span_bytes_no_digest: AtomicU64,
    heap_span_bytes_content_changed: AtomicU64,
    pub(crate) detail: SubmitDetailCounters,
}

impl SubmitCounters {
    pub(crate) fn record_stage_micros(&self, stage: SubmitStage, micros: u64) {
        let counter = match stage {
            SubmitStage::Materialize => &self.materialize,
            SubmitStage::ReadabilitySnapshot => &self.readability_snapshot,
            SubmitStage::DirtyPlan => &self.dirty_plan,
            SubmitStage::Probe => &self.probe,
            SubmitStage::ReadHash => &self.read_hash,
            SubmitStage::Upload => &self.upload,
            SubmitStage::Translate => &self.translate,
            SubmitStage::GpuSubmit => &self.gpu_submit,
            SubmitStage::Commit => &self.commit,
        };
        add_counter(counter, micros);
    }

    pub(crate) fn record_sync_counter(&self, kind: UmaSyncCounter, count: u64) {
        let counter = match kind {
            UmaSyncCounter::XmemSnapshots => &self.xmem_snapshots,
            UmaSyncCounter::ProcMapsSnapshots => &self.proc_maps_snapshots,
            UmaSyncCounter::DirtyLogEvictions => &self.dirty_log_evictions,
            UmaSyncCounter::RemapSamePfnSkippedPages => &self.remap_same_pfn_skipped_pages,
            UmaSyncCounter::HeapSpanBytesNoDigest => &self.heap_span_bytes_no_digest,
            UmaSyncCounter::HeapSpanBytesContentChanged => &self.heap_span_bytes_content_changed,
        };
        add_counter(counter, count);
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> SubmitTotals {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        SubmitTotals {
            submit_us_materialize: load(&self.materialize),
            submit_us_readability_snapshot: load(&self.readability_snapshot),
            submit_us_dirty_plan: load(&self.dirty_plan),
            submit_us_probe: load(&self.probe),
            submit_us_read_hash: load(&self.read_hash),
            submit_us_upload: load(&self.upload),
            submit_us_translate: load(&self.translate),
            submit_us_gpu_submit: load(&self.gpu_submit),
            submit_us_commit: load(&self.commit),
            readability_xmem_snapshots: load(&self.xmem_snapshots),
            readability_proc_maps_snapshots: load(&self.proc_maps_snapshots),
            dirty_log_evictions: load(&self.dirty_log_evictions),
            remap_same_pfn_skipped_pages: load(&self.remap_same_pfn_skipped_pages),
            heap_span_bytes_no_digest: load(&self.heap_span_bytes_no_digest),
            heap_span_bytes_content_changed: load(&self.heap_span_bytes_content_changed),
            detail: self.detail.snapshot(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct SubmitTotals {
    pub(crate) submit_us_materialize: u64,
    pub(crate) submit_us_readability_snapshot: u64,
    pub(crate) submit_us_dirty_plan: u64,
    pub(crate) submit_us_probe: u64,
    pub(crate) submit_us_read_hash: u64,
    pub(crate) submit_us_upload: u64,
    pub(crate) submit_us_translate: u64,
    pub(crate) submit_us_gpu_submit: u64,
    pub(crate) submit_us_commit: u64,
    pub(crate) readability_xmem_snapshots: u64,
    pub(crate) readability_proc_maps_snapshots: u64,
    pub(crate) dirty_log_evictions: u64,
    pub(crate) remap_same_pfn_skipped_pages: u64,
    pub(crate) heap_span_bytes_no_digest: u64,
    pub(crate) heap_span_bytes_content_changed: u64,
    #[serde(flatten)]
    pub(crate) detail: SubmitDetailTotals,
}

#[cfg(test)]
mod tests {
    use uvr_runtime_core::{DxMetricKind, SubmitStage, UmaSyncCounter};

    use crate::monitor_metrics::DxCounters;

    #[test]
    fn stage_times_and_sync_counters_accumulate_under_their_own_json_field() {
        let counters = DxCounters::default();
        let expected = [
            (SubmitStage::Materialize, "submit_us_materialize"),
            (
                SubmitStage::ReadabilitySnapshot,
                "submit_us_readability_snapshot",
            ),
            (SubmitStage::DirtyPlan, "submit_us_dirty_plan"),
            (SubmitStage::Probe, "submit_us_probe"),
            (SubmitStage::ReadHash, "submit_us_read_hash"),
            (SubmitStage::Upload, "submit_us_upload"),
            (SubmitStage::Translate, "submit_us_translate"),
            (SubmitStage::GpuSubmit, "submit_us_gpu_submit"),
            (SubmitStage::Commit, "submit_us_commit"),
        ]
        .map(|(stage, key)| (DxMetricKind::SubmitStageMicros(stage), key))
        .into_iter()
        .chain(
            [
                (UmaSyncCounter::XmemSnapshots, "readability_xmem_snapshots"),
                (
                    UmaSyncCounter::ProcMapsSnapshots,
                    "readability_proc_maps_snapshots",
                ),
                (UmaSyncCounter::DirtyLogEvictions, "dirty_log_evictions"),
                (
                    UmaSyncCounter::RemapSamePfnSkippedPages,
                    "remap_same_pfn_skipped_pages",
                ),
                (
                    UmaSyncCounter::HeapSpanBytesNoDigest,
                    "heap_span_bytes_no_digest",
                ),
                (
                    UmaSyncCounter::HeapSpanBytesContentChanged,
                    "heap_span_bytes_content_changed",
                ),
            ]
            .map(|(counter, key)| (DxMetricKind::UmaSync(counter), key)),
        );
        let mut recorded = Vec::new();
        for (value, (kind, key)) in (1u64..).zip(expected) {
            counters.record(kind, value);
            counters.record(kind, 100);
            recorded.push((key, value + 100));
        }

        let json = match serde_json::to_value(counters.snapshot()) {
            Ok(json) => json,
            Err(err) => panic!("totals must serialize: {err}"),
        };
        for (key, total) in recorded {
            assert_eq!(json[key], total, "{key}");
        }
    }
}
