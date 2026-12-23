// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use uvr_runtime_core::{SubmitDetail, SubmitSubStage};

use crate::monitor_metrics::add_counter;

#[derive(Default)]
pub(crate) struct SubmitDetailCounters {
    actor_wait: AtomicU64,
    snapshot_staging: AtomicU64,
    snapshot_flushes: AtomicU64,
    dirty_scan: AtomicU64,
    epoch_walk: AtomicU64,
    scan_ops: AtomicU64,
    probe_plan: AtomicU64,
    alloc_buffers: AtomicU64,
    raw_spans_created: AtomicU64,
    raw_spans_evicted_lru: AtomicU64,
    raw_spans_evicted_unmap: AtomicU64,
    raw_spans_resident_bytes: AtomicU64,
    unique_dirty_pages: AtomicU64,
    uploaded_pages: AtomicU64,
    xmem_read_actor_calls: AtomicU64,
    images_hashed_unchanged: AtomicU64,
    command_slot_wait: AtomicU64,
    gpu_busy: AtomicU64,
}

impl SubmitDetailCounters {
    const fn sub_stage(&self, stage: SubmitSubStage) -> &AtomicU64 {
        match stage {
            SubmitSubStage::DirtyPlanActorWait => &self.actor_wait,
            SubmitSubStage::DirtyPlanSnapshotStaging => &self.snapshot_staging,
            SubmitSubStage::DirtyPlanSnapshotFlushes => &self.snapshot_flushes,
            SubmitSubStage::DirtyPlanDirtyScan => &self.dirty_scan,
            SubmitSubStage::DirtyPlanEpochWalk => &self.epoch_walk,
            SubmitSubStage::MaterializeScanOps => &self.scan_ops,
            SubmitSubStage::MaterializeProbePlan => &self.probe_plan,
            SubmitSubStage::MaterializeAllocBuffers => &self.alloc_buffers,
        }
    }

    pub(crate) fn record(&self, detail: SubmitDetail, count: u64) {
        let counter = match detail {
            SubmitDetail::SubStageMicros(stage) => self.sub_stage(stage),
            SubmitDetail::RawSpansCreated => &self.raw_spans_created,
            SubmitDetail::RawSpansEvictedLru => &self.raw_spans_evicted_lru,
            SubmitDetail::RawSpansEvictedUnmap => &self.raw_spans_evicted_unmap,
            SubmitDetail::RawSpansResidentBytes => {
                self.raw_spans_resident_bytes
                    .store(count, Ordering::Relaxed);
                return;
            }
            SubmitDetail::UniqueDirtyPages => &self.unique_dirty_pages,
            SubmitDetail::UploadedPages => &self.uploaded_pages,
            SubmitDetail::XmemReadActorCalls => &self.xmem_read_actor_calls,
            SubmitDetail::ImagesHashedUnchanged => &self.images_hashed_unchanged,
            SubmitDetail::CommandSlotWaitMicros => &self.command_slot_wait,
            SubmitDetail::GpuBusyMicros => &self.gpu_busy,
        };
        add_counter(counter, count);
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> SubmitDetailTotals {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        SubmitDetailTotals {
            dirty_plan_us_actor_wait: load(&self.actor_wait),
            dirty_plan_us_snapshot_staging: load(&self.snapshot_staging),
            dirty_plan_us_snapshot_flushes: load(&self.snapshot_flushes),
            dirty_plan_us_dirty_scan: load(&self.dirty_scan),
            dirty_plan_us_epoch_walk: load(&self.epoch_walk),
            materialize_us_scan_ops: load(&self.scan_ops),
            materialize_us_probe_plan: load(&self.probe_plan),
            materialize_us_alloc_buffers: load(&self.alloc_buffers),
            raw_spans_created: load(&self.raw_spans_created),
            raw_spans_evicted_lru: load(&self.raw_spans_evicted_lru),
            raw_spans_evicted_unmap: load(&self.raw_spans_evicted_unmap),
            raw_spans_resident_bytes: load(&self.raw_spans_resident_bytes),
            uma_unique_dirty_pages: load(&self.unique_dirty_pages),
            uma_uploaded_pages: load(&self.uploaded_pages),
            uma_xmem_read_actor_calls: load(&self.xmem_read_actor_calls),
            uma_images_hashed_unchanged: load(&self.images_hashed_unchanged),
            vk_command_slot_wait_us: load(&self.command_slot_wait),
            vk_gpu_busy_us: load(&self.gpu_busy),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct SubmitDetailTotals {
    pub(crate) dirty_plan_us_actor_wait: u64,
    pub(crate) dirty_plan_us_snapshot_staging: u64,
    pub(crate) dirty_plan_us_snapshot_flushes: u64,
    pub(crate) dirty_plan_us_dirty_scan: u64,
    pub(crate) dirty_plan_us_epoch_walk: u64,
    pub(crate) materialize_us_scan_ops: u64,
    pub(crate) materialize_us_probe_plan: u64,
    pub(crate) materialize_us_alloc_buffers: u64,
    pub(crate) raw_spans_created: u64,
    pub(crate) raw_spans_evicted_lru: u64,
    pub(crate) raw_spans_evicted_unmap: u64,
    pub(crate) raw_spans_resident_bytes: u64,
    pub(crate) uma_unique_dirty_pages: u64,
    pub(crate) uma_uploaded_pages: u64,
    pub(crate) uma_xmem_read_actor_calls: u64,
    pub(crate) uma_images_hashed_unchanged: u64,
    pub(crate) vk_command_slot_wait_us: u64,
    pub(crate) vk_gpu_busy_us: u64,
}

#[cfg(test)]
mod tests {
    use uvr_runtime_core::{DxMetricKind, SubmitDetail, SubmitSubStage};

    use crate::monitor_metrics::DxCounters;

    #[test]
    fn details_accumulate_under_their_own_json_field_and_resident_bytes_follow_the_latest_value() {
        let sub_stage_keys = [
            "dirty_plan_us_actor_wait",
            "dirty_plan_us_snapshot_staging",
            "dirty_plan_us_snapshot_flushes",
            "dirty_plan_us_dirty_scan",
            "dirty_plan_us_epoch_walk",
            "materialize_us_scan_ops",
            "materialize_us_probe_plan",
            "materialize_us_alloc_buffers",
        ];
        let accumulated = SubmitSubStage::ALL
            .map(SubmitDetail::SubStageMicros)
            .into_iter()
            .zip(sub_stage_keys)
            .chain([
                (SubmitDetail::RawSpansCreated, "raw_spans_created"),
                (SubmitDetail::RawSpansEvictedLru, "raw_spans_evicted_lru"),
                (
                    SubmitDetail::RawSpansEvictedUnmap,
                    "raw_spans_evicted_unmap",
                ),
                (SubmitDetail::UniqueDirtyPages, "uma_unique_dirty_pages"),
                (SubmitDetail::UploadedPages, "uma_uploaded_pages"),
                (
                    SubmitDetail::XmemReadActorCalls,
                    "uma_xmem_read_actor_calls",
                ),
                (
                    SubmitDetail::ImagesHashedUnchanged,
                    "uma_images_hashed_unchanged",
                ),
                (
                    SubmitDetail::CommandSlotWaitMicros,
                    "vk_command_slot_wait_us",
                ),
                (SubmitDetail::GpuBusyMicros, "vk_gpu_busy_us"),
            ]);
        let counters = DxCounters::default();
        let mut expected = Vec::new();
        for (value, (detail, key)) in (1u64..).zip(accumulated) {
            counters.record(DxMetricKind::SubmitDetail(detail), value);
            counters.record(DxMetricKind::SubmitDetail(detail), 100);
            expected.push((key, value + 100));
        }
        for resident in [900, 40] {
            counters.record(
                DxMetricKind::SubmitDetail(SubmitDetail::RawSpansResidentBytes),
                resident,
            );
        }
        expected.push(("raw_spans_resident_bytes", 40));

        let json = match serde_json::to_value(counters.snapshot()) {
            Ok(json) => json,
            Err(err) => panic!("totals must serialize: {err}"),
        };
        for (key, total) in expected {
            assert_eq!(json[key], total, "{key}");
        }
    }
}
