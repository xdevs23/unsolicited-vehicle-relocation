// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use uvr_gfx_core::{GfxError, SubmissionTicket};
use uvr_runtime_core::{DxMetricKind, SubmitDetail, SubmitStage, SubmitSubStage};

use crate::queue_submit_prepare::GpuSubmission;
use crate::state::D3D12XInner;
use crate::submit_profile::{SubmitProfile, record_nonzero};

pub(crate) struct SnapshotTiming {
    pub(crate) entered_actor_at: Instant,
    pub(crate) staging: Duration,
    pub(crate) flushes: Duration,
}

#[derive(Default)]
struct AtomicTally(AtomicU64);

impl AtomicTally {
    fn add(&self, delta: u64) {
        let earlier = self.0.fetch_add(delta, Ordering::Relaxed);
        debug_assert!(earlier <= u64::MAX - delta);
    }

    fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

#[derive(Default)]
pub(crate) struct SubmitDetailTally {
    sub_stage_nanos: [AtomicTally; SubmitSubStage::ALL.len()],
    unique_dirty_pages: AtomicTally,
    uploaded_pages: AtomicTally,
    images_hashed_unchanged: AtomicTally,
}

impl SubmitDetailTally {
    pub(crate) fn add_elapsed(&self, sub_stage: SubmitSubStage, elapsed: Duration) {
        let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        for (stage, tally) in SubmitSubStage::ALL.iter().zip(&self.sub_stage_nanos) {
            if *stage == sub_stage {
                tally.add(nanos);
            }
        }
    }

    pub(crate) fn time<T>(&self, sub_stage: SubmitSubStage, work: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let outcome = work();
        self.add_elapsed(sub_stage, started.elapsed());
        outcome
    }

    pub(crate) fn add_snapshot_timing(&self, requested_at: Instant, timing: &SnapshotTiming) {
        self.add_elapsed(
            SubmitSubStage::DirtyPlanActorWait,
            timing
                .entered_actor_at
                .saturating_duration_since(requested_at),
        );
        self.add_elapsed(SubmitSubStage::DirtyPlanSnapshotStaging, timing.staging);
        self.add_elapsed(SubmitSubStage::DirtyPlanSnapshotFlushes, timing.flushes);
    }

    pub(crate) fn count_uploaded_pages(&self, unique: u64, uploaded: u64) {
        self.unique_dirty_pages.add(unique);
        self.uploaded_pages.add(uploaded);
    }

    pub(crate) fn count_images_hashed_unchanged(&self, images: u64) {
        self.images_hashed_unchanged.add(images);
    }

    pub(crate) fn record(&self, inner: &D3D12XInner) {
        let sub_stages =
            SubmitSubStage::ALL
                .iter()
                .zip(&self.sub_stage_nanos)
                .map(|(&stage, nanos)| {
                    let micros = Duration::from_nanos(nanos.get()).as_micros();
                    (
                        SubmitDetail::SubStageMicros(stage),
                        u64::try_from(micros).unwrap_or(u64::MAX),
                    )
                });
        let counts = [
            (SubmitDetail::UniqueDirtyPages, &self.unique_dirty_pages),
            (SubmitDetail::UploadedPages, &self.uploaded_pages),
            (
                SubmitDetail::ImagesHashedUnchanged,
                &self.images_hashed_unchanged,
            ),
        ]
        .map(|(detail, tally)| (detail, tally.get()));
        for (detail, count) in sub_stages.chain(counts) {
            record_nonzero(inner, DxMetricKind::SubmitDetail(detail), count);
        }
    }
}

pub(crate) fn submit_to_gpu(
    inner: &D3D12XInner,
    profile: &SubmitProfile,
    submission: &GpuSubmission,
    waits: &[SubmissionTicket],
) -> Result<SubmissionTicket, GfxError> {
    let gpu_dev = submission.gpu_dev.as_ref();
    let submitted = profile.time(SubmitStage::GpuSubmit, || {
        gpu_dev.submit_ops(submission.role, &submission.gpu_ops, waits)
    });
    let timing = gpu_dev.take_submission_timing();
    for (detail, micros) in [
        (
            SubmitDetail::CommandSlotWaitMicros,
            timing.command_slot_wait_us,
        ),
        (SubmitDetail::GpuBusyMicros, timing.gpu_busy_us),
    ] {
        record_nonzero(inner, DxMetricKind::SubmitDetail(detail), micros);
    }
    submitted
}
