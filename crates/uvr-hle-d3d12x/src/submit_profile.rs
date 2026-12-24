// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use uvr_runtime_core::{DxMetricKind, SubmitStage, SubmitSubStage, UmaSyncCounter};

use crate::state::D3D12XInner;
use crate::submit_detail::SubmitDetailTally;

const SUBMIT_STAGE_COUNT: usize = 9;

const ALL_STAGES: [SubmitStage; SUBMIT_STAGE_COUNT] = [
    SubmitStage::Materialize,
    SubmitStage::ReadabilitySnapshot,
    SubmitStage::DirtyPlan,
    SubmitStage::Probe,
    SubmitStage::ReadHash,
    SubmitStage::Upload,
    SubmitStage::Translate,
    SubmitStage::GpuSubmit,
    SubmitStage::Commit,
];

const fn stage_index(stage: SubmitStage) -> usize {
    match stage {
        SubmitStage::Materialize => 0,
        SubmitStage::ReadabilitySnapshot => 1,
        SubmitStage::DirtyPlan => 2,
        SubmitStage::Probe => 3,
        SubmitStage::ReadHash => 4,
        SubmitStage::Upload => 5,
        SubmitStage::Translate => 6,
        SubmitStage::GpuSubmit => 7,
        SubmitStage::Commit => 8,
    }
}

thread_local! {
    static THREAD_STAGE_NANOS: [AtomicU64; SUBMIT_STAGE_COUNT] =
        const { [const { AtomicU64::new(0) }; SUBMIT_STAGE_COUNT] };
}

fn add_local_nanos(stage: SubmitStage, nanos: u64) {
    if nanos > 0 {
        THREAD_STAGE_NANOS.with(|slots| {
            let slot = &slots[stage_index(stage)];
            let next = slot.load(Ordering::Relaxed).saturating_add(nanos);
            slot.store(next, Ordering::Relaxed);
        });
    }
}

#[derive(Default)]
struct StageNanos {
    materialize: AtomicU64,
    readability_snapshot: AtomicU64,
    dirty_plan: AtomicU64,
    probe: AtomicU64,
    read_hash: AtomicU64,
    upload: AtomicU64,
    translate: AtomicU64,
    gpu_submit: AtomicU64,
    commit: AtomicU64,
}

impl StageNanos {
    const fn of(&self, stage: SubmitStage) -> &AtomicU64 {
        match stage {
            SubmitStage::Materialize => &self.materialize,
            SubmitStage::ReadabilitySnapshot => &self.readability_snapshot,
            SubmitStage::DirtyPlan => &self.dirty_plan,
            SubmitStage::Probe => &self.probe,
            SubmitStage::ReadHash => &self.read_hash,
            SubmitStage::Upload => &self.upload,
            SubmitStage::Translate => &self.translate,
            SubmitStage::GpuSubmit => &self.gpu_submit,
            SubmitStage::Commit => &self.commit,
        }
    }
}

#[derive(Default)]
pub(crate) struct SubmitProfile {
    stages: StageNanos,
    xmem_snapshots: AtomicU64,
    proc_maps_snapshots: AtomicU64,
    detail: SubmitDetailTally,
}

fn add(counter: &AtomicU64, delta: u64) {
    if delta > 0 {
        let earlier = counter.fetch_add(delta, Ordering::Relaxed);
        debug_assert!(earlier <= u64::MAX - delta);
    }
}

impl SubmitProfile {
    pub(crate) fn local_stage_nanos(stage: SubmitStage) -> u64 {
        THREAD_STAGE_NANOS.with(|slots| slots[stage_index(stage)].load(Ordering::Relaxed))
    }

    pub(crate) fn add_local_excluded_nanos(stage: SubmitStage, nanos: u64) {
        add_local_nanos(stage, nanos);
    }

    fn local_total_nanos(stages: &[SubmitStage]) -> u64 {
        THREAD_STAGE_NANOS.with(|slots| {
            stages.iter().fold(0u64, |acc, &stage| {
                acc.saturating_add(slots[stage_index(stage)].load(Ordering::Relaxed))
            })
        })
    }

    fn add_elapsed(&self, stage: SubmitStage, elapsed: Duration) {
        let nanos = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        add(self.stages.of(stage), nanos);
        add_local_nanos(stage, nanos);
    }

    pub(crate) fn total_elapsed(&self, stages: &[SubmitStage]) -> Duration {
        stages
            .iter()
            .map(|&stage| Duration::from_nanos(self.stages.of(stage).load(Ordering::Relaxed)))
            .sum()
    }

    pub(crate) fn time<T>(&self, stage: SubmitStage, work: impl FnOnce() -> T) -> T {
        self.time_excluding(stage, &[], work)
    }

    pub(crate) fn time_excluding<T>(
        &self,
        stage: SubmitStage,
        nested: &[SubmitStage],
        work: impl FnOnce() -> T,
    ) -> T {
        let nested_before = Self::local_total_nanos(nested);
        let started = Instant::now();
        let outcome = work();
        let elapsed = started.elapsed();
        let nested_nanos = Self::local_total_nanos(nested).saturating_sub(nested_before);
        self.add_elapsed(
            stage,
            elapsed.saturating_sub(Duration::from_nanos(nested_nanos)),
        );
        outcome
    }

    pub(crate) fn time_sub_stage_excluding<T>(
        &self,
        sub_stage: SubmitSubStage,
        nested: &[SubmitStage],
        work: impl FnOnce() -> T,
    ) -> T {
        let nested_before = Self::local_total_nanos(nested);
        let started = Instant::now();
        let outcome = work();
        let elapsed = started.elapsed();
        let nested_nanos = Self::local_total_nanos(nested).saturating_sub(nested_before);
        self.detail.add_elapsed(
            sub_stage,
            elapsed.saturating_sub(Duration::from_nanos(nested_nanos)),
        );
        outcome
    }

    pub(crate) const fn detail(&self) -> &SubmitDetailTally {
        &self.detail
    }

    pub(crate) fn count_xmem_snapshot(&self) {
        add(&self.xmem_snapshots, 1);
    }

    pub(crate) fn count_proc_maps_snapshot(&self) {
        add(&self.proc_maps_snapshots, 1);
    }

    pub(crate) fn record(&self, inner: &D3D12XInner) {
        for stage in ALL_STAGES {
            let micros = u64::try_from(self.total_elapsed(&[stage]).as_micros());
            record_nonzero(
                inner,
                DxMetricKind::SubmitStageMicros(stage),
                micros.unwrap_or(u64::MAX),
            );
        }
        for (kind, counter) in [
            (UmaSyncCounter::XmemSnapshots, &self.xmem_snapshots),
            (UmaSyncCounter::ProcMapsSnapshots, &self.proc_maps_snapshots),
        ] {
            let count = counter.load(Ordering::Relaxed);
            record_nonzero(inner, DxMetricKind::UmaSync(kind), count);
        }
        self.detail.record(inner);
    }
}

pub(crate) fn record_nonzero(inner: &D3D12XInner, kind: DxMetricKind, count: u64) {
    if count > 0 {
        inner.record_dx_metric(kind, count);
    }
}

#[cfg(test)]
#[path = "tests_submit_profile.rs"]
mod tests;
