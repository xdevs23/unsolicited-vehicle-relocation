// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_gfx_core::QueueRole;
use uvr_runtime_core::{
    DxMetricKind, PhysicalPageStoreConsumer, SubmitDetail, SubmitStage, SubmitSubStage,
    UmaSyncCounter,
};

use super::SubmitProfile;
use crate::pso_resolve::PendingAsyncPipelines;
use crate::queue_submit_stages::{SubmitRequest, prepare_execution_submission};
use crate::submit_detail::SnapshotTiming;
use crate::tests_live_uma_fixture::{RecordedProfile, UniformPageStore};
use crate::tests_uma_image_sync_state::{release_all, setup_sync_harness};

#[test]
fn nested_stage_time_is_attributed_only_to_the_nested_stage() {
    let profile = SubmitProfile::default();
    let nested = Duration::from_hours(1);
    let outcome = profile.time_excluding(SubmitStage::Materialize, &[SubmitStage::Probe], || {
        profile.add_elapsed(SubmitStage::Probe, nested);
        17
    });
    assert_eq!(outcome, 17);
    assert_eq!(profile.total_elapsed(&[SubmitStage::Probe]), nested);
    assert_eq!(
        profile.total_elapsed(&[SubmitStage::Materialize]),
        Duration::ZERO
    );
}

#[test]
fn recorded_profile_reports_whole_microseconds_and_counts() {
    let profile = SubmitProfile::default();
    profile.add_elapsed(SubmitStage::Upload, Duration::from_nanos(1_500));
    profile.add_elapsed(SubmitStage::Upload, Duration::from_nanos(2_700));
    profile.add_elapsed(SubmitStage::Commit, Duration::from_nanos(3_100));
    profile.count_xmem_snapshot();
    profile.count_proc_maps_snapshot();
    profile.count_proc_maps_snapshot();
    let recorded = RecordedProfile::of(&profile);
    let micros = |stage| recorded.metric(DxMetricKind::SubmitStageMicros(stage));
    assert_eq!(micros(SubmitStage::Upload), 4);
    assert_eq!(micros(SubmitStage::Commit), 3);
    assert_eq!(micros(SubmitStage::Translate), 0);
    for (counter, expected) in [
        (UmaSyncCounter::XmemSnapshots, 1),
        (UmaSyncCounter::ProcMapsSnapshots, 2),
    ] {
        assert_eq!(recorded.counter(counter), expected);
    }
}

#[test]
fn concurrent_thread_nested_stage_never_subtracts_from_calling_thread_probe() {
    let profile = Arc::new(SubmitProfile::default());
    let bg_profile = Arc::clone(&profile);
    let elapsed_probe = profile.time_excluding(
        SubmitStage::Probe,
        &[SubmitStage::ReadabilitySnapshot],
        || {
            let handle = std::thread::spawn(move || {
                bg_profile.add_elapsed(SubmitStage::ReadabilitySnapshot, Duration::from_hours(1));
            });
            assert!(handle.join().is_ok());
            42
        },
    );
    assert_eq!(elapsed_probe, 42);
    assert!(profile.total_elapsed(&[SubmitStage::Probe]) > Duration::ZERO);
    assert_eq!(
        profile.total_elapsed(&[SubmitStage::ReadabilitySnapshot]),
        Duration::from_hours(1)
    );
}

#[test]
fn preparing_a_submission_times_every_stage_it_passes() {
    let hx = setup_sync_harness(true, None);
    let store = Arc::new(UniformPageStore::new(0, &[]));
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as _);
    let profile = SubmitProfile::default();
    let prepared = prepare_execution_submission(
        &hx.module.inner,
        SubmitRequest {
            queue_handle: hx.queue.handle,
            dev_handle: hx.dev.handle,
            role: QueueRole::Graphics,
            recorded_ops: Arc::from([]),
            live_guest_mem: true,
            pending_async: PendingAsyncPipelines::new(),
        },
        &profile,
    );
    assert!(prepared.is_ok());
    assert_eq!(store.snapshots(), 1);
    for stage in [
        SubmitStage::ReadabilitySnapshot,
        SubmitStage::Materialize,
        SubmitStage::DirtyPlan,
        SubmitStage::Translate,
    ] {
        assert!(
            profile.total_elapsed(&[stage]) > Duration::ZERO,
            "{stage:?}"
        );
    }
    assert_eq!(
        profile.total_elapsed(&[SubmitStage::GpuSubmit]),
        Duration::ZERO
    );
    release_all(&hx.module, hx.owned);
}

#[test]
fn sub_stage_times_are_recorded_separately_and_actor_wait_ends_when_the_actor_starts() {
    let profile = SubmitProfile::default();
    let requested_at = Instant::now();
    profile.detail().add_snapshot_timing(
        requested_at,
        &SnapshotTiming {
            entered_actor_at: requested_at + Duration::from_micros(250),
            staging: Duration::from_micros(30),
            flushes: Duration::from_nanos(4_900),
        },
    );
    profile.detail().add_elapsed(
        SubmitSubStage::MaterializeScanOps,
        Duration::from_micros(700),
    );
    profile.detail().count_images_hashed_unchanged(3);
    let recorded = RecordedProfile::of(&profile);
    let detail = |detail| recorded.metric(DxMetricKind::SubmitDetail(detail));
    let expected = [250, 30, 4, 0, 0, 700, 0, 0];
    for (sub_stage, micros) in SubmitSubStage::ALL.into_iter().zip(expected) {
        assert_eq!(
            detail(SubmitDetail::SubStageMicros(sub_stage)),
            micros,
            "{sub_stage:?}"
        );
    }
    assert_eq!(detail(SubmitDetail::ImagesHashedUnchanged), 3);
}

#[test]
fn materialize_probe_plan_sub_stage_excludes_probe_and_readability_snapshot() {
    let profile = SubmitProfile::default();
    let nested = Duration::from_hours(1);
    let outcome = profile.time_excluding(
        SubmitStage::Materialize,
        &[SubmitStage::ReadabilitySnapshot, SubmitStage::Probe],
        || {
            profile.time_sub_stage_excluding(
                SubmitSubStage::MaterializeProbePlan,
                &[SubmitStage::ReadabilitySnapshot, SubmitStage::Probe],
                || {
                    profile.add_elapsed(SubmitStage::Probe, nested);
                    profile.add_elapsed(SubmitStage::ReadabilitySnapshot, nested);
                    99
                },
            )
        },
    );
    assert_eq!(outcome, 99);
    let recorded = RecordedProfile::of(&profile);
    let materialize_us = recorded.metric(DxMetricKind::SubmitStageMicros(SubmitStage::Materialize));
    let probe_plan_us = recorded.metric(DxMetricKind::SubmitDetail(SubmitDetail::SubStageMicros(
        SubmitSubStage::MaterializeProbePlan,
    )));
    assert_eq!(probe_plan_us, 0);
    assert!(probe_plan_us <= materialize_us);
}
