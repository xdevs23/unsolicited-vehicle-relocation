// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::Duration;

use uvr_gfx_core::QueueRole;
use uvr_runtime_core::{DxMetricKind, PhysicalPageStoreConsumer, SubmitStage, UmaSyncCounter};

use super::SubmitProfile;
use crate::pso_resolve::PendingAsyncPipelines;
use crate::queue_submit_stages::{SubmitRequest, prepare_execution_submission};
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
