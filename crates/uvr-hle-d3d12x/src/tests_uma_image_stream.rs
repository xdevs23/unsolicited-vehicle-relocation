// SPDX-License-Identifier: MIT

use std::time::Duration;

use super::{
    BackgroundImageBudget, BackgroundImagePacer, BackgroundImageReport, BackgroundImageUsage,
    MAX_SUBMIT_STREAM_BYTES, MIN_SUBMIT_STREAM_BYTES, SUBMIT_STREAM_TIME,
};

const MIB: u64 = 1 << 20;
const HUGE_BUDGET: u64 = 1 << 30;

fn report(admitted_bytes: u64, has_deferred: bool, elapsed: Duration) -> BackgroundImageReport {
    BackgroundImageReport {
        usage: BackgroundImageUsage {
            admitted_bytes,
            has_deferred,
        },
        elapsed,
    }
}

#[test]
fn budget_admits_up_to_its_limit_but_never_blocks_the_first_image() {
    let budget = BackgroundImageBudget::new(10);
    assert!(budget.try_admit(6));
    assert!(!budget.try_admit(5));
    assert!(budget.try_admit(4));
    assert_eq!(
        budget.usage(),
        BackgroundImageUsage {
            admitted_bytes: 10,
            has_deferred: true
        }
    );

    let oversized = BackgroundImageBudget::new(10);
    assert!(oversized.try_admit(1000));
    assert!(!oversized.try_admit(1));

    let refunded = BackgroundImageBudget::new(10);
    assert!(refunded.try_admit(10));
    refunded.refund(10);
    assert!(refunded.try_admit(10));
    assert!(!refunded.usage().has_deferred);
}

#[test]
fn ceiling_and_ramp_cap_at_256_mib_even_when_chunk_budget_is_larger() {
    assert_eq!(
        BackgroundImagePacer::ceiling_bytes(HUGE_BUDGET),
        MAX_SUBMIT_STREAM_BYTES
    );
    assert_eq!(BackgroundImagePacer::ceiling_bytes(64 * MIB), 64 * MIB);
    assert_eq!(MAX_SUBMIT_STREAM_BYTES, 256 * MIB);

    let mut pacer = BackgroundImagePacer::default();
    let start = pacer.limit_bytes();
    let fast = SUBMIT_STREAM_TIME / 100;
    pacer.note_submit(report(start, false, fast), HUGE_BUDGET);
    assert_eq!(pacer.limit_bytes(), start);
    pacer.note_submit(report(start, true, fast), HUGE_BUDGET);
    assert_eq!(pacer.limit_bytes(), start * 2);
    pacer.note_submit(report(0, true, fast), HUGE_BUDGET);
    assert_eq!(pacer.limit_bytes(), start * 2);
    for _ in 0..16 {
        pacer.note_submit(report(pacer.limit_bytes(), true, fast), HUGE_BUDGET);
    }
    assert_eq!(pacer.limit_bytes(), 256 * MIB);
}

#[test]
fn slow_submits_throttle_below_32_mib_and_small_max_bytes_never_exceeds_cap() {
    let mut pacer = BackgroundImagePacer::default();
    let start = pacer.limit_bytes();
    let affordable = start * 3;
    pacer.note_submit(
        report(affordable * 8, true, SUBMIT_STREAM_TIME * 8),
        HUGE_BUDGET,
    );
    assert_eq!(pacer.limit_bytes(), affordable);

    pacer.note_submit(report(16 * MIB, true, SUBMIT_STREAM_TIME * 2), HUGE_BUDGET);
    assert_eq!(pacer.limit_bytes(), 8 * MIB);

    pacer.note_submit(report(MIB, true, Duration::from_secs(26)), HUGE_BUDGET);
    assert_eq!(pacer.limit_bytes(), MIN_SUBMIT_STREAM_BYTES);
    assert!(pacer.limit_bytes() < start);

    pacer.note_submit(report(16 * MIB, true, SUBMIT_STREAM_TIME / 10), 16 * MIB);
    assert_eq!(pacer.limit_bytes(), 8 * MIB);
    pacer.note_submit(report(16 * MIB, true, SUBMIT_STREAM_TIME / 10), 16 * MIB);
    assert_eq!(pacer.limit_bytes(), 16 * MIB);
    pacer.note_submit(report(16 * MIB, true, SUBMIT_STREAM_TIME / 10), 16 * MIB);
    assert_eq!(pacer.limit_bytes(), 16 * MIB);

    pacer.note_submit(report(2 * MIB, true, Duration::from_secs(10)), 2 * MIB);
    assert_eq!(pacer.limit_bytes(), 2 * MIB);
}

#[test]
fn snapshot_uma_staging_caps_initial_background_budget_at_chunk_budget_ceiling() {
    use uvr_gfx_core::{ContentDigest, DrawVariantKey};

    use crate::descriptor_table_cache::DescriptorTableCache;
    use crate::fast_views::FastTableViews;
    use crate::raw_uma_heap_buffers::UncoveredHeapStaging;
    use crate::state::{
        BoundRootView, BundleRootConstantOverlay, DeviceState, ObjectTables, RecordedCmdOp,
        RecordedDispatchState, RootViewKind, RootViewSource,
    };
    use crate::state_services::D3D12XServices;
    use crate::tests::mock_gfx::{MockGpuHandle, mock_caps, open_mock_device_with_caps};
    use crate::uma_mirror::snapshot_uma_staging;

    let cap_bytes = 8 * MIB;
    let mut caps = mock_caps();
    caps.limits.max_memory_allocation_size = cap_bytes;
    let gpu = open_mock_device_with_caps(MockGpuHandle::new(), caps);
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    tables
        .devices
        .extend([(1, DeviceState::new(Some(gpu), None))]);
    let dispatch = RecordedCmdOp::Dispatch(Box::new(RecordedDispatchState {
        pipeline_digest: ContentDigest::from_bytes([1; 32]),
        variant: DrawVariantKey::default(),
        pso_root_layout: None,
        root_constants: Vec::new(),
        root_constant_overlay: BundleRootConstantOverlay::default(),
        root_views: vec![BoundRootView {
            param_index: 0,
            kind: RootViewKind::Cbv,
            source: RootViewSource::RawUma { gpu_va: 0x10_0000 },
        }],
        root_tables: Vec::new(),
        root_signature: None,
        bound_sampler_heap: None,
        bound_resource_heap: None,
        group_x: 1,
        group_y: 1,
        group_z: 1,
        use_thread_dimensions: false,
    }));
    let services = D3D12XServices::new();
    let mut cache = DescriptorTableCache::new(&tables, 1);
    let snap = match snapshot_uma_staging(
        &services,
        &tables,
        1,
        &[dispatch],
        true,
        UncoveredHeapStaging::Skip,
        &mut cache,
    ) {
        Ok(snap) => snap,
        Err(err) => panic!("snapshot_uma_staging failed: {err}"),
    };
    let Some(staging) = snap.staging else {
        panic!("staging snapshot must exist");
    };
    assert!(staging.background_images.try_admit(6 * MIB));
    assert!(!staging.background_images.try_admit(3 * MIB));
    assert!(staging.background_images.try_admit(2 * MIB));
}
