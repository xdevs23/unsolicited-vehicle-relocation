// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::thread;

use uvr_gfx_core::{
    FramePaceSample, GfxError, PipelineResolver, PipelineResolverConfig, PipelineTier,
    PipelineTimestampSample, ShaderStage, StageBytecodeRef, ceil_timestamp_period_ns,
};

use crate::cost_model::{CandidateVerdict, PipelineTimingAccumulator, select_faster_candidate};
use crate::resolver::Tier1PipelineResolver;
use crate::tests_fixtures::{SampleGraphicsInput, sample_compute_input, tier2_test_config};
use crate::tests_mock::{MockDevice, MockTicketMode};
use crate::tests_tier2_cost_model::{
    build_recording_tools, drain_to_swap, push_timing_samples_and_advance, ticket, timestamp_caps,
};
use crate::worker::HeadroomRegime;

#[test]
fn multi_sample_stability_and_noise_tolerance_reject_single_sample_and_jitter() {
    let mut single_inc = PipelineTimingAccumulator::default();
    single_inc.record(20_000_000, 1);
    let mut single_chal = PipelineTimingAccumulator::default();
    single_chal.record(10_000_000, 1);
    assert!(!single_inc.is_stable());
    assert_eq!(
        select_faster_candidate(single_inc, single_chal, 2),
        CandidateVerdict::KeepIncumbent
    );

    let mut two_inc = single_inc;
    two_inc.record(20_000_000, 1);
    let mut two_chal = single_chal;
    two_chal.record(10_000_000, 1);
    assert!(!two_inc.is_stable());
    assert_eq!(
        select_faster_candidate(two_inc, two_chal, 2),
        CandidateVerdict::KeepIncumbent
    );

    let mut one_ns_inc = PipelineTimingAccumulator::default();
    let mut one_ns_chal = PipelineTimingAccumulator::default();
    for _ in 0..3 {
        one_ns_inc.record(10_000_000, 1);
        one_ns_chal.record(9_999_999, 1);
    }
    assert_eq!(
        select_faster_candidate(one_ns_inc, one_ns_chal, 2),
        CandidateVerdict::KeepIncumbent
    );

    let mut jitter_inc = PipelineTimingAccumulator::default();
    for ns in [10_000, 10_500, 9_500] {
        jitter_inc.record(ns, 1);
    }
    let mut jitter_chal = PipelineTimingAccumulator::default();
    for ns in [9_800, 10_300, 9_300] {
        jitter_chal.record(ns, 1);
    }
    assert_eq!(
        select_faster_candidate(jitter_inc, jitter_chal, 2),
        CandidateVerdict::KeepIncumbent
    );

    let mut clear_chal = PipelineTimingAccumulator::default();
    for ns in [8_200, 8_400, 8_300] {
        clear_chal.record(ns, 1);
    }
    assert_eq!(
        select_faster_candidate(jitter_inc, clear_chal, 2),
        CandidateVerdict::AdoptChallenger
    );
}

#[test]
fn abandoned_evaluating_trial_expires_restores_incumbent_and_retires_challenger() {
    let caps = timestamp_caps(true, false);
    let (device, counters) = MockDevice::with_capabilities(caps);
    counters.update(|g| g.ticket_mode = MockTicketMode::Explicit(HashSet::new()));
    let (tools, _records) = build_recording_tools();
    let resolver = match Tier1PipelineResolver::new(device, tools, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };

    let gfx = SampleGraphicsInput::new(101);
    let stages = gfx.stages();
    let t1 = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve 1 failed: {err}"),
    };
    assert!(
        resolver
            .resolve_graphics(&gfx.desc, &gfx.variant, &stages)
            .is_ok()
    );
    assert_eq!(
        push_timing_samples_and_advance(
            &resolver,
            &counters,
            t1.handle,
            &[50_000_000, 50_000_000, 50_000_000],
            1,
        ),
        0
    );
    drain_to_swap(&resolver, Some(ticket(5)));
    let challenger = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve challenger failed: {err}"),
    };
    assert_eq!(challenger.tier, PipelineTier::Tier2Optimized);
    assert!(resolver.cache.has_active_evaluations());

    let mut expired_swaps = 0u64;
    let mut expiry_ticket = ticket(10);
    for step in 0..8u64 {
        let frame_ticket = ticket(10 + step);
        let report = match resolver
            .apply_frame_boundary(Some(frame_ticket), HeadroomRegime::Open { concurrency: 1 })
        {
            Ok(r) => r,
            Err(err) => panic!("silent frame boundary {step} failed: {err}"),
        };
        if report.completed_swaps > 0 {
            expired_swaps = expired_swaps.saturating_add(report.completed_swaps);
            expiry_ticket = frame_ticket;
            break;
        }
    }
    assert_eq!(expired_swaps, 1);
    assert!(!resolver.cache.has_active_evaluations());
    assert!(!counters.snapshot().timestamps.enabled);

    let restored = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve after expiry failed: {err}"),
    };
    assert_eq!(restored.handle, t1.handle);
    assert_eq!(restored.tier, PipelineTier::Tier1FastLinked);

    counters.update(move |g| {
        if let MockTicketMode::Explicit(set) = &mut g.ticket_mode {
            set.extend([expiry_ticket]);
        }
    });
    let retire_report = match resolver
        .apply_frame_boundary(Some(ticket(30)), HeadroomRegime::Open { concurrency: 1 })
    {
        Ok(r) => r,
        Err(err) => panic!("retirement boundary failed: {err}"),
    };
    assert_eq!(retire_report.retired_handles, 1);
    assert!(
        counters
            .snapshot()
            .destroyed_pipeline_handles
            .contains(&challenger.handle)
    );
}

#[test]
fn cancelled_followup_trial_settles_without_requeue_loop_or_template_leak() {
    let caps = timestamp_caps(true, false);
    let (device, counters) = MockDevice::with_capabilities(caps);
    let (tools, _records) = build_recording_tools();
    let resolver = match Tier1PipelineResolver::new(device, tools, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };

    let gfx = SampleGraphicsInput::new(102);
    let stages = gfx.stages();
    let t1 = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve 1 failed: {err}"),
    };
    assert!(
        resolver
            .resolve_graphics(&gfx.desc, &gfx.variant, &stages)
            .is_ok()
    );
    assert_eq!(
        push_timing_samples_and_advance(
            &resolver,
            &counters,
            t1.handle,
            &[50_000_000, 50_000_000, 50_000_000],
            1,
        ),
        0
    );
    drain_to_swap(&resolver, Some(ticket(5)));
    let lto = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve LTO failed: {err}"),
    };
    assert_eq!(lto.tier, PipelineTier::Tier2Optimized);

    assert_eq!(
        push_timing_samples_and_advance(
            &resolver,
            &counters,
            lto.handle,
            &[70_000_000, 70_000_000],
            10
        ),
        0
    );
    counters.update(move |g| {
        g.pending_timestamps.push(PipelineTimestampSample {
            handle: lto.handle,
            gpu_duration_ns: 70_000_000,
            invocation_count: 1,
        });
    });
    let rollback = match resolver.apply_frame_boundary(Some(ticket(12)), HeadroomRegime::Tight) {
        Ok(r) => r.completed_swaps,
        Err(err) => panic!("tight rollback boundary failed: {err}"),
    };
    assert_eq!(rollback, 1);

    assert_eq!(resolver.persist_cache_on_shutdown(), Ok(0));
    assert!(
        resolver
            .apply_frame_boundary(Some(ticket(20)), HeadroomRegime::Tight)
            .is_ok()
    );
    assert!(!counters.snapshot().timestamps.enabled);

    assert_eq!(
        push_timing_samples_and_advance(
            &resolver,
            &counters,
            t1.handle,
            &[90_000_000, 90_000_000, 90_000_000],
            30,
        ),
        0
    );
    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.tier2_pending, 0);
    assert_eq!(counters.snapshot().lto_links, 1);
    assert_eq!(counters.snapshot().monolithic_created, 0);
}

#[test]
fn drain_timestamps_error_in_frame_boundary_never_leaks_finished_tier2_handles() {
    let caps = timestamp_caps(true, false);
    let (device, counters) = MockDevice::with_capabilities(caps);
    let (tools, _records) = build_recording_tools();
    let resolver = match Tier1PipelineResolver::new(device, tools, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };

    let gfx = SampleGraphicsInput::new(103);
    let stages = gfx.stages();
    let t1 = match resolver.resolve_graphics(&gfx.desc, &gfx.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("resolve 1 failed: {err}"),
    };
    assert!(
        resolver
            .resolve_graphics(&gfx.desc, &gfx.variant, &stages)
            .is_ok()
    );
    assert_eq!(
        push_timing_samples_and_advance(
            &resolver,
            &counters,
            t1.handle,
            &[50_000_000, 50_000_000, 50_000_000],
            1,
        ),
        0
    );
    counters.wait_for_lto_count(1);

    counters.update(|g| g.timestamps.fail_drain = true);
    let failed =
        resolver.apply_frame_boundary(Some(ticket(10)), HeadroomRegime::Open { concurrency: 1 });
    assert_eq!(failed, Err(GfxError::DeviceUnavailable));

    counters.update(|g| g.timestamps.fail_drain = false);
    let recovered = match resolver
        .apply_frame_boundary(Some(ticket(11)), HeadroomRegime::Open { concurrency: 1 })
    {
        Ok(r) => r,
        Err(err) => panic!("recovered frame boundary failed: {err}"),
    };
    assert_eq!(recovered.completed_swaps, 1);

    drop(resolver);
    let snap = counters.snapshot();
    assert_eq!(
        snap.pipelines_destroyed,
        snap.fast_links + snap.lto_links + snap.monolithic_created + snap.compute_created
    );
}

#[test]
fn disabled_tier2_and_idle_frame_boundary_skip_timestamps_and_budget_queries() {
    let caps = timestamp_caps(true, true);
    let (device, counters) = MockDevice::with_capabilities(caps);
    let (tools, _records) = build_recording_tools();
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: false,
    };
    let resolver = match Tier1PipelineResolver::new(device, tools, &config) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };

    let (cs_desc, cs_bytes, cs_digest) = sample_compute_input(104);
    let cs_stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };
    assert!(resolver.resolve_compute(&cs_desc, cs_stage).is_ok());
    assert!(!counters.snapshot().timestamps.enabled);

    let report = match resolver.on_frame_boundary(FramePaceSample {
        frame_duration_ns: NonZeroU64::new(4_000_000),
        target_frame_ns: NonZeroU64::new(16_666_667),
        latest_gpu_ticket: None,
    }) {
        Ok(r) => r,
        Err(err) => panic!("on_frame_boundary failed: {err}"),
    };
    assert_eq!(report.completed_swaps, 0);
    assert_eq!(counters.snapshot().refresh_budget_calls, 0);
}

#[test]
fn tier2_enabled_fast_paths_frame_boundary_when_no_timestamps_arrived() {
    let caps = timestamp_caps(true, false);
    let (device, counters) = MockDevice::with_capabilities(caps);
    let (tools, _records) = build_recording_tools();
    let resolver = match Tier1PipelineResolver::new(device, tools, &tier2_test_config()) {
        Ok(r) => r,
        Err(err) => panic!("resolver init failed: {err}"),
    };

    let sample = FramePaceSample {
        frame_duration_ns: NonZeroU64::new(4_000_000),
        target_frame_ns: NonZeroU64::new(16_666_667),
        latest_gpu_ticket: None,
    };
    assert!(resolver.on_frame_boundary(sample).is_ok());
    assert_eq!(counters.snapshot().refresh_budget_calls, 0);
    assert!(!counters.snapshot().timestamps.enabled);

    let gfx = SampleGraphicsInput::new(105);
    let stages = gfx.stages();
    assert!(
        resolver
            .resolve_graphics(&gfx.desc, &gfx.variant, &stages)
            .is_ok()
    );
    assert!(counters.snapshot().timestamps.enabled);
    assert!(resolver.on_frame_boundary(sample).is_ok());
    assert_eq!(counters.snapshot().refresh_budget_calls, 0);

    drop(resolver);
    assert!(!counters.snapshot().timestamps.enabled);
}

#[test]
fn quantization_floor_uses_actual_gpu_timestamp_period_and_median_rejects_outlier() {
    assert_eq!(ceil_timestamp_period_ns(0.5), Some(1));
    assert_eq!(ceil_timestamp_period_ns(1.0), Some(1));
    assert_eq!(ceil_timestamp_period_ns(40.0), Some(40));
    assert_eq!(ceil_timestamp_period_ns(83.333_336), Some(84));
    assert_eq!(ceil_timestamp_period_ns(0.0), None);
    assert_eq!(ceil_timestamp_period_ns(f32::NAN), None);

    let mut caps = timestamp_caps(true, false);
    caps.limits.timestamp_period_ns_bits = 40.0f32.to_bits();
    let quant_ns = caps.timestamp_pair_quantization_ns();
    assert_eq!(quant_ns, 80);

    let mut inc = PipelineTimingAccumulator::default();
    let mut chal = PipelineTimingAccumulator::default();
    for _ in 0..3 {
        inc.record(10_000, 1);
        chal.record(9_920, 1);
    }
    assert_eq!(
        select_faster_candidate(inc, chal, quant_ns),
        CandidateVerdict::KeepIncumbent
    );

    let mut faster = PipelineTimingAccumulator::default();
    for _ in 0..3 {
        faster.record(9_919, 1);
    }
    assert_eq!(
        select_faster_candidate(inc, faster, quant_ns),
        CandidateVerdict::AdoptChallenger
    );

    let mut outlier = PipelineTimingAccumulator::default();
    for ns in [10_000, 50_000, 10_000] {
        outlier.record(ns, 1);
    }
    assert_eq!(outlier.median_gpu_ns(), Some(10_000));
}

#[test]
fn serialized_timestamp_toggles_never_duplicate_under_concurrent_access() {
    let caps = timestamp_caps(true, false);
    let (device, counters) = MockDevice::with_capabilities(caps);
    let (tools, _records) = build_recording_tools();
    let resolver = match Tier1PipelineResolver::new(device, tools, &tier2_test_config()) {
        Ok(r) => Arc::new(r),
        Err(err) => panic!("resolver init failed: {err}"),
    };

    let sample = FramePaceSample {
        frame_duration_ns: NonZeroU64::new(4_000_000),
        target_frame_ns: NonZeroU64::new(16_666_667),
        latest_gpu_ticket: None,
    };
    let mut handles = Vec::new();
    for worker_idx in 0..4u8 {
        let shared = Arc::clone(&resolver);
        handles.push(thread::spawn(move || {
            let gfx = SampleGraphicsInput::new(120 + worker_idx);
            let stages = gfx.stages();
            for _ in 0..4 {
                assert!(
                    shared
                        .resolve_graphics(&gfx.desc, &gfx.variant, &stages)
                        .is_ok()
                );
                assert!(shared.on_frame_boundary(sample).is_ok());
            }
        }));
    }
    for handle in handles {
        assert!(handle.join().is_ok());
    }
    let before_drop = resolver.next_frame_index();
    assert!(before_drop > 16);
    drop(resolver);

    let snap = counters.snapshot();
    assert!(!snap.timestamps.enabled);
    assert_eq!(snap.timestamp_toggles.first().copied(), Some(true));
    assert_eq!(snap.timestamp_toggles.last().copied(), Some(false));
    for pair in snap.timestamp_toggles.windows(2) {
        assert_ne!(pair[0], pair[1]);
    }
}
