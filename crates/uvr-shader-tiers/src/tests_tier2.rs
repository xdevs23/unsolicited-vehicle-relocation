// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::num::NonZeroU64;

use uvr_gfx_core::{
    FramePaceSample, MemoryPressure, PipelineResolver, PipelineResolverConfig, PipelineTier,
    QueueRole, SubmissionTicket, TimelinePoint,
};

use crate::headroom::{CpuTickSample, HeadroomTracker, cpu_tick_sample, evaluate_cpu_idle_cores};
use crate::tests_fixtures::{
    SampleGraphicsInput, create_resolver_with, create_tier1_resolver_with, tier2_test_config,
    wait_for_lto_count,
};
use crate::tests_mock::{MockCountersHandle, MockDevice, MockLtoBehavior, MockTicketMode};
use crate::worker::HeadroomRegime;

struct GateReleaseGuard {
    counters: MockCountersHandle,
}

impl Drop for GateReleaseGuard {
    fn drop(&mut self) {
        self.counters.try_update(|c| {
            c.lto_behavior = MockLtoBehavior::Normal;
        });
    }
}

fn nz(v: u64) -> Option<NonZeroU64> {
    NonZeroU64::new(v)
}

fn graphics_ticket(point: u64) -> SubmissionTicket {
    let Some(nz_point) = NonZeroU64::new(point) else {
        panic!("ticket point must be non-zero");
    };
    SubmissionTicket {
        role: QueueRole::Graphics,
        point: TimelinePoint::new(nz_point),
    }
}

#[test]
fn tier2_disabled_performs_zero_promotions_and_preserves_tier1() {
    let (device, counters) = MockDevice::new(true);
    let config = PipelineResolverConfig {
        enable_tier2: false,
        cache_dir: None,
        async_graphics_compile: false,
    };
    let resolver = create_resolver_with(device, &config);
    let input = SampleGraphicsInput::new(1);
    let stages = input.stages();

    let first = match resolver.resolve_graphics(&input.desc, &input.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("first resolve failed: {err}"),
    };
    assert_eq!(first.tier, PipelineTier::Tier1FastLinked);
    let second = match resolver.resolve_graphics(&input.desc, &input.variant, &stages) {
        Ok(r) => r,
        Err(err) => panic!("second resolve failed: {err}"),
    };
    assert_eq!(second.tier, PipelineTier::Tier1FastLinked);
    assert_eq!(second.handle, first.handle);

    let report = match resolver.on_frame_boundary(FramePaceSample {
        frame_duration_ns: nz(4_000_000),
        target_frame_ns: nz(16_666_667),
        latest_gpu_ticket: None,
    }) {
        Ok(r) => r,
        Err(err) => panic!("on_frame_boundary failed: {err}"),
    };
    assert_eq!(report.queued_tier2_jobs, 0);
    assert_eq!(report.completed_swaps, 0);
    assert_eq!(report.retired_handles, 0);

    let persisted = match resolver.flush_and_persist_cache() {
        Ok(bytes) => bytes,
        Err(err) => panic!("flush failed: {err}"),
    };
    assert_eq!(persisted, 0);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.tier2_promoted, 0);
    assert_eq!(stats.tier2_swapped, 0);
    assert_eq!(stats.tier2_pending, 0);

    let c = counters.snapshot();
    assert_eq!(c.fast_links, 1);
    assert_eq!(c.lto_links, 0);
}

fn eval_regime(
    tracker: &mut HeadroomTracker,
    duration_ns: Option<u64>,
    target_ns: Option<u64>,
    budgets: bool,
    pressure: Option<MemoryPressure>,
    cpu: Option<CpuTickSample>,
) -> HeadroomRegime {
    let sample = FramePaceSample {
        frame_duration_ns: duration_ns.and_then(nz),
        target_frame_ns: target_ns.and_then(nz),
        latest_gpu_ticket: None,
    };
    tracker.evaluate_regime_with_samples(sample, budgets, pressure, cpu, 0)
}

#[test]
fn headroom_enforces_frame_baseline_memory_pressure_and_cpu_core_idle() {
    let t0 = CpuTickSample {
        total: 100,
        available: 50,
    };
    let busy = CpuTickSample {
        total: 200,
        available: 74,
    };
    let idle_one_core = CpuTickSample {
        total: 200,
        available: 75,
    };
    assert_eq!(evaluate_cpu_idle_cores(None, Some(t0), 4, None), None);
    assert_eq!(evaluate_cpu_idle_cores(Some(t0), Some(t0), 4, None), None);
    assert_eq!(
        evaluate_cpu_idle_cores(Some(t0), Some(t0), 4, Some(1)),
        Some(1)
    );
    assert_eq!(
        evaluate_cpu_idle_cores(Some(t0), Some(busy), 4, Some(1)),
        Some(0)
    );
    assert_eq!(
        evaluate_cpu_idle_cores(Some(t0), Some(idle_one_core), 4, Some(0)),
        Some(1)
    );

    let mut tracker = HeadroomTracker::new();
    let nom = Some(MemoryPressure::Nominal);
    let zero_cpu = Some(CpuTickSample {
        total: 0,
        available: 0,
    });
    let full_idle = Some(CpuTickSample {
        total: 1_000,
        available: 1_000,
    });
    assert_eq!(
        eval_regime(&mut tracker, None, Some(16_666_667), false, nom, zero_cpu),
        HeadroomRegime::Boot
    );
    assert!(matches!(
        eval_regime(&mut tracker, Some(10_000_000), None, false, nom, full_idle),
        HeadroomRegime::Open { .. }
    ));
    assert!(matches!(
        eval_regime(&mut tracker, Some(9_000_000), None, false, nom, full_idle),
        HeadroomRegime::Open { .. }
    ));
    assert_eq!(
        eval_regime(&mut tracker, Some(20_000_000), None, false, nom, full_idle),
        HeadroomRegime::Tight
    );
    assert_eq!(
        eval_regime(
            &mut tracker,
            Some(4_000_000),
            Some(16_666_667),
            true,
            None,
            full_idle
        ),
        HeadroomRegime::Tight
    );
    assert_eq!(
        eval_regime(
            &mut tracker,
            Some(4_000_000),
            Some(16_666_667),
            true,
            Some(MemoryPressure::Elevated),
            full_idle,
        ),
        HeadroomRegime::Tight
    );
    assert!(matches!(
        eval_regime(
            &mut tracker,
            Some(4_000_000),
            Some(16_666_667),
            true,
            nom,
            full_idle
        ),
        HeadroomRegime::Open { .. }
    ));
}

#[test]
fn headroom_excludes_nice_ticks_and_allows_open_when_proc_stat_unavailable() {
    let nice_t0 = cpu_tick_sample(100, 0, 0, 100, 0);
    let nice_t1 = cpu_tick_sample(125, 75, 0, 100, 0);
    assert_eq!(
        evaluate_cpu_idle_cores(Some(nice_t0), Some(nice_t1), 4, None),
        Some(0)
    );

    let nom = Some(MemoryPressure::Nominal);
    let mut no_proc_tracker = HeadroomTracker::new();
    assert_eq!(
        eval_regime(
            &mut no_proc_tracker,
            Some(4_000_000),
            Some(16_666_667),
            false,
            nom,
            None
        ),
        HeadroomRegime::Open { concurrency: 1 }
    );
    assert_eq!(
        eval_regime(
            &mut no_proc_tracker,
            Some(25_000_000),
            Some(16_666_667),
            false,
            nom,
            None
        ),
        HeadroomRegime::Tight
    );
    assert_eq!(
        eval_regime(
            &mut no_proc_tracker,
            Some(4_000_000),
            Some(16_666_667),
            true,
            Some(MemoryPressure::Elevated),
            None
        ),
        HeadroomRegime::Tight
    );
}

#[test]
fn headroom_denial_blocks_dispatch_until_recovered() {
    let (device, counters) = MockDevice::new(true);
    let resolver = create_tier1_resolver_with(device, &tier2_test_config());
    let input = SampleGraphicsInput::new(2);
    let stages = input.stages();

    assert!(
        resolver
            .resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );
    assert!(
        resolver
            .resolve_graphics(&input.desc, &input.variant, &stages)
            .is_ok()
    );

    let missing_dur = match resolver.on_frame_boundary(FramePaceSample {
        frame_duration_ns: None,
        target_frame_ns: nz(16_666_667),
        latest_gpu_ticket: None,
    }) {
        Ok(r) => r,
        Err(err) => panic!("none duration boundary failed: {err}"),
    };
    assert!(!missing_dur.headroom_available);
    assert_eq!(missing_dur.queued_tier2_jobs, 1);

    let over_budget = match resolver.on_frame_boundary(FramePaceSample {
        frame_duration_ns: nz(25_000_000),
        target_frame_ns: nz(16_666_667),
        latest_gpu_ticket: None,
    }) {
        Ok(r) => r,
        Err(err) => panic!("over-budget frame boundary failed: {err}"),
    };
    assert!(!over_budget.headroom_available);
    assert_eq!(over_budget.queued_tier2_jobs, 1);

    counters.update(|g| g.memory_pressure = Some(MemoryPressure::Critical));
    let critical_mem = match resolver.on_frame_boundary(FramePaceSample {
        frame_duration_ns: nz(4_000_000),
        target_frame_ns: nz(16_666_667),
        latest_gpu_ticket: None,
    }) {
        Ok(r) => r,
        Err(err) => panic!("critical memory frame boundary failed: {err}"),
    };
    assert!(!critical_mem.headroom_available);
    assert_eq!(critical_mem.queued_tier2_jobs, 1);
    assert_eq!(counters.snapshot().lto_links, 0);

    let recovered =
        match resolver.apply_frame_boundary(None, HeadroomRegime::Open { concurrency: 1 }) {
            Ok(r) => r,
            Err(err) => panic!("recovered frame boundary failed: {err}"),
        };
    assert!(recovered.headroom_available);
    wait_for_lto_count(&counters, 1);
}

fn touch_graphics(
    resolver: &dyn PipelineResolver,
    input: &SampleGraphicsInput,
    times: usize,
) -> uvr_gfx_core::ResolvedPipeline {
    let stages = input.stages();
    let mut last = None;
    for _ in 0..times {
        match resolver.resolve_graphics(&input.desc, &input.variant, &stages) {
            Ok(r) => last = Some(r),
            Err(err) => panic!("resolve_graphics failed: {err}"),
        }
    }
    let Some(res) = last else {
        panic!("times must be at least 1");
    };
    res
}

#[test]
fn hot_pipeline_swaps_and_retires_only_after_gpu_ticket_completes() {
    let (device, counters) = MockDevice::new(true);
    counters.update(|g| {
        g.ticket_mode = MockTicketMode::Explicit(HashSet::new());
        g.lto_behavior = MockLtoBehavior::GateOnCall {
            target_call: 2,
            open: false,
        };
    });
    let resolver = create_tier1_resolver_with(device, &tier2_test_config());
    let gate_guard = GateReleaseGuard {
        counters: counters.clone(),
    };
    let hot_a = SampleGraphicsInput::new(3);
    let hot_b = SampleGraphicsInput::new(4);

    let a1 = touch_graphics(&resolver, &hot_a, 1);
    assert_eq!(a1.tier, PipelineTier::Tier1FastLinked);
    let a2 = touch_graphics(&resolver, &hot_a, 1);
    assert_eq!(a2.handle, a1.handle);

    assert!(
        resolver
            .apply_frame_boundary(None, HeadroomRegime::Open { concurrency: 1 })
            .is_ok()
    );
    wait_for_lto_count(&counters, 1);

    let b2 = touch_graphics(&resolver, &hot_b, 2);
    assert_eq!(b2.tier, PipelineTier::Tier1FastLinked);
    wait_for_lto_count(&counters, 2);

    let swap_ticket = graphics_ticket(10);
    let swap_report = match resolver
        .apply_frame_boundary(Some(swap_ticket), HeadroomRegime::Open { concurrency: 1 })
    {
        Ok(r) => r,
        Err(err) => panic!("swap frame boundary failed: {err}"),
    };
    assert_eq!(swap_report.completed_swaps, 1);
    assert_eq!(swap_report.retired_handles, 0);

    let after_swap = touch_graphics(&resolver, &hot_a, 1);
    assert_eq!(after_swap.tier, PipelineTier::Tier2Optimized);
    assert!(!after_swap.gpl_fast_linked);
    assert!(after_swap.cache_hit);
    assert_ne!(after_swap.handle, a1.handle);

    let still_in_flight = match resolver.apply_frame_boundary(
        Some(graphics_ticket(11)),
        HeadroomRegime::Open { concurrency: 1 },
    ) {
        Ok(r) => r,
        Err(err) => panic!("in-flight boundary failed: {err}"),
    };
    assert_eq!(still_in_flight.retired_handles, 0);
    assert_eq!(counters.snapshot().pipelines_destroyed, 0);

    counters.update(move |g| {
        if let MockTicketMode::Explicit(completed) = &mut g.ticket_mode {
            completed.extend([swap_ticket]);
        }
    });
    let retired_report = match resolver.apply_frame_boundary(
        Some(graphics_ticket(12)),
        HeadroomRegime::Open { concurrency: 1 },
    ) {
        Ok(r) => r,
        Err(err) => panic!("retired boundary failed: {err}"),
    };
    assert_eq!(retired_report.retired_handles, 1);
    assert_eq!(counters.snapshot().pipelines_destroyed, 1);
    drop(gate_guard);

    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.tier2_promoted, 1);
    assert_eq!(stats.tier2_swapped, 1);
}

#[test]
fn worker_panic_does_not_hang_flush_and_shutdown_cancels_unstarted_jobs() {
    let (panic_dev, panic_counters) = MockDevice::new(true);
    panic_counters.update(|g| g.lto_behavior = MockLtoBehavior::Panic);
    let resolver = create_resolver_with(panic_dev, &tier2_test_config());
    let in1 = SampleGraphicsInput::new(10);
    let in2 = SampleGraphicsInput::new(11);
    for input in [&in1, &in2] {
        let stages = input.stages();
        assert!(
            resolver
                .resolve_graphics(&input.desc, &input.variant, &stages)
                .is_ok()
        );
        assert!(
            resolver
                .resolve_graphics(&input.desc, &input.variant, &stages)
                .is_ok()
        );
    }
    assert_eq!(resolver.flush_and_persist_cache(), Ok(0));
    let stats = match resolver.stats() {
        Ok(s) => s,
        Err(err) => panic!("stats failed: {err}"),
    };
    assert_eq!(stats.tier2_pending, 0);
    assert_eq!(stats.tier2_promoted, 0);

    let (shut_dev, shut_counters) = MockDevice::new(true);
    let shut_resolver = create_resolver_with(shut_dev, &tier2_test_config());
    let stages = in1.stages();
    assert!(
        shut_resolver
            .resolve_graphics(&in1.desc, &in1.variant, &stages)
            .is_ok()
    );
    assert!(
        shut_resolver
            .resolve_graphics(&in1.desc, &in1.variant, &stages)
            .is_ok()
    );
    assert_eq!(shut_resolver.persist_cache_on_shutdown(), Ok(0));
    assert_eq!(shut_counters.snapshot().lto_links, 0);
}
