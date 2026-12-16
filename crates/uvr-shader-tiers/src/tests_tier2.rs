// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use uvr_gfx_core::{
    FramePaceSample, MemoryPressure, PipelineResolver, PipelineResolverConfig, PipelineTier,
    QueueRole, SubmissionTicket, TimelinePoint,
};

use crate::headroom::{CpuTickSample, HeadroomTracker, evaluate_cpu_headroom};
use crate::tests_fixtures::{
    SampleGraphicsInput, create_resolver_with, create_tier1_resolver_with, tier2_test_config,
    wait_for_lto_count,
};
use crate::tests_mock::{MockDevice, MockDeviceCounters, MockLtoBehavior, MockTicketMode};

struct GateReleaseGuard {
    counters: Arc<Mutex<MockDeviceCounters>>,
}

impl Drop for GateReleaseGuard {
    fn drop(&mut self) {
        let mut c = match self.counters.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        c.lto_behavior = MockLtoBehavior::Normal;
        c.gate_cv.notify_all();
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

    let c = match counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    assert_eq!(c.fast_links, 1);
    assert_eq!(c.lto_links, 0);
}

#[test]
fn headroom_enforces_frame_baseline_memory_pressure_and_cpu_core_idle() {
    let t0 = CpuTickSample {
        total: 100,
        idle: 50,
    };
    let busy = CpuTickSample {
        total: 200,
        idle: 74,
    };
    let idle_one_core = CpuTickSample {
        total: 200,
        idle: 75,
    };
    assert!(!evaluate_cpu_headroom(None, Some(t0), 4, false));
    assert!(!evaluate_cpu_headroom(Some(t0), Some(t0), 4, false));
    assert!(evaluate_cpu_headroom(Some(t0), Some(t0), 4, true));
    assert!(!evaluate_cpu_headroom(Some(t0), Some(busy), 4, true));
    assert!(evaluate_cpu_headroom(
        Some(t0),
        Some(idle_one_core),
        4,
        false
    ));

    let mut tracker = HeadroomTracker::new();
    let sample_none = FramePaceSample {
        frame_duration_ns: None,
        target_frame_ns: nz(16_666_667),
        latest_gpu_ticket: None,
    };
    assert!(!tracker.evaluate_with_samples(
        sample_none,
        false,
        Some(MemoryPressure::Nominal),
        Some(CpuTickSample { total: 0, idle: 0 }),
    ));
    let full_idle = Some(CpuTickSample {
        total: 1_000,
        idle: 1_000,
    });
    let first_untargeted = FramePaceSample {
        frame_duration_ns: nz(10_000_000),
        target_frame_ns: None,
        latest_gpu_ticket: None,
    };
    assert!(!tracker.evaluate_with_samples(
        first_untargeted,
        false,
        Some(MemoryPressure::Nominal),
        full_idle,
    ));
    let second_untargeted = FramePaceSample {
        frame_duration_ns: nz(9_000_000),
        target_frame_ns: None,
        latest_gpu_ticket: None,
    };
    assert!(tracker.evaluate_with_samples(
        second_untargeted,
        false,
        Some(MemoryPressure::Nominal),
        full_idle,
    ));
    let spike_untargeted = FramePaceSample {
        frame_duration_ns: nz(20_000_000),
        target_frame_ns: None,
        latest_gpu_ticket: None,
    };
    assert!(!tracker.evaluate_with_samples(
        spike_untargeted,
        false,
        Some(MemoryPressure::Nominal),
        full_idle,
    ));
    let targeted_fast = FramePaceSample {
        frame_duration_ns: nz(4_000_000),
        target_frame_ns: nz(16_666_667),
        latest_gpu_ticket: None,
    };
    assert!(!tracker.evaluate_with_samples(targeted_fast, true, None, full_idle));
    assert!(!tracker.evaluate_with_samples(
        targeted_fast,
        true,
        Some(MemoryPressure::Elevated),
        full_idle,
    ));
    assert!(tracker.evaluate_with_samples(
        targeted_fast,
        true,
        Some(MemoryPressure::Nominal),
        full_idle,
    ));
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

    match counters.lock() {
        Ok(mut g) => g.memory_pressure = Some(MemoryPressure::Critical),
        Err(err) => panic!("counters poisoned: {err}"),
    }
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
    {
        let c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        assert_eq!(c.lto_links, 0);
    }

    let recovered = match resolver.apply_frame_boundary(None, true) {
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
    match counters.lock() {
        Ok(mut g) => {
            g.ticket_mode = MockTicketMode::Explicit(HashSet::new());
            g.lto_behavior = MockLtoBehavior::GateOnCall {
                target_call: 2,
                open: false,
            };
        }
        Err(err) => panic!("counters poisoned: {err}"),
    }
    let resolver = create_tier1_resolver_with(device, &tier2_test_config());
    let gate_guard = GateReleaseGuard {
        counters: Arc::clone(&counters),
    };
    let hot_a = SampleGraphicsInput::new(3);
    let hot_b = SampleGraphicsInput::new(4);

    let a1 = touch_graphics(&resolver, &hot_a, 1);
    assert_eq!(a1.tier, PipelineTier::Tier1FastLinked);
    let a2 = touch_graphics(&resolver, &hot_a, 1);
    assert_eq!(a2.handle, a1.handle);

    assert!(resolver.apply_frame_boundary(None, true).is_ok());
    wait_for_lto_count(&counters, 1);

    let b2 = touch_graphics(&resolver, &hot_b, 2);
    assert_eq!(b2.tier, PipelineTier::Tier1FastLinked);
    wait_for_lto_count(&counters, 2);

    let swap_ticket = graphics_ticket(10);
    let swap_report = match resolver.apply_frame_boundary(Some(swap_ticket), true) {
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

    let still_in_flight = match resolver.apply_frame_boundary(Some(graphics_ticket(11)), true) {
        Ok(r) => r,
        Err(err) => panic!("in-flight boundary failed: {err}"),
    };
    assert_eq!(still_in_flight.retired_handles, 0);
    {
        let c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        assert_eq!(c.pipelines_destroyed, 0);
    }

    match counters.lock() {
        Ok(mut g) => {
            if let MockTicketMode::Explicit(completed) = &mut g.ticket_mode {
                completed.extend([swap_ticket]);
            }
        }
        Err(err) => panic!("counters poisoned: {err}"),
    }
    let retired_report = match resolver.apply_frame_boundary(Some(graphics_ticket(12)), true) {
        Ok(r) => r,
        Err(err) => panic!("retired boundary failed: {err}"),
    };
    assert_eq!(retired_report.retired_handles, 1);
    {
        let c = match counters.lock() {
            Ok(g) => g,
            Err(err) => panic!("counters poisoned: {err}"),
        };
        assert_eq!(c.pipelines_destroyed, 1);
    }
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
    match panic_counters.lock() {
        Ok(mut g) => g.lto_behavior = MockLtoBehavior::Panic,
        Err(err) => panic!("counters poisoned: {err}"),
    }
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
    let c = match shut_counters.lock() {
        Ok(g) => g,
        Err(err) => panic!("counters poisoned: {err}"),
    };
    assert_eq!(c.lto_links, 0);
}
