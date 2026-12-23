// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::time::Duration;

use crate::lane_budget::{
    AdaptiveLaneBudget, CompileLaneClass, CompileMemorySample, CompletedCompile,
    default_initial_lanes,
};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;
const COST: u64 = 1000;

fn budget(max_lanes: usize) -> AdaptiveLaneBudget {
    match NonZeroUsize::new(max_lanes) {
        Some(lanes) => AdaptiveLaneBudget::with_initial_lanes(lanes, default_initial_lanes(lanes)),
        None => panic!("lane count must be non-zero"),
    }
}

fn run_trials(
    lanes: &mut AdaptiveLaneBudget,
    trials: usize,
    worker_cap: usize,
    latency_us: impl Fn(usize) -> u64,
) -> Vec<usize> {
    let mut visited = Vec::new();
    for _ in 0..trials {
        let limit = lanes.lane_limit(None);
        let active_lanes = limit.min(worker_cap);
        let started_in_trial = lanes.trial();
        visited.push(limit);
        for _ in 0..active_lanes {
            lanes.observe_completion(CompletedCompile {
                class: CompileLaneClass::Submit,
                estimated_cost: COST,
                elapsed: Duration::from_micros(latency_us(active_lanes)),
                active_lanes,
                saturated: true,
                started_in_trial,
            });
        }
    }
    visited
}

#[test]
fn sixty_four_thread_host_does_not_start_at_all_threads_and_converges_on_63_worker_bursts() {
    let mut lanes = budget(64);
    let initial = lanes.lane_limit(None);
    assert!(initial < 64, "initial lane budget must stay below 64");
    assert_eq!(initial, 32);

    let physical_cores = 16usize;
    let visited = run_trials(&mut lanes, 120, 63, |active| {
        let contended = active.max(physical_cores);
        u64::try_from(contended * 1000).unwrap_or(u64::MAX)
    });
    assert!(
        visited[60..]
            .iter()
            .all(|limit| limit.abs_diff(physical_cores) <= 2),
        "{:?}",
        &visited[60..]
    );
}

#[test]
fn lanes_settle_where_more_lanes_only_add_latency() {
    let physical_cores = 12usize;
    let mut lanes = budget(24);
    let visited = run_trials(&mut lanes, 200, 24, |active| {
        let contended = active.max(physical_cores);
        u64::try_from(contended * 1000).unwrap_or(u64::MAX)
    });
    assert_eq!(visited[0], 12);
    assert!(
        visited[100..]
            .iter()
            .all(|limit| limit.abs_diff(physical_cores) <= 2),
        "{:?}",
        &visited[100..]
    );
}

#[test]
fn lanes_maximize_throughput_even_when_smt_adds_sublinear_latency() {
    let mut lanes = budget(24);
    let visited = run_trials(&mut lanes, 120, 24, |active| {
        if active <= 12 {
            1000
        } else {
            let extra = u64::try_from(active - 12).unwrap_or(u64::MAX);
            1000 + extra * 50
        }
    });
    assert!(visited[40..].contains(&24), "{:?}", &visited[40..]);
    assert!(
        visited[60..].iter().all(|&limit| limit >= 22),
        "{:?}",
        &visited[60..]
    );
}

#[test]
fn alternating_submit_and_background_completions_still_converge() {
    let physical_cores = 10usize;
    let mut lanes = budget(32);
    let mut visited = Vec::new();
    for _ in 0..160 {
        let limit = lanes.lane_limit(None);
        let started_in_trial = lanes.trial();
        visited.push(limit);
        let latency = u64::try_from(limit.max(physical_cores) * 1000).unwrap_or(u64::MAX);
        for idx in 0..(limit * 2) {
            let class = if idx % 2 == 0 {
                CompileLaneClass::Submit
            } else {
                CompileLaneClass::Background
            };
            let class_latency = if class == CompileLaneClass::Background {
                latency * 2
            } else {
                latency
            };
            lanes.observe_completion(CompletedCompile {
                class,
                estimated_cost: COST,
                elapsed: Duration::from_micros(class_latency),
                active_lanes: limit,
                saturated: true,
                started_in_trial,
            });
            if lanes.trial() != started_in_trial {
                break;
            }
        }
    }
    assert!(
        visited[80..]
            .iter()
            .all(|limit| limit.abs_diff(physical_cores) <= 2),
        "{:?}",
        &visited[80..]
    );
}

#[test]
fn lanes_return_to_the_maximum_while_throughput_scales() {
    let mut lanes = budget(16);
    let visited = run_trials(&mut lanes, 60, 16, |_| 1000);
    assert!(visited[20..].contains(&16));
    assert!(
        visited[40..].iter().all(|&limit| limit >= 14),
        "{visited:?}"
    );
}

#[test]
fn unsaturated_or_unknown_cost_completions_do_not_move_the_limit() {
    let mut lanes = budget(8);
    let initial = lanes.lane_limit(None);
    for (saturated, estimated_cost) in [(false, COST), (true, 0)] {
        for _ in 0..64 {
            lanes.observe_completion(CompletedCompile {
                class: CompileLaneClass::Submit,
                estimated_cost,
                elapsed: Duration::from_secs(1),
                active_lanes: initial,
                saturated,
                started_in_trial: lanes.trial(),
            });
        }
    }
    assert_eq!(lanes.lane_limit(None), initial);
}

#[test]
fn retained_game_rss_growth_during_burst_drain_does_not_collapse_lane_budget() {
    let mut lanes = budget(64);
    let initial = lanes.lane_limit(None);
    let sample = |resident_gib, available_gib| CompileMemorySample {
        total: 64 * GIB,
        resident: resident_gib * GIB,
        available: available_gib * GIB,
    };

    lanes.observe_idle_memory(sample(2, 62));
    for active in (1..=8).rev() {
        lanes.observe_busy_memory(active, sample(18, 48));
    }
    lanes.observe_idle_memory(sample(18, 48));

    assert_eq!(lanes.lane_limit(Some(sample(18, 48))), initial);
    assert_eq!(lanes.lane_limit(Some(sample(18, 40))), initial);
}

#[test]
fn transient_reclaimed_rss_and_mem_available_reserve_throttle_lanes_without_deadlock() {
    let mut lanes = budget(64);
    let sample_mib = |resident_mib, available_mib| CompileMemorySample {
        total: 64 * GIB,
        resident: resident_mib * MIB,
        available: available_mib * MIB,
    };

    lanes.observe_idle_memory(sample_mib(2 * 1024, 62 * 1024));
    lanes.observe_busy_memory(8, sample_mib(18 * 1024, 46 * 1024));
    lanes.observe_busy_memory(1, sample_mib(10 * 1024, 54 * 1024));
    lanes.observe_idle_memory(sample_mib(2 * 1024, 62 * 1024));

    assert_eq!(lanes.lane_limit(Some(sample_mib(2 * 1024, 12 * 1024))), 4);
    assert_eq!(lanes.lane_limit(Some(sample_mib(2 * 1024, 4 * 1024))), 1);
    assert_eq!(lanes.lane_limit(Some(sample_mib(2 * 1024, 512))), 1);
}
