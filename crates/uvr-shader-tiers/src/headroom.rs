// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::thread;

use procfs::CurrentSI;
use uvr_actor::ConsistentCell;
use uvr_gfx_core::{FramePaceSample, MemoryPressure};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuTickSample {
    pub total: u64,
    pub idle: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadroomDecision {
    pub headroom_available: bool,
    pub idle_cores: usize,
}

#[must_use]
pub fn read_cpu_ticks() -> Option<CpuTickSample> {
    let stats = procfs::KernelStats::current().ok()?;
    let cpu = stats.total;
    let total = cpu
        .user
        .saturating_add(cpu.nice)
        .saturating_add(cpu.system)
        .saturating_add(cpu.idle)
        .saturating_add(cpu.iowait.unwrap_or(0))
        .saturating_add(cpu.irq.unwrap_or(0))
        .saturating_add(cpu.softirq.unwrap_or(0))
        .saturating_add(cpu.steal.unwrap_or(0));
    Some(CpuTickSample {
        total,
        idle: cpu.idle,
    })
}

#[must_use]
pub fn evaluate_cpu_idle_cores(
    prev: Option<CpuTickSample>,
    curr: Option<CpuTickSample>,
    cores: u64,
    last_idle_cores: usize,
) -> usize {
    let (Some(prev), Some(curr)) = (prev, curr) else {
        return 0;
    };
    let total_delta = curr.total.saturating_sub(prev.total);
    if total_delta == 0 {
        return last_idle_cores;
    }
    let idle_delta = curr.idle.saturating_sub(prev.idle);
    let idle_cores_u64 = idle_delta
        .saturating_mul(cores)
        .checked_div(total_delta)
        .unwrap_or(0);
    usize::try_from(idle_cores_u64).unwrap_or(usize::MAX)
}

#[must_use]
pub fn evaluate_headroom_decision(
    sample: FramePaceSample,
    prior_baseline_ns: Option<u64>,
    budgets_reported: bool,
    pressure: Option<MemoryPressure>,
    cpu_has_idle: bool,
) -> bool {
    let Some(frame_duration_ns) = sample.frame_duration_ns else {
        return false;
    };
    let memory_ok = match (budgets_reported, pressure) {
        (_, Some(MemoryPressure::Nominal)) | (false, None) => true,
        (true, None) | (_, Some(MemoryPressure::Elevated | MemoryPressure::Critical)) => false,
    };
    let frame_ok = match sample.target_frame_ns {
        Some(target) => frame_duration_ns.get() <= target.get(),
        None => prior_baseline_ns.is_some_and(|baseline| frame_duration_ns.get() <= baseline),
    };
    memory_ok && frame_ok && cpu_has_idle
}

#[derive(Debug, Clone, Copy)]
pub struct HeadroomTracker {
    prev_cpu: Option<CpuTickSample>,
    last_idle_cores: usize,
    cores: u64,
    frame_baseline_ns: Option<u64>,
}

impl HeadroomTracker {
    #[must_use]
    pub fn new() -> Self {
        let cores = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        Self {
            prev_cpu: None,
            last_idle_cores: 0,
            cores: u64::try_from(cores).unwrap_or(u64::MAX),
            frame_baseline_ns: None,
        }
    }

    fn update_cpu_idle_cores(&mut self, curr: Option<CpuTickSample>) -> usize {
        let idle_cores =
            evaluate_cpu_idle_cores(self.prev_cpu, curr, self.cores, self.last_idle_cores);
        if let Some(sample) = curr {
            let total_advanced = self
                .prev_cpu
                .is_some_and(|prev| sample.total.saturating_sub(prev.total) > 0);
            if total_advanced {
                self.last_idle_cores = idle_cores;
                self.prev_cpu = Some(sample);
            } else if self.prev_cpu.is_none() {
                self.prev_cpu = Some(sample);
            }
        }
        idle_cores
    }

    #[must_use]
    pub fn evaluate_decision_with_samples(
        &mut self,
        sample: FramePaceSample,
        budgets_reported: bool,
        pressure: Option<MemoryPressure>,
        cpu_sample: Option<CpuTickSample>,
    ) -> HeadroomDecision {
        let prior_baseline_ns = self.frame_baseline_ns;
        if let Some(frame_ns) = sample.frame_duration_ns {
            let duration = frame_ns.get();
            self.frame_baseline_ns = Some(match prior_baseline_ns {
                None => duration,
                Some(prev) => prev.midpoint(duration),
            });
        }
        let idle_cores = self.update_cpu_idle_cores(cpu_sample);
        let headroom_available = evaluate_headroom_decision(
            sample,
            prior_baseline_ns,
            budgets_reported,
            pressure,
            idle_cores >= 1,
        );
        HeadroomDecision {
            headroom_available,
            idle_cores: if headroom_available {
                idle_cores.max(1)
            } else {
                0
            },
        }
    }
}

pub struct HeadroomMonitor {
    state: ConsistentCell<HeadroomTracker>,
}

impl HeadroomMonitor {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: ConsistentCell::new(HeadroomTracker::new()),
        }
    }

    #[must_use]
    pub fn evaluate_decision_with_samples(
        &self,
        sample: FramePaceSample,
        budgets_reported: bool,
        pressure: Option<MemoryPressure>,
        cpu_sample: Option<CpuTickSample>,
    ) -> HeadroomDecision {
        self.state.modify(|current| {
            let mut next = *current;
            let decision =
                next.evaluate_decision_with_samples(sample, budgets_reported, pressure, cpu_sample);
            (next, decision)
        })
    }
}
