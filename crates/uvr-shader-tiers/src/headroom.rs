// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::thread;

use procfs::CurrentSI;
use uvr_actor::ConsistentCell;
use uvr_gfx_core::{FramePaceSample, MemoryPressure};

use crate::worker_types::HeadroomRegime;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuTickSample {
    pub total: u64,
    pub available: u64,
}

#[must_use]
pub const fn cpu_tick_sample(
    user: u64,
    nice: u64,
    system: u64,
    idle: u64,
    other: u64,
) -> CpuTickSample {
    let total = user
        .saturating_add(nice)
        .saturating_add(system)
        .saturating_add(idle)
        .saturating_add(other);
    CpuTickSample {
        total,
        available: idle.saturating_add(nice),
    }
}

#[must_use]
pub fn read_cpu_ticks() -> Option<CpuTickSample> {
    let stats = procfs::KernelStats::current().ok()?;
    let cpu = stats.total;
    let other = cpu
        .iowait
        .unwrap_or(0)
        .saturating_add(cpu.irq.unwrap_or(0))
        .saturating_add(cpu.softirq.unwrap_or(0))
        .saturating_add(cpu.steal.unwrap_or(0));
    Some(cpu_tick_sample(
        cpu.user, cpu.nice, cpu.system, cpu.idle, other,
    ))
}

#[must_use]
pub fn evaluate_cpu_idle_cores(
    prev: Option<CpuTickSample>,
    curr: Option<CpuTickSample>,
    cores: u64,
    last_idle_cores: Option<usize>,
) -> Option<usize> {
    let (Some(prev), Some(curr)) = (prev, curr) else {
        return None;
    };
    let total_delta = curr.total.saturating_sub(prev.total);
    if total_delta == 0 {
        return last_idle_cores;
    }
    let available_delta = curr.available.saturating_sub(prev.available);
    let idle_cores_u64 = available_delta
        .saturating_mul(cores)
        .checked_div(total_delta)
        .unwrap_or(0);
    Some(usize::try_from(idle_cores_u64).unwrap_or(usize::MAX))
}

const fn is_memory_ok(budgets_reported: bool, pressure: Option<MemoryPressure>) -> bool {
    match (budgets_reported, pressure) {
        (_, Some(MemoryPressure::Nominal)) | (false, None) => true,
        (true, None) | (_, Some(MemoryPressure::Elevated | MemoryPressure::Critical)) => false,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HeadroomTracker {
    prev_cpu: Option<CpuTickSample>,
    last_idle_cores: Option<usize>,
    cores: u64,
    frame_baseline_ns: Option<u64>,
}

impl HeadroomTracker {
    #[must_use]
    pub fn new() -> Self {
        let cores = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        Self {
            prev_cpu: None,
            last_idle_cores: None,
            cores: u64::try_from(cores).unwrap_or(u64::MAX),
            frame_baseline_ns: None,
        }
    }

    fn update_cpu_idle_cores(&mut self, curr: CpuTickSample) -> Option<usize> {
        let idle_cores =
            evaluate_cpu_idle_cores(self.prev_cpu, Some(curr), self.cores, self.last_idle_cores);
        let total_advanced = self
            .prev_cpu
            .is_some_and(|prev| curr.total.saturating_sub(prev.total) > 0);
        if total_advanced {
            self.last_idle_cores = idle_cores;
            self.prev_cpu = Some(curr);
        } else if self.prev_cpu.is_none() {
            self.prev_cpu = Some(curr);
        }
        idle_cores
    }

    #[must_use]
    pub fn evaluate_regime_with_samples(
        &mut self,
        sample: FramePaceSample,
        budgets_reported: bool,
        pressure: Option<MemoryPressure>,
        cpu_sample: Option<CpuTickSample>,
    ) -> HeadroomRegime {
        let prior_baseline_ns = self.frame_baseline_ns;
        if let Some(frame_ns) = sample.frame_duration_ns {
            let duration = frame_ns.get();
            self.frame_baseline_ns = Some(match prior_baseline_ns {
                None => duration,
                Some(prev) => prev.midpoint(duration),
            });
        }
        let memory_ok = is_memory_ok(budgets_reported, pressure);
        let Some(curr_cpu) = cpu_sample else {
            if !memory_ok {
                return HeadroomRegime::Tight;
            }
            let frame_ok = match (sample.frame_duration_ns, sample.target_frame_ns) {
                (Some(dur), Some(target)) => dur.get() <= target.get(),
                (Some(dur), None) => prior_baseline_ns.is_none_or(|b| dur.get() <= b),
                (None, _) => prior_baseline_ns.is_none(),
            };
            return if frame_ok {
                HeadroomRegime::Open { concurrency: 1 }
            } else {
                HeadroomRegime::Tight
            };
        };

        let idle_cores_opt = self.update_cpu_idle_cores(curr_cpu);
        if !memory_ok {
            return HeadroomRegime::Tight;
        }
        let Some(idle_cores) = idle_cores_opt else {
            return HeadroomRegime::Boot;
        };
        let frame_ok = match (sample.frame_duration_ns, sample.target_frame_ns) {
            (Some(dur), Some(target)) => dur.get() <= target.get(),
            (Some(dur), None) => prior_baseline_ns.is_some_and(|b| dur.get() <= b),
            (None, _) => false,
        };
        if frame_ok && idle_cores >= 1 {
            HeadroomRegime::Open {
                concurrency: idle_cores,
            }
        } else {
            HeadroomRegime::Tight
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
    pub fn evaluate_regime_with_samples(
        &self,
        sample: FramePaceSample,
        budgets_reported: bool,
        pressure: Option<MemoryPressure>,
        cpu_sample: Option<CpuTickSample>,
    ) -> HeadroomRegime {
        self.state.modify(|current| {
            let mut next = *current;
            let regime =
                next.evaluate_regime_with_samples(sample, budgets_reported, pressure, cpu_sample);
            (next, regime)
        })
    }
}
