// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::time::{Duration, Instant};

use procfs::CurrentSI;
use uvr_actor::{ConsistentCell, default_parallelism};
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

const fn is_frame_within_pace(
    frame_duration_ns: Option<NonZeroU64>,
    target_frame_ns: Option<NonZeroU64>,
    prior_baseline_ns: Option<u64>,
) -> bool {
    match (frame_duration_ns, target_frame_ns) {
        (Some(dur), Some(target)) => dur.get() <= target.get(),
        (Some(dur), None) => match prior_baseline_ns {
            None => true,
            Some(baseline) => dur.get() <= baseline.saturating_add(baseline / 4),
        },
        (None, _) => true,
    }
}

fn os_clock_tick_period() -> Duration {
    let ticks_per_sec = rustix::param::clock_ticks_per_second().max(1);
    let nanos = Duration::from_secs(1).as_nanos() / u128::from(ticks_per_sec);
    Duration::from_nanos(u64::try_from(nanos).unwrap_or(1).max(1))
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
        let cores = default_parallelism().get();
        Self {
            prev_cpu: None,
            last_idle_cores: None,
            cores: u64::try_from(cores).unwrap_or(u64::MAX),
            frame_baseline_ns: None,
        }
    }

    pub fn check_or_seed_cpu_advance(&mut self, curr: CpuTickSample) -> bool {
        match self.prev_cpu {
            None => {
                self.prev_cpu = Some(curr);
                false
            }
            Some(prev) => curr.total.saturating_sub(prev.total) > 0,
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
        let frame_ok = is_frame_within_pace(
            sample.frame_duration_ns,
            sample.target_frame_ns,
            prior_baseline_ns,
        );
        let Some(curr_cpu) = cpu_sample else {
            if !memory_ok {
                return HeadroomRegime::Tight;
            }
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
        if frame_ok && idle_cores >= 1 {
            HeadroomRegime::Open {
                concurrency: idle_cores,
            }
        } else {
            HeadroomRegime::Tight
        }
    }
}

#[derive(Clone, Copy)]
struct HeadroomMonitorState {
    tracker: HeadroomTracker,
    last_probe_at: Option<Instant>,
}

pub struct HeadroomMonitor {
    tick_period: Duration,
    state: ConsistentCell<HeadroomMonitorState>,
}

impl HeadroomMonitor {
    #[must_use]
    pub fn new() -> Self {
        Self {
            tick_period: os_clock_tick_period(),
            state: ConsistentCell::new(HeadroomMonitorState {
                tracker: HeadroomTracker::new(),
                last_probe_at: None,
            }),
        }
    }

    pub fn mark_regime_observed(&self) {
        let now = Instant::now();
        self.state.modify(|current| {
            let mut next = *current;
            next.last_probe_at = Some(now);
            (next, ())
        });
    }

    #[must_use]
    pub fn try_claim_non_present_probe(&self) -> bool {
        let now = Instant::now();
        let tick_period = self.tick_period;
        self.state.modify(|current| {
            let due = current
                .last_probe_at
                .is_none_or(|prev| now.saturating_duration_since(prev) >= tick_period);
            if !due {
                return (*current, false);
            }
            let mut next = *current;
            next.last_probe_at = Some(now);
            (next, true)
        })
    }

    #[must_use]
    pub fn check_or_seed_cpu_advance(&self, curr: CpuTickSample) -> bool {
        self.state.modify(|current| {
            let mut next = *current;
            let advanced = next.tracker.check_or_seed_cpu_advance(curr);
            (next, advanced)
        })
    }

    #[must_use]
    pub fn evaluate_regime_with_samples(
        &self,
        sample: FramePaceSample,
        budgets_reported: bool,
        pressure: Option<MemoryPressure>,
        cpu_sample: Option<CpuTickSample>,
    ) -> HeadroomRegime {
        let now = Instant::now();
        self.state.modify(|current| {
            let mut next = *current;
            next.last_probe_at = Some(now);
            let regime = next.tracker.evaluate_regime_with_samples(
                sample,
                budgets_reported,
                pressure,
                cpu_sample,
            );
            (next, regime)
        })
    }
}
