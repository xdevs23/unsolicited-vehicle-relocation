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
        available: idle,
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
    prior_uncontended_ns: Option<u64>,
    prior_jitter_ns: u64,
    background_active: bool,
) -> bool {
    match (frame_duration_ns, target_frame_ns) {
        (Some(dur), Some(target)) => dur.get() <= target.get(),
        (Some(dur), None) => match prior_uncontended_ns {
            None => !background_active,
            Some(uncontended) => {
                let proportional_slack = uncontended / 4;
                let tolerance = if prior_jitter_ns > proportional_slack {
                    prior_jitter_ns
                } else {
                    proportional_slack
                };
                dur.get() <= uncontended.saturating_add(tolerance)
            }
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
    uncontended_frame_ns: Option<u64>,
    uncontended_jitter_ns: u64,
    aimd_concurrency: usize,
    last_regime_was_open: bool,
}

impl HeadroomTracker {
    #[must_use]
    pub fn new() -> Self {
        let cores = default_parallelism().get();
        Self {
            prev_cpu: None,
            last_idle_cores: None,
            cores: u64::try_from(cores).unwrap_or(u64::MAX),
            uncontended_frame_ns: None,
            uncontended_jitter_ns: 0,
            aimd_concurrency: 0,
            last_regime_was_open: false,
        }
    }

    #[must_use]
    pub const fn uncontended_frame_ns(&self) -> Option<u64> {
        self.uncontended_frame_ns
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

    fn aimd_step_up(&mut self, active_background: usize, idle_cores: usize) -> HeadroomRegime {
        let max_for_step = active_background
            .saturating_add(1)
            .min(active_background.saturating_add(idle_cores));
        self.aimd_concurrency = self
            .aimd_concurrency
            .saturating_add(1)
            .min(max_for_step)
            .max(1);
        HeadroomRegime::Open {
            concurrency: self.aimd_concurrency,
        }
    }

    fn update_uncontended_frame(&mut self, duration: u64, background_active: bool) {
        match self.uncontended_frame_ns {
            None => {
                if !background_active {
                    self.uncontended_frame_ns = Some(duration);
                }
            }
            Some(prev) => {
                if !background_active {
                    let deviation = duration.abs_diff(prev);
                    self.uncontended_jitter_ns = self.uncontended_jitter_ns.midpoint(deviation);
                    self.uncontended_frame_ns = Some(prev.midpoint(duration));
                } else if duration < prev {
                    self.uncontended_frame_ns = Some(prev.midpoint(duration));
                }
            }
        }
    }

    #[must_use]
    pub fn evaluate_regime_with_samples(
        &mut self,
        sample: FramePaceSample,
        budgets_reported: bool,
        pressure: Option<MemoryPressure>,
        cpu_sample: Option<CpuTickSample>,
        active_background: usize,
    ) -> HeadroomRegime {
        let background_active = active_background > 0 || self.last_regime_was_open;
        let prior_uncontended = self.uncontended_frame_ns;
        let prior_jitter = self.uncontended_jitter_ns;
        if let Some(frame_ns) = sample.frame_duration_ns {
            self.update_uncontended_frame(frame_ns.get(), background_active);
        }
        let memory_ok = is_memory_ok(budgets_reported, pressure);
        let frame_ok = is_frame_within_pace(
            sample.frame_duration_ns,
            sample.target_frame_ns,
            prior_uncontended,
            prior_jitter,
            background_active,
        );
        let Some(curr_cpu) = cpu_sample else {
            let regime = if memory_ok && frame_ok {
                self.aimd_concurrency = 1;
                HeadroomRegime::Open { concurrency: 1 }
            } else {
                self.aimd_concurrency /= 2;
                HeadroomRegime::Tight
            };
            self.last_regime_was_open = matches!(regime, HeadroomRegime::Open { .. });
            return regime;
        };

        let idle_cores_opt = self.update_cpu_idle_cores(curr_cpu);
        if !memory_ok {
            self.aimd_concurrency /= 2;
            self.last_regime_was_open = false;
            return HeadroomRegime::Tight;
        }
        let Some(idle_cores) = idle_cores_opt else {
            self.last_regime_was_open = false;
            return HeadroomRegime::Boot;
        };
        let regime = match sample.frame_duration_ns {
            Some(_) => {
                if !frame_ok {
                    self.aimd_concurrency /= 2;
                    HeadroomRegime::Tight
                } else if idle_cores >= 1 {
                    self.aimd_step_up(active_background, idle_cores)
                } else if active_background > 0 {
                    self.aimd_concurrency = self.aimd_concurrency.min(active_background).max(1);
                    HeadroomRegime::Open {
                        concurrency: self.aimd_concurrency,
                    }
                } else {
                    self.aimd_concurrency /= 2;
                    HeadroomRegime::Tight
                }
            }
            None => {
                if idle_cores == 0 {
                    self.aimd_concurrency /= 2;
                    HeadroomRegime::Tight
                } else if self.uncontended_frame_ns.is_some() {
                    self.aimd_step_up(active_background, idle_cores)
                } else {
                    HeadroomRegime::Open {
                        concurrency: idle_cores,
                    }
                }
            }
        };
        self.last_regime_was_open = matches!(regime, HeadroomRegime::Open { .. });
        regime
    }
}

#[derive(Clone, Copy)]
struct HeadroomMonitorState {
    tracker: HeadroomTracker,
    last_probe_at: Option<Instant>,
    last_present_at: Option<Instant>,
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
                last_present_at: None,
            }),
        }
    }

    fn pause_threshold(&self, tracker: &HeadroomTracker) -> Duration {
        let frame_pause = tracker.uncontended_frame_ns().map_or(Duration::ZERO, |ns| {
            Duration::from_nanos(ns.saturating_mul(2))
        });
        frame_pause.max(self.tick_period.saturating_mul(4))
    }

    pub fn mark_regime_observed(&self) {
        self.mark_regime_observed_at(Instant::now());
    }

    pub fn mark_regime_observed_at(&self, now: Instant) {
        self.state.modify(|current| {
            let mut next = *current;
            next.last_probe_at = Some(now);
            next.last_present_at = Some(now);
            (next, ())
        });
    }

    pub fn mark_present_observed(&self) {
        let now = Instant::now();
        self.state.modify(|current| {
            let mut next = *current;
            next.last_present_at = Some(now);
            (next, ())
        });
    }

    #[must_use]
    pub fn try_claim_non_present_probe(&self) -> bool {
        self.try_claim_non_present_probe_at(Instant::now())
    }

    #[must_use]
    pub fn try_claim_non_present_probe_at(&self, now: Instant) -> bool {
        let tick_period = self.tick_period;
        self.state.modify(|current| {
            if let Some(last_pres) = current.last_present_at {
                let pause_threshold = self.pause_threshold(&current.tracker);
                if now.saturating_duration_since(last_pres) < pause_threshold {
                    return (*current, false);
                }
            }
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
        active_background: usize,
    ) -> HeadroomRegime {
        self.evaluate_regime_with_samples_at(
            Instant::now(),
            sample,
            budgets_reported,
            pressure,
            cpu_sample,
            active_background,
        )
    }

    #[must_use]
    pub fn evaluate_regime_with_samples_at(
        &self,
        now: Instant,
        sample: FramePaceSample,
        budgets_reported: bool,
        pressure: Option<MemoryPressure>,
        cpu_sample: Option<CpuTickSample>,
        active_background: usize,
    ) -> HeadroomRegime {
        self.state.modify(|current| {
            let mut next = *current;
            next.last_probe_at = Some(now);
            if sample.frame_duration_ns.is_some() {
                next.last_present_at = Some(now);
            }
            let regime = next.tracker.evaluate_regime_with_samples(
                sample,
                budgets_reported,
                pressure,
                cpu_sample,
                active_background,
            );
            (next, regime)
        })
    }
}
