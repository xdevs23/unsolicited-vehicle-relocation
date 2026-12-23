// SPDX-License-Identifier: MIT

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;
use std::time::Duration;

use procfs::Current;

use crate::worker_types::duration_as_nanos_u64;

const MEMORY_RESERVE_DIVISOR: u64 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileMemorySample {
    pub total: u64,
    pub available: u64,
    pub resident: u64,
}

#[must_use]
pub fn read_compile_memory() -> Option<CompileMemorySample> {
    let meminfo = procfs::Meminfo::current().ok()?;
    let available = meminfo.mem_available?;
    let total = meminfo.mem_total;
    let resident_pages = procfs::process::Process::myself()
        .and_then(|process| process.statm())
        .ok()?
        .resident;
    let page_bytes = u64::try_from(rustix::param::page_size()).ok()?;
    Some(CompileMemorySample {
        total,
        available,
        resident: resident_pages.saturating_mul(page_bytes),
    })
}

fn read_sysfs_u32(path: &Path) -> Option<u32> {
    fs::read_to_string(path).ok()?.trim().parse::<u32>().ok()
}

fn detect_physical_core_count_in(cpu_dir: &Path) -> Option<NonZeroUsize> {
    let entries = fs::read_dir(cpu_dir).ok()?;
    let mut physical_cores = BTreeSet::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(suffix) = name_str.strip_prefix("cpu") else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let topology = entry.path().join("topology");
        let Some(package_id) = read_sysfs_u32(&topology.join("physical_package_id")) else {
            continue;
        };
        let Some(core_id) = read_sysfs_u32(&topology.join("core_id")) else {
            continue;
        };
        physical_cores.extend([(package_id, core_id)]);
    }
    NonZeroUsize::new(physical_cores.len())
}

#[must_use]
pub fn detect_physical_core_count() -> Option<NonZeroUsize> {
    detect_physical_core_count_in(Path::new("/sys/devices/system/cpu"))
}

pub(crate) const fn default_initial_lanes(max_lanes: NonZeroUsize) -> NonZeroUsize {
    let half = max_lanes.get() / 2;
    if half == 0 {
        NonZeroUsize::MIN
    } else {
        match NonZeroUsize::new(half) {
            Some(lanes) => lanes,
            None => NonZeroUsize::MIN,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompileLaneClass {
    Submit,
    Background,
}

#[derive(Debug, Clone, Copy)]
pub struct CompletedCompile {
    pub class: CompileLaneClass,
    pub estimated_cost: u64,
    pub elapsed: Duration,
    pub active_lanes: usize,
    pub saturated: bool,
    pub started_in_trial: u64,
}

#[derive(Debug, Clone, Copy)]
struct LaneTrialResult {
    lanes: usize,
    weighted_cost: u128,
    total_nanos: u128,
}

impl LaneTrialResult {
    fn is_better_than(self, other: Self) -> bool {
        let lhs = self.weighted_cost.saturating_mul(other.total_nanos);
        let rhs = other.weighted_cost.saturating_mul(self.total_nanos);
        match lhs.cmp(&rhs) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => self.lanes < other.lanes,
        }
    }
}

#[derive(Debug, Default)]
struct ClassTrialWindow {
    trial: u64,
    weighted_cost: u128,
    total_nanos: u128,
    samples: usize,
    max_active_lanes: usize,
    previous: Option<LaneTrialResult>,
}

impl ClassTrialWindow {
    const fn reset_samples(&mut self, trial: u64) {
        self.trial = trial;
        self.weighted_cost = 0;
        self.total_nanos = 0;
        self.samples = 0;
        self.max_active_lanes = 0;
    }

    fn record_sample(&mut self, trial: u64, effective_lanes: usize, cost: u64, elapsed: Duration) {
        if self.trial != trial {
            self.reset_samples(trial);
        }
        let lanes_u128 = u128::try_from(effective_lanes).unwrap_or(u128::MAX);
        let nanos = u128::from(duration_as_nanos_u64(elapsed).max(1));
        self.weighted_cost = self
            .weighted_cost
            .saturating_add(u128::from(cost).saturating_mul(lanes_u128));
        self.total_nanos = self.total_nanos.saturating_add(nanos);
        self.samples = self.samples.saturating_add(1);
        self.max_active_lanes = self.max_active_lanes.max(effective_lanes);
    }

    const fn is_ready(&self) -> bool {
        self.samples >= self.max_active_lanes && self.max_active_lanes > 0
    }

    fn take_result(&mut self) -> LaneTrialResult {
        let result = LaneTrialResult {
            lanes: self.max_active_lanes.max(1),
            weighted_cost: self.weighted_cost,
            total_nanos: self.total_nanos.max(1),
        };
        self.reset_samples(self.trial);
        result
    }
}

#[derive(Debug)]
struct ThroughputClimber {
    max_lanes: usize,
    lanes: usize,
    step: usize,
    shrinking: bool,
    trial: u64,
    submit: ClassTrialWindow,
    background: ClassTrialWindow,
}

impl ThroughputClimber {
    fn new(max_lanes: NonZeroUsize, initial_lanes: NonZeroUsize) -> Self {
        let max_lanes = max_lanes.get();
        let lanes = initial_lanes.get().min(max_lanes).max(1);
        Self {
            max_lanes,
            lanes,
            step: (max_lanes / 4).max(1),
            shrinking: true,
            trial: 0,
            submit: ClassTrialWindow::default(),
            background: ClassTrialWindow::default(),
        }
    }

    fn window_mut(&mut self, class: CompileLaneClass) -> &mut ClassTrialWindow {
        match class {
            CompileLaneClass::Submit => &mut self.submit,
            CompileLaneClass::Background => &mut self.background,
        }
    }

    fn observe(&mut self, completed: CompletedCompile) {
        if completed.started_in_trial != self.trial
            || !completed.saturated
            || completed.active_lanes == 0
            || completed.estimated_cost == 0
        {
            return;
        }
        let trial = self.trial;
        let effective_lanes = completed.active_lanes.min(self.lanes).max(1);
        let window = self.window_mut(completed.class);
        window.record_sample(
            trial,
            effective_lanes,
            completed.estimated_cost,
            completed.elapsed,
        );
        if window.is_ready() {
            self.finish_trial(completed.class);
        }
    }

    fn step_target(&self) -> usize {
        if self.shrinking {
            self.lanes.saturating_sub(self.step).max(1)
        } else {
            self.lanes.saturating_add(self.step).min(self.max_lanes)
        }
    }

    fn finish_trial(&mut self, class: CompileLaneClass) {
        let (result, previous) = {
            let window = self.window_mut(class);
            let result = window.take_result();
            let previous = window.previous;
            window.previous = Some(result);
            (result, previous)
        };
        if let Some(previous) = previous {
            match result.lanes.cmp(&previous.lanes) {
                Ordering::Equal => {}
                Ordering::Less => {
                    if previous.is_better_than(result) {
                        self.shrinking = false;
                        self.step = (self.step / 2).max(1);
                    } else {
                        self.shrinking = true;
                    }
                }
                Ordering::Greater => {
                    if previous.is_better_than(result) {
                        self.shrinking = true;
                        self.step = (self.step / 2).max(1);
                    } else {
                        self.shrinking = false;
                    }
                }
            }
        }
        let mut next = self.step_target();
        if next == self.lanes {
            self.shrinking = !self.shrinking;
            next = self.step_target();
        }
        self.lanes = next;
        self.trial = self.trial.wrapping_add(1);
    }
}

#[derive(Debug, Default)]
struct LaneMemoryModel {
    burst_peak_resident: Option<u64>,
    burst_peak_lanes: usize,
    transient_bytes_per_lane: Option<u64>,
}

impl LaneMemoryModel {
    fn observe_busy(&mut self, active_lanes: usize, sample: CompileMemorySample) {
        if active_lanes == 0 {
            return;
        }
        self.burst_peak_resident = Some(
            self.burst_peak_resident
                .map_or(sample.resident, |peak| peak.max(sample.resident)),
        );
        self.burst_peak_lanes = self.burst_peak_lanes.max(active_lanes);
    }

    fn observe_idle(&mut self, sample: CompileMemorySample) {
        if let (Some(peak), Ok(peak_lanes)) = (
            self.burst_peak_resident.take(),
            u64::try_from(self.burst_peak_lanes),
        ) && peak_lanes > 0
        {
            let reclaimed = peak.saturating_sub(sample.resident);
            if let Some(per_lane) = reclaimed.checked_div(peak_lanes).filter(|&bytes| bytes > 0) {
                self.transient_bytes_per_lane = Some(match self.transient_bytes_per_lane {
                    Some(previous) => previous.midpoint(per_lane),
                    None => per_lane,
                });
            }
        }
        self.burst_peak_lanes = 0;
    }

    fn affordable_lanes(&self, sample: CompileMemorySample) -> Option<usize> {
        let reserve = sample.total / MEMORY_RESERVE_DIVISOR;
        let headroom = sample.available.saturating_sub(reserve);
        if headroom == 0 {
            return Some(1);
        }
        let transient = self.transient_bytes_per_lane.filter(|&bytes| bytes > 0)?;
        let lanes = usize::try_from(headroom / transient).unwrap_or(usize::MAX);
        Some(lanes.max(1))
    }
}

#[derive(Debug)]
pub struct AdaptiveLaneBudget {
    throughput: ThroughputClimber,
    memory: LaneMemoryModel,
}

impl AdaptiveLaneBudget {
    #[must_use]
    pub fn for_host(max_lanes: NonZeroUsize) -> Self {
        let half = default_initial_lanes(max_lanes);
        let initial = match detect_physical_core_count() {
            Some(physical) => physical.min(half),
            None => half,
        };
        Self::with_initial_lanes(max_lanes, initial)
    }

    #[must_use]
    pub fn with_initial_lanes(max_lanes: NonZeroUsize, initial_lanes: NonZeroUsize) -> Self {
        Self {
            throughput: ThroughputClimber::new(max_lanes, initial_lanes),
            memory: LaneMemoryModel::default(),
        }
    }

    #[must_use]
    pub const fn trial(&self) -> u64 {
        self.throughput.trial
    }

    #[must_use]
    pub fn lane_limit(&self, memory: Option<CompileMemorySample>) -> usize {
        let affordable = memory
            .and_then(|sample| self.memory.affordable_lanes(sample))
            .unwrap_or(usize::MAX);
        self.throughput.lanes.min(affordable).max(1)
    }

    pub fn observe_idle_memory(&mut self, sample: CompileMemorySample) {
        self.memory.observe_idle(sample);
    }

    pub fn observe_busy_memory(&mut self, active_lanes: usize, sample: CompileMemorySample) {
        self.memory.observe_busy(active_lanes, sample);
    }

    pub fn observe_completion(&mut self, completed: CompletedCompile) {
        self.throughput.observe(completed);
    }
}
