// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::time::{Duration, Instant};

use procfs::{Current, CurrentSI};
use uvr_actor::default_parallelism;
use uvr_profile_core::HostHeadroom;

const HEADROOM_SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
const PSI_DELTA_STALL_PERCENT_NUM: u64 = 5;
const PSI_DELTA_STALL_PERCENT_DEN: u64 = 100;
const PSI_AVG10_ELEVATED_THRESHOLD: f32 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CpuTickSample {
    pub(crate) total: u64,
    pub(crate) available: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PsiSample {
    pub(crate) some_total_us: u64,
    pub(crate) some_avg10: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RawHeadroomSample {
    pub(crate) cpu: Option<CpuTickSample>,
    pub(crate) cpu_psi: Option<PsiSample>,
    pub(crate) io_psi: Option<PsiSample>,
    pub(crate) mem_psi: Option<PsiSample>,
    pub(crate) mem_available_bytes: u64,
}

#[must_use]
pub(crate) const fn cpu_tick_sample(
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

fn read_cpu_ticks() -> Option<CpuTickSample> {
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
pub(crate) fn read_mem_available_bytes() -> u64 {
    procfs::Meminfo::current()
        .ok()
        .and_then(|info| info.mem_available.or(Some(info.mem_free)))
        .unwrap_or(0)
}

fn read_cpu_psi() -> Option<PsiSample> {
    let psi = procfs::CpuPressure::current().ok()?;
    Some(PsiSample {
        some_total_us: psi.some.total,
        some_avg10: psi.some.avg10,
    })
}

fn read_io_psi() -> Option<PsiSample> {
    let psi = procfs::IoPressure::current().ok()?;
    Some(PsiSample {
        some_total_us: psi.some.total,
        some_avg10: psi.some.avg10,
    })
}

fn read_mem_psi() -> Option<PsiSample> {
    let psi = procfs::MemoryPressure::current().ok()?;
    Some(PsiSample {
        some_total_us: psi.some.total,
        some_avg10: psi.some.avg10,
    })
}

fn read_raw_headroom_sample() -> RawHeadroomSample {
    RawHeadroomSample {
        cpu: read_cpu_ticks(),
        cpu_psi: read_cpu_psi(),
        io_psi: read_io_psi(),
        mem_psi: read_mem_psi(),
        mem_available_bytes: read_mem_available_bytes(),
    }
}

fn evaluate_psi_elevated(
    prev_total_us: &mut Option<u64>,
    curr: Option<PsiSample>,
    dt_us: u64,
    last_elevated: &mut bool,
) -> bool {
    let Some(sample) = curr else {
        *last_elevated = false;
        return false;
    };
    let elevated = match *prev_total_us {
        Some(prev) if dt_us > 0 => {
            let stall_delta = sample.some_total_us.saturating_sub(prev);
            let lhs =
                u128::from(stall_delta).saturating_mul(u128::from(PSI_DELTA_STALL_PERCENT_DEN));
            let rhs = u128::from(dt_us).saturating_mul(u128::from(PSI_DELTA_STALL_PERCENT_NUM));
            lhs >= rhs
        }
        Some(_) => *last_elevated || sample.some_avg10 >= PSI_AVG10_ELEVATED_THRESHOLD,
        None => sample.some_avg10 >= PSI_AVG10_ELEVATED_THRESHOLD,
    };
    *prev_total_us = Some(sample.some_total_us);
    *last_elevated = elevated;
    elevated
}

#[derive(Debug, Clone)]
pub(crate) struct HostHeadroomMonitor {
    cores: u64,
    prev_cpu: Option<CpuTickSample>,
    last_idle_cores: usize,
    prev_cpu_psi_total: Option<u64>,
    prev_io_psi_total: Option<u64>,
    prev_mem_psi_total: Option<u64>,
    last_cpu_psi_elevated: bool,
    last_io_psi_elevated: bool,
    last_mem_psi_elevated: bool,
    last_sample_at: Option<Instant>,
    last_headroom: Option<HostHeadroom>,
    sample_epoch: u64,
}

impl HostHeadroomMonitor {
    #[must_use]
    pub(crate) fn new() -> Self {
        let cores = default_parallelism().get();
        Self::with_cores(u64::try_from(cores).unwrap_or(u64::MAX).max(1))
    }

    #[must_use]
    pub(crate) fn with_cores(cores: u64) -> Self {
        Self {
            cores: cores.max(1),
            prev_cpu: None,
            last_idle_cores: 0,
            prev_cpu_psi_total: None,
            prev_io_psi_total: None,
            prev_mem_psi_total: None,
            last_cpu_psi_elevated: false,
            last_io_psi_elevated: false,
            last_mem_psi_elevated: false,
            last_sample_at: None,
            last_headroom: None,
            sample_epoch: 0,
        }
    }

    #[must_use]
    pub(crate) fn sample(&mut self, now: Instant) -> (HostHeadroom, u64) {
        if let (Some(prev_at), Some(cached)) = (self.last_sample_at, self.last_headroom)
            && now.saturating_duration_since(prev_at) < HEADROOM_SAMPLE_INTERVAL
        {
            return (cached, self.sample_epoch);
        }
        let dt_us = self.last_sample_at.map_or(0, |prev_at| {
            u64::try_from(now.saturating_duration_since(prev_at).as_micros()).unwrap_or(u64::MAX)
        });
        let raw = read_raw_headroom_sample();
        let headroom = self.update_from_raw(raw, dt_us);
        self.last_sample_at = Some(now);
        self.last_headroom = Some(headroom);
        self.sample_epoch = self.sample_epoch.saturating_add(1);
        (headroom, self.sample_epoch)
    }

    #[must_use]
    pub(crate) fn update_from_raw(&mut self, raw: RawHeadroomSample, dt_us: u64) -> HostHeadroom {
        let idle_cores = self.evaluate_cpu(raw.cpu);
        let cpu_psi_elevated = evaluate_psi_elevated(
            &mut self.prev_cpu_psi_total,
            raw.cpu_psi,
            dt_us,
            &mut self.last_cpu_psi_elevated,
        );
        let io_psi_elevated = evaluate_psi_elevated(
            &mut self.prev_io_psi_total,
            raw.io_psi,
            dt_us,
            &mut self.last_io_psi_elevated,
        );
        let mem_psi_elevated = evaluate_psi_elevated(
            &mut self.prev_mem_psi_total,
            raw.mem_psi,
            dt_us,
            &mut self.last_mem_psi_elevated,
        );
        HostHeadroom {
            idle_cores,
            cpu_psi_elevated,
            io_psi_elevated,
            mem_psi_elevated,
            mem_available_bytes: raw.mem_available_bytes,
        }
    }

    fn evaluate_cpu(&mut self, curr: Option<CpuTickSample>) -> usize {
        let Some(curr) = curr else {
            self.last_idle_cores = 0;
            return 0;
        };
        let Some(prev) = self.prev_cpu else {
            self.prev_cpu = Some(curr);
            self.last_idle_cores = 0;
            return 0;
        };
        let total_delta = curr.total.saturating_sub(prev.total);
        if total_delta == 0 {
            return self.last_idle_cores;
        }
        let avail_delta = curr.available.saturating_sub(prev.available);
        let scaled = u128::from(avail_delta).saturating_mul(u128::from(self.cores))
            / u128::from(total_delta);
        let computed = usize::try_from(scaled).unwrap_or(usize::MAX);
        self.prev_cpu = Some(curr);
        self.last_idle_cores = computed;
        computed
    }
}
