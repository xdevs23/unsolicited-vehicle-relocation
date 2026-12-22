// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;
use std::time::{Duration, Instant};

use uvr_gfx_core::{FramePaceSample, MemoryPressure};

use crate::headroom::{
    CpuTickSample, HeadroomMonitor, HeadroomTracker, cpu_tick_sample, evaluate_cpu_idle_cores,
};
use crate::worker::HeadroomRegime;

fn nz(v: u64) -> Option<NonZeroU64> {
    NonZeroU64::new(v)
}

fn empty_pace_sample() -> FramePaceSample {
    FramePaceSample {
        frame_duration_ns: None,
        target_frame_ns: None,
        latest_gpu_ticket: None,
    }
}

fn frame_sample(duration_ns: u64) -> FramePaceSample {
    FramePaceSample {
        frame_duration_ns: nz(duration_ns),
        target_frame_ns: None,
        latest_gpu_ticket: None,
    }
}

#[test]
fn headroom_steady_state_without_target_stays_open_under_jitter_and_tightens_on_spike() {
    let mut tracker = HeadroomTracker::new();
    let nom = Some(MemoryPressure::Nominal);
    let t0 = CpuTickSample {
        total: 1_000,
        available: 800,
    };
    let mut total = t0.total;
    let mut available = t0.available;
    assert_eq!(
        tracker.evaluate_regime_with_samples(empty_pace_sample(), false, nom, Some(t0), 0),
        HeadroomRegime::Boot
    );

    let jitter_frames = [
        16_000_000u64,
        18_400_000,
        13_600_000,
        18_000_000,
        14_200_000,
        17_800_000,
        14_500_000,
        17_600_000,
    ];
    for frame_ns in jitter_frames {
        total += 100;
        available += 80;
        let regime = tracker.evaluate_regime_with_samples(
            frame_sample(frame_ns),
            false,
            nom,
            Some(CpuTickSample { total, available }),
            0,
        );
        assert!(
            matches!(regime, HeadroomRegime::Open { concurrency } if concurrency >= 1),
            "expected steady jitter frame {frame_ns}ns to stay Open, got {regime:?}"
        );
    }

    total += 100;
    available += 80;
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            frame_sample(30_000_000),
            false,
            nom,
            Some(CpuTickSample { total, available }),
            0,
        ),
        HeadroomRegime::Tight
    );
}

#[test]
fn headroom_none_frame_duration_opens_on_idle_cores_and_respects_memory_pressure() {
    let mut tracker = HeadroomTracker::new();
    let t0 = CpuTickSample {
        total: 100,
        available: 50,
    };
    let t1 = CpuTickSample {
        total: 200,
        available: 150,
    };
    let t2 = CpuTickSample {
        total: 300,
        available: 150,
    };

    assert_eq!(
        tracker.evaluate_regime_with_samples(
            empty_pace_sample(),
            true,
            Some(MemoryPressure::Nominal),
            Some(t0),
            0,
        ),
        HeadroomRegime::Boot
    );
    assert!(matches!(
        tracker.evaluate_regime_with_samples(
            empty_pace_sample(),
            true,
            Some(MemoryPressure::Nominal),
            Some(t1),
            0,
        ),
        HeadroomRegime::Open { concurrency } if concurrency >= 1
    ));
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            empty_pace_sample(),
            true,
            Some(MemoryPressure::Elevated),
            Some(t1),
            0,
        ),
        HeadroomRegime::Tight
    );
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            empty_pace_sample(),
            true,
            Some(MemoryPressure::Nominal),
            Some(t2),
            0,
        ),
        HeadroomRegime::Tight
    );
}

#[test]
fn headroom_background_slowdown_tightens_immediately_and_never_ratchets_baseline() {
    let mut tracker = HeadroomTracker::new();
    let nom = Some(MemoryPressure::Nominal);
    let mut total = 1_000u64;
    let mut available = 800u64;
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            empty_pace_sample(),
            false,
            nom,
            Some(CpuTickSample { total, available }),
            0,
        ),
        HeadroomRegime::Boot
    );

    total += 100;
    available += 80;
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            frame_sample(8_000_000),
            false,
            nom,
            Some(CpuTickSample { total, available }),
            0,
        ),
        HeadroomRegime::Open { concurrency: 1 }
    );
    assert_eq!(tracker.uncontended_frame_ns(), Some(8_000_000));

    for _ in 0..10 {
        total += 100;
        available += 80;
        assert_eq!(
            tracker.evaluate_regime_with_samples(
                frame_sample(40_000_000),
                false,
                nom,
                Some(CpuTickSample { total, available }),
                1,
            ),
            HeadroomRegime::Tight
        );
        assert_eq!(tracker.uncontended_frame_ns(), Some(8_000_000));
    }

    total += 100;
    available += 80;
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            frame_sample(8_000_000),
            false,
            nom,
            Some(CpuTickSample { total, available }),
            0,
        ),
        HeadroomRegime::Open { concurrency: 1 }
    );
}

#[test]
fn headroom_aimd_ramps_additively_cuts_on_overpace_and_holds_when_idle_zero() {
    let mut tracker = HeadroomTracker::new();
    let nom = Some(MemoryPressure::Nominal);
    let mut total = 1_000u64;
    let mut available = 1_000u64;
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            empty_pace_sample(),
            false,
            nom,
            Some(CpuTickSample { total, available }),
            0,
        ),
        HeadroomRegime::Boot
    );

    for step in 0..4usize {
        total += 100;
        available += 100;
        assert_eq!(
            tracker.evaluate_regime_with_samples(
                frame_sample(8_000_000),
                false,
                nom,
                Some(CpuTickSample { total, available }),
                step,
            ),
            HeadroomRegime::Open {
                concurrency: step + 1
            }
        );
    }

    total += 100;
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            frame_sample(8_000_000),
            false,
            nom,
            Some(CpuTickSample { total, available }),
            4,
        ),
        HeadroomRegime::Open { concurrency: 4 }
    );

    total += 100;
    available += 100;
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            frame_sample(40_000_000),
            false,
            nom,
            Some(CpuTickSample { total, available }),
            4,
        ),
        HeadroomRegime::Tight
    );

    total += 100;
    available += 100;
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            frame_sample(8_000_000),
            false,
            nom,
            Some(CpuTickSample { total, available }),
            4,
        ),
        HeadroomRegime::Open { concurrency: 3 }
    );
}

#[test]
fn headroom_cpu_tick_sample_counts_only_idle_ticks_not_nice_ticks() {
    let t0 = cpu_tick_sample(100, 0, 0, 100, 0);
    let busy_nice = cpu_tick_sample(100, 300, 0, 100, 0);
    assert_eq!(t0.available, 100);
    assert_eq!(busy_nice.available, 100);
    assert_eq!(
        evaluate_cpu_idle_cores(Some(t0), Some(busy_nice), 32, None),
        Some(0)
    );

    let half_idle = cpu_tick_sample(100, 100, 0, 200, 0);
    assert_eq!(
        evaluate_cpu_idle_cores(Some(t0), Some(half_idle), 8, None),
        Some(4)
    );
}

#[test]
fn headroom_non_present_probe_suppresses_during_active_presents_and_allows_after_pause() {
    let monitor = HeadroomMonitor::new();
    let t0 = Instant::now();
    assert!(monitor.try_claim_non_present_probe_at(t0));
    assert!(!monitor.try_claim_non_present_probe_at(t0));

    let cpu0 = CpuTickSample {
        total: 100,
        available: 80,
    };
    let cpu1 = CpuTickSample {
        total: 200,
        available: 160,
    };
    assert_eq!(
        monitor.evaluate_regime_with_samples_at(
            t0,
            empty_pace_sample(),
            false,
            Some(MemoryPressure::Nominal),
            Some(cpu0),
            0,
        ),
        HeadroomRegime::Boot
    );

    let t1 = t0 + Duration::from_millis(50);
    assert_eq!(
        monitor.evaluate_regime_with_samples_at(
            t1,
            frame_sample(33_000_000),
            false,
            Some(MemoryPressure::Nominal),
            Some(cpu1),
            0,
        ),
        HeadroomRegime::Open { concurrency: 1 }
    );

    assert!(!monitor.try_claim_non_present_probe_at(t1 + Duration::from_millis(16)));
    assert!(!monitor.try_claim_non_present_probe_at(t1 + Duration::from_millis(60)));
    assert!(monitor.try_claim_non_present_probe_at(t1 + Duration::from_millis(70)));
}
