// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::{FramePaceSample, MemoryPressure};

use crate::headroom::{CpuTickSample, HeadroomTracker};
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
        tracker.evaluate_regime_with_samples(empty_pace_sample(), false, nom, Some(t0)),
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
        let sample = FramePaceSample {
            frame_duration_ns: nz(frame_ns),
            target_frame_ns: None,
            latest_gpu_ticket: None,
        };
        let regime = tracker.evaluate_regime_with_samples(
            sample,
            false,
            nom,
            Some(CpuTickSample { total, available }),
        );
        assert!(
            matches!(regime, HeadroomRegime::Open { concurrency } if concurrency >= 1),
            "expected steady jitter frame {frame_ns}ns to stay Open, got {regime:?}"
        );
    }

    total += 100;
    available += 80;
    let spike = FramePaceSample {
        frame_duration_ns: nz(30_000_000),
        target_frame_ns: None,
        latest_gpu_ticket: None,
    };
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            spike,
            false,
            nom,
            Some(CpuTickSample { total, available }),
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
        ),
        HeadroomRegime::Boot
    );
    assert!(matches!(
        tracker.evaluate_regime_with_samples(
            empty_pace_sample(),
            true,
            Some(MemoryPressure::Nominal),
            Some(t1),
        ),
        HeadroomRegime::Open { concurrency } if concurrency >= 1
    ));
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            empty_pace_sample(),
            true,
            Some(MemoryPressure::Elevated),
            Some(t1),
        ),
        HeadroomRegime::Tight
    );
    assert_eq!(
        tracker.evaluate_regime_with_samples(
            empty_pace_sample(),
            true,
            Some(MemoryPressure::Nominal),
            Some(t2),
        ),
        HeadroomRegime::Tight
    );
}
