// SPDX-License-Identifier: MIT

use std::time::{Duration, Instant};

use uvr_gfx_core::SubmissionTiming;

use super::{QueueBusyClock, SubmissionTimingCounters};
use crate::command_timestamps::TimestampQueryConfig;

fn clock(valid_bits: u32, period_ns: f32) -> QueueBusyClock {
    QueueBusyClock::new(TimestampQueryConfig {
        valid_bits,
        period_ns,
    })
}

#[test]
fn overlapping_submissions_count_shared_gpu_time_once() {
    let mut clock = clock(64, 2.0);
    assert_eq!(clock.advance(100, 200), 200);
    assert_eq!(clock.advance(150, 260), 120);
    assert_eq!(clock.advance(170, 240), 0);
    assert_eq!(clock.advance(260, 270), 20);
    assert_eq!(clock.advance(1_000, 1_005), 10);
}

#[test]
fn busy_time_survives_a_timestamp_counter_wraparound() {
    let wrap = 1u64 << 36;
    let mut clock = clock(36, 1.0);
    assert_eq!(clock.advance(wrap - 100, wrap - 40), 60);
    assert_eq!(clock.advance(wrap - 60, 30), 70);
    assert_eq!(clock.advance(20, 50), 20);
    assert_eq!(clock.advance(90, 95), 5);
}

#[test]
fn narrow_timestamp_counter_resets_after_idle_gap_exceeding_half_wrap_period() {
    let wrap = 1u64 << 36;
    let half = 1u64 << 35;
    let t0 = Instant::now();
    let mut clock = clock(36, 1.0);
    assert_eq!(clock.advance_at(1_000, 1_100, t0), 100);

    let t1 = t0 + Duration::from_nanos(half + 1_000);
    let after_gap_start = (1_100 + half + 1_000) % wrap;
    let after_gap_end = (after_gap_start + 250) % wrap;
    assert_eq!(clock.advance_at(after_gap_start, after_gap_end, t1), 250);
    assert_eq!(
        clock.advance_at((after_gap_end + 10) % wrap, (after_gap_end + 90) % wrap, t1),
        80
    );
}

#[test]
fn taken_timing_reports_whole_microseconds_and_keeps_the_remainder() {
    let counters = SubmissionTimingCounters::default();
    counters.add_command_slot_wait(Duration::from_nanos(1_700));
    counters.add_gpu_busy_nanos(900);
    assert_eq!(
        counters.take(),
        SubmissionTiming {
            command_slot_wait_us: 1,
            gpu_busy_us: 0,
        }
    );
    counters.add_command_slot_wait(Duration::from_nanos(300));
    counters.add_gpu_busy_nanos(2_100);
    assert_eq!(
        counters.take(),
        SubmissionTiming {
            command_slot_wait_us: 1,
            gpu_busy_us: 3,
        }
    );
    assert_eq!(counters.take(), SubmissionTiming::default());
}
