// SPDX-License-Identifier: MIT

use std::time::{Duration, Instant};

use crate::cushion::playback_time;

const MIN_GAP_DIVISOR: usize = 20;

fn duration_from_nanos(nanos: u128) -> Duration {
    let nanos_per_sec = Duration::from_secs(1).as_nanos();
    let secs = u64::try_from(nanos / nanos_per_sec).unwrap_or(u64::MAX);
    let subsec_nanos = u32::try_from(nanos % nanos_per_sec).unwrap_or(0);
    Duration::new(secs, subsec_nanos)
}

fn add_periods(base: Instant, period: Duration, count: u128) -> Instant {
    base + duration_from_nanos(count.saturating_mul(period.as_nanos()))
}

fn next_beat_after(prev: Instant, period: Duration, now: Instant) -> Instant {
    let period_ns = period.as_nanos();
    if period_ns == 0 || prev + period > now {
        return prev + period;
    }
    let behind_ns = now.saturating_duration_since(prev).as_nanos();
    add_periods(prev, period, behind_ns / period_ns + 1)
}

pub(crate) struct TickPacer {
    period_frames: usize,
    beat_at: Option<Instant>,
    earliest_at: Option<Instant>,
}

impl TickPacer {
    #[must_use]
    pub(crate) fn new(
        period_frames: usize,
        started_at: Option<Instant>,
        previous_tick_at: Option<Instant>,
    ) -> Self {
        let period_frames = period_frames.max(1);
        let mut pacer = Self {
            period_frames,
            beat_at: None,
            earliest_at: None,
        };
        if let Some(started) = started_at {
            pacer.beat_at = Some(started + pacer.period());
            pacer.earliest_at = Some(started + pacer.min_gap());
        }
        if let Some(previous) = previous_tick_at {
            let previous_floor = previous + pacer.min_gap();
            pacer.earliest_at = pacer.earliest_at.max(Some(previous_floor));
        }
        pacer
    }

    #[must_use]
    fn period(&self) -> Duration {
        playback_time(self.period_frames)
    }

    #[must_use]
    fn min_gap(&self) -> Duration {
        playback_time(
            self.period_frames
                .saturating_sub(self.period_frames / MIN_GAP_DIVISOR),
        )
    }

    #[must_use]
    fn due_at(&self) -> Option<Instant> {
        match (self.beat_at, self.earliest_at) {
            (Some(beat), Some(earliest)) => Some(beat.max(earliest)),
            (beat, earliest) => beat.or(earliest),
        }
    }

    #[must_use]
    pub(crate) fn wait_until(&self, now: Instant) -> Option<Instant> {
        self.due_at().filter(|&due| due > now)
    }

    pub(crate) fn record_issue(&mut self, now: Instant) {
        let period = self.period();
        let next_beat = self
            .beat_at
            .map_or(now + period, |prev| next_beat_after(prev, period, now));
        self.beat_at = Some(next_beat);
        self.earliest_at = Some(now + self.min_gap());
    }

    pub(crate) fn record_reissue(&mut self, now: Instant) {
        let period = self.period();
        self.earliest_at = self.earliest_at.max(Some(now + self.min_gap()));
        let next_beat = self
            .beat_at
            .map_or(now + period, |prev| next_beat_after(prev, period, now));
        self.beat_at = self.beat_at.max(Some(next_beat));
    }

    pub(crate) fn record_demand_satisfied(&mut self, now: Instant) {
        let period = self.period();
        let period_ns = period.as_nanos();
        if period_ns == 0 {
            return;
        }
        if let Some(prev) = self.beat_at
            && now > prev
        {
            let whole_periods = now.saturating_duration_since(prev).as_nanos() / period_ns;
            if whole_periods > 0 {
                self.beat_at = Some(add_periods(prev, period, whole_periods));
            }
        }
    }
}
