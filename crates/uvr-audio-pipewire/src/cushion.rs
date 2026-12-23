// SPDX-License-Identifier: MIT

use std::time::Duration;

use uvr_runtime_core::OUTPUT_SAMPLE_RATE_HZ;

const HISTORY_WINDOWS: usize = 16;

#[must_use]
pub(crate) fn frames_in(elapsed: Duration) -> usize {
    let frames = elapsed
        .as_nanos()
        .saturating_mul(u128::from(OUTPUT_SAMPLE_RATE_HZ))
        .div_ceil(Duration::from_secs(1).as_nanos());
    usize::try_from(frames).unwrap_or(usize::MAX)
}

#[must_use]
pub(crate) fn playback_time(frames: usize) -> Duration {
    let frames = u32::try_from(frames).unwrap_or(u32::MAX);
    Duration::from_secs(1).saturating_mul(frames) / OUTPUT_SAMPLE_RATE_HZ
}

pub(crate) struct LatencyCushion {
    capacity: usize,
    held_latency: usize,
    window_latency: usize,
    window_played: usize,
    history: [usize; HISTORY_WINDOWS],
    history_cursor: usize,
}

impl LatencyCushion {
    #[must_use]
    pub(crate) const fn new(capacity: usize) -> Self {
        Self {
            capacity,
            held_latency: 0,
            window_latency: 0,
            window_played: 0,
            history: [0; HISTORY_WINDOWS],
            history_cursor: 0,
        }
    }

    #[must_use]
    const fn max_headroom(&self) -> usize {
        self.capacity / 2
    }

    pub(crate) fn observe_latency(&mut self, latency: Duration) {
        let frames = frames_in(latency);
        if frames > self.capacity {
            return;
        }
        let bounded = frames.min(self.max_headroom());
        self.window_latency = self.window_latency.max(bounded);
        self.held_latency = self.held_latency.max(bounded);
    }

    pub(crate) fn record_playback(&mut self, played_frames: usize) {
        if self.capacity == 0 {
            return;
        }
        self.window_played = self.window_played.saturating_add(played_frames);
        while self.window_played >= self.capacity {
            self.window_played -= self.capacity;
            self.history[self.history_cursor] = self.window_latency;
            self.history_cursor = (self.history_cursor + 1) % self.history.len();
            self.window_latency = 0;
            let recent_peak = self.history.iter().copied().max().unwrap_or(0);
            self.held_latency = (self.held_latency / 2).max(recent_peak);
        }
    }

    #[must_use]
    pub(crate) fn answer_frames(&self, period_frames: usize) -> usize {
        self.held_latency.max(period_frames)
    }

    #[must_use]
    pub(crate) fn target_frames(&self, quantum_frames: usize, period_frames: usize) -> usize {
        let quantum = quantum_frames.max(1);
        let playing_and_next = quantum.saturating_mul(2);
        let max_target = self.max_headroom().max(playing_and_next).min(self.capacity);
        self.answer_frames(period_frames)
            .div_ceil(quantum)
            .saturating_mul(quantum)
            .saturating_add(playing_and_next)
            .min(max_target)
    }
}
