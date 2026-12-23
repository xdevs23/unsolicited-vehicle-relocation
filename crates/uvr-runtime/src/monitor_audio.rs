// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use serde::Serialize;
use uvr_actor::Latest;
use uvr_runtime_core::AudioPlaybackTelemetry;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub(crate) struct AudioTotals {
    pub(crate) underruns: u64,
    pub(crate) ring_fill_frames: u64,
    pub(crate) ring_target_frames: u64,
    pub(crate) tick_to_submit_us: u64,
    pub(crate) late_ticks: u64,
    pub(crate) lost_ticks: u64,
    pub(crate) silent_gap_blocks: u64,
}

impl From<AudioPlaybackTelemetry> for AudioTotals {
    fn from(playback: AudioPlaybackTelemetry) -> Self {
        Self {
            underruns: playback.underruns,
            ring_fill_frames: playback.ring_fill_frames,
            ring_target_frames: playback.ring_target_frames,
            tick_to_submit_us: playback.tick_to_submit_us,
            late_ticks: playback.late_ticks,
            lost_ticks: playback.lost_ticks,
            silent_gap_blocks: playback.silent_gap_blocks,
        }
    }
}

pub(crate) struct AudioGauges {
    latest: Latest<AudioTotals>,
}

impl Default for AudioGauges {
    fn default() -> Self {
        Self {
            latest: Latest::new(AudioTotals::default()),
        }
    }
}

impl AudioGauges {
    pub(crate) fn record(&self, playback: AudioPlaybackTelemetry) {
        if self.latest.publish(playback.into()) == 0 {
            eprintln!("uvr-runtime: audio telemetry version wrapped to zero");
        }
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> AudioTotals {
        *self.latest.load()
    }
}
