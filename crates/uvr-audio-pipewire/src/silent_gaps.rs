// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::cushion::frames_in;
use crate::rt_process::STEREO_CHANNELS;

const MAX_GAP_BLOCKS: u64 = 4;
const MAX_GAP_DURATION: Duration = Duration::from_millis(45);

struct SilentRun {
    last_signal_at: Instant,
    blocks: u64,
    frames: usize,
}

pub(crate) struct SilentGapMeter {
    runs_since_signal: BTreeMap<u64, SilentRun>,
    gap_blocks: u64,
}

impl SilentGapMeter {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            runs_since_signal: BTreeMap::new(),
            gap_blocks: 0,
        }
    }

    #[must_use]
    pub(crate) const fn gap_blocks(&self) -> u64 {
        self.gap_blocks
    }

    pub(crate) fn record_block(
        &mut self,
        source_id: u64,
        voices: &[(u64, Vec<f32>)],
        now: Instant,
    ) {
        let has_signal = voices
            .iter()
            .any(|(_, samples)| samples.iter().any(|&sample| sample != 0.0));
        if has_signal {
            let ended = self.runs_since_signal.insert(
                source_id,
                SilentRun {
                    last_signal_at: now,
                    blocks: 0,
                    frames: 0,
                },
            );
            if let Some(run) = ended
                && run.blocks > 0
                && run.blocks <= MAX_GAP_BLOCKS
                && run.frames <= frames_in(MAX_GAP_DURATION)
                && now.saturating_duration_since(run.last_signal_at) <= MAX_GAP_DURATION
            {
                self.gap_blocks = self.gap_blocks.saturating_add(run.blocks);
            }
            return;
        }
        let exceeded = if let Some(run) = self.runs_since_signal.get_mut(&source_id) {
            let frames = voices
                .iter()
                .map(|(_, samples)| samples.len() / STEREO_CHANNELS)
                .max()
                .unwrap_or(0);
            run.blocks = run.blocks.saturating_add(1);
            run.frames = run.frames.saturating_add(frames);
            run.blocks > MAX_GAP_BLOCKS
                || run.frames > frames_in(MAX_GAP_DURATION)
                || now.saturating_duration_since(run.last_signal_at) > MAX_GAP_DURATION
        } else {
            false
        };
        if exceeded {
            self.forget_source(source_id);
        }
    }

    pub(crate) fn forget_source(&mut self, source_id: u64) {
        self.runs_since_signal.retain(|&id, _| id != source_id);
    }

    pub(crate) fn forget_all_sources(&mut self) {
        self.runs_since_signal.clear();
    }
}
