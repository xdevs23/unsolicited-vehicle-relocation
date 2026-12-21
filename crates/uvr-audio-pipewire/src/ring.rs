// SPDX-License-Identifier: MIT

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use uvr_runtime_core::{OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ};

const STEREO_CHANNELS: usize = OUTPUT_CHANNELS as usize;

pub(crate) struct AudioMixRing {
    voices: HashMap<u64, VecDeque<f32>>,
    last_silent_drain: Instant,
    mixed_since_silent_clock: bool,
}

impl AudioMixRing {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            voices: HashMap::new(),
            last_silent_drain: Instant::now(),
            mixed_since_silent_clock: false,
        }
    }

    pub(crate) fn push_sanitized_voice_stereo_f32(&mut self, voice_id: u64, samples: &[f32]) {
        let usable = samples.len() - (samples.len() % STEREO_CHANNELS);
        if usable == 0 {
            return;
        }
        self.voices
            .retain(|&id, queue| id == voice_id || !queue.is_empty());
        let queue = self.voices.entry(voice_id).or_default();
        if queue.try_reserve(usable).is_err() {
            return;
        }
        queue.extend(samples[..usable].iter().copied());
    }

    pub(crate) fn remove_voice(&mut self, voice_id: u64) {
        drop(self.voices.remove(&voice_id));
        self.voices.retain(|_, queue| !queue.is_empty());
    }

    pub(crate) fn flush(&mut self) {
        self.voices.clear();
        self.last_silent_drain = Instant::now();
        self.mixed_since_silent_clock = false;
    }

    pub(crate) fn reset_silent_clock(&mut self, now: Instant) {
        self.last_silent_drain = now;
        self.mixed_since_silent_clock = false;
    }

    #[must_use]
    pub(crate) fn has_audio(&self) -> bool {
        self.voices.values().any(|queue| !queue.is_empty())
    }

    pub(crate) fn mix_into(&mut self, out_stereo_f32: &mut [f32]) -> usize {
        let usable = out_stereo_f32.len() - (out_stereo_f32.len() % STEREO_CHANNELS);
        if usable == 0 {
            return 0;
        }
        let mut max_taken = 0usize;
        for queue in self.voices.values() {
            max_taken = max_taken.max(queue.len().min(usable));
        }
        let mixed_samples = max_taken - (max_taken % STEREO_CHANNELS);
        if mixed_samples == 0 {
            return 0;
        }
        let out = &mut out_stereo_f32[..mixed_samples];
        out.fill(0.0);
        for queue in self.voices.values_mut() {
            let take = queue.len().min(mixed_samples);
            for (dst, sample) in out[..take].iter_mut().zip(queue.drain(..take)) {
                *dst += sample;
            }
        }
        self.voices.retain(|_, queue| !queue.is_empty());
        self.mixed_since_silent_clock = true;
        for sample in out.iter_mut() {
            *sample = sample.clamp(-1.0, 1.0);
        }
        mixed_samples / STEREO_CHANNELS
    }

    pub(crate) fn drain_silent_clock(&mut self, now: Instant) {
        if self.mixed_since_silent_clock {
            self.mixed_since_silent_clock = false;
            self.last_silent_drain = now;
            return;
        }
        if self.voices.is_empty() {
            self.last_silent_drain = now;
            return;
        }
        let elapsed = now.saturating_duration_since(self.last_silent_drain);
        let rate = u64::from(OUTPUT_SAMPLE_RATE_HZ);
        let whole_frames = elapsed.as_secs().saturating_mul(rate);
        let subsec_frames = u64::from(elapsed.subsec_nanos()).saturating_mul(rate) / 1_000_000_000;
        let frames_to_drain = whole_frames.saturating_add(subsec_frames);
        if frames_to_drain == 0 {
            return;
        }
        let samples_to_drain = usize::try_from(frames_to_drain)
            .unwrap_or(usize::MAX)
            .saturating_mul(STEREO_CHANNELS);
        for queue in self.voices.values_mut() {
            let take = queue.len().min(samples_to_drain);
            drop(queue.drain(..take));
        }
        self.voices.retain(|_, queue| !queue.is_empty());
        let whole_secs = frames_to_drain / rate;
        let rem_nanos = (frames_to_drain % rate).saturating_mul(1_000_000_000) / rate;
        let step = Duration::from_secs(whole_secs).saturating_add(Duration::from_nanos(rem_nanos));
        self.last_silent_drain = self
            .last_silent_drain
            .checked_add(step)
            .map_or(now, |advanced| advanced.min(now));
    }
}

impl Default for AudioMixRing {
    fn default() -> Self {
        Self::new()
    }
}
