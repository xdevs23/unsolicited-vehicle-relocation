// SPDX-License-Identifier: MIT

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use uvr_runtime_core::{OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ};

const STEREO_CHANNELS: usize = OUTPUT_CHANNELS as usize;

struct VoiceQueue {
    source_id: u64,
    delay_frames: usize,
    samples: VecDeque<f32>,
}

impl VoiceQueue {
    fn total_frames(&self) -> usize {
        self.delay_frames
            .saturating_add(self.samples.len() / STEREO_CHANNELS)
    }
}

pub(crate) struct AudioMixRing {
    voices: HashMap<u64, VoiceQueue>,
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

    fn push_voice_at_frontier(
        &mut self,
        source_id: u64,
        voice_id: u64,
        samples: &[f32],
        frontier_frames: usize,
    ) {
        let usable = samples.len() - (samples.len() % STEREO_CHANNELS);
        if usable == 0 {
            return;
        }
        if let Some(queue) = self.voices.get_mut(&voice_id) {
            queue.source_id = source_id;
            let pad_frames = frontier_frames.saturating_sub(queue.total_frames());
            let pad_samples = pad_frames.saturating_mul(STEREO_CHANNELS);
            let total_add = pad_samples.saturating_add(usable);
            if queue.samples.try_reserve(total_add).is_err() {
                return;
            }
            if pad_samples > 0 {
                queue.samples.extend(std::iter::repeat_n(0.0, pad_samples));
            }
            queue.samples.extend(samples[..usable].iter().copied());
        } else {
            let mut buf = VecDeque::new();
            if buf.try_reserve(usable).is_err() {
                return;
            }
            buf.extend(samples[..usable].iter().copied());
            drop(self.voices.insert(
                voice_id,
                VoiceQueue {
                    source_id,
                    delay_frames: frontier_frames,
                    samples: buf,
                },
            ));
        }
    }

    pub(crate) fn push_source_quantum(&mut self, source_id: u64, voices: &[(u64, Vec<f32>)]) {
        self.voices.retain(|_, queue| !queue.samples.is_empty());
        let frontier_frames = self.source_queued_frames(source_id);
        for (voice_id, samples) in voices {
            self.push_voice_at_frontier(source_id, *voice_id, samples, frontier_frames);
        }
    }

    pub(crate) fn remove_voice(&mut self, voice_id: u64) {
        drop(self.voices.remove(&voice_id));
        self.voices.retain(|_, queue| !queue.samples.is_empty());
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
        self.voices.values().any(|queue| !queue.samples.is_empty())
    }

    #[must_use]
    pub(crate) fn queued_frames(&self) -> usize {
        self.longest_queue(|_| true)
    }

    #[must_use]
    pub(crate) fn source_queued_frames(&self, source_id: u64) -> usize {
        self.longest_queue(|queue| queue.source_id == source_id)
    }

    fn longest_queue(&self, include: impl Fn(&VoiceQueue) -> bool) -> usize {
        self.voices
            .values()
            .filter(|queue| !queue.samples.is_empty() && include(queue))
            .map(VoiceQueue::total_frames)
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn mix_into(&mut self, out_stereo_f32: &mut [f32]) -> usize {
        let usable = out_stereo_f32.len() - (out_stereo_f32.len() % STEREO_CHANNELS);
        if usable == 0 {
            return 0;
        }
        let mixed_samples = usable.min(self.queued_frames().saturating_mul(STEREO_CHANNELS));
        if mixed_samples == 0 {
            return 0;
        }
        let mixed_frames = mixed_samples / STEREO_CHANNELS;
        let out = &mut out_stereo_f32[..mixed_samples];
        out.fill(0.0);
        for queue in self.voices.values_mut() {
            let skip_frames = queue.delay_frames.min(mixed_frames);
            queue.delay_frames -= skip_frames;
            let remaining_frames = mixed_frames - skip_frames;
            if remaining_frames == 0 {
                continue;
            }
            let take = queue
                .samples
                .len()
                .min(remaining_frames.saturating_mul(STEREO_CHANNELS));
            let offset = skip_frames.saturating_mul(STEREO_CHANNELS);
            for (dst, sample) in out[offset..offset + take]
                .iter_mut()
                .zip(queue.samples.drain(..take))
            {
                *dst += sample;
            }
        }
        self.voices.retain(|_, queue| !queue.samples.is_empty());
        self.mixed_since_silent_clock = true;
        for sample in out.iter_mut() {
            *sample = sample.clamp(-1.0, 1.0);
        }
        mixed_frames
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
        let drain_frames = usize::try_from(frames_to_drain).unwrap_or(usize::MAX);
        for queue in self.voices.values_mut() {
            let skip_frames = queue.delay_frames.min(drain_frames);
            queue.delay_frames -= skip_frames;
            let samples_to_drain = (drain_frames - skip_frames).saturating_mul(STEREO_CHANNELS);
            let take = queue.samples.len().min(samples_to_drain);
            drop(queue.samples.drain(..take));
        }
        self.voices.retain(|_, queue| !queue.samples.is_empty());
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
