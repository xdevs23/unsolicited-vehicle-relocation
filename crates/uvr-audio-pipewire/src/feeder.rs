// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use uvr_actor::SpscProducer;
use uvr_runtime_core::{AudioDemandSource, AudioPacing, AudioPlaybackTelemetry, TelemetrySink};

use crate::cushion::LatencyCushion;
use crate::demand::{DemandBoard, FillState};
use crate::meters::StreamMeters;
use crate::ring::AudioMixRing;
use crate::rt_process::{DEFAULT_QUANTUM_FRAMES, RT_RING_CAPACITY, STEREO_CHANNELS, TaggedFrame};
use crate::silent_gaps::SilentGapMeter;

pub(crate) struct RingFeed {
    pub(crate) pcm_tx: SpscProducer<TaggedFrame>,
    pub(crate) meters: Arc<StreamMeters>,
    serviced_device_frames: u64,
}

impl RingFeed {
    #[must_use]
    pub(crate) const fn new(pcm_tx: SpscProducer<TaggedFrame>, meters: Arc<StreamMeters>) -> Self {
        Self {
            pcm_tx,
            meters,
            serviced_device_frames: 0,
        }
    }

    #[must_use]
    pub(crate) fn has_unserviced_playback(&self) -> bool {
        self.meters.device_frames.load(Ordering::Acquire) != self.serviced_device_frames
    }
}

pub(crate) struct MixFeeder {
    pub(crate) ring: AudioMixRing,
    demand: DemandBoard,
    active_streams: BTreeSet<u64>,
    cushion: LatencyCushion,
    silent_gaps: SilentGapMeter,
    mix_buf: Vec<f32>,
}

impl MixFeeder {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            ring: AudioMixRing::new(),
            demand: DemandBoard::new(),
            active_streams: BTreeSet::new(),
            cushion: LatencyCushion::new(RT_RING_CAPACITY.get()),
            silent_gaps: SilentGapMeter::new(),
            mix_buf: Vec::new(),
        }
    }

    pub(crate) fn attach_source(&mut self, source: AudioDemandSource) {
        self.demand.attach(source);
    }

    pub(crate) fn detach_source(&mut self, source_id: u64) {
        self.demand.detach(source_id);
        self.silent_gaps.forget_source(source_id);
    }

    pub(crate) fn activate_stream(&mut self, source_id: u64) {
        self.active_streams.extend(std::iter::once(source_id));
    }

    pub(crate) fn deactivate_stream(&mut self, source_id: u64) {
        self.active_streams.retain(|&id| id != source_id);
        self.silent_gaps.forget_source(source_id);
    }

    pub(crate) fn detach_all_sources(&mut self) {
        self.demand.clear();
        self.active_streams.clear();
        self.silent_gaps.forget_all_sources();
    }

    pub(crate) fn set_pacing(&mut self, pacing: AudioPacing) {
        if self.demand.pacing() != pacing {
            self.silent_gaps.forget_all_sources();
        }
        self.demand.set_pacing(pacing);
    }

    pub(crate) fn flush(&mut self) {
        self.ring.flush();
        self.silent_gaps.forget_all_sources();
    }

    #[must_use]
    pub(crate) fn wants_output(&self) -> bool {
        self.demand.has_sources() || !self.active_streams.is_empty() || self.ring.has_audio()
    }

    #[must_use]
    pub(crate) fn is_live(&self) -> bool {
        self.demand.expects_audio() || !self.active_streams.is_empty() || self.ring.has_audio()
    }

    #[must_use]
    pub(crate) fn next_service_deadline(&self) -> Option<Instant> {
        self.demand.next_tick_deadline()
    }

    #[must_use]
    pub(crate) fn initial_target_frames(&self) -> usize {
        self.target_frames(DEFAULT_QUANTUM_FRAMES)
    }

    fn target_frames(&self, quantum_frames: usize) -> usize {
        self.cushion
            .target_frames(quantum_frames, self.demand.longest_period_frames())
    }

    pub(crate) fn submit(
        &mut self,
        source_id: u64,
        voices: &[(u64, Vec<f32>)],
        now: Instant,
        device_clock: u64,
    ) {
        let has_audio = voices
            .iter()
            .any(|(_, samples)| samples.len() >= STEREO_CHANNELS);
        if has_audio {
            self.silent_gaps.record_block(source_id, voices, now);
            self.ring.push_source_quantum(source_id, voices);
            self.demand
                .record_submission(source_id, now, &mut self.cushion);
        } else {
            self.silent_gaps.forget_source(source_id);
            self.demand
                .record_empty_quantum(source_id, now, device_clock, &mut self.cushion);
        }
    }

    pub(crate) fn service(&mut self, feed: &mut RingFeed, now: Instant) -> usize {
        let quantum = feed.meters.graph_quantum_frames.load(Ordering::Acquire);
        let device_frames = feed.meters.device_frames.load(Ordering::Acquire);
        let elapsed = device_frames.wrapping_sub(feed.serviced_device_frames);
        feed.serviced_device_frames = device_frames;
        let playing = feed.meters.playing.load(Ordering::Acquire);
        if playing {
            self.cushion
                .record_playback(usize::try_from(elapsed).unwrap_or(usize::MAX));
        }
        let target_frames = self.target_frames(quantum);
        feed.meters
            .target_frames
            .store(target_frames, Ordering::Release);

        let runs_dry_next_cycle = playing && feed.pcm_tx.len() < quantum;
        if runs_dry_next_cycle && self.demand.mixable_frames(&self.ring) == 0 {
            self.demand.stop_waiting_for_empty_sources(&self.ring);
        }
        let mut pushed = self.push_mix(feed, target_frames);
        self.demand.issue_ticks(
            now,
            FillState {
                device_clock: device_frames,
                quantum_frames: quantum,
                ring_fill: feed.pcm_tx.len(),
                ring_target: target_frames,
                playing,
            },
            &self.ring,
            &self.cushion,
        );
        pushed = pushed.saturating_add(self.push_mix(feed, target_frames));
        feed.meters
            .feed_live
            .store(self.is_live(), Ordering::Release);
        pushed
    }

    fn push_mix(&mut self, feed: &mut RingFeed, target_frames: usize) -> usize {
        let wanted = target_frames
            .min(feed.pcm_tx.capacity())
            .saturating_sub(feed.pcm_tx.len())
            .min(self.demand.mixable_frames(&self.ring));
        if wanted == 0 {
            return 0;
        }
        feed.meters.feed_live.store(true, Ordering::Release);
        let epoch = feed.meters.flush_epoch.load(Ordering::Relaxed);
        self.mix_buf.clear();
        self.mix_buf
            .resize(wanted.saturating_mul(STEREO_CHANNELS), 0.0);
        let mixed_frames = self.ring.mix_into(&mut self.mix_buf);
        self.mix_buf
            .as_chunks::<STEREO_CHANNELS>()
            .0
            .iter()
            .take(mixed_frames)
            .take_while(|&&samples| feed.pcm_tx.push(TaggedFrame { epoch, samples }).is_ok())
            .count()
    }

    #[must_use]
    pub(crate) fn telemetry(
        &self,
        feed: Option<&RingFeed>,
        underruns: u64,
    ) -> AudioPlaybackTelemetry {
        let as_count = |frames: usize| u64::try_from(frames).unwrap_or(u64::MAX);
        AudioPlaybackTelemetry {
            underruns,
            ring_fill_frames: feed.map_or(0, |feed| as_count(feed.pcm_tx.len())),
            ring_target_frames: feed.map_or(0, |feed| {
                as_count(feed.meters.target_frames.load(Ordering::Acquire))
            }),
            tick_to_submit_us: u64::try_from(self.demand.last_latency().as_micros())
                .unwrap_or(u64::MAX),
            late_ticks: self.demand.late_ticks(),
            lost_ticks: self.demand.lost_ticks(),
            silent_gap_blocks: self.silent_gaps.gap_blocks(),
        }
    }

    pub(crate) fn publish_telemetry(
        &self,
        sink: &dyn TelemetrySink,
        feed: Option<&RingFeed>,
        underruns: u64,
    ) {
        if sink.metrics_enabled() {
            sink.record_audio_playback(self.telemetry(feed, underruns));
        }
    }
}
