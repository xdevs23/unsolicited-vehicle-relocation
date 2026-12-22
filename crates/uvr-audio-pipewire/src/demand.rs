// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use uvr_runtime_core::{AudioDemandListener, AudioDemandSource, AudioPacing};

use crate::cushion::{LatencyCushion, frames_in};
use crate::ring::AudioMixRing;

struct OutstandingTick {
    first_issued_at: Instant,
    last_issued_at: Instant,
    issued_at_device_frames: u64,
    issued_while_playing: bool,
    timed_out: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SourceFeed {
    Starting,
    Flowing,
    Silent,
}

struct DemandSource {
    listener: Arc<dyn AudioDemandListener>,
    period_frames: usize,
    outstanding: Option<OutstandingTick>,
    feed: SourceFeed,
    silent_paced_to: Option<u64>,
}

#[derive(Clone, Copy)]
pub(crate) struct FillState {
    pub(crate) device_clock: u64,
    pub(crate) quantum_frames: usize,
    pub(crate) ring_fill: usize,
    pub(crate) ring_target: usize,
    pub(crate) playing: bool,
}

fn tick_timed_out(tick: &OutstandingTick, now: Instant, fill: FillState, allowed: usize) -> bool {
    let elapsed = now.saturating_duration_since(tick.last_issued_at);
    if frames_in(elapsed) <= allowed {
        return false;
    }
    let device_unanswered = fill.device_clock.wrapping_sub(tick.issued_at_device_frames);
    let min_device_frames = allowed.max(fill.quantum_frames);
    usize::try_from(device_unanswered)
        .ok()
        .is_none_or(|frames| frames >= min_device_frames)
}

pub(crate) struct DemandBoard {
    sources: BTreeMap<u64, DemandSource>,
    pacing: AudioPacing,
    late_ticks: u64,
    lost_ticks: u64,
    last_latency: Duration,
}

impl DemandBoard {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            sources: BTreeMap::new(),
            pacing: AudioPacing::MonotonicFallback,
            late_ticks: 0,
            lost_ticks: 0,
            last_latency: Duration::ZERO,
        }
    }

    pub(crate) fn attach(&mut self, source: AudioDemandSource) {
        if self.pacing == AudioPacing::DeviceDemand {
            source.listener.pacing_changed(self.pacing);
        }
        drop(self.sources.insert(
            source.source_id,
            DemandSource {
                listener: source.listener,
                period_frames: source.period_frames.max(1),
                outstanding: None,
                feed: SourceFeed::Starting,
                silent_paced_to: None,
            },
        ));
    }

    pub(crate) fn detach(&mut self, source_id: u64) {
        drop(self.sources.remove(&source_id));
    }

    pub(crate) fn clear(&mut self) {
        self.set_pacing(AudioPacing::MonotonicFallback);
        self.sources.clear();
    }

    #[must_use]
    pub(crate) fn has_sources(&self) -> bool {
        !self.sources.is_empty()
    }

    #[must_use]
    pub(crate) fn expects_audio(&self) -> bool {
        self.sources
            .values()
            .any(|source| source.feed != SourceFeed::Silent)
    }

    #[must_use]
    pub(crate) fn longest_period_frames(&self) -> usize {
        self.sources
            .values()
            .map(|source| source.period_frames)
            .max()
            .unwrap_or(0)
    }

    #[must_use]
    pub(crate) const fn late_ticks(&self) -> u64 {
        self.late_ticks
    }

    #[must_use]
    pub(crate) const fn lost_ticks(&self) -> u64 {
        self.lost_ticks
    }

    #[must_use]
    pub(crate) const fn last_latency(&self) -> Duration {
        self.last_latency
    }

    pub(crate) fn set_pacing(&mut self, pacing: AudioPacing) {
        if self.pacing == pacing {
            return;
        }
        self.pacing = pacing;
        for source in self.sources.values_mut() {
            source.outstanding = None;
            source.feed = SourceFeed::Starting;
            source.silent_paced_to = None;
            source.listener.pacing_changed(pacing);
        }
    }

    fn record_tick_latency(
        &mut self,
        tick: &OutstandingTick,
        period_frames: usize,
        now: Instant,
        cushion: &mut LatencyCushion,
    ) {
        if tick.timed_out && !tick.issued_while_playing {
            return;
        }
        let latency = now.saturating_duration_since(tick.first_issued_at);
        self.last_latency = latency;
        if frames_in(latency) > period_frames {
            self.late_ticks = self.late_ticks.saturating_add(1);
        }
        cushion.observe_latency(latency);
    }

    pub(crate) fn record_submission(
        &mut self,
        source_id: u64,
        now: Instant,
        cushion: &mut LatencyCushion,
    ) {
        let Some(source) = self.sources.get_mut(&source_id) else {
            return;
        };
        source.feed = SourceFeed::Flowing;
        source.silent_paced_to = None;
        let period_frames = source.period_frames;
        if let Some(tick) = source.outstanding.take() {
            self.record_tick_latency(&tick, period_frames, now, cushion);
        }
    }

    pub(crate) fn record_empty_quantum(
        &mut self,
        source_id: u64,
        now: Instant,
        device_clock: u64,
        cushion: &mut LatencyCushion,
    ) {
        let Some(source) = self.sources.get_mut(&source_id) else {
            return;
        };
        source.feed = SourceFeed::Silent;
        let period_frames = source.period_frames;
        let period = u64::try_from(period_frames).unwrap_or(u64::MAX);
        if let Some(tick) = source.outstanding.take() {
            let base = source
                .silent_paced_to
                .unwrap_or(tick.issued_at_device_frames);
            source.silent_paced_to = Some(base.wrapping_add(period));
            self.record_tick_latency(&tick, period_frames, now, cushion);
        } else {
            source.silent_paced_to = Some(device_clock);
        }
    }

    #[must_use]
    pub(crate) fn mixable_frames(&self, ring: &AudioMixRing) -> usize {
        self.sources
            .iter()
            .filter(|(_, source)| source.feed == SourceFeed::Flowing)
            .map(|(&source_id, _)| ring.source_queued_frames(source_id))
            .min()
            .unwrap_or_else(|| ring.queued_frames())
    }

    pub(crate) fn stop_waiting_for_empty_sources(&mut self, ring: &AudioMixRing) {
        if !ring.has_audio() {
            return;
        }
        for (&source_id, source) in &mut self.sources {
            if ring.source_queued_frames(source_id) == 0 {
                source.feed = SourceFeed::Silent;
            }
        }
    }

    pub(crate) fn issue_ticks(
        &mut self,
        now: Instant,
        fill: FillState,
        ring: &AudioMixRing,
        cushion: &LatencyCushion,
    ) {
        if self.pacing != AudioPacing::DeviceDemand {
            return;
        }
        let other_audio_waits = ring.has_audio();
        for (&source_id, source) in &mut self.sources {
            let allowed = cushion.answer_frames(source.period_frames);
            if source.feed == SourceFeed::Silent {
                let Some(paced_to) = source.silent_paced_to else {
                    continue;
                };
                if let Some(tick) = &mut source.outstanding {
                    if !tick.timed_out && tick_timed_out(tick, now, fill, allowed) {
                        self.lost_ticks = self.lost_ticks.saturating_add(1);
                        tick.timed_out = true;
                        tick.last_issued_at = now;
                        tick.issued_at_device_frames = fill.device_clock;
                        source.silent_paced_to = None;
                        source.listener.reissue_quantum();
                    }
                    continue;
                }
                let behind = fill.device_clock.wrapping_sub(paced_to);
                if behind == 0 || behind >= (u64::MAX / 2) {
                    continue;
                }
                let max_lag =
                    u64::try_from(fill.quantum_frames.saturating_add(source.period_frames))
                        .unwrap_or(u64::MAX);
                if behind > max_lag {
                    source.silent_paced_to = Some(fill.device_clock);
                }
                source.outstanding = Some(OutstandingTick {
                    first_issued_at: now,
                    last_issued_at: now,
                    issued_at_device_frames: fill.device_clock,
                    issued_while_playing: fill.playing,
                    timed_out: false,
                });
                source.listener.request_quantum();
                continue;
            }

            let queued_frames = ring.source_queued_frames(source_id);
            if fill.ring_fill.saturating_add(queued_frames) >= fill.ring_target {
                continue;
            }
            match &mut source.outstanding {
                None => {
                    source.outstanding = Some(OutstandingTick {
                        first_issued_at: now,
                        last_issued_at: now,
                        issued_at_device_frames: fill.device_clock,
                        issued_while_playing: fill.playing,
                        timed_out: false,
                    });
                    source.listener.request_quantum();
                }
                Some(tick) if tick.timed_out => {
                    if !fill.playing || (queued_frames == 0 && other_audio_waits) {
                        source.feed = SourceFeed::Silent;
                    }
                }
                Some(tick) => {
                    if !tick_timed_out(tick, now, fill, allowed) {
                        continue;
                    }
                    self.lost_ticks = self.lost_ticks.saturating_add(1);
                    tick.timed_out = true;
                    tick.last_issued_at = now;
                    tick.issued_at_device_frames = fill.device_clock;
                    let never_answered = source.feed == SourceFeed::Starting;
                    if never_answered
                        || (queued_frames == 0 && (!fill.playing || other_audio_waits))
                    {
                        source.feed = SourceFeed::Silent;
                    }
                    source.listener.reissue_quantum();
                }
            }
        }
    }
}
