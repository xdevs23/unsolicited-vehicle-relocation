// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use uvr_actor::SpscRing;
use uvr_runtime_core::{AudioDemandCadence, AudioDemandListener, AudioDemandSource, AudioPacing};

use crate::cushion::playback_time;
use crate::feeder::{MixFeeder, RingFeed};
use crate::meters::StreamMeters;
use crate::rt_process::{RT_RING_CAPACITY, RtDrainState, STEREO_CHANNELS, TaggedFrame};

pub(super) const PERIOD_FRAMES: usize = 480;
pub(super) const VOICE: u64 = 7;
pub(super) const OTHER_VOICE: u64 = 9;
pub(super) const STEP: Duration = Duration::from_micros(250);
pub(super) const MIXER_PERIOD: Duration = Duration::from_millis(10);
pub(super) const MIN_TICK_GAP: Duration = Duration::from_micros(9_500);

#[derive(Default)]
pub(super) struct AutoResetEvent {
    pub(super) signaled: AtomicBool,
    pub(super) signal_count: AtomicU64,
    pub(super) reissue_count: AtomicU64,
    pub(super) coalesced: AtomicU64,
    pub(super) device_paced: AtomicBool,
}

impl AutoResetEvent {
    fn take_request(&self) -> bool {
        self.signaled.swap(false, Ordering::AcqRel)
    }

    pub(super) fn reissues(&self) -> u64 {
        self.reissue_count.load(Ordering::Acquire)
    }
}

impl AudioDemandListener for AutoResetEvent {
    fn request_quantum(&self) {
        let prev_signals = self.signal_count.fetch_add(1, Ordering::AcqRel);
        assert!(prev_signals < u64::MAX);
        if self.signaled.swap(true, Ordering::AcqRel) {
            let previous = self.coalesced.fetch_add(1, Ordering::AcqRel);
            assert!(previous < u64::MAX);
        }
    }

    fn reissue_quantum(&self) {
        let prev_signals = self.signal_count.fetch_add(1, Ordering::AcqRel);
        assert!(prev_signals < u64::MAX);
        let prev_reissues = self.reissue_count.fetch_add(1, Ordering::AcqRel);
        assert!(prev_reissues < u64::MAX);
    }

    fn pacing_changed(&self, pacing: AudioPacing) {
        self.device_paced
            .store(pacing == AudioPacing::DeviceDemand, Ordering::Release);
    }
}

#[derive(Default)]
pub(super) struct ClockedMixer {
    started_at: Option<Duration>,
    produced_blocks: u64,
    ready_blocks: u32,
    pub(super) mixed_blocks: u32,
    pub(super) silent_blocks: u32,
}

impl ClockedMixer {
    fn take_block(&mut self, now: Duration, level: f32) -> f32 {
        let started_at = *self.started_at.get_or_insert(now);
        let elapsed_ns = now.saturating_sub(started_at).as_nanos();
        let total_produced =
            u64::try_from(elapsed_ns / MIXER_PERIOD.as_nanos()).unwrap_or(u64::MAX) + 1;
        let newly_produced = total_produced.saturating_sub(self.produced_blocks);
        self.produced_blocks = total_produced;
        self.ready_blocks = self
            .ready_blocks
            .saturating_add(u32::try_from(newly_produced).unwrap_or(u32::MAX))
            .min(1);
        if self.ready_blocks > 0 {
            self.ready_blocks -= 1;
            self.mixed_blocks += 1;
            level
        } else {
            self.silent_blocks += 1;
            0.0
        }
    }
}

pub(super) struct Guest {
    pub(super) event: Arc<AutoResetEvent>,
    pub(super) level: f32,
    pub(super) base_latency: Duration,
    pub(super) stall: Duration,
    pub(super) stall_every: u64,
    pub(super) stall_after: u64,
    pub(super) empty_quantum: bool,
    pub(super) answered: u64,
    pub(super) busy_until: Option<Duration>,
    pending_level: f32,
    pub(super) mixer: Option<ClockedMixer>,
    seen_signals: u64,
    pub(super) tick_times: Vec<Duration>,
}

impl Guest {
    fn next_latency(&self) -> Duration {
        if self.stall > Duration::ZERO
            && self.answered >= self.stall_after
            && (self.answered - self.stall_after).is_multiple_of(self.stall_every)
        {
            self.stall
        } else {
            self.base_latency
        }
    }
}

pub(super) struct PacedSimulation {
    pub(super) origin: Instant,
    pub(super) clock: Duration,
    next_cycle: Duration,
    pub(super) quantum: usize,
    pub(super) feeder: MixFeeder,
    pub(super) feed: RingFeed,
    pub(super) drain: RtDrainState,
    pub(super) guests: BTreeMap<u64, Guest>,
    pub(super) played: Vec<f32>,
}

impl PacedSimulation {
    pub(super) fn new(quantum: usize) -> Self {
        let (pcm_tx, consumer) = SpscRing::<TaggedFrame>::channel(RT_RING_CAPACITY);
        let mut feeder = MixFeeder::new();
        let meters = Arc::new(StreamMeters::new(feeder.initial_target_frames()));
        meters
            .graph_quantum_frames
            .store(quantum, Ordering::Release);
        feeder.set_pacing(AudioPacing::DeviceDemand);
        Self {
            origin: Instant::now(),
            clock: Duration::ZERO,
            next_cycle: Duration::ZERO,
            quantum,
            feeder,
            feed: RingFeed::new(pcm_tx, Arc::clone(&meters)),
            drain: RtDrainState::new(consumer, meters),
            guests: BTreeMap::new(),
            played: Vec::new(),
        }
    }

    pub(super) fn now(&self) -> Instant {
        self.origin + self.clock
    }

    pub(super) fn device_clock(&self) -> u64 {
        self.feed.meters.device_frames.load(Ordering::Acquire)
    }

    pub(super) fn attach_paced(
        &mut self,
        voice: u64,
        level: f32,
        base_latency: Duration,
        last_tick_at: Option<Instant>,
    ) {
        let event = Arc::new(AutoResetEvent::default());
        self.feeder.attach_source(AudioDemandSource {
            source_id: voice,
            period_frames: PERIOD_FRAMES,
            cadence: AudioDemandCadence::PeriodPaced { last_tick_at },
            listener: Arc::clone(&event) as Arc<dyn AudioDemandListener>,
        });
        assert!(event.device_paced.load(Ordering::Acquire));
        assert!(
            self.guests
                .insert(
                    voice,
                    Guest {
                        event,
                        level,
                        base_latency,
                        stall: Duration::ZERO,
                        stall_every: 1,
                        stall_after: 0,
                        empty_quantum: false,
                        answered: 0,
                        busy_until: None,
                        pending_level: level,
                        mixer: None,
                        seen_signals: 0,
                        tick_times: Vec::new(),
                    },
                )
                .is_none()
        );
    }

    pub(super) fn attach_clocked_mixer(
        &mut self,
        voice: u64,
        level: f32,
        base_latency: Duration,
        last_tick_at: Option<Instant>,
    ) {
        self.attach_paced(voice, level, base_latency, last_tick_at);
        self.guest(voice).mixer = Some(ClockedMixer::default());
    }

    pub(super) fn detach(&mut self, voice: u64) -> Guest {
        self.feeder.detach_source(voice);
        match self.guests.remove(&voice) {
            Some(guest) => guest,
            None => panic!("guest {voice} is not attached"),
        }
    }

    pub(super) fn set_quantum(&mut self, quantum: usize) {
        self.quantum = quantum;
        self.feed
            .meters
            .graph_quantum_frames
            .store(quantum, Ordering::Release);
    }

    pub(super) fn mixer(&self, voice: u64) -> &ClockedMixer {
        match self
            .guests
            .get(&voice)
            .and_then(|guest| guest.mixer.as_ref())
        {
            Some(mixer) => mixer,
            None => panic!("guest {voice} has no clocked mixer"),
        }
    }

    pub(super) fn guest(&mut self, voice: u64) -> &mut Guest {
        match self.guests.get_mut(&voice) {
            Some(guest) => guest,
            None => panic!("guest {voice} is not attached"),
        }
    }

    fn record_signals(&mut self) {
        for guest in self.guests.values_mut() {
            let total = guest.event.signal_count.load(Ordering::Acquire);
            while guest.seen_signals < total {
                guest.seen_signals += 1;
                guest.tick_times.push(self.clock);
            }
        }
    }

    pub(super) fn service(&mut self) {
        let now = self.now();
        let pushed = self.feeder.service(&mut self.feed, now);
        assert!(pushed <= RT_RING_CAPACITY.get());
        self.record_signals();
    }

    pub(super) fn run_graph_cycle(&mut self) {
        let mut out = vec![0.0f32; self.quantum * STEREO_CHANNELS];
        let epoch = self.feed.meters.flush_epoch.load(Ordering::Acquire);
        assert_eq!(self.drain.drain_frames(epoch, &mut out), self.quantum);
        self.played.extend(out.iter().step_by(STEREO_CHANNELS));
        self.feed.meters.record_graph_cycle(self.quantum);
        self.service();
    }

    fn run_guests(&mut self) {
        loop {
            let mut submissions = Vec::new();
            for (&voice, guest) in &mut self.guests {
                if guest.busy_until.is_none() && guest.event.take_request() {
                    guest.pending_level = guest.mixer.as_mut().map_or(guest.level, |mixer| {
                        mixer.take_block(self.clock, guest.level)
                    });
                    guest.busy_until = Some(self.clock + guest.next_latency());
                }
                if guest.busy_until.is_some_and(|until| until <= self.clock) {
                    guest.busy_until = None;
                    guest.answered += 1;
                    submissions.push((voice, guest.pending_level, guest.empty_quantum));
                }
            }
            if submissions.is_empty() {
                return;
            }
            let now = self.now();
            let device_clock = self.device_clock();
            for (voice, level, empty) in submissions {
                if empty {
                    self.feeder.submit(voice, &[], now, device_clock);
                } else {
                    self.feeder.submit(
                        voice,
                        &[(voice, vec![level; PERIOD_FRAMES * STEREO_CHANNELS])],
                        now,
                        device_clock,
                    );
                }
                self.service();
            }
        }
    }

    pub(super) fn run_for(&mut self, duration: Duration) {
        let end = self.clock + duration;
        while self.clock < end {
            if self.clock >= self.next_cycle {
                self.run_graph_cycle();
                self.next_cycle += playback_time(self.quantum);
            }
            if self
                .feeder
                .next_service_deadline()
                .is_some_and(|deadline| deadline <= self.now())
            {
                self.service();
            }
            self.run_guests();
            self.clock += STEP;
        }
    }

    pub(super) fn run_frozen_device_for(&mut self, duration: Duration) {
        let end = self.clock + duration;
        while self.clock < end {
            if self
                .feeder
                .next_service_deadline()
                .is_some_and(|deadline| deadline <= self.now())
            {
                self.service();
            }
            self.run_guests();
            self.clock += STEP;
        }
    }

    pub(super) fn total_queued_frames(&self) -> usize {
        self.drain.queued_frames() + self.feeder.ring.queued_frames()
    }

    pub(super) fn underruns(&self) -> u64 {
        self.feed.meters.underrun_events.load(Ordering::Acquire)
    }

    pub(super) fn is_playing(&self) -> bool {
        self.feed.meters.playing.load(Ordering::Acquire)
    }

    pub(super) fn target(&self) -> usize {
        self.feed.meters.target_frames.load(Ordering::Acquire)
    }
}
