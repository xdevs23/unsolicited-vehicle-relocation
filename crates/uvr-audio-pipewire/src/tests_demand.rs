// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use uvr_actor::SpscRing;
use uvr_runtime_core::{AudioDemandCadence, AudioDemandListener, AudioDemandSource, AudioPacing};

use crate::cushion::frames_in;
use crate::feeder::{MixFeeder, RingFeed};
use crate::meters::StreamMeters;
use crate::rt_process::{RT_RING_CAPACITY, RtDrainState, STEREO_CHANNELS, TaggedFrame};

pub(super) const PERIOD_FRAMES: usize = 480;
pub(super) const VOICE: u64 = 7;
pub(super) const OTHER_VOICE: u64 = 9;
pub(super) const STEP: Duration = Duration::from_micros(250);

#[derive(Default)]
pub(super) struct AutoResetEvent {
    pub(super) signaled: AtomicBool,
    pub(super) coalesced: AtomicU64,
    pub(super) device_paced: AtomicBool,
}

impl AudioDemandListener for AutoResetEvent {
    fn request_quantum(&self) {
        if self.signaled.swap(true, Ordering::AcqRel) {
            let previous = self.coalesced.fetch_add(1, Ordering::AcqRel);
            assert!(previous < u64::MAX);
        }
    }

    fn pacing_changed(&self, pacing: AudioPacing) {
        self.device_paced
            .store(pacing == AudioPacing::DeviceDemand, Ordering::Release);
    }
}

pub(super) struct Guest {
    pub(super) event: Arc<AutoResetEvent>,
    pub(super) level: f32,
    pub(super) stall: Duration,
    pub(super) stall_every: u64,
    pub(super) stall_after: u64,
    pub(super) empty_quantum: bool,
    pub(super) answered: u64,
    pub(super) busy_until: Option<Duration>,
}

impl Guest {
    fn next_latency(&self) -> Duration {
        if self.stall > Duration::ZERO
            && self.answered >= self.stall_after
            && (self.answered - self.stall_after).is_multiple_of(self.stall_every)
        {
            self.stall
        } else {
            Duration::ZERO
        }
    }
}

pub(super) struct Simulation {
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

impl Simulation {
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

    pub(super) fn device_clock(&self) -> u64 {
        self.feed.meters.device_frames.load(Ordering::Acquire)
    }

    pub(super) fn attach(&mut self, voice: u64, level: f32, stall: Duration, stall_every: u64) {
        self.attach_with_warmup(voice, level, stall, stall_every, 1);
    }

    pub(super) fn attach_with_warmup(
        &mut self,
        voice: u64,
        level: f32,
        stall: Duration,
        stall_every: u64,
        stall_after: u64,
    ) {
        let event = Arc::new(AutoResetEvent::default());
        self.feeder.attach_source(AudioDemandSource {
            source_id: voice,
            period_frames: PERIOD_FRAMES,
            cadence: AudioDemandCadence::OnDemand,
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
                        stall,
                        stall_every,
                        stall_after,
                        empty_quantum: false,
                        answered: 0,
                        busy_until: None,
                    },
                )
                .is_none()
        );
    }

    pub(super) fn guest(&mut self, voice: u64) -> &mut Guest {
        match self.guests.get_mut(&voice) {
            Some(guest) => guest,
            None => panic!("guest {voice} is not attached"),
        }
    }

    pub(super) fn service(&mut self) {
        let pushed = self
            .feeder
            .service(&mut self.feed, self.origin + self.clock);
        assert!(pushed <= RT_RING_CAPACITY.get());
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
                if guest.busy_until.is_none() && guest.event.signaled.swap(false, Ordering::AcqRel)
                {
                    guest.busy_until = Some(self.clock + guest.next_latency());
                }
                if guest.busy_until.is_some_and(|until| until <= self.clock) {
                    guest.busy_until = None;
                    guest.answered += 1;
                    submissions.push((voice, guest.level, guest.empty_quantum));
                }
            }
            if submissions.is_empty() {
                return;
            }
            let device_clock = self.device_clock();
            for (voice, level, empty) in submissions {
                if empty {
                    self.feeder
                        .submit(voice, &[], self.origin + self.clock, device_clock);
                } else {
                    self.feeder.submit(
                        voice,
                        &[(voice, vec![level; PERIOD_FRAMES * STEREO_CHANNELS])],
                        self.origin + self.clock,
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
            self.run_guests();
            if self.clock >= self.next_cycle {
                self.run_graph_cycle();
                self.next_cycle += Duration::from_secs_f64(
                    f64::from(u32::try_from(self.quantum).unwrap_or(u32::MAX)) / 48_000.0,
                );
            }
            self.clock += STEP;
        }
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

#[test]
fn periodic_guest_stalls_starting_after_playing_recover_without_repeat_underruns() {
    for quantum in [256, 480, 1024, 2048] {
        for stall_ms in [0, 8, 12, 18, 25, 35, 60] {
            let mut sim = Simulation::new(quantum);
            sim.attach_with_warmup(VOICE, 0.5, Duration::ZERO, 16, 0);
            sim.run_for(Duration::from_secs(2));
            assert!(sim.is_playing(), "quantum {quantum} never entered Playing");
            assert_eq!(sim.underruns(), 0);

            sim.guest(VOICE).stall = Duration::from_millis(stall_ms);
            sim.guest(VOICE).stall_after = sim.guest(VOICE).answered + 1;
            sim.run_for(Duration::from_secs(2));
            let after_first = sim.underruns();
            assert!(
                after_first <= 1,
                "quantum {quantum} stall {stall_ms}ms underran {after_first} times on first stall"
            );

            let stable_start = sim.played.len();
            sim.run_for(Duration::from_secs(10));
            assert!(sim.is_playing(), "quantum {quantum} stall {stall_ms}ms");
            assert_eq!(
                sim.underruns(),
                after_first,
                "quantum {quantum} stall {stall_ms}ms re-underran after learning"
            );
            assert!(
                sim.played[stable_start..]
                    .iter()
                    .all(|&sample| (sample - 0.5).abs() < 1e-6),
                "quantum {quantum} stall {stall_ms}ms played a gap after learning"
            );
        }
    }
}

#[test]
fn prompt_guest_receives_one_uncoalesced_tick_per_submitted_period() {
    let mut sim = Simulation::new(1024);
    sim.attach(VOICE, 0.5, Duration::ZERO, 1);
    sim.run_for(Duration::from_secs(4));
    assert_eq!(sim.guest(VOICE).event.coalesced.load(Ordering::Acquire), 0);
    let telemetry = sim.feeder.telemetry(Some(&sim.feed), sim.underruns());
    assert_eq!((telemetry.late_ticks, telemetry.lost_ticks), (0, 0));
    let produced = usize::try_from(sim.guest(VOICE).answered).unwrap_or(0) * PERIOD_FRAMES;
    let first = sim.played.iter().position(|&s| s != 0.0).unwrap_or(0);
    let consumed = sim.played.len() - first;
    assert!(produced >= consumed);
    assert!(produced - consumed <= sim.target() + PERIOD_FRAMES);
}

#[test]
fn unexpected_stall_underruns_once_then_rebuffers_to_a_target_that_covers_it() {
    let stall = Duration::from_millis(150);
    let mut sim = Simulation::new(256);
    sim.attach(VOICE, 0.5, Duration::ZERO, 32);
    sim.run_for(Duration::from_secs(2));
    assert_eq!(sim.underruns(), 0);
    let target_before = sim.target();
    sim.guest(VOICE).stall = stall;

    while sim.is_playing() {
        sim.run_for(STEP);
        assert!(sim.clock < Duration::from_secs(10), "the stall never hit");
    }
    assert_eq!(sim.underruns(), 1);
    while !sim.is_playing() {
        let filled = sim.drain.queued_frames();
        sim.run_for(STEP);
        if sim.is_playing() {
            assert!(filled >= sim.target());
        }
        assert!(
            sim.clock < Duration::from_secs(20),
            "playback never resumed"
        );
    }
    assert!(sim.target() > target_before);
    assert!(sim.target() >= frames_in(stall));

    sim.run_for(Duration::from_secs(10));
    assert_eq!(sim.underruns(), 1);
    let telemetry = sim.feeder.telemetry(Some(&sim.feed), sim.underruns());
    assert_eq!(telemetry.underruns, 1);
    assert!(telemetry.late_ticks > 1);
    assert!(telemetry.lost_ticks > 0);
    assert!(telemetry.ring_fill_frames > 0);
    assert_eq!(
        usize::try_from(telemetry.ring_target_frames),
        Ok(sim.target())
    );
}

#[test]
fn detached_source_drains_every_submitted_frame_without_an_underrun() {
    let mut sim = Simulation::new(1024);
    sim.attach(VOICE, 0.5, Duration::ZERO, 1);
    sim.run_for(Duration::from_secs(1));
    let submitted = usize::try_from(sim.guest(VOICE).answered).unwrap_or(0) * PERIOD_FRAMES;
    drop(sim.guests.remove(&VOICE));
    sim.feeder.detach_source(VOICE);
    sim.service();
    sim.run_for(Duration::from_secs(1));
    assert!(!sim.is_playing());
    assert_eq!(sim.underruns(), 0);
    let steady = sim
        .played
        .iter()
        .filter(|&&s| (s - 0.5).abs() < 1e-6)
        .count();
    assert!(steady <= submitted);
    assert!(submitted - steady <= crate::rt_process::DECLICK_FADE_IN_FRAMES);
}

#[test]
fn clip_shorter_than_the_target_plays_without_a_demand_source() {
    let mut sim = Simulation::new(1024);
    sim.feeder.submit(
        VOICE,
        &[(VOICE, vec![0.5; 100 * STEREO_CHANNELS])],
        sim.origin,
        sim.device_clock(),
    );
    sim.service();
    assert!(sim.target() > 100);
    sim.run_for(Duration::from_millis(100));
    assert!(sim.played.iter().any(|&sample| sample > 0.0));
    assert!(!sim.is_playing());
    assert_eq!(sim.underruns(), 0);
}

#[test]
fn audio_written_before_start_counts_toward_the_prefill() {
    let mut sim = Simulation::new(1024);
    let written = 2 * PERIOD_FRAMES;
    sim.feeder.submit(
        VOICE,
        &[(VOICE, vec![0.5; written * STEREO_CHANNELS])],
        sim.origin,
        sim.device_clock(),
    );
    sim.attach(VOICE, 0.5, Duration::from_millis(8), 1);
    sim.service();
    assert!(written < sim.target());
    while !sim.is_playing() {
        let filled = sim.drain.queued_frames();
        sim.run_for(STEP);
        if sim.is_playing() {
            assert!(filled >= sim.target());
        }
        assert!(sim.clock < Duration::from_secs(1), "playback never started");
    }
    sim.run_for(Duration::from_secs(2));
    assert_eq!(sim.underruns(), 0);
}

#[test]
fn clip_plays_beside_a_started_source_that_never_answers() {
    let mut sim = Simulation::new(1024);
    sim.attach_with_warmup(OTHER_VOICE, 0.5, Duration::from_secs(60), 1, 0);
    sim.feeder.submit(
        VOICE,
        &[(VOICE, vec![0.25; 100 * STEREO_CHANNELS])],
        sim.origin,
        sim.device_clock(),
    );
    sim.service();
    sim.run_for(Duration::from_millis(200));
    assert!(sim.played.iter().any(|&sample| sample > 0.0));
    assert_eq!(sim.underruns(), 0);
}

#[test]
fn concurrent_sources_mix_in_step_and_survive_one_going_silent() {
    let mut sim = Simulation::new(1024);
    sim.attach(VOICE, 0.25, Duration::from_millis(8), 5);
    sim.attach(OTHER_VOICE, 0.5, Duration::from_millis(18), 7);
    sim.run_for(Duration::from_secs(4));
    let settled = sim.played.len() / 2;
    assert!(
        sim.played[settled..]
            .iter()
            .all(|&sample| (sample - 0.75).abs() < 1e-6)
    );

    sim.guest(OTHER_VOICE).busy_until = Some(Duration::MAX);
    sim.run_for(Duration::from_secs(4));
    assert_eq!(sim.underruns(), 0);
    let tail = sim.played.len() - 48_000;
    assert!(
        sim.played[tail..]
            .iter()
            .all(|&sample| (sample - 0.25).abs() < 1e-6)
    );
}

#[test]
fn losing_the_device_returns_sources_to_monotonic_pacing_and_stops_ticks() {
    let mut sim = Simulation::new(1024);
    sim.attach(VOICE, 0.5, Duration::ZERO, 1);
    sim.feeder.set_pacing(AudioPacing::MonotonicFallback);
    sim.service();
    let event = Arc::clone(&sim.guest(VOICE).event);
    assert!(!event.device_paced.load(Ordering::Acquire));
    assert!(!event.signaled.load(Ordering::Acquire));
    sim.feeder.set_pacing(AudioPacing::DeviceDemand);
    sim.service();
    assert!(event.signaled.load(Ordering::Acquire));
}
