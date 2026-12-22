// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use uvr_actor::{ReactorWaker, SpscConsumer, SpscRing};

use crate::cushion::LatencyCushion;
use crate::meters::StreamMeters;
use crate::rt_process::{
    DECLICK_FADE_IN_FRAMES, DECLICK_FADE_OUT_FRAMES, RT_RING_CAPACITY, RtDrainState,
    STEREO_CHANNELS, TaggedFrame, maybe_wake_reactor,
};

const TEST_RING_CAP: NonZeroUsize = match NonZeroUsize::new(256) {
    Some(cap) => cap,
    None => panic!("TEST_RING_CAP must be non-zero"),
};

fn drain_with_live_feed(
    consumer: SpscConsumer<TaggedFrame>,
    target_frames: usize,
) -> (RtDrainState, Arc<StreamMeters>) {
    let meters = Arc::new(StreamMeters::new(target_frames));
    meters.feed_live.store(true, Ordering::Release);
    (RtDrainState::new(consumer, Arc::clone(&meters)), meters)
}

struct CountingWaker {
    wakes: AtomicUsize,
}

impl CountingWaker {
    fn new() -> Self {
        Self {
            wakes: AtomicUsize::new(0),
        }
    }

    fn count(&self) -> usize {
        self.wakes.load(Ordering::Acquire)
    }
}

impl ReactorWaker for CountingWaker {
    fn wake(&self) {
        let prev = self.wakes.fetch_add(1, Ordering::AcqRel);
        assert!(prev < usize::MAX);
    }
}

#[test]
fn rt_spsc_drain_discards_only_pre_flush_and_fades_post_flush_frames() {
    let (mut producer, consumer) = SpscRing::<TaggedFrame>::channel(TEST_RING_CAP);
    let (mut drain, meters) = drain_with_live_feed(consumer, 2);

    for &(epoch, samples) in &[
        (0, [0.1, -0.1]),
        (0, [0.2, -0.2]),
        (1, [0.5, -0.5]),
        (2, [0.75, -0.75]),
    ] {
        assert!(producer.push(TaggedFrame { epoch, samples }).is_ok());
    }

    let mut out = [9.0f32; 6];
    assert_eq!(drain.drain_frames(1, &mut out), 3);
    let fade_in = f32::from(u16::try_from(DECLICK_FADE_IN_FRAMES).unwrap_or(1));
    let step1 = 1.0 / fade_in;
    let step2 = 2.0 / fade_in;
    assert!((out[0] - 0.5 * step1).abs() < 1e-6);
    assert!((out[1] + 0.5 * step1).abs() < 1e-6);
    assert!((out[2] - 0.75 * step2).abs() < 1e-6);
    assert!((out[3] + 0.75 * step2).abs() < 1e-6);
    assert!(out[4].abs() < out[2].abs());
    assert_eq!(meters.underrun_events.load(Ordering::Acquire), 1);
}

#[test]
fn rt_underrun_ramps_smoothly_to_zero_and_fades_back_in_on_recovery() {
    let (mut producer, consumer) = SpscRing::<TaggedFrame>::channel(TEST_RING_CAP);
    let (mut drain, meters) = drain_with_live_feed(consumer, 2);

    let mut initial_silence = [1.0f32; 16];
    assert_eq!(drain.drain_frames(0, &mut initial_silence), 8);
    assert!(initial_silence.iter().all(|&s| s == 0.0));
    assert_eq!(meters.underrun_events.load(Ordering::Acquire), 0);

    for _ in 0..8 {
        assert!(
            producer
                .push(TaggedFrame {
                    epoch: 0,
                    samples: [1.0, -1.0],
                })
                .is_ok()
        );
    }

    let drain_frames = 8 + DECLICK_FADE_OUT_FRAMES + 8;
    let mut underrun_buf = vec![0.0f32; drain_frames * STEREO_CHANNELS];
    assert_eq!(drain.drain_frames(0, &mut underrun_buf), drain_frames);
    assert_eq!(meters.underrun_events.load(Ordering::Acquire), 1);

    let max_fade_out_step =
        1.0 / f32::from(u16::try_from(DECLICK_FADE_OUT_FRAMES).unwrap_or(1)) + 1e-5;
    for frame in 8..drain_frames {
        let prev_l = underrun_buf[(frame - 1) * 2];
        let cur_l = underrun_buf[frame * 2];
        let prev_r = underrun_buf[(frame - 1) * 2 + 1];
        let cur_r = underrun_buf[frame * 2 + 1];
        assert!((cur_l - prev_l).abs() <= max_fade_out_step);
        assert!((cur_r - prev_r).abs() <= max_fade_out_step);
    }
    let tail_start = (8 + DECLICK_FADE_OUT_FRAMES) * STEREO_CHANNELS;
    assert!(underrun_buf[tail_start..].iter().all(|&s| s == 0.0));

    let recovery_frames = DECLICK_FADE_IN_FRAMES + 4;
    for _ in 0..recovery_frames {
        assert!(
            producer
                .push(TaggedFrame {
                    epoch: 0,
                    samples: [1.0, -1.0],
                })
                .is_ok()
        );
    }
    let mut recovery_buf = vec![0.0f32; recovery_frames * STEREO_CHANNELS];
    assert_eq!(drain.drain_frames(0, &mut recovery_buf), recovery_frames);
    assert_eq!(meters.underrun_events.load(Ordering::Acquire), 1);

    let max_fade_in_step =
        1.0 / f32::from(u16::try_from(DECLICK_FADE_IN_FRAMES).unwrap_or(1)) + 1e-5;
    assert!(recovery_buf[0].abs() <= max_fade_in_step);
    assert!(recovery_buf[1].abs() <= max_fade_in_step);
    for frame in 1..recovery_frames {
        let prev_l = recovery_buf[(frame - 1) * 2];
        let cur_l = recovery_buf[frame * 2];
        let prev_r = recovery_buf[(frame - 1) * 2 + 1];
        let cur_r = recovery_buf[frame * 2 + 1];
        assert!((cur_l - prev_l).abs() <= max_fade_in_step);
        assert!((cur_r - prev_r).abs() <= max_fade_in_step);
    }
    let steady = (DECLICK_FADE_IN_FRAMES - 1) * STEREO_CHANNELS;
    assert!((recovery_buf[steady] - 1.0).abs() < 1e-6);
    assert!((recovery_buf[steady + 1] + 1.0).abs() < 1e-6);
}

#[test]
fn ended_feed_fades_smoothly_to_silence_without_an_underrun() {
    let (mut producer, consumer) = SpscRing::<TaggedFrame>::channel(TEST_RING_CAP);
    let (mut drain, meters) = drain_with_live_feed(consumer, 64);
    meters.feed_live.store(false, Ordering::Release);
    let max_fade_out_step =
        1.0 / f32::from(u16::try_from(DECLICK_FADE_OUT_FRAMES).unwrap_or(1)) + 1e-5;
    for _ in 0..2 {
        for _ in 0..8 {
            assert!(
                producer
                    .push(TaggedFrame {
                        epoch: 0,
                        samples: [0.8, -0.8],
                    })
                    .is_ok()
            );
        }
        let total = 8 + DECLICK_FADE_OUT_FRAMES + 4;
        let mut out = vec![0.0f32; total * STEREO_CHANNELS];
        assert_eq!(drain.drain_frames(0, &mut out), total);
        assert!(out[0] > 0.0);
        for frame in 8..total {
            assert!((out[frame * 2] - out[(frame - 1) * 2]).abs() <= max_fade_out_step);
        }
        let tail = (8 + DECLICK_FADE_OUT_FRAMES) * STEREO_CHANNELS;
        assert!(out[tail..].iter().all(|&s| s == 0.0));
        assert_eq!(meters.underrun_events.load(Ordering::Acquire), 0);
    }
}

#[test]
fn latency_cushion_covers_observed_latency_within_the_ring_and_releases_when_unneeded() {
    let capacity = RT_RING_CAPACITY.get();
    let max_headroom = capacity / 2;
    let mut cushion = LatencyCushion::new(capacity);
    assert_eq!(cushion.target_frames(1024, 480), 3 * 1024);
    assert_eq!(cushion.target_frames(256, 480), 4 * 256);

    cushion.observe_latency(Duration::from_millis(60));
    assert_eq!(cushion.target_frames(1024, 480), 5 * 1024);
    assert_eq!(cushion.target_frames(256, 480), 14 * 256);

    cushion.observe_latency(Duration::from_mins(1));
    assert_eq!(cushion.target_frames(1024, 480), 5 * 1024);

    cushion.observe_latency(Duration::from_millis(500));
    assert_eq!(cushion.target_frames(256, 480), max_headroom);
    assert_eq!(cushion.target_frames(1024, 480), max_headroom);
    assert_eq!(cushion.target_frames(capacity, 480), capacity);

    cushion.record_playback(15 * capacity);
    assert_eq!(cushion.answer_frames(480), max_headroom);
    cushion.record_playback(capacity);
    assert_eq!(cushion.answer_frames(480), max_headroom);
    cushion.record_playback(capacity);
    assert_eq!(cushion.answer_frames(480), max_headroom / 2);
    cushion.record_playback(6 * capacity);
    assert_eq!(cushion.target_frames(256, 480), 4 * 256);
}

#[test]
fn rt_wake_is_suppressed_when_unarmed_or_ring_above_refill_target() {
    let target = 4096;

    let wake_armed = AtomicBool::new(false);
    let waker = CountingWaker::new();

    maybe_wake_reactor(&wake_armed, 0, target, &waker);
    assert_eq!(waker.count(), 0);

    wake_armed.store(true, Ordering::Release);
    maybe_wake_reactor(&wake_armed, target, target, &waker);
    assert_eq!(waker.count(), 0);
    assert!(wake_armed.load(Ordering::Acquire));

    maybe_wake_reactor(&wake_armed, target - 1, target, &waker);
    assert_eq!(waker.count(), 1);
    assert!(!wake_armed.load(Ordering::Acquire));

    maybe_wake_reactor(&wake_armed, 0, target, &waker);
    assert_eq!(waker.count(), 1);
}
