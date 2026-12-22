// SPDX-License-Identifier: MIT

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use uvr_actor::{ReactorWaker, SpscRing};

use crate::ring::AudioMixRing;
use crate::rt_process::{
    AdaptiveJitterCushion, DECLICK_FADE_IN_FRAMES, DECLICK_FADE_OUT_FRAMES,
    MAX_REFILL_TARGET_FRAMES, RT_RING_CAPACITY_FRAMES, RtDrainState, STEREO_CHANNELS, TaggedFrame,
    maybe_wake_reactor, pump_ring_into_spsc, refill_target_frames,
};

const TEST_RING_CAP: NonZeroUsize = match NonZeroUsize::new(256) {
    Some(cap) => cap,
    None => panic!("TEST_RING_CAP must be non-zero"),
};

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
    let underruns = Arc::new(AtomicU64::new(0));
    let producer_active = Arc::new(AtomicBool::new(true));
    let mut drain = RtDrainState::new(
        consumer,
        Arc::clone(&underruns),
        Arc::clone(&producer_active),
    );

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
    assert_eq!(underruns.load(Ordering::Acquire), 1);
}

#[test]
fn reactor_pump_omits_trailing_silence_padding_from_spsc_ring() {
    let (mut producer, consumer) = SpscRing::<TaggedFrame>::channel(TEST_RING_CAP);
    let underruns = Arc::new(AtomicU64::new(0));
    let producer_active = Arc::new(AtomicBool::new(false));
    let mut drain = RtDrainState::new(
        consumer,
        Arc::clone(&underruns),
        Arc::clone(&producer_active),
    );
    let mut ring = AudioMixRing::new();
    let mut mix_buf = Vec::new();

    assert_eq!(
        pump_ring_into_spsc(&mut ring, &mut mix_buf, &mut producer, 16, 0),
        0
    );
    assert_eq!(producer.len(), 0);

    ring.push_sanitized_voice_stereo_f32(1, &[0.25, -0.25, 0.5, -0.5]);
    assert_eq!(
        pump_ring_into_spsc(&mut ring, &mut mix_buf, &mut producer, 16, 0),
        2
    );
    assert_eq!(producer.len(), 2);

    ring.push_sanitized_voice_stereo_f32(1, &[0.75, -0.75]);
    assert_eq!(
        pump_ring_into_spsc(&mut ring, &mut mix_buf, &mut producer, 16, 0),
        1
    );
    assert_eq!(producer.len(), 3);

    let mut out = [1.0f32; 8];
    assert_eq!(drain.drain_frames(0, &mut out), 4);
    assert_eq!(&out[..6], &[0.25, -0.25, 0.5, -0.5, 0.75, -0.75]);
    let fade_out = f32::from(u16::try_from(DECLICK_FADE_OUT_FRAMES).unwrap_or(1));
    let expected_fade = 0.75 * (fade_out - 1.0) / fade_out;
    assert!((out[6] - expected_fade).abs() < 1e-6);
    assert!((out[7] + expected_fade).abs() < 1e-6);
    assert_eq!(underruns.load(Ordering::Acquire), 0);
}

#[test]
fn rt_underrun_ramps_smoothly_to_zero_and_fades_back_in_on_recovery() {
    let (mut producer, consumer) = SpscRing::<TaggedFrame>::channel(TEST_RING_CAP);
    let underruns = Arc::new(AtomicU64::new(0));
    let producer_active = Arc::new(AtomicBool::new(true));
    let mut drain = RtDrainState::new(
        consumer,
        Arc::clone(&underruns),
        Arc::clone(&producer_active),
    );

    let mut initial_silence = [1.0f32; 16];
    assert_eq!(drain.drain_frames(0, &mut initial_silence), 8);
    assert!(initial_silence.iter().all(|&s| s == 0.0));
    assert_eq!(underruns.load(Ordering::Acquire), 0);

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
    assert_eq!(underruns.load(Ordering::Acquire), 1);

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
    assert_eq!(underruns.load(Ordering::Acquire), 1);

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
fn normal_end_of_stream_fades_smoothly_without_underrun_or_cushion_growth() {
    let (mut producer, consumer) = SpscRing::<TaggedFrame>::channel(TEST_RING_CAP);
    let underruns = Arc::new(AtomicU64::new(0));
    let producer_active = Arc::new(AtomicBool::new(false));
    let mut drain = RtDrainState::new(
        consumer,
        Arc::clone(&underruns),
        Arc::clone(&producer_active),
    );
    let mut cushion = AdaptiveJitterCushion::new();
    let baseline = cushion.update(1024, 0, 8);
    assert_eq!(baseline, refill_target_frames(1024));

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
        producer_active.store(false, Ordering::Release);
        let total = 8 + DECLICK_FADE_OUT_FRAMES + 4;
        let mut out = vec![0.0f32; total * STEREO_CHANNELS];
        assert_eq!(drain.drain_frames(0, &mut out), total);
        for frame in 8..total {
            let prev_l = out[(frame - 1) * 2];
            let cur_l = out[frame * 2];
            assert!((cur_l - prev_l).abs() <= max_fade_out_step);
        }
        let tail = (8 + DECLICK_FADE_OUT_FRAMES) * STEREO_CHANNELS;
        assert!(out[tail..].iter().all(|&s| s == 0.0));
        assert_eq!(underruns.load(Ordering::Acquire), 0);
        assert_eq!(
            cushion.update(1024, underruns.load(Ordering::Acquire), 8),
            baseline
        );
    }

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
    producer_active.store(true, Ordering::Release);
    let total = 8 + DECLICK_FADE_OUT_FRAMES + 4;
    let mut out = vec![0.0f32; total * STEREO_CHANNELS];
    assert_eq!(drain.drain_frames(0, &mut out), total);
    assert_eq!(underruns.load(Ordering::Acquire), 1);
    assert_eq!(
        cushion.update(1024, underruns.load(Ordering::Acquire), 0),
        baseline * 2
    );
}

#[test]
fn adaptive_jitter_cushion_grows_on_underrun_is_bounded_and_decays_when_clean() {
    assert_eq!(RT_RING_CAPACITY_FRAMES, 32_768);
    assert_eq!(MAX_REFILL_TARGET_FRAMES, RT_RING_CAPACITY_FRAMES / 2);
    assert_eq!(refill_target_frames(256), 2048);
    assert_eq!(refill_target_frames(1024), 4096);

    let mut cushion = AdaptiveJitterCushion::new();
    let baseline = cushion.update(1024, 0, 512);
    assert_eq!(baseline, 4096);

    let after_one = cushion.update(1024, 1, 0);
    assert_eq!(after_one, 8192);

    let after_two = cushion.update(1024, 2, 0);
    assert_eq!(after_two, MAX_REFILL_TARGET_FRAMES);

    let after_burst = cushion.update(1024, 100, 0);
    assert_eq!(after_burst, MAX_REFILL_TARGET_FRAMES);

    let mut decayed = after_burst;
    for _ in 0..300 {
        decayed = cushion.update(1024, 100, 512);
    }
    assert!(decayed < MAX_REFILL_TARGET_FRAMES);
    assert!(decayed >= baseline);
}

#[test]
fn rt_wake_is_suppressed_when_unarmed_or_ring_above_refill_target() {
    let target = refill_target_frames(1024);
    assert_eq!(target, 4096);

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
