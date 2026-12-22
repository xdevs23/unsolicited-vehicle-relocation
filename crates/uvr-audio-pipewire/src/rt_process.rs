// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::num::NonZeroUsize;
use std::ptr;
use std::slice;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

use uvr_actor::{ReactorWaker, SpscConsumer, SpscProducer};
use uvr_runtime_core::{OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ};

use crate::ring::AudioMixRing;

pub(crate) const STEREO_CHANNELS: usize = OUTPUT_CHANNELS as usize;
pub(crate) const STEREO_F32_STRIDE_BYTES: usize = STEREO_CHANNELS * size_of::<f32>();
pub(crate) const DEFAULT_QUANTUM_FRAMES: usize = 1024;
pub(crate) const RT_RING_CAPACITY_FRAMES: usize = 32_768;
pub(crate) const MAX_REFILL_TARGET_FRAMES: usize = RT_RING_CAPACITY_FRAMES / 2;
pub(crate) const RT_RING_CAPACITY: NonZeroUsize = match NonZeroUsize::new(RT_RING_CAPACITY_FRAMES) {
    Some(cap) => cap,
    None => panic!("RT_RING_CAPACITY_FRAMES must be non-zero"),
};

const fn frames_for_rate_divisor(sample_rate_hz: u32, divisor: usize) -> usize {
    let frames = (sample_rate_hz as usize) / divisor;
    if frames == 0 { 1 } else { frames }
}

pub(crate) const DECLICK_FADE_OUT_FRAMES: usize =
    frames_for_rate_divisor(OUTPUT_SAMPLE_RATE_HZ, 400);
pub(crate) const DECLICK_FADE_IN_FRAMES: usize =
    frames_for_rate_divisor(OUTPUT_SAMPLE_RATE_HZ, 800);
const MIN_TARGET_FRAMES: usize = 2048;
const RT_SCRATCH_FRAMES: usize = 2048;
const RT_SCRATCH_SAMPLES: usize = RT_SCRATCH_FRAMES * STEREO_CHANNELS;
const CLEAN_PUMPS_BEFORE_DECAY: u32 = 256;
const MAX_UNDERRUN_STEPS_PER_UPDATE: u64 = 16;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TaggedFrame {
    pub(crate) epoch: u64,
    pub(crate) samples: [f32; 2],
}

#[must_use]
pub(crate) const fn refill_target_frames(quantum_frames: usize) -> usize {
    let desired = quantum_frames.saturating_mul(4);
    if desired < MIN_TARGET_FRAMES {
        MIN_TARGET_FRAMES
    } else if desired > MAX_REFILL_TARGET_FRAMES {
        MAX_REFILL_TARGET_FRAMES
    } else {
        desired
    }
}

pub(crate) struct AdaptiveJitterCushion {
    observed_underruns: u64,
    extra_frames: usize,
    clean_pumps: u32,
}

impl AdaptiveJitterCushion {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            observed_underruns: 0,
            extra_frames: 0,
            clean_pumps: 0,
        }
    }

    #[must_use]
    pub(crate) fn update(
        &mut self,
        quantum_frames: usize,
        underrun_events: u64,
        pushed_frames: usize,
    ) -> usize {
        let baseline = refill_target_frames(quantum_frames);
        let max_extra = MAX_REFILL_TARGET_FRAMES.saturating_sub(baseline);
        if underrun_events > self.observed_underruns {
            let steps =
                (underrun_events - self.observed_underruns).min(MAX_UNDERRUN_STEPS_PER_UPDATE);
            self.observed_underruns = underrun_events;
            self.clean_pumps = 0;
            let mut target = baseline
                .saturating_add(self.extra_frames)
                .min(MAX_REFILL_TARGET_FRAMES);
            for _ in 0..steps {
                target = target.saturating_mul(2).min(MAX_REFILL_TARGET_FRAMES);
            }
            self.extra_frames = target.saturating_sub(baseline);
        } else if pushed_frames > 0 && self.extra_frames > 0 {
            self.clean_pumps = self.clean_pumps.saturating_add(1);
            if self.clean_pumps >= CLEAN_PUMPS_BEFORE_DECAY {
                self.clean_pumps = 0;
                let step = quantum_frames.max(512);
                self.extra_frames = self.extra_frames.saturating_sub(step);
            }
        }
        self.extra_frames = self.extra_frames.min(max_extra);
        baseline.saturating_add(self.extra_frames)
    }
}

pub(crate) fn pump_ring_into_spsc(
    ring: &mut AudioMixRing,
    mix_buf: &mut Vec<f32>,
    pcm_tx: &mut SpscProducer<TaggedFrame>,
    target_frames: usize,
    flush_epoch: u64,
) -> usize {
    if !ring.has_audio() {
        return 0;
    }
    let in_ring = pcm_tx.len();
    if in_ring >= target_frames {
        return 0;
    }
    let free = pcm_tx.capacity().saturating_sub(in_ring);
    let need = (target_frames - in_ring).min(free);
    if need == 0 {
        return 0;
    }
    let sample_count = need.saturating_mul(STEREO_CHANNELS);
    mix_buf.resize(sample_count, 0.0);
    let mixed_frames = ring.mix_into(&mut mix_buf[..sample_count]);
    let mut pushed = 0usize;
    for frame_idx in 0..mixed_frames {
        let base = frame_idx * STEREO_CHANNELS;
        let frame = TaggedFrame {
            epoch: flush_epoch,
            samples: [mix_buf[base], mix_buf[base + 1]],
        };
        if pcm_tx.push(frame).is_err() {
            break;
        }
        pushed += 1;
    }
    pushed
}

pub(crate) fn maybe_wake_reactor(
    wake_armed: &AtomicBool,
    remaining_frames: usize,
    target_frames: usize,
    wake: &impl ReactorWaker,
) {
    if remaining_frames >= target_frames {
        return;
    }
    fence(Ordering::SeqCst);
    if wake_armed.swap(false, Ordering::AcqRel) {
        wake.wake();
    }
}

pub(crate) fn increment_atomic_u64(counter: &AtomicU64) {
    let prev = counter.fetch_add(1, Ordering::Relaxed);
    if prev == u64::MAX {
        counter.store(u64::MAX, Ordering::Relaxed);
    }
}

fn fade_ratio(step: usize, total: usize) -> f32 {
    let step_u16 = u16::try_from(step).unwrap_or(u16::MAX);
    let total_u16 = u16::try_from(total).unwrap_or(u16::MAX).max(1);
    f32::from(step_u16) / f32::from(total_u16)
}

pub(crate) struct RtDrainState {
    consumer: SpscConsumer<TaggedFrame>,
    underrun_events: Arc<AtomicU64>,
    producer_active: Arc<AtomicBool>,
    last_flush_epoch: u64,
    has_audio_since_reset: bool,
    in_silence: bool,
    last_output: [f32; 2],
    fade_out_start: [f32; 2],
    fade_out_pos: usize,
    fade_in_start: [f32; 2],
    fade_in_pos: usize,
}

impl RtDrainState {
    pub(crate) fn new(
        consumer: SpscConsumer<TaggedFrame>,
        underrun_events: Arc<AtomicU64>,
        producer_active: Arc<AtomicBool>,
    ) -> Self {
        Self {
            consumer,
            underrun_events,
            producer_active,
            last_flush_epoch: 0,
            has_audio_since_reset: false,
            in_silence: false,
            last_output: [0.0, 0.0],
            fade_out_start: [0.0, 0.0],
            fade_out_pos: DECLICK_FADE_OUT_FRAMES,
            fade_in_start: [0.0, 0.0],
            fade_in_pos: DECLICK_FADE_IN_FRAMES,
        }
    }

    pub(crate) fn drain_frames(&mut self, flush_epoch: u64, out_stereo_f32: &mut [f32]) -> usize {
        if flush_epoch != self.last_flush_epoch {
            self.last_flush_epoch = flush_epoch;
            self.in_silence = false;
            self.has_audio_since_reset = false;
            self.fade_in_start = self.last_output;
            self.fade_in_pos = 0;
            if self.last_output == [0.0, 0.0] {
                self.fade_out_pos = DECLICK_FADE_OUT_FRAMES;
            } else {
                self.fade_out_start = self.last_output;
                self.fade_out_pos = 0;
            }
        }
        let frames = out_stereo_f32.len() / STEREO_CHANNELS;
        for frame_idx in 0..frames {
            let popped = loop {
                match self.consumer.pop() {
                    Some(frame) if frame.epoch < flush_epoch => {}
                    other => break other,
                }
            };
            let sample = if let Some(frame) = popped {
                self.has_audio_since_reset = true;
                if self.in_silence || self.fade_out_pos < DECLICK_FADE_OUT_FRAMES {
                    self.in_silence = false;
                    self.fade_out_pos = DECLICK_FADE_OUT_FRAMES;
                    self.fade_in_start = self.last_output;
                    self.fade_in_pos = 0;
                }
                if self.fade_in_pos < DECLICK_FADE_IN_FRAMES {
                    self.fade_in_pos += 1;
                    let gain = fade_ratio(self.fade_in_pos, DECLICK_FADE_IN_FRAMES);
                    let inv = 1.0 - gain;
                    [
                        self.fade_in_start[0] * inv + frame.samples[0] * gain,
                        self.fade_in_start[1] * inv + frame.samples[1] * gain,
                    ]
                } else {
                    frame.samples
                }
            } else {
                if !self.in_silence && self.has_audio_since_reset {
                    self.in_silence = true;
                    if self.producer_active.load(Ordering::Acquire) {
                        increment_atomic_u64(&self.underrun_events);
                    }
                    self.fade_out_start = self.last_output;
                    self.fade_out_pos = if self.last_output == [0.0, 0.0] {
                        DECLICK_FADE_OUT_FRAMES
                    } else {
                        0
                    };
                }
                if self.fade_out_pos < DECLICK_FADE_OUT_FRAMES {
                    self.fade_out_pos += 1;
                    let remaining = fade_ratio(
                        DECLICK_FADE_OUT_FRAMES - self.fade_out_pos,
                        DECLICK_FADE_OUT_FRAMES,
                    );
                    [
                        self.fade_out_start[0] * remaining,
                        self.fade_out_start[1] * remaining,
                    ]
                } else {
                    [0.0, 0.0]
                }
            };
            self.last_output = sample;
            let base = frame_idx * STEREO_CHANNELS;
            out_stereo_f32[base] = sample[0];
            out_stereo_f32[base + 1] = sample[1];
        }
        frames
    }
}

pub(crate) struct RtProcessState {
    drain: RtDrainState,
    scratch: Box<[f32]>,
}

impl RtProcessState {
    pub(crate) fn new(
        consumer: SpscConsumer<TaggedFrame>,
        underrun_events: Arc<AtomicU64>,
        producer_active: Arc<AtomicBool>,
    ) -> Self {
        Self {
            drain: RtDrainState::new(consumer, underrun_events, producer_active),
            scratch: vec![0.0f32; RT_SCRATCH_SAMPLES].into_boxed_slice(),
        }
    }

    #[must_use]
    pub(crate) fn remaining_frames(&self) -> usize {
        self.drain.consumer.len()
    }
}

pub(crate) struct RtActiveGuard<'a> {
    flag: &'a AtomicBool,
}

impl<'a> RtActiveGuard<'a> {
    pub(crate) fn new(flag: &'a AtomicBool) -> Self {
        Self { flag }
    }
}

impl Drop for RtActiveGuard<'_> {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

fn fill_unaligned_output(
    rt: &mut RtProcessState,
    flush_epoch: u64,
    data_ptr: *mut c_void,
    frames: usize,
) {
    let chunk_cap_frames = rt.scratch.len() / STEREO_CHANNELS;
    if chunk_cap_frames == 0 {
        // SAFETY: `data_ptr` spans at least `frames * STEREO_F32_STRIDE_BYTES` writable bytes.
        unsafe {
            ptr::write_bytes(data_ptr.cast::<u8>(), 0, frames * STEREO_F32_STRIDE_BYTES);
        }
        return;
    }
    let mut dst_byte_offset = 0usize;
    let mut remaining_frames = frames;
    while remaining_frames > 0 {
        let chunk_frames = remaining_frames.min(chunk_cap_frames);
        let chunk_samples = chunk_frames * STEREO_CHANNELS;
        let chunk_bytes = chunk_frames * STEREO_F32_STRIDE_BYTES;
        let dst_slice = &mut rt.scratch[..chunk_samples];
        let written = rt.drain.drain_frames(flush_epoch, dst_slice);
        debug_assert_eq!(written, chunk_frames);
        // SAFETY: `data_ptr` spans `frames * STEREO_F32_STRIDE_BYTES` writable bytes owned
        // exclusively during this dequeue/queue cycle and does not overlap `rt.scratch`.
        unsafe {
            ptr::copy_nonoverlapping(
                dst_slice.as_ptr().cast::<u8>(),
                data_ptr.cast::<u8>().add(dst_byte_offset),
                chunk_bytes,
            );
        }
        dst_byte_offset += chunk_bytes;
        remaining_frames -= chunk_frames;
    }
}

pub(crate) fn write_rt_buffer(
    rt: &mut RtProcessState,
    flush_epoch: u64,
    data_ptr: *mut c_void,
    frames: usize,
    sample_count: usize,
) -> usize {
    if data_ptr.addr().is_multiple_of(align_of::<f32>()) {
        // SAFETY: `data_ptr` is non-null, `f32`-aligned, and spans `sample_count * 4` writable
        // bytes owned exclusively during this dequeue/queue cycle.
        let out_slice = unsafe { slice::from_raw_parts_mut(data_ptr.cast::<f32>(), sample_count) };
        let written = rt.drain.drain_frames(flush_epoch, out_slice);
        debug_assert_eq!(written, frames);
    } else {
        fill_unaligned_output(rt, flush_epoch, data_ptr, frames);
    }
    rt.remaining_frames()
}
