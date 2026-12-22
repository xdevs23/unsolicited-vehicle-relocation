// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::num::NonZeroUsize;
use std::ptr;
use std::slice;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

use uvr_actor::{ReactorWaker, SpscConsumer};
use uvr_runtime_core::{OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ};

use crate::meters::StreamMeters;

pub(crate) const STEREO_CHANNELS: usize = OUTPUT_CHANNELS as usize;
pub(crate) const STEREO_F32_STRIDE_BYTES: usize = STEREO_CHANNELS * size_of::<f32>();
pub(crate) const DEFAULT_QUANTUM_FRAMES: usize = 1024;
pub(crate) const RT_RING_CAPACITY_FRAMES: usize = 32_768;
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
const RT_SCRATCH_FRAMES: usize = 2048;
const RT_SCRATCH_SAMPLES: usize = RT_SCRATCH_FRAMES * STEREO_CHANNELS;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TaggedFrame {
    pub(crate) epoch: u64,
    pub(crate) samples: [f32; 2],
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlaybackPhase {
    Buffering,
    Playing,
}

pub(crate) struct RtDrainState {
    consumer: SpscConsumer<TaggedFrame>,
    meters: Arc<StreamMeters>,
    phase: PlaybackPhase,
    first_unflushed: Option<TaggedFrame>,
    last_flush_epoch: u64,
    last_output: [f32; 2],
    fade_out_start: [f32; 2],
    fade_out_pos: usize,
    fade_in_start: [f32; 2],
    fade_in_pos: usize,
}

impl RtDrainState {
    pub(crate) fn new(consumer: SpscConsumer<TaggedFrame>, meters: Arc<StreamMeters>) -> Self {
        Self {
            consumer,
            meters,
            phase: PlaybackPhase::Buffering,
            first_unflushed: None,
            last_flush_epoch: 0,
            last_output: [0.0, 0.0],
            fade_out_start: [0.0, 0.0],
            fade_out_pos: DECLICK_FADE_OUT_FRAMES,
            fade_in_start: [0.0, 0.0],
            fade_in_pos: DECLICK_FADE_IN_FRAMES,
        }
    }

    #[must_use]
    pub(crate) fn queued_frames(&self) -> usize {
        self.consumer
            .len()
            .saturating_add(usize::from(self.first_unflushed.is_some()))
    }

    fn enter_buffering(&mut self) {
        self.phase = PlaybackPhase::Buffering;
        self.meters.playing.store(false, Ordering::Release);
        self.fade_out_start = self.last_output;
        self.fade_out_pos = if self.last_output == [0.0, 0.0] {
            DECLICK_FADE_OUT_FRAMES
        } else {
            0
        };
    }

    fn enter_playing(&mut self) {
        self.phase = PlaybackPhase::Playing;
        self.meters.playing.store(true, Ordering::Release);
        self.fade_out_pos = DECLICK_FADE_OUT_FRAMES;
        self.fade_in_start = self.last_output;
        self.fade_in_pos = 0;
    }

    fn discard_flushed_frames(&mut self, flush_epoch: u64) {
        self.first_unflushed = self
            .first_unflushed
            .take()
            .filter(|frame| frame.epoch >= flush_epoch);
        while self.first_unflushed.is_none() {
            let Some(frame) = self.consumer.pop() else {
                break;
            };
            if frame.epoch >= flush_epoch {
                self.first_unflushed = Some(frame);
            }
        }
    }

    fn start_when_filled(&mut self) {
        if self.phase == PlaybackPhase::Playing {
            return;
        }
        let feed_ended = !self.meters.feed_live.load(Ordering::Acquire);
        let queued = self.queued_frames();
        let target = self.meters.target_frames.load(Ordering::Acquire);
        if queued > 0 && (feed_ended || queued >= target) {
            self.enter_playing();
        }
    }

    fn next_playing_frame(&mut self) -> Option<TaggedFrame> {
        if self.phase == PlaybackPhase::Buffering {
            return None;
        }
        let popped = self.first_unflushed.take().or_else(|| self.consumer.pop());
        if popped.is_none() {
            if self.meters.feed_live.load(Ordering::Acquire) {
                increment_atomic_u64(&self.meters.underrun_events);
            }
            self.enter_buffering();
        }
        popped
    }

    fn fade_in_sample(&mut self, samples: [f32; 2]) -> [f32; 2] {
        if self.fade_in_pos >= DECLICK_FADE_IN_FRAMES {
            return samples;
        }
        self.fade_in_pos += 1;
        let gain = fade_ratio(self.fade_in_pos, DECLICK_FADE_IN_FRAMES);
        let inv = 1.0 - gain;
        [
            self.fade_in_start[0] * inv + samples[0] * gain,
            self.fade_in_start[1] * inv + samples[1] * gain,
        ]
    }

    fn fade_out_sample(&mut self) -> [f32; 2] {
        if self.fade_out_pos >= DECLICK_FADE_OUT_FRAMES {
            return [0.0, 0.0];
        }
        self.fade_out_pos += 1;
        let remaining = fade_ratio(
            DECLICK_FADE_OUT_FRAMES - self.fade_out_pos,
            DECLICK_FADE_OUT_FRAMES,
        );
        [
            self.fade_out_start[0] * remaining,
            self.fade_out_start[1] * remaining,
        ]
    }

    pub(crate) fn drain_frames(&mut self, flush_epoch: u64, out_stereo_f32: &mut [f32]) -> usize {
        if flush_epoch != self.last_flush_epoch {
            self.last_flush_epoch = flush_epoch;
            self.discard_flushed_frames(flush_epoch);
            self.enter_buffering();
        }
        self.start_when_filled();
        let frames = out_stereo_f32.as_chunks_mut::<STEREO_CHANNELS>().0;
        for out in &mut *frames {
            let sample = match self.next_playing_frame() {
                Some(frame) => self.fade_in_sample(frame.samples),
                None => self.fade_out_sample(),
            };
            self.last_output = sample;
            *out = sample;
        }
        frames.len()
    }
}

pub(crate) struct RtProcessState {
    drain: RtDrainState,
    scratch: Box<[f32]>,
}

impl RtProcessState {
    pub(crate) fn new(consumer: SpscConsumer<TaggedFrame>, meters: Arc<StreamMeters>) -> Self {
        Self {
            drain: RtDrainState::new(consumer, meters),
            scratch: vec![0.0f32; RT_SCRATCH_SAMPLES].into_boxed_slice(),
        }
    }

    #[must_use]
    pub(crate) fn remaining_frames(&self) -> usize {
        self.drain.queued_frames()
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
