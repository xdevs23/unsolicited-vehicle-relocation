// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::num::NonZeroUsize;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering, fence};

use uvr_actor::{ReactorWaker, SpscConsumer};
use uvr_runtime_core::OUTPUT_CHANNELS;

pub(crate) const STEREO_CHANNELS: usize = OUTPUT_CHANNELS as usize;
pub(crate) const STEREO_F32_STRIDE_BYTES: usize = STEREO_CHANNELS * size_of::<f32>();
pub(crate) const DEFAULT_QUANTUM_FRAMES: usize = 1024;
pub(crate) const RT_RING_CAPACITY_FRAMES: usize = 8192;
pub(crate) const RT_RING_CAPACITY: NonZeroUsize = match NonZeroUsize::new(RT_RING_CAPACITY_FRAMES) {
    Some(cap) => cap,
    None => panic!("RT_RING_CAPACITY_FRAMES must be non-zero"),
};
const MIN_TARGET_FRAMES: usize = 512;
const RT_SCRATCH_FRAMES: usize = 2048;
const RT_SCRATCH_SAMPLES: usize = RT_SCRATCH_FRAMES * STEREO_CHANNELS;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TaggedFrame {
    pub(crate) epoch: u64,
    pub(crate) samples: [f32; 2],
}

#[must_use]
pub(crate) const fn refill_target_frames(quantum_frames: usize) -> usize {
    let desired = quantum_frames.saturating_mul(2);
    if desired < MIN_TARGET_FRAMES {
        MIN_TARGET_FRAMES
    } else if desired > RT_RING_CAPACITY_FRAMES {
        RT_RING_CAPACITY_FRAMES
    } else {
        desired
    }
}

pub(crate) fn maybe_wake_reactor(
    wake_armed: &AtomicBool,
    remaining_frames: usize,
    quantum_frames: usize,
    wake: &impl ReactorWaker,
) {
    let target = refill_target_frames(quantum_frames);
    if remaining_frames >= target {
        return;
    }
    fence(Ordering::SeqCst);
    if wake_armed.swap(false, Ordering::AcqRel) {
        wake.wake();
    }
}

pub(crate) struct RtProcessState {
    consumer: SpscConsumer<TaggedFrame>,
    scratch: Box<[f32]>,
}

impl RtProcessState {
    pub(crate) fn new(consumer: SpscConsumer<TaggedFrame>) -> Self {
        Self {
            consumer,
            scratch: vec![0.0f32; RT_SCRATCH_SAMPLES].into_boxed_slice(),
        }
    }

    #[must_use]
    pub(crate) fn remaining_frames(&self) -> usize {
        self.consumer.len()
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

pub(crate) fn drain_spsc_frames(
    consumer: &mut SpscConsumer<TaggedFrame>,
    flush_epoch: u64,
    out_stereo_f32: &mut [f32],
) -> usize {
    let frames = out_stereo_f32.len() / STEREO_CHANNELS;
    for frame_idx in 0..frames {
        let [left, right] = loop {
            match consumer.pop() {
                Some(frame) if frame.epoch < flush_epoch => {}
                Some(frame) => break frame.samples,
                None => break [0.0, 0.0],
            }
        };
        let base = frame_idx * STEREO_CHANNELS;
        out_stereo_f32[base] = left;
        out_stereo_f32[base + 1] = right;
    }
    frames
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
        let written = drain_spsc_frames(&mut rt.consumer, flush_epoch, dst_slice);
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
        let written = drain_spsc_frames(&mut rt.consumer, flush_epoch, out_slice);
        debug_assert_eq!(written, frames);
    } else {
        fill_unaligned_output(rt, flush_epoch, data_ptr, frames);
    }
    rt.remaining_frames()
}
