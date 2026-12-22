// SPDX-License-Identifier: MIT

use std::ffi::{CStr, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

use uvr_actor::ReactorWaker;
use uvr_runtime_core::{OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ};

use crate::ffi_abi::{PipeWireLib, PwBuffer, PwStream};
use crate::reactor::EventFdWaker;
use crate::rt_process::{
    DEFAULT_QUANTUM_FRAMES, RtActiveGuard, RtProcessState, STEREO_CHANNELS,
    STEREO_F32_STRIDE_BYTES, maybe_wake_reactor, refill_target_frames, write_rt_buffer,
};
use crate::spa::StreamState;

pub(crate) struct SharedStreamState {
    pub(crate) lib: PipeWireLib,
    pub(crate) stream: AtomicPtr<PwStream>,
    pub(crate) stream_state: AtomicI32,
    pub(crate) logged_streaming: AtomicBool,
    pub(crate) error_logged: AtomicBool,
    pub(crate) destroying: AtomicBool,
    pub(crate) rt_active: AtomicBool,
    pub(crate) flush_epoch: Arc<AtomicU64>,
    pub(crate) requested_quantum_frames: Arc<AtomicUsize>,
    pub(crate) adaptive_target_frames: Arc<AtomicUsize>,
    pub(crate) wake_armed: Arc<AtomicBool>,
    pub(crate) wake: EventFdWaker,
    pub(crate) queue_errors: AtomicU64,
    pub(crate) callback_panics: AtomicU64,
}

pub(crate) struct ProcessCallbackState {
    pub(crate) shared: SharedStreamState,
    pub(crate) rt_state: *mut RtProcessState,
}

fn increment_rt_counter(counter: &AtomicU64) {
    let prev = counter.fetch_add(1, Ordering::Relaxed);
    if prev == u64::MAX {
        counter.store(u64::MAX, Ordering::Relaxed);
    }
}

fn requeue_buffer(shared: &SharedStreamState, stream: *mut PwStream, pw_buf: *mut PwBuffer) {
    // SAFETY: `stream` and `pw_buf` are valid pointers acquired from `pw_stream_dequeue_buffer`.
    let rc = unsafe { (shared.lib.stream_queue_buffer)(stream, pw_buf) };
    if rc < 0 {
        increment_rt_counter(&shared.queue_errors);
    }
}

fn log_stream_failure(new_state: StreamState, old_state: StreamState, detail: Option<&str>) {
    let prev = old_state.name();
    match (new_state, detail) {
        (StreamState::Error, Some(detail)) => {
            eprintln!("uvr-audio-pipewire: stream entered error state from {prev}: {detail}");
        }
        (StreamState::Error, None) => {
            eprintln!("uvr-audio-pipewire: stream entered error state from {prev}");
        }
        (_, Some(detail)) => {
            eprintln!("uvr-audio-pipewire: stream disconnected from {prev}: {detail}");
        }
        (_, None) => {
            eprintln!("uvr-audio-pipewire: stream disconnected from {prev}");
        }
    }
}

/// # Safety
/// `user_data` must be either null or a valid pointer to `ProcessCallbackState` kept alive until
/// `pw_stream_destroy` completes, and `error` must be null or a valid NUL-terminated C string.
pub(crate) unsafe extern "C" fn on_stream_state_changed(
    user_data: *mut c_void,
    old_state: c_int,
    new_state: c_int,
    error: *const c_char,
) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: `user_data` points to `ProcessCallbackState` owned by `PipeWireStreamHandle`, which
    // destroys the stream before dropping `callback_state`. Only `shared` (atomic fields) is read.
    let shared = unsafe { &(*user_data.cast::<ProcessCallbackState>()).shared };
    shared.stream_state.store(new_state, Ordering::Release);
    let old_state = StreamState::from_raw(old_state);
    let new_state = StreamState::from_raw(new_state);
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let error_text = if error.is_null() {
            None
        } else {
            // SAFETY: PipeWire passes either null or a valid NUL-terminated C string for `error`
            // for the duration of `on_stream_state_changed`.
            Some(unsafe { CStr::from_ptr(error) }.to_string_lossy())
        };
        match new_state {
            StreamState::Error => {
                if !shared.error_logged.swap(true, Ordering::AcqRel) {
                    log_stream_failure(new_state, old_state, error_text.as_deref());
                }
                shared.wake.wake();
            }
            StreamState::Unconnected
                if old_state.is_live() && !shared.destroying.load(Ordering::Acquire) =>
            {
                if !shared.error_logged.swap(true, Ordering::AcqRel) {
                    log_stream_failure(new_state, old_state, error_text.as_deref());
                }
                shared.wake.wake();
            }
            StreamState::Streaming => {
                shared.error_logged.store(false, Ordering::Release);
                if !shared.logged_streaming.swap(true, Ordering::AcqRel) {
                    eprintln!(
                        "uvr-audio-pipewire: PipeWire stream is now streaming ({OUTPUT_SAMPLE_RATE_HZ} Hz {OUTPUT_CHANNELS}ch f32)"
                    );
                }
                shared.wake.wake();
            }
            StreamState::Unconnected
            | StreamState::Connecting
            | StreamState::Paused
            | StreamState::Unknown => {}
        }
    }));
    if outcome.is_err() {
        increment_rt_counter(&shared.callback_panics);
    }
}

fn write_rt_audio_output(
    shared: &SharedStreamState,
    rt_ptr: *mut RtProcessState,
    data_ptr: *mut c_void,
    frames: usize,
    sample_count: usize,
    byte_len: usize,
) {
    if frames == 0 {
        return;
    }
    if rt_ptr.is_null() || shared.rt_active.swap(true, Ordering::Acquire) {
        // SAFETY: `data_ptr` spans at least `byte_len` writable bytes owned during dequeue/queue.
        unsafe {
            ptr::write_bytes(data_ptr.cast::<u8>(), 0, byte_len);
        }
        return;
    }
    let active_guard = RtActiveGuard::new(&shared.rt_active);
    // SAFETY: `rt_ptr` is a valid heap allocation owned by `PipeWireStreamHandle`, synchronized
    // before drop by `pw_stream_destroy`, and `rt_active` guarantees exclusive RT access.
    let rt = unsafe { &mut *rt_ptr };
    let flush_epoch = shared.flush_epoch.load(Ordering::Acquire);
    let remaining_frames = write_rt_buffer(rt, flush_epoch, data_ptr, frames, sample_count);
    drop(active_guard);
    shared
        .requested_quantum_frames
        .store(frames, Ordering::Release);
    let target_frames = shared
        .adaptive_target_frames
        .load(Ordering::Acquire)
        .max(refill_target_frames(frames));
    maybe_wake_reactor(
        &shared.wake_armed,
        remaining_frames,
        target_frames,
        &shared.wake,
    );
}

/// # Safety
/// `user_data` must be either null or a valid pointer to `ProcessCallbackState` kept alive until
/// `pw_stream_destroy` synchronizes with the `PipeWire` data loop.
pub(crate) unsafe extern "C" fn on_stream_process(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: `user_data` points to the heap-allocated `ProcessCallbackState` owned by
    // `PipeWireStreamHandle`, which synchronizes with the data loop via `pw_stream_destroy` before
    // dropping `callback_state`.
    let state = unsafe { &*user_data.cast::<ProcessCallbackState>() };
    let shared = &state.shared;
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let stream = shared.stream.load(Ordering::Acquire);
        if stream.is_null() {
            return;
        }
        // SAFETY: `stream` is valid and this callback executes on the PipeWire data-loop thread.
        let pw_buf = unsafe { (shared.lib.stream_dequeue_buffer)(stream) };
        if pw_buf.is_null() {
            return;
        }
        // SAFETY: Non-null `pw_buf` returned by `pw_stream_dequeue_buffer` is owned until re-queued.
        let spa_buf = unsafe { (*pw_buf).buffer };
        if spa_buf.is_null() {
            requeue_buffer(shared, stream, pw_buf);
            return;
        }
        // SAFETY: `spa_buf` is non-null and initialized by PipeWire.
        let (n_datas, datas) = unsafe { ((*spa_buf).n_datas, (*spa_buf).datas) };
        if n_datas == 0 || datas.is_null() {
            requeue_buffer(shared, stream, pw_buf);
            return;
        }
        // SAFETY: `n_datas >= 1` guarantees `datas` points to at least one valid `SpaData`.
        let (data_ptr, maxsize, chunk) =
            unsafe { ((*datas).data, (*datas).maxsize, (*datas).chunk) };
        if data_ptr.is_null() || chunk.is_null() {
            requeue_buffer(shared, stream, pw_buf);
            return;
        }
        let max_frames = usize::try_from(maxsize).unwrap_or(0) / STEREO_F32_STRIDE_BYTES;
        // SAFETY: `pw_buf` is valid and owned by this callback.
        let requested_frames = usize::try_from(unsafe { (*pw_buf).requested }).unwrap_or(0);
        let frames = if requested_frames > 0 {
            requested_frames.min(max_frames)
        } else {
            max_frames.min(DEFAULT_QUANTUM_FRAMES)
        };
        let sample_count = frames.saturating_mul(STEREO_CHANNELS);
        let byte_len = frames.saturating_mul(STEREO_F32_STRIDE_BYTES);
        write_rt_audio_output(
            shared,
            state.rt_state,
            data_ptr,
            frames,
            sample_count,
            byte_len,
        );
        let size_u32 = u32::try_from(byte_len).unwrap_or(0);
        let stride_i32 = i32::try_from(STEREO_F32_STRIDE_BYTES).unwrap_or(8);
        let frames_u64 = u64::try_from(frames).unwrap_or(0);
        // SAFETY: `chunk` and `pw_buf` are valid writable PipeWire structs owned until queue.
        unsafe {
            (*chunk).offset = 0;
            (*chunk).size = size_u32;
            (*chunk).stride = stride_i32;
            (*pw_buf).size = frames_u64;
        }
        requeue_buffer(shared, stream, pw_buf);
    }));
    if outcome.is_err() {
        increment_rt_counter(&shared.callback_panics);
    }
}
