// SPDX-License-Identifier: MIT

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{ManuallyDrop, align_of, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use uvr_runtime_core::{OUTPUT_CHANNELS, OUTPUT_SAMPLE_RATE_HZ};

use crate::error::PipeWireError;
use crate::ffi_abi::{
    PipeWireLib, PwBuffer, PwProperties, PwStream, PwStreamEvents, PwThreadLoop, SpaDict,
    SpaDictItem, SpaPod,
};
use crate::ring::AudioMixRing;
use crate::spa::{
    AudioFormatPod, PW_ID_ANY, PW_STREAM_FLAG_AUTOCONNECT, PW_STREAM_FLAG_MAP_BUFFERS,
    PW_STREAM_FLAG_RT_PROCESS, PW_STREAM_STATE_CONNECTING, PW_VERSION_STREAM_EVENTS,
    SPA_DIRECTION_OUTPUT, StreamState,
};

const STEREO_F32_STRIDE_BYTES: usize = (OUTPUT_CHANNELS as usize) * size_of::<f32>();
const DEFAULT_QUANTUM_FRAMES: usize = 1024;
const RT_SCRATCH_FRAMES: usize = 2048;
const RT_SCRATCH_SAMPLES: usize = RT_SCRATCH_FRAMES * (OUTPUT_CHANNELS as usize);

struct ProcessCallbackState {
    lib: &'static PipeWireLib,
    stream: AtomicPtr<PwStream>,
    ring: Arc<Mutex<AudioMixRing>>,
    scratch: Mutex<Box<[f32]>>,
    stream_state: AtomicI32,
    logged_streaming: AtomicBool,
    error_logged: AtomicBool,
    destroying: AtomicBool,
    queue_errors: AtomicU64,
    callback_panics: AtomicU64,
}

fn increment_rt_counter(counter: &AtomicU64) {
    let prev = counter.fetch_add(1, Ordering::Relaxed);
    if prev == u64::MAX {
        counter.store(u64::MAX, Ordering::Relaxed);
    }
}

fn requeue_buffer(state: &ProcessCallbackState, stream: *mut PwStream, pw_buf: *mut PwBuffer) {
    // SAFETY: `stream` and `pw_buf` are valid pointers acquired from `pw_stream_dequeue_buffer`.
    let rc = unsafe { (state.lib.stream_queue_buffer)(stream, pw_buf) };
    if rc < 0 {
        increment_rt_counter(&state.queue_errors);
    }
}

fn create_playback_properties(lib: &PipeWireLib) -> Result<*mut PwProperties, PipeWireError> {
    let prop_items = [
        SpaDictItem {
            key: c"media.type".as_ptr(),
            value: c"Audio".as_ptr(),
        },
        SpaDictItem {
            key: c"media.category".as_ptr(),
            value: c"Playback".as_ptr(),
        },
        SpaDictItem {
            key: c"media.role".as_ptr(),
            value: c"Game".as_ptr(),
        },
    ];
    let prop_dict = SpaDict {
        flags: 0,
        n_items: u32::try_from(prop_items.len()).unwrap_or(0),
        items: prop_items.as_ptr(),
    };
    // SAFETY: `prop_dict` and all `SpaDictItem` pointers are valid for this synchronous call.
    let props = unsafe { (lib.properties_new_dict)(&raw const prop_dict) };
    if props.is_null() {
        Err(PipeWireError::PropertiesCreateFailed)
    } else {
        Ok(props)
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

unsafe extern "C" fn on_stream_state_changed(
    user_data: *mut c_void,
    old_state: c_int,
    new_state: c_int,
    error: *const c_char,
) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: `user_data` points to `ProcessCallbackState` owned by `PipeWireStreamHandle`, which
    // destroys the stream before dropping `callback_state`.
    let state = unsafe { &*user_data.cast::<ProcessCallbackState>() };
    state.stream_state.store(new_state, Ordering::Release);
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
                if !state.error_logged.swap(true, Ordering::AcqRel) {
                    log_stream_failure(new_state, old_state, error_text.as_deref());
                }
            }
            StreamState::Unconnected
                if old_state.is_live() && !state.destroying.load(Ordering::Acquire) =>
            {
                if !state.error_logged.swap(true, Ordering::AcqRel) {
                    log_stream_failure(new_state, old_state, error_text.as_deref());
                }
            }
            StreamState::Streaming => {
                state.error_logged.store(false, Ordering::Release);
                if !state.logged_streaming.swap(true, Ordering::AcqRel) {
                    eprintln!(
                        "uvr-audio-pipewire: PipeWire stream is now streaming ({OUTPUT_SAMPLE_RATE_HZ} Hz {OUTPUT_CHANNELS}ch f32)"
                    );
                }
            }
            StreamState::Unconnected
            | StreamState::Connecting
            | StreamState::Paused
            | StreamState::Unknown => {}
        }
    }));
    if outcome.is_err() {
        increment_rt_counter(&state.callback_panics);
    }
}

fn fill_unaligned_output(state: &ProcessCallbackState, data_ptr: *mut c_void, frames: usize) {
    let mut dst_byte_offset = 0usize;
    let mut remaining_frames = frames;
    if let Ok(mut scratch_guard) = state.scratch.try_lock() {
        let scratch = &mut **scratch_guard;
        let chunk_cap_frames = scratch.len() / usize::from(OUTPUT_CHANNELS);
        if chunk_cap_frames == 0 {
            // SAFETY: `data_ptr` spans at least `frames * STEREO_F32_STRIDE_BYTES` writable bytes.
            unsafe {
                ptr::write_bytes(data_ptr.cast::<u8>(), 0, frames * STEREO_F32_STRIDE_BYTES);
            }
            return;
        }
        let mut ring_guard = state.ring.try_lock().ok();
        while remaining_frames > 0 {
            let chunk_frames = remaining_frames.min(chunk_cap_frames);
            let chunk_samples = chunk_frames * usize::from(OUTPUT_CHANNELS);
            let chunk_bytes = chunk_frames * STEREO_F32_STRIDE_BYTES;
            let dst_slice = &mut scratch[..chunk_samples];
            if let Some(ring) = ring_guard.as_mut() {
                let mixed = ring.mix_into(dst_slice);
                debug_assert_eq!(mixed, chunk_frames);
            } else {
                dst_slice.fill(0.0);
            }
            // SAFETY: `data_ptr` spans `frames * STEREO_F32_STRIDE_BYTES` writable bytes owned
            // exclusively during this dequeue/queue cycle and does not overlap `scratch`.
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
    } else {
        // SAFETY: `data_ptr` spans at least `frames * STEREO_F32_STRIDE_BYTES` writable bytes.
        unsafe {
            ptr::write_bytes(data_ptr.cast::<u8>(), 0, frames * STEREO_F32_STRIDE_BYTES);
        }
    }
}

unsafe extern "C" fn on_stream_process(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: `user_data` points to the heap-allocated `ProcessCallbackState` owned by
    // `PipeWireStreamHandle`, which synchronizes with the data loop via `pw_stream_destroy` before
    // dropping `callback_state`.
    let state = unsafe { &*user_data.cast::<ProcessCallbackState>() };
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let stream = state.stream.load(Ordering::Acquire);
        if stream.is_null() {
            return;
        }
        // SAFETY: `stream` is valid and this callback executes on the PipeWire data-loop thread.
        let pw_buf = unsafe { (state.lib.stream_dequeue_buffer)(stream) };
        if pw_buf.is_null() {
            return;
        }
        // SAFETY: Non-null `pw_buf` returned by `pw_stream_dequeue_buffer` is owned until re-queued.
        let spa_buf = unsafe { (*pw_buf).buffer };
        if spa_buf.is_null() {
            requeue_buffer(state, stream, pw_buf);
            return;
        }
        // SAFETY: `spa_buf` is non-null and initialized by PipeWire.
        let (n_datas, datas) = unsafe { ((*spa_buf).n_datas, (*spa_buf).datas) };
        if n_datas == 0 || datas.is_null() {
            requeue_buffer(state, stream, pw_buf);
            return;
        }
        // SAFETY: `n_datas >= 1` guarantees `datas` points to at least one valid `SpaData`.
        let (data_ptr, maxsize, chunk) =
            unsafe { ((*datas).data, (*datas).maxsize, (*datas).chunk) };
        if data_ptr.is_null() || chunk.is_null() {
            requeue_buffer(state, stream, pw_buf);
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
        let sample_count = frames.saturating_mul(usize::from(OUTPUT_CHANNELS));
        let byte_len = frames.saturating_mul(STEREO_F32_STRIDE_BYTES);
        if frames > 0 {
            if data_ptr.addr().is_multiple_of(align_of::<f32>()) {
                // SAFETY: `data_ptr` is non-null, `f32`-aligned, and spans `maxsize >= byte_len`
                // writable bytes owned exclusively during this dequeue/queue cycle.
                let out_slice =
                    unsafe { slice::from_raw_parts_mut(data_ptr.cast::<f32>(), sample_count) };
                if let Ok(mut ring) = state.ring.try_lock() {
                    let mixed = ring.mix_into(out_slice);
                    debug_assert_eq!(mixed, frames);
                } else {
                    out_slice.fill(0.0);
                }
            } else {
                fill_unaligned_output(state, data_ptr, frames);
            }
        }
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
        requeue_buffer(state, stream, pw_buf);
    }));
    if outcome.is_err() {
        increment_rt_counter(&state.callback_panics);
    }
}

pub(crate) struct PipeWireStreamHandle {
    lib: &'static PipeWireLib,
    thread_loop: *mut PwThreadLoop,
    stream: *mut PwStream,
    events: ManuallyDrop<Box<PwStreamEvents>>,
    callback_state: ManuallyDrop<Box<ProcessCallbackState>>,
}

// SAFETY: `PipeWireStreamHandle` owns its PipeWire thread loop and stream exclusively and only
// mutates them during construction and `Drop` with `pw_stream_destroy` synchronization.
unsafe impl Send for PipeWireStreamHandle {}
// SAFETY: Shared references to `PipeWireStreamHandle` only read atomic callback state.
unsafe impl Sync for PipeWireStreamHandle {}

impl PipeWireStreamHandle {
    pub(crate) fn connect(
        lib: &'static PipeWireLib,
        ring: Arc<Mutex<AudioMixRing>>,
        suppress_error_log: bool,
    ) -> Result<Self, PipeWireError> {
        // SAFETY: Static NUL-terminated thread name with null properties dict.
        let thread_loop = unsafe { (lib.thread_loop_new)(c"uvr-audio".as_ptr(), ptr::null()) };
        if thread_loop.is_null() {
            return Err(PipeWireError::LoopCreateFailed);
        }

        // SAFETY: `thread_loop` is valid and not yet started.
        let pw_loop = unsafe { (lib.thread_loop_get_loop)(thread_loop) };
        if pw_loop.is_null() {
            // SAFETY: `thread_loop` was created above and never started.
            unsafe { (lib.thread_loop_destroy)(thread_loop) };
            return Err(PipeWireError::LoopCreateFailed);
        }

        let props = match create_playback_properties(lib) {
            Ok(props) => props,
            Err(err) => {
                // SAFETY: `thread_loop` was created above and never started.
                unsafe { (lib.thread_loop_destroy)(thread_loop) };
                return Err(err);
            }
        };

        let events = Box::new(PwStreamEvents {
            version: PW_VERSION_STREAM_EVENTS,
            destroy: None,
            state_changed: Some(on_stream_state_changed),
            control_info: None,
            io_changed: None,
            param_changed: None,
            add_buffer: None,
            remove_buffer: None,
            process: Some(on_stream_process),
            drained: None,
            command: None,
            trigger_done: None,
        });
        let callback_state = Box::new(ProcessCallbackState {
            lib,
            stream: AtomicPtr::new(ptr::null_mut()),
            ring,
            scratch: Mutex::new(vec![0.0f32; RT_SCRATCH_SAMPLES].into_boxed_slice()),
            stream_state: AtomicI32::new(PW_STREAM_STATE_CONNECTING),
            logged_streaming: AtomicBool::new(false),
            error_logged: AtomicBool::new(suppress_error_log),
            destroying: AtomicBool::new(false),
            queue_errors: AtomicU64::new(0),
            callback_panics: AtomicU64::new(0),
        });
        let events_ptr: *const PwStreamEvents = &raw const *events;
        let state_ptr: *mut c_void = (&raw const *callback_state).cast::<c_void>().cast_mut();

        // SAFETY: `pw_loop`, `props` (ownership transferred to PipeWire), `events_ptr`, and
        // `state_ptr` are valid; `events` and `callback_state` outlive the stream.
        let stream = unsafe {
            (lib.stream_new_simple)(
                pw_loop,
                c"uvr-audio-playback".as_ptr(),
                props,
                events_ptr,
                state_ptr,
            )
        };
        if stream.is_null() {
            // SAFETY: `thread_loop` was created above and never started.
            unsafe { (lib.thread_loop_destroy)(thread_loop) };
            return Err(PipeWireError::StreamCreateFailed);
        }
        callback_state.stream.store(stream, Ordering::Release);

        let pod = AudioFormatPod::new_stereo_f32_le(OUTPUT_SAMPLE_RATE_HZ);
        let pod_ptr: *const SpaPod = pod.as_words().as_ptr().cast::<SpaPod>();
        let params = [pod_ptr];
        let flags =
            PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS;

        // SAFETY: `stream` and `params` (single valid 8-byte aligned SPA format pod) are valid
        // for this synchronous call before `pw_thread_loop_start`.
        let connect_rc = unsafe {
            (lib.stream_connect)(
                stream,
                SPA_DIRECTION_OUTPUT,
                PW_ID_ANY,
                flags,
                params.as_ptr(),
                1,
            )
        };
        if connect_rc < 0 {
            callback_state.destroying.store(true, Ordering::Release);
            // SAFETY: Cleanly tears down stream and unstarted loop on connection failure.
            unsafe {
                (lib.stream_destroy)(stream);
                (lib.thread_loop_destroy)(thread_loop);
            }
            return Err(PipeWireError::StreamConnectFailed { code: connect_rc });
        }

        // SAFETY: `thread_loop` and `stream` are initialized; starting loop begins RT callbacks.
        let start_rc = unsafe { (lib.thread_loop_start)(thread_loop) };
        if start_rc < 0 {
            callback_state.destroying.store(true, Ordering::Release);
            // SAFETY: Thread failed to start; destroy stream before loop.
            unsafe {
                (lib.stream_destroy)(stream);
                (lib.thread_loop_destroy)(thread_loop);
            }
            return Err(PipeWireError::LoopStartFailed { code: start_rc });
        }

        Ok(Self {
            lib,
            thread_loop,
            stream,
            events: ManuallyDrop::new(events),
            callback_state: ManuallyDrop::new(callback_state),
        })
    }

    #[must_use]
    pub(crate) fn is_streaming(&self) -> bool {
        StreamState::from_raw(self.callback_state.stream_state.load(Ordering::Acquire))
            .is_streaming()
    }

    #[must_use]
    pub(crate) fn is_failed(&self) -> bool {
        StreamState::from_raw(self.callback_state.stream_state.load(Ordering::Acquire)).is_failed()
    }
}

impl Drop for PipeWireStreamHandle {
    fn drop(&mut self) {
        self.callback_state
            .destroying
            .store(true, Ordering::Release);
        // SAFETY: Stopping `thread_loop` halts main-loop events, and `pw_stream_destroy` (called
        // under the thread-loop lock) synchronizes with the RT data loop so no `PW_STREAM_FLAG_RT_PROCESS`
        // `on_stream_process` or `on_stream_state_changed` callback can still execute before
        // `pw_thread_loop_destroy`, `events`, and `callback_state` are dropped.
        unsafe {
            (self.lib.thread_loop_stop)(self.thread_loop);
            (self.lib.thread_loop_lock)(self.thread_loop);
            (self.lib.stream_destroy)(self.stream);
            (self.lib.thread_loop_unlock)(self.thread_loop);
            (self.lib.thread_loop_destroy)(self.thread_loop);
            ManuallyDrop::drop(&mut self.events);
            ManuallyDrop::drop(&mut self.callback_state);
        }
    }
}
