// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

use uvr_actor::SpscConsumer;
use uvr_runtime_core::OUTPUT_SAMPLE_RATE_HZ;

use crate::error::PipeWireError;
use crate::ffi_abi::{
    PipeWireLib, PwProperties, PwStream, PwStreamEvents, PwThreadLoop, SpaDict, SpaDictItem, SpaPod,
};
use crate::ffi_callbacks::{
    ProcessCallbackState, SharedStreamState, on_stream_process, on_stream_state_changed,
};
use crate::reactor::EventFdWaker;
use crate::rt_process::{RtProcessState, TaggedFrame};
use crate::spa::{
    AudioFormatPod, PW_ID_ANY, PW_STREAM_FLAG_AUTOCONNECT, PW_STREAM_FLAG_MAP_BUFFERS,
    PW_STREAM_FLAG_RT_PROCESS, PW_STREAM_STATE_CONNECTING, PW_VERSION_STREAM_EVENTS,
    SPA_DIRECTION_OUTPUT, StreamState,
};

fn create_playback_properties(lib: PipeWireLib) -> Result<*mut PwProperties, PipeWireError> {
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

pub(crate) struct StreamConnectConfig {
    pub(crate) lib: PipeWireLib,
    pub(crate) consumer: SpscConsumer<TaggedFrame>,
    pub(crate) flush_epoch: Arc<AtomicU64>,
    pub(crate) requested_quantum_frames: Arc<AtomicUsize>,
    pub(crate) adaptive_target_frames: Arc<AtomicUsize>,
    pub(crate) underrun_events: Arc<AtomicU64>,
    pub(crate) producer_active: Arc<AtomicBool>,
    pub(crate) wake_armed: Arc<AtomicBool>,
    pub(crate) wake: EventFdWaker,
    pub(crate) suppress_error_log: bool,
}

pub(crate) struct PipeWireStreamHandle {
    lib: PipeWireLib,
    thread_loop: *mut PwThreadLoop,
    stream: *mut PwStream,
    events: ManuallyDrop<Box<PwStreamEvents>>,
    callback_state: ManuallyDrop<Box<ProcessCallbackState>>,
}

// SAFETY: `PipeWireStreamHandle` owns its PipeWire thread loop, stream, and RT consumer state
// exclusively and synchronizes teardown via `pw_stream_destroy` in `Drop`.
unsafe impl Send for PipeWireStreamHandle {}
// SAFETY: Shared references to `PipeWireStreamHandle` only read atomic callback state.
unsafe impl Sync for PipeWireStreamHandle {}

fn build_stream_callback_parts(
    config: StreamConnectConfig,
) -> (
    Box<PwStreamEvents>,
    Box<ProcessCallbackState>,
    *mut RtProcessState,
) {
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
    let rt_state = Box::into_raw(Box::new(RtProcessState::new(
        config.consumer,
        config.underrun_events,
        config.producer_active,
    )));
    let callback_state = Box::new(ProcessCallbackState {
        shared: SharedStreamState {
            lib: config.lib,
            stream: AtomicPtr::new(ptr::null_mut()),
            stream_state: AtomicI32::new(PW_STREAM_STATE_CONNECTING),
            logged_streaming: AtomicBool::new(false),
            error_logged: AtomicBool::new(config.suppress_error_log),
            destroying: AtomicBool::new(false),
            rt_active: AtomicBool::new(false),
            flush_epoch: config.flush_epoch,
            requested_quantum_frames: config.requested_quantum_frames,
            adaptive_target_frames: config.adaptive_target_frames,
            wake_armed: config.wake_armed,
            wake: config.wake,
            queue_errors: AtomicU64::new(0),
            callback_panics: AtomicU64::new(0),
        },
        rt_state,
    });
    (events, callback_state, rt_state)
}

/// # Safety
/// `stream`, `thread_loop`, and `rt_state` must be valid unstarted resources created in
/// `PipeWireStreamHandle::connect` with no running data-loop callbacks.
unsafe fn destroy_unstarted_stream(
    lib: PipeWireLib,
    stream: *mut PwStream,
    thread_loop: *mut PwThreadLoop,
    rt_state: *mut RtProcessState,
) {
    // SAFETY: Caller guarantees `stream`, `thread_loop`, and `rt_state` are unstarted and owned.
    unsafe {
        (lib.stream_destroy)(stream);
        (lib.thread_loop_destroy)(thread_loop);
        drop(Box::from_raw(rt_state));
    }
}

impl PipeWireStreamHandle {
    pub(crate) fn connect(config: StreamConnectConfig) -> Result<Self, PipeWireError> {
        let lib = config.lib;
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

        let (events, callback_state, rt_state) = build_stream_callback_parts(config);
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
            // SAFETY: Stream was never created; reclaim `rt_state` and destroy unstarted loop.
            unsafe {
                drop(Box::from_raw(rt_state));
                (lib.thread_loop_destroy)(thread_loop);
            }
            return Err(PipeWireError::StreamCreateFailed);
        }
        callback_state
            .shared
            .stream
            .store(stream, Ordering::Release);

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
            callback_state
                .shared
                .destroying
                .store(true, Ordering::Release);
            // SAFETY: Stream and loop were never started; destroy both before reclaiming `rt_state`.
            unsafe { destroy_unstarted_stream(lib, stream, thread_loop, rt_state) };
            return Err(PipeWireError::StreamConnectFailed { code: connect_rc });
        }

        // SAFETY: `thread_loop` and `stream` are initialized; starting loop begins RT callbacks.
        let start_rc = unsafe { (lib.thread_loop_start)(thread_loop) };
        if start_rc < 0 {
            callback_state
                .shared
                .destroying
                .store(true, Ordering::Release);
            // SAFETY: Thread failed to start; destroy stream and loop before reclaiming `rt_state`.
            unsafe { destroy_unstarted_stream(lib, stream, thread_loop, rt_state) };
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
        StreamState::from_raw(
            self.callback_state
                .shared
                .stream_state
                .load(Ordering::Acquire),
        )
        .is_streaming()
    }

    #[must_use]
    pub(crate) fn is_failed(&self) -> bool {
        StreamState::from_raw(
            self.callback_state
                .shared
                .stream_state
                .load(Ordering::Acquire),
        )
        .is_failed()
    }
}

impl Drop for PipeWireStreamHandle {
    fn drop(&mut self) {
        self.callback_state
            .shared
            .destroying
            .store(true, Ordering::Release);
        let rt_ptr = self.callback_state.rt_state;
        // SAFETY: Stopping `thread_loop` halts main-loop events, and `pw_stream_destroy` (called
        // under the thread-loop lock) synchronizes with the RT data loop so no callback can run
        // before `pw_thread_loop_destroy`, `rt_state`, `events`, and `callback_state` are dropped.
        unsafe {
            (self.lib.thread_loop_stop)(self.thread_loop);
            (self.lib.thread_loop_lock)(self.thread_loop);
            (self.lib.stream_destroy)(self.stream);
            (self.lib.thread_loop_unlock)(self.thread_loop);
            (self.lib.thread_loop_destroy)(self.thread_loop);
            if !rt_ptr.is_null() {
                drop(Box::from_raw(rt_ptr));
            }
            ManuallyDrop::drop(&mut self.events);
            ManuallyDrop::drop(&mut self.callback_state);
        }
    }
}
