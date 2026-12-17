// SPDX-License-Identifier: MIT

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("uvr-audio-pipewire requires x86_64 Linux");

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::OnceLock;

use crate::error::PipeWireError;

const RTLD_LAZY: c_int = 0x0001;
const RTLD_LOCAL: c_int = 0x0000;

// SAFETY: Standard POSIX dynamic linker entry points provided by libc on Linux x86_64;
// no safe std API dynamically opens `libpipewire-0.3.so.0` at runtime.
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[repr(C)]
pub(crate) struct PwThreadLoop {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct PwLoop {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct PwStream {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct PwProperties {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct SpaPod {
    _opaque: [u8; 0],
}

#[repr(C)]
pub(crate) struct SpaDictItem {
    pub(crate) key: *const c_char,
    pub(crate) value: *const c_char,
}

#[repr(C)]
pub(crate) struct SpaDict {
    pub(crate) flags: u32,
    pub(crate) n_items: u32,
    pub(crate) items: *const SpaDictItem,
}

#[repr(C)]
pub(crate) struct PwStreamEvents {
    pub(crate) version: u32,
    pub(crate) destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    pub(crate) state_changed:
        Option<unsafe extern "C" fn(*mut c_void, c_int, c_int, *const c_char)>,
    pub(crate) control_info: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
    pub(crate) io_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *mut c_void, u32)>,
    pub(crate) param_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *const SpaPod)>,
    pub(crate) add_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut PwBuffer)>,
    pub(crate) remove_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut PwBuffer)>,
    pub(crate) process: Option<unsafe extern "C" fn(*mut c_void)>,
    pub(crate) drained: Option<unsafe extern "C" fn(*mut c_void)>,
    pub(crate) command: Option<unsafe extern "C" fn(*mut c_void, *const c_void)>,
    pub(crate) trigger_done: Option<unsafe extern "C" fn(*mut c_void)>,
}

#[repr(C)]
pub(crate) struct PwBuffer {
    pub(crate) buffer: *mut SpaBuffer,
    pub(crate) user_data: *mut c_void,
    pub(crate) size: u64,
    pub(crate) requested: u64,
    pub(crate) time: u64,
}

#[repr(C)]
pub(crate) struct SpaBuffer {
    pub(crate) n_metas: u32,
    pub(crate) n_datas: u32,
    pub(crate) metas: *mut c_void,
    pub(crate) datas: *mut SpaData,
}

#[repr(C)]
pub(crate) struct SpaData {
    pub(crate) data_type: u32,
    pub(crate) flags: u32,
    pub(crate) fd: i64,
    pub(crate) mapoffset: u32,
    pub(crate) maxsize: u32,
    pub(crate) data: *mut c_void,
    pub(crate) chunk: *mut SpaChunk,
}

#[repr(C)]
pub(crate) struct SpaChunk {
    pub(crate) offset: u32,
    pub(crate) size: u32,
    pub(crate) stride: i32,
    pub(crate) flags: i32,
}

const _: () = {
    assert!(size_of::<PwStreamEvents>() == 96);
    assert!(offset_of!(PwStreamEvents, state_changed) == 16);
    assert!(offset_of!(PwStreamEvents, process) == 64);
    assert!(size_of::<PwBuffer>() == 40);
    assert!(offset_of!(PwBuffer, buffer) == 0);
    assert!(offset_of!(PwBuffer, size) == 16);
    assert!(offset_of!(PwBuffer, requested) == 24);
    assert!(size_of::<SpaBuffer>() == 24);
    assert!(offset_of!(SpaBuffer, n_datas) == 4);
    assert!(offset_of!(SpaBuffer, datas) == 16);
    assert!(size_of::<SpaData>() == 40);
    assert!(offset_of!(SpaData, maxsize) == 20);
    assert!(offset_of!(SpaData, data) == 24);
    assert!(offset_of!(SpaData, chunk) == 32);
    assert!(size_of::<SpaChunk>() == 16);
    assert!(offset_of!(SpaChunk, offset) == 0);
    assert!(offset_of!(SpaChunk, size) == 4);
    assert!(offset_of!(SpaChunk, stride) == 8);
};

pub(crate) type PwInitFn = unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char);
pub(crate) type PwThreadLoopNewFn =
    unsafe extern "C" fn(*const c_char, *const SpaDict) -> *mut PwThreadLoop;
pub(crate) type PwThreadLoopStartFn = unsafe extern "C" fn(*mut PwThreadLoop) -> c_int;
pub(crate) type PwThreadLoopStopFn = unsafe extern "C" fn(*mut PwThreadLoop);
pub(crate) type PwThreadLoopDestroyFn = unsafe extern "C" fn(*mut PwThreadLoop);
pub(crate) type PwThreadLoopGetLoopFn = unsafe extern "C" fn(*mut PwThreadLoop) -> *mut PwLoop;
pub(crate) type PwThreadLoopLockFn = unsafe extern "C" fn(*mut PwThreadLoop);
pub(crate) type PwThreadLoopUnlockFn = unsafe extern "C" fn(*mut PwThreadLoop);
pub(crate) type PwPropertiesNewDictFn = unsafe extern "C" fn(*const SpaDict) -> *mut PwProperties;
pub(crate) type PwStreamNewSimpleFn = unsafe extern "C" fn(
    *mut PwLoop,
    *const c_char,
    *mut PwProperties,
    *const PwStreamEvents,
    *mut c_void,
) -> *mut PwStream;
pub(crate) type PwStreamConnectFn =
    unsafe extern "C" fn(*mut PwStream, u32, u32, u32, *const *const SpaPod, u32) -> c_int;
pub(crate) type PwStreamDequeueBufferFn = unsafe extern "C" fn(*mut PwStream) -> *mut PwBuffer;
pub(crate) type PwStreamQueueBufferFn = unsafe extern "C" fn(*mut PwStream, *mut PwBuffer) -> c_int;
pub(crate) type PwStreamDestroyFn = unsafe extern "C" fn(*mut PwStream);

pub(crate) struct PipeWireLib {
    pub(crate) init: PwInitFn,
    pub(crate) thread_loop_new: PwThreadLoopNewFn,
    pub(crate) thread_loop_start: PwThreadLoopStartFn,
    pub(crate) thread_loop_stop: PwThreadLoopStopFn,
    pub(crate) thread_loop_destroy: PwThreadLoopDestroyFn,
    pub(crate) thread_loop_get_loop: PwThreadLoopGetLoopFn,
    pub(crate) thread_loop_lock: PwThreadLoopLockFn,
    pub(crate) thread_loop_unlock: PwThreadLoopUnlockFn,
    pub(crate) properties_new_dict: PwPropertiesNewDictFn,
    pub(crate) stream_new_simple: PwStreamNewSimpleFn,
    pub(crate) stream_connect: PwStreamConnectFn,
    pub(crate) stream_dequeue_buffer: PwStreamDequeueBufferFn,
    pub(crate) stream_queue_buffer: PwStreamQueueBufferFn,
    pub(crate) stream_destroy: PwStreamDestroyFn,
}

#[derive(Clone, Copy)]
enum LibraryLoadError {
    LibraryUnavailable,
    MissingSymbol { symbol: &'static str },
}

impl LibraryLoadError {
    const fn into_pipewire_error(self) -> PipeWireError {
        match self {
            Self::LibraryUnavailable => PipeWireError::LibraryUnavailable,
            Self::MissingSymbol { symbol } => PipeWireError::MissingSymbol { symbol },
        }
    }
}

static PIPEWIRE_LIB: OnceLock<Result<PipeWireLib, LibraryLoadError>> = OnceLock::new();

fn resolve_raw_symbol(
    handle: *mut c_void,
    name: &'static CStr,
) -> Result<*mut c_void, LibraryLoadError> {
    // SAFETY: `handle` is a valid non-null `dlopen` handle for `libpipewire-0.3.so.0` and `name`
    // is a static NUL-terminated ASCII symbol name.
    let ptr = unsafe { dlsym(handle, name.as_ptr()) };
    if ptr.is_null() {
        return Err(LibraryLoadError::MissingSymbol {
            symbol: name.to_str().unwrap_or("unknown"),
        });
    }
    Ok(ptr)
}

macro_rules! load_pw_fn {
    ($handle:expr, $name:literal, $ty:ty) => {{
        let raw = resolve_raw_symbol($handle, $name)?;
        // SAFETY: `raw` is a non-null function symbol resolved from `libpipewire-0.3.so.0` whose
        // C ABI signature was verified against PipeWire 0.3 headers.
        unsafe { std::mem::transmute::<*mut c_void, $ty>(raw) }
    }};
}

impl PipeWireLib {
    pub(crate) fn load() -> Result<&'static Self, PipeWireError> {
        let result = PIPEWIRE_LIB.get_or_init(|| {
            // SAFETY: Static NUL-terminated SONAME passed to POSIX `dlopen`; handle stays resident
            // for process lifetime so PipeWire's internal one-time `pw_init` state stays valid.
            let handle =
                unsafe { dlopen(c"libpipewire-0.3.so.0".as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if handle.is_null() {
                return Err(LibraryLoadError::LibraryUnavailable);
            }
            let lib = Self {
                init: load_pw_fn!(handle, c"pw_init", PwInitFn),
                thread_loop_new: load_pw_fn!(handle, c"pw_thread_loop_new", PwThreadLoopNewFn),
                thread_loop_start: load_pw_fn!(
                    handle,
                    c"pw_thread_loop_start",
                    PwThreadLoopStartFn
                ),
                thread_loop_stop: load_pw_fn!(handle, c"pw_thread_loop_stop", PwThreadLoopStopFn),
                thread_loop_destroy: load_pw_fn!(
                    handle,
                    c"pw_thread_loop_destroy",
                    PwThreadLoopDestroyFn
                ),
                thread_loop_get_loop: load_pw_fn!(
                    handle,
                    c"pw_thread_loop_get_loop",
                    PwThreadLoopGetLoopFn
                ),
                thread_loop_lock: load_pw_fn!(handle, c"pw_thread_loop_lock", PwThreadLoopLockFn),
                thread_loop_unlock: load_pw_fn!(
                    handle,
                    c"pw_thread_loop_unlock",
                    PwThreadLoopUnlockFn
                ),
                properties_new_dict: load_pw_fn!(
                    handle,
                    c"pw_properties_new_dict",
                    PwPropertiesNewDictFn
                ),
                stream_new_simple: load_pw_fn!(
                    handle,
                    c"pw_stream_new_simple",
                    PwStreamNewSimpleFn
                ),
                stream_connect: load_pw_fn!(handle, c"pw_stream_connect", PwStreamConnectFn),
                stream_dequeue_buffer: load_pw_fn!(
                    handle,
                    c"pw_stream_dequeue_buffer",
                    PwStreamDequeueBufferFn
                ),
                stream_queue_buffer: load_pw_fn!(
                    handle,
                    c"pw_stream_queue_buffer",
                    PwStreamQueueBufferFn
                ),
                stream_destroy: load_pw_fn!(handle, c"pw_stream_destroy", PwStreamDestroyFn),
            };
            // SAFETY: `pw_init(NULL, NULL)` initializes PipeWire once per process.
            unsafe { (lib.init)(ptr::null_mut(), ptr::null_mut()) };
            Ok(lib)
        });
        match result {
            Ok(lib) => Ok(lib),
            Err(err) => Err(err.into_pipewire_error()),
        }
    }
}
