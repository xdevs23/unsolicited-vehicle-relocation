// SPDX-License-Identifier: MIT

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("uvr-audio-pipewire requires x86_64 Linux");

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::ptr;

use uvr_actor::OnceInit;

use crate::error::PipeWireError;

const RTLD_LAZY: c_int = 0x0001;
const RTLD_LOCAL: c_int = 0x0000;

static PIPEWIRE_LIB: OnceInit<Result<PipeWireLib, LibraryLoadError>> = OnceInit::new();

// SAFETY: Standard POSIX dynamic linker entry points provided by libc;
// no safe std API dynamically opens `libpipewire-0.3.so.0` at runtime.
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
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

#[derive(Clone, Copy)]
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
pub(crate) enum LibraryLoadError {
    LibraryUnavailable,
    MissingSymbol { symbol: &'static str },
}

impl LibraryLoadError {
    pub(crate) const fn into_pipewire_error(self) -> PipeWireError {
        match self {
            Self::LibraryUnavailable => PipeWireError::LibraryUnavailable,
            Self::MissingSymbol { symbol } => PipeWireError::MissingSymbol { symbol },
        }
    }
}

#[repr(C)]
union RawSymbol<T: Copy> {
    raw: *mut c_void,
    func: T,
}

/// # Safety
/// `handle` must be a valid non-null handle returned by `dlopen`, and `T` must be a C ABI
/// function pointer type whose signature exactly matches the exported symbol named by `name`.
unsafe fn load_symbol<T: Copy>(
    handle: *mut c_void,
    name: &'static CStr,
) -> Result<T, LibraryLoadError> {
    const {
        assert!(size_of::<T>() == size_of::<*mut c_void>());
        assert!(align_of::<T>() == align_of::<*mut c_void>());
    }
    // SAFETY: Caller guarantees `handle` is a valid non-null `dlopen` handle, and `name` is a
    // static NUL-terminated C string.
    let raw = unsafe { dlsym(handle, name.as_ptr()) };
    if raw.is_null() {
        return Err(LibraryLoadError::MissingSymbol {
            symbol: name.to_str().unwrap_or("unknown"),
        });
    }
    // SAFETY: `raw` is a non-null function symbol returned by POSIX `dlsym` whose C ABI matches
    // `T` per caller contract, and the compile-time assertion above verifies `T` has identical
    // size and alignment to `*mut c_void`.
    Ok(unsafe { RawSymbol::<T> { raw }.func })
}

fn load_symbols(handle: *mut c_void) -> Result<PipeWireLib, LibraryLoadError> {
    // SAFETY: `handle` is a valid non-null `dlopen` handle for `libpipewire-0.3.so.0`, and each
    // `Pw*Fn` alias matches the PipeWire 0.3 C ABI for the named symbol.
    unsafe {
        Ok(PipeWireLib {
            init: load_symbol(handle, c"pw_init")?,
            thread_loop_new: load_symbol(handle, c"pw_thread_loop_new")?,
            thread_loop_start: load_symbol(handle, c"pw_thread_loop_start")?,
            thread_loop_stop: load_symbol(handle, c"pw_thread_loop_stop")?,
            thread_loop_destroy: load_symbol(handle, c"pw_thread_loop_destroy")?,
            thread_loop_get_loop: load_symbol(handle, c"pw_thread_loop_get_loop")?,
            thread_loop_lock: load_symbol(handle, c"pw_thread_loop_lock")?,
            thread_loop_unlock: load_symbol(handle, c"pw_thread_loop_unlock")?,
            properties_new_dict: load_symbol(handle, c"pw_properties_new_dict")?,
            stream_new_simple: load_symbol(handle, c"pw_stream_new_simple")?,
            stream_connect: load_symbol(handle, c"pw_stream_connect")?,
            stream_dequeue_buffer: load_symbol(handle, c"pw_stream_dequeue_buffer")?,
            stream_queue_buffer: load_symbol(handle, c"pw_stream_queue_buffer")?,
            stream_destroy: load_symbol(handle, c"pw_stream_destroy")?,
        })
    }
}

impl PipeWireLib {
    pub(crate) fn load() -> Result<Self, LibraryLoadError> {
        *PIPEWIRE_LIB.get_or_init(Self::load_uncached)
    }

    fn load_uncached() -> Result<Self, LibraryLoadError> {
        // SAFETY: Static NUL-terminated SONAME passed to POSIX `dlopen`; on success the handle
        // stays resident for process lifetime so PipeWire's one-time `pw_init` state stays valid.
        let handle = unsafe { dlopen(c"libpipewire-0.3.so.0".as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(LibraryLoadError::LibraryUnavailable);
        }
        match load_symbols(handle) {
            Ok(lib) => {
                // SAFETY: `pw_init(NULL, NULL)` is called at most once per process via
                // `PIPEWIRE_LIB`.
                unsafe { (lib.init)(ptr::null_mut(), ptr::null_mut()) };
                Ok(lib)
            }
            Err(err) => {
                // SAFETY: `handle` was opened above and no symbols were retained from it.
                let close_rc = unsafe { dlclose(handle) };
                if close_rc != 0 {
                    eprintln!("uvr-audio-pipewire: dlclose failed with code {close_rc}");
                }
                Err(err)
            }
        }
    }
}
