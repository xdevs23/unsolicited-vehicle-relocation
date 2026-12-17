// SPDX-License-Identifier: MIT

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{offset_of, transmute};
use std::num::NonZeroU64;
use std::ptr;
use std::sync::{Arc, OnceLock};

use uvr_runtime_core::{CarrierHost, CarrierVmError, VaReserveMode};

use crate::event_worker::{EventSignalCmd, EventSignalQueue, is_on_wine_thread};

const RTLD_LAZY: c_int = 0x0001;
const RTLD_NOLOAD: c_int = 0x0004;

const NT_MEM_RESERVE: u32 = 0x2000;
const NT_MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
const NT_MEM_RELEASE: u32 = 0x8000;
const NT_MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
const NT_PAGE_NOACCESS: u32 = 0x01;
const NT_EVENT_ALL_ACCESS: u32 = 0x001F_0003;
const NT_NOTIFICATION_EVENT: u32 = 0;
const NT_SYNCHRONIZATION_EVENT: u32 = 1;
const NT_DUPLICATE_SAME_ACCESS: u32 = 0x0000_0002;

const STATUS_NO_MEMORY: i32 = 0xC000_0017u32.cast_signed();
const STATUS_PROCEDURE_NOT_FOUND: i32 = 0xC000_007Au32.cast_signed();
const STATUS_COMMITMENT_LIMIT: i32 = 0xC000_012Du32.cast_signed();

#[repr(C)]
struct DlPhdrInfo {
    addr: usize,
    name: *const c_char,
    phdr: *const c_void,
    phnum: u16,
}

type DlIterateCallback =
    unsafe extern "C" fn(info: *mut DlPhdrInfo, size: usize, data: *mut c_void) -> c_int;

type NtAllocateVirtualMemoryFn = unsafe extern "C" fn(
    process: *mut c_void,
    base_address: *mut *mut c_void,
    zero_bits: usize,
    region_size: *mut usize,
    allocation_type: u32,
    protect: u32,
) -> i32;

type NtAllocateVirtualMemoryExFn = unsafe extern "C" fn(
    process: *mut c_void,
    base_address: *mut *mut c_void,
    region_size: *mut usize,
    allocation_type: u32,
    protect: u32,
    extended_parameters: *mut c_void,
    parameter_count: u32,
) -> i32;

type NtFreeVirtualMemoryFn = unsafe extern "C" fn(
    process: *mut c_void,
    base_address: *mut *mut c_void,
    region_size: *mut usize,
    free_type: u32,
) -> i32;

type NtSetEventFn = unsafe extern "C" fn(handle: *mut c_void, previous_state: *mut i32) -> i32;
type NtCreateEventFn = unsafe extern "C" fn(
    event_handle: *mut *mut c_void,
    desired_access: u32,
    object_attributes: *mut c_void,
    event_type: u32,
    initial_state: u8,
) -> i32;
type NtCloseFn = unsafe extern "C" fn(handle: *mut c_void) -> i32;
type NtDuplicateObjectFn = unsafe extern "C" fn(
    source_process: *mut c_void,
    source_handle: *mut c_void,
    target_process: *mut c_void,
    target_handle: *mut *mut c_void,
    desired_access: u32,
    handle_attributes: u32,
    options: u32,
) -> i32;

#[derive(Clone, Copy, Default)]
struct RawNtdllSymbols {
    alloc_vm: *mut c_void,
    alloc_vm_ex: *mut c_void,
    free_vm: *mut c_void,
    set_event: *mut c_void,
    create_event: *mut c_void,
    close_handle: *mut c_void,
    duplicate_object: *mut c_void,
}

#[derive(Clone, Copy)]
struct WineNtHooks {
    alloc_vm: Option<NtAllocateVirtualMemoryFn>,
    alloc_vm_ex: Option<NtAllocateVirtualMemoryExFn>,
    free_vm: Option<NtFreeVirtualMemoryFn>,
    set_event: Option<NtSetEventFn>,
    create_event: Option<NtCreateEventFn>,
    close_handle: Option<NtCloseFn>,
    duplicate_object: Option<NtDuplicateObjectFn>,
}

impl WineNtHooks {
    const fn is_wine_present(&self) -> bool {
        self.alloc_vm.is_some()
            || self.alloc_vm_ex.is_some()
            || self.free_vm.is_some()
            || self.set_event.is_some()
            || self.create_event.is_some()
            || self.close_handle.is_some()
            || self.duplicate_object.is_some()
    }
}

static WINE_NT_HOOKS: OnceLock<WineNtHooks> = OnceLock::new();

// SAFETY: Standard Linux glibc dynamic linker symbols; std provides no API for locating `RTLD_LOCAL` shared objects such as Wine's `ntdll.so`.
unsafe extern "C" {
    fn dl_iterate_phdr(callback: DlIterateCallback, data: *mut c_void) -> c_int;
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

fn nt_current_process() -> *mut c_void {
    ptr::without_provenance_mut(usize::MAX)
}

unsafe extern "C" fn find_wine_ntdll_symbols(
    info: *mut DlPhdrInfo,
    size: usize,
    data: *mut c_void,
) -> c_int {
    if info.is_null() || data.is_null() || size < offset_of!(DlPhdrInfo, phdr) {
        return 0;
    }
    // SAFETY: `dl_iterate_phdr` passes a valid `DlPhdrInfo` with `name` within `size` bytes.
    let name_ptr = unsafe { (*info).name };
    if name_ptr.is_null() {
        return 0;
    }
    // SAFETY: `dlpi_name` is a non-null NUL-terminated C string owned by the dynamic linker for this callback.
    let name_bytes = unsafe { CStr::from_ptr(name_ptr) }.to_bytes();
    if name_bytes != b"ntdll.so" && !name_bytes.ends_with(b"/ntdll.so") {
        return 0;
    }
    // SAFETY: `name_ptr` names an already-loaded shared object in this process; `RTLD_NOLOAD | RTLD_LAZY` retrieves its handle without loading new libraries.
    let handle = unsafe { dlopen(name_ptr, RTLD_NOLOAD | RTLD_LAZY) };
    if handle.is_null() {
        return 0;
    }
    // SAFETY: `handle` is a valid non-null handle to Wine's `ntdll.so` and all symbol names are static NUL-terminated C strings.
    let alloc_vm = unsafe { dlsym(handle, c"NtAllocateVirtualMemory".as_ptr()) };
    // SAFETY: `handle` is a valid non-null handle to Wine's `ntdll.so` and the symbol name is a static NUL-terminated C string.
    let alloc_vm_ex = unsafe { dlsym(handle, c"NtAllocateVirtualMemoryEx".as_ptr()) };
    // SAFETY: `handle` is a valid non-null handle to Wine's `ntdll.so` and the symbol name is a static NUL-terminated C string.
    let free_vm = unsafe { dlsym(handle, c"NtFreeVirtualMemory".as_ptr()) };
    // SAFETY: `handle` is a valid non-null handle to Wine's `ntdll.so` and the symbol name is a static NUL-terminated C string.
    let set_event = unsafe { dlsym(handle, c"NtSetEvent".as_ptr()) };
    // SAFETY: `handle` is a valid non-null handle to Wine's `ntdll.so` and the symbol name is a static NUL-terminated C string.
    let create_event = unsafe { dlsym(handle, c"NtCreateEvent".as_ptr()) };
    // SAFETY: `handle` is a valid non-null handle to Wine's `ntdll.so` and the symbol name is a static NUL-terminated C string.
    let close_handle = unsafe { dlsym(handle, c"NtClose".as_ptr()) };
    // SAFETY: `handle` is a valid non-null handle to Wine's `ntdll.so` and the symbol name is a static NUL-terminated C string.
    let duplicate_object = unsafe { dlsym(handle, c"NtDuplicateObject".as_ptr()) };
    // SAFETY: `handle` was acquired with `dlopen` above and Wine pins `ntdll.so` for the process lifetime.
    let close_rc = unsafe { dlclose(handle) };
    if close_rc != 0 {
        eprintln!("uvr-runtime: dlclose(ntdll.so) returned {close_rc}");
    }
    // SAFETY: `data` points to the caller's stack-owned `RawNtdllSymbols` slot in `resolve_wine_nt_hooks`.
    unsafe {
        *data.cast::<RawNtdllSymbols>() = RawNtdllSymbols {
            alloc_vm,
            alloc_vm_ex,
            free_vm,
            set_event,
            create_event,
            close_handle,
            duplicate_object,
        };
    }
    1
}

fn fallback_global_symbol(current: *mut c_void, symbol: &CStr) -> *mut c_void {
    if !current.is_null() {
        return current;
    }
    // SAFETY: `dlsym` with `RTLD_DEFAULT` (null handle) and a valid static NUL-terminated C string safely resolves optional global fallback symbols.
    unsafe { dlsym(ptr::null_mut(), symbol.as_ptr()) }
}

fn resolve_wine_nt_hooks() -> WineNtHooks {
    *WINE_NT_HOOKS.get_or_init(|| {
        let mut raw = RawNtdllSymbols::default();
        // SAFETY: `find_wine_ntdll_symbols` matches glibc's callback ABI and `raw` lives for the entire `dl_iterate_phdr` call.
        let iter_rc = unsafe { dl_iterate_phdr(find_wine_ntdll_symbols, (&raw mut raw).cast()) };
        if iter_rc == 0 {
            raw = RawNtdllSymbols::default();
        }
        let alloc_sym = fallback_global_symbol(raw.alloc_vm, c"NtAllocateVirtualMemory");
        let alloc_ex_sym = fallback_global_symbol(raw.alloc_vm_ex, c"NtAllocateVirtualMemoryEx");
        let free_sym = fallback_global_symbol(raw.free_vm, c"NtFreeVirtualMemory");
        let event_sym = fallback_global_symbol(raw.set_event, c"NtSetEvent");
        let create_event_sym = fallback_global_symbol(raw.create_event, c"NtCreateEvent");
        let close_sym = fallback_global_symbol(raw.close_handle, c"NtClose");
        let dup_sym = fallback_global_symbol(raw.duplicate_object, c"NtDuplicateObject");

        let alloc_vm = (!alloc_sym.is_null()).then(|| {
            // SAFETY: `alloc_sym` is non-null and matches Wine 11.0 x86_64-unix `ntdll.so` SysV `NtAllocateVirtualMemory`.
            unsafe { transmute::<*mut c_void, NtAllocateVirtualMemoryFn>(alloc_sym) }
        });
        let alloc_vm_ex = (!alloc_ex_sym.is_null()).then(|| {
            // SAFETY: `alloc_ex_sym` is non-null and matches Wine 11.0 x86_64-unix `ntdll.so` SysV `NtAllocateVirtualMemoryEx`.
            unsafe { transmute::<*mut c_void, NtAllocateVirtualMemoryExFn>(alloc_ex_sym) }
        });
        let free_vm = (!free_sym.is_null()).then(|| {
            // SAFETY: `free_sym` is non-null and matches Wine 11.0 x86_64-unix `ntdll.so` SysV `NtFreeVirtualMemory`.
            unsafe { transmute::<*mut c_void, NtFreeVirtualMemoryFn>(free_sym) }
        });
        let set_event = (!event_sym.is_null()).then(|| {
            // SAFETY: `event_sym` is non-null and matches Wine 11.0 x86_64-unix `ntdll.so` SysV `NtSetEvent`.
            unsafe { transmute::<*mut c_void, NtSetEventFn>(event_sym) }
        });
        let create_event = (!create_event_sym.is_null()).then(|| {
            // SAFETY: `create_event_sym` is non-null and matches Wine 11.0 x86_64-unix `ntdll.so` SysV `NtCreateEvent`.
            unsafe { transmute::<*mut c_void, NtCreateEventFn>(create_event_sym) }
        });
        let close_handle = (!close_sym.is_null()).then(|| {
            // SAFETY: `close_sym` is non-null and matches Wine 11.0 x86_64-unix `ntdll.so` SysV `NtClose`.
            unsafe { transmute::<*mut c_void, NtCloseFn>(close_sym) }
        });
        let duplicate_object = (!dup_sym.is_null()).then(|| {
            // SAFETY: `dup_sym` is non-null and matches Wine 11.0 x86_64-unix `ntdll.so` SysV `NtDuplicateObject`.
            unsafe { transmute::<*mut c_void, NtDuplicateObjectFn>(dup_sym) }
        });
        WineNtHooks {
            alloc_vm,
            alloc_vm_ex,
            free_vm,
            set_event,
            create_event,
            close_handle,
            duplicate_object,
        }
    })
}

fn map_nt_failure(status: i32) -> CarrierVmError {
    if status == STATUS_NO_MEMORY || status == STATUS_COMMITMENT_LIMIT {
        CarrierVmError::OutOfMemory
    } else {
        CarrierVmError::SystemFailure { code: status }
    }
}

pub struct WineCarrierHost {
    event_queue: Arc<EventSignalQueue>,
}

impl WineCarrierHost {
    #[must_use]
    pub fn new() -> Self {
        Self {
            event_queue: Arc::new(EventSignalQueue::new()),
        }
    }

    #[must_use]
    pub(crate) fn wait_event_signal(&self) -> Option<EventSignalCmd> {
        self.event_queue.wait_next()
    }

    pub(crate) fn shutdown_event_worker(&self) {
        self.event_queue.shutdown();
    }
}

impl CarrierHost for WineCarrierHost {
    fn reserve_va(
        &self,
        base_hint: u64,
        size: usize,
        mode: VaReserveMode,
    ) -> Result<u64, CarrierVmError> {
        if size == 0 {
            return Err(CarrierVmError::InvalidSize);
        }
        if mode == VaReserveMode::ReplacePlaceholder && base_hint == 0 {
            return Err(CarrierVmError::InvalidAddress);
        }
        let hooks = resolve_wine_nt_hooks();
        if hooks.free_vm.is_none() {
            return Err(CarrierVmError::Unsupported);
        }
        let mut base = if base_hint == 0 {
            ptr::null_mut()
        } else {
            let raw = usize::try_from(base_hint).map_err(|_| CarrierVmError::InvalidAddress)?;
            ptr::with_exposed_provenance_mut(raw)
        };
        let mut region_size = size;
        let cur = nt_current_process();
        let ex_flag = match mode {
            VaReserveMode::Standard => None,
            VaReserveMode::Placeholder => Some(NT_MEM_RESERVE | NT_MEM_RESERVE_PLACEHOLDER),
            VaReserveMode::ReplacePlaceholder => Some(NT_MEM_RESERVE | NT_MEM_REPLACE_PLACEHOLDER),
        };
        let status = if let Some(alloc_flag) = ex_flag {
            let Some(alloc_vm_ex) = hooks.alloc_vm_ex else {
                return Err(CarrierVmError::Unsupported);
            };
            // SAFETY: `alloc_vm_ex` is Wine's SysV `NtAllocateVirtualMemoryEx`, `base` and `region_size` are valid stack locals, and no extended parameters are passed.
            unsafe {
                alloc_vm_ex(
                    cur,
                    &raw mut base,
                    &raw mut region_size,
                    alloc_flag,
                    NT_PAGE_NOACCESS,
                    ptr::null_mut(),
                    0,
                )
            }
        } else {
            let Some(alloc_vm) = hooks.alloc_vm else {
                return Err(CarrierVmError::Unsupported);
            };
            // SAFETY: `alloc_vm` is Wine's SysV `NtAllocateVirtualMemory`, `base` and `region_size` are valid stack locals, and `NT_MEM_RESERVE | NT_PAGE_NOACCESS` reserves VA in Wine's view tree.
            unsafe {
                alloc_vm(
                    cur,
                    &raw mut base,
                    0,
                    &raw mut region_size,
                    NT_MEM_RESERVE,
                    NT_PAGE_NOACCESS,
                )
            }
        };
        if status == 0 && !base.is_null() {
            return u64::try_from(base.addr()).map_err(|_| CarrierVmError::InvalidAddress);
        }
        Err(map_nt_failure(status))
    }

    fn release_va(&self, base: u64, size: usize) -> Result<(), CarrierVmError> {
        if base == 0 {
            return Err(CarrierVmError::InvalidAddress);
        }
        if size == 0 {
            return Err(CarrierVmError::InvalidSize);
        }
        let Some(free_vm) = resolve_wine_nt_hooks().free_vm else {
            return Err(CarrierVmError::Unsupported);
        };
        let raw = usize::try_from(base).map_err(|_| CarrierVmError::InvalidAddress)?;
        let mut base_ptr: *mut c_void = ptr::with_exposed_provenance_mut(raw);
        let mut region_size: usize = 0;
        // SAFETY: `free_vm` is Wine's SysV `NtFreeVirtualMemory`, `base_ptr` was reserved via `reserve_va`, and `NT_MEM_RELEASE` with `region_size = 0` releases the entire Wine reservation.
        let status = unsafe {
            free_vm(
                nt_current_process(),
                &raw mut base_ptr,
                &raw mut region_size,
                NT_MEM_RELEASE,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(map_nt_failure(status))
        }
    }

    fn signal_event(&self, event_handle: NonZeroU64) -> Result<(), CarrierVmError> {
        if !is_on_wine_thread() {
            return self
                .event_queue
                .enqueue(EventSignalCmd::SetEvent(event_handle));
        }
        let Some(set_event) = resolve_wine_nt_hooks().set_event else {
            return Err(CarrierVmError::Unsupported);
        };
        let raw =
            usize::try_from(event_handle.get()).map_err(|_| CarrierVmError::InvalidAddress)?;
        let mut prev_state: i32 = 0;
        // SAFETY: `set_event` is Wine's SysV `NtSetEvent`, `is_on_wine_thread()` verified we are executing on a Wine-initialized thread, `raw` is a non-null guest Win32 event `HANDLE`, and `prev_state` is a valid stack local.
        let status = unsafe { set_event(ptr::without_provenance_mut(raw), &raw mut prev_state) };
        if status == 0 {
            Ok(())
        } else {
            Err(CarrierVmError::SystemFailure { code: status })
        }
    }

    fn create_event(
        &self,
        manual_reset: bool,
        initial_state: bool,
    ) -> Result<NonZeroU64, CarrierVmError> {
        if !is_on_wine_thread() {
            return Err(CarrierVmError::NotOnCarrierThread);
        }
        let Some(create_event) = resolve_wine_nt_hooks().create_event else {
            return Err(CarrierVmError::Unsupported);
        };
        let mut handle: *mut c_void = ptr::null_mut();
        let event_type = if manual_reset {
            NT_NOTIFICATION_EVENT
        } else {
            NT_SYNCHRONIZATION_EVENT
        };
        // SAFETY: `create_event` is Wine's SysV `NtCreateEvent`, `is_on_wine_thread()` verified a Wine-initialized thread, `handle` is a valid stack local, and null object attributes create an unnamed event.
        let status = unsafe {
            create_event(
                &raw mut handle,
                NT_EVENT_ALL_ACCESS,
                ptr::null_mut(),
                event_type,
                u8::from(initial_state),
            )
        };
        if status != 0 {
            return Err(map_nt_failure(status));
        }
        let raw = u64::try_from(handle.addr()).map_err(|_| CarrierVmError::InvalidAddress)?;
        NonZeroU64::new(raw).ok_or(CarrierVmError::InvalidAddress)
    }

    fn duplicate_handle(&self, handle: NonZeroU64) -> Result<NonZeroU64, CarrierVmError> {
        if !is_on_wine_thread() {
            return Err(CarrierVmError::NotOnCarrierThread);
        }
        let hooks = resolve_wine_nt_hooks();
        let Some(duplicate_object) = hooks.duplicate_object else {
            return Err(if hooks.is_wine_present() {
                CarrierVmError::SystemFailure {
                    code: STATUS_PROCEDURE_NOT_FOUND,
                }
            } else {
                CarrierVmError::Unsupported
            });
        };
        let raw = usize::try_from(handle.get()).map_err(|_| CarrierVmError::InvalidAddress)?;
        let mut target: *mut c_void = ptr::null_mut();
        let cur = nt_current_process();
        // SAFETY: `duplicate_object` is Wine's SysV `NtDuplicateObject`, `is_on_wine_thread()` verified a Wine-initialized thread, `raw` is a non-null guest Win32 `HANDLE`, and `target` is a valid stack local.
        let status = unsafe {
            duplicate_object(
                cur,
                ptr::without_provenance_mut(raw),
                cur,
                &raw mut target,
                0,
                0,
                NT_DUPLICATE_SAME_ACCESS,
            )
        };
        if status != 0 {
            return Err(map_nt_failure(status));
        }
        let dup_raw = u64::try_from(target.addr()).map_err(|_| CarrierVmError::InvalidAddress)?;
        NonZeroU64::new(dup_raw).ok_or(CarrierVmError::InvalidAddress)
    }

    fn close_handle(&self, handle: NonZeroU64) -> Result<(), CarrierVmError> {
        if !is_on_wine_thread() {
            return self
                .event_queue
                .enqueue(EventSignalCmd::CloseHandle(handle));
        }
        if self
            .event_queue
            .try_enqueue_if_active_or_pending(EventSignalCmd::CloseHandle(handle))?
        {
            return Ok(());
        }
        let Some(close_handle) = resolve_wine_nt_hooks().close_handle else {
            return Err(CarrierVmError::Unsupported);
        };
        let raw = usize::try_from(handle.get()).map_err(|_| CarrierVmError::InvalidAddress)?;
        // SAFETY: `close_handle` is Wine's SysV `NtClose`, `is_on_wine_thread()` verified a Wine-initialized thread, and `raw` is a non-null guest Win32 `HANDLE`.
        let status = unsafe { close_handle(ptr::without_provenance_mut(raw)) };
        if status == 0 {
            Ok(())
        } else {
            Err(CarrierVmError::SystemFailure { code: status })
        }
    }
}
