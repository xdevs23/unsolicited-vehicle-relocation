// SPDX-License-Identifier: MIT

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("uvr-hle-xmem requires x86_64 Linux");

use std::ffi::{CStr, c_void};
use std::io;
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::ptr;
use std::sync::OnceLock;

use uvr_runtime_core::{CarrierHost, CarrierVmError, VaReserveMode};

use crate::abi::{PageGranule, align_up};
use crate::error::{CarrierOperation, OsOperation, XmemError};

const SC_PAGESIZE: i32 = 30;
const MFD_CLOEXEC: u32 = 0x0001;
const FALLOC_FL_KEEP_SIZE: i32 = 0x01;
const FALLOC_FL_PUNCH_HOLE: i32 = 0x02;

pub const PROT_NONE: i32 = 0x0;
pub const PROT_READ: i32 = 0x1;
pub const PROT_WRITE: i32 = 0x2;
pub const PROT_EXEC: i32 = 0x4;

const MAP_SHARED: i32 = 0x01;
const MAP_PRIVATE: i32 = 0x02;
const MAP_FIXED: i32 = 0x10;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_NORESERVE: i32 = 0x4000;
const MADV_DONTNEED: i32 = 4;
const EINTR: i32 = 4;

static HOST_PAGE_SIZE: OnceLock<u64> = OnceLock::new();

// SAFETY: Standard Linux x86_64 libc symbols linked by std; no safe std equivalents exist for memfd, fallocate, mmap, mprotect, madvise, or sysconf.
unsafe extern "C" {
    fn sysconf(name: i32) -> i64;
    fn memfd_create(name: *const i8, flags: u32) -> i32;
    fn ftruncate(fd: i32, length: i64) -> i32;
    fn fallocate(fd: i32, mode: i32, offset: i64, len: i64) -> i32;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaBacking {
    Carrier,
    Mmap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaReservation {
    pub raw_base: u64,
    pub raw_size: u64,
    pub aligned_base: u64,
    pub usable_size: u64,
    pub backing: VaBacking,
}

impl VaReservation {
    const fn exact(base: u64, size: u64, backing: VaBacking) -> Self {
        Self {
            raw_base: base,
            raw_size: size,
            aligned_base: base,
            usable_size: size,
            backing,
        }
    }
}

fn u64_to_usize(value: u64) -> Result<usize, XmemError> {
    usize::try_from(value).map_err(|_| XmemError::InvalidArgument)
}

fn u64_to_i64(value: u64) -> Result<i64, XmemError> {
    i64::try_from(value).map_err(|_| XmemError::InvalidArgument)
}

fn usize_to_u64(value: usize) -> Result<u64, XmemError> {
    u64::try_from(value).map_err(|_| XmemError::InvalidArgument)
}

fn addr_to_mut_ptr(addr: u64) -> Result<*mut c_void, XmemError> {
    Ok(ptr::with_exposed_provenance_mut(u64_to_usize(addr)?))
}

fn map_failed_ptr() -> *mut c_void {
    ptr::without_provenance_mut(usize::MAX)
}

fn os_err(operation: OsOperation) -> XmemError {
    XmemError::Os {
        operation,
        source: io::Error::last_os_error(),
    }
}

pub fn host_page_size() -> Result<u64, XmemError> {
    if let Some(&cached) = HOST_PAGE_SIZE.get() {
        return Ok(cached);
    }
    // SAFETY: `sysconf(_SC_PAGESIZE)` takes a valid POSIX constant and performs no pointer dereference; std has no page-size query.
    let raw = unsafe { sysconf(SC_PAGESIZE) };
    let Ok(size) = u64::try_from(raw) else {
        return Err(XmemError::InvalidHostPageSize { raw });
    };
    if size == 0 || !size.is_power_of_two() {
        return Err(XmemError::InvalidHostPageSize { raw });
    }
    Ok(*HOST_PAGE_SIZE.get_or_init(|| size))
}

pub fn create_memfd(name: &CStr, size: u64) -> Result<OwnedFd, XmemError> {
    let signed_size = u64_to_i64(size)?;
    // SAFETY: `name` is a valid NUL-terminated C string and `MFD_CLOEXEC` is a valid Linux memfd flag.
    let raw_fd = unsafe { memfd_create(name.as_ptr(), MFD_CLOEXEC) };
    if raw_fd < 0 {
        return Err(os_err(OsOperation::MemfdCreate));
    }
    // SAFETY: `memfd_create` returned a fresh owned file descriptor >= 0.
    let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    loop {
        // SAFETY: `raw_fd` is owned by `fd` and `signed_size` is a non-negative length.
        let rc = unsafe { ftruncate(raw_fd, signed_size) };
        if rc == 0 {
            return Ok(fd);
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(EINTR) {
            return Err(XmemError::Os {
                operation: OsOperation::Ftruncate,
                source: err,
            });
        }
    }
}

pub fn punch_hole(fd: RawFd, offset: u64, len: u64) -> Result<(), XmemError> {
    let off = u64_to_i64(offset)?;
    let length = u64_to_i64(len)?;
    loop {
        // SAFETY: `fd` is a valid memfd descriptor and `FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE` operates solely on the backing file range.
        let rc = unsafe { fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, off, length) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(EINTR) {
            return Err(XmemError::Os {
                operation: OsOperation::Fallocate,
                source: err,
            });
        }
    }
}

fn reserve_va_carrier(
    host: &dyn CarrierHost,
    preferred: Option<u64>,
    size: u64,
    mode: VaReserveMode,
) -> Result<Option<u64>, XmemError> {
    let len = u64_to_usize(size)?;
    match host.reserve_va(preferred.unwrap_or(0), len, mode) {
        Ok(base) => {
            if let Some(expected) = preferred
                && base != expected
            {
                if let Err(err) = host.release_va(base, len) {
                    eprintln!("uvr-hle-xmem: carrier VA mismatch cleanup failed: {err}");
                }
                return Err(XmemError::PreferredAddressUnavailable { address: expected });
            }
            Ok(Some(base))
        }
        Err(CarrierVmError::Unsupported) => Ok(None),
        Err(source) => Err(XmemError::Carrier {
            operation: CarrierOperation::ReserveVa,
            source,
        }),
    }
}

fn mmap_anonymous_none(preferred: Option<u64>, size: u64) -> Result<u64, XmemError> {
    let len = u64_to_usize(size)?;
    let hint = match preferred {
        Some(addr) => addr_to_mut_ptr(addr)?,
        None => ptr::null_mut(),
    };
    // SAFETY: Anonymous `PROT_NONE` reservation without `MAP_FIXED` never overwrites existing mappings; std provides no virtual memory reservation API.
    let ptr = unsafe {
        mmap(
            hint,
            len,
            PROT_NONE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
            -1,
            0,
        )
    };
    if ptr == map_failed_ptr() {
        return Err(os_err(OsOperation::Mmap));
    }
    let mapped = usize_to_u64(ptr.addr())?;
    if let Some(expected) = preferred
        && mapped != expected
    {
        // SAFETY: `ptr` and `len` were just returned by `mmap` above.
        if unsafe { munmap(ptr, len) } < 0 {
            return Err(os_err(OsOperation::Munmap));
        }
        return Err(XmemError::PreferredAddressUnavailable { address: expected });
    }
    Ok(mapped)
}

fn reserve_va_raw(
    carrier: Option<&dyn CarrierHost>,
    preferred: Option<u64>,
    size: u64,
) -> Result<(u64, VaBacking), XmemError> {
    if let Some(host) = carrier
        && let Some(base) = reserve_va_carrier(host, preferred, size, VaReserveMode::Standard)?
    {
        return Ok((base, VaBacking::Carrier));
    }
    Ok((mmap_anonymous_none(preferred, size)?, VaBacking::Mmap))
}

pub fn reserve_va_placeholder(
    carrier: Option<&dyn CarrierHost>,
    preferred: Option<u64>,
    size: u64,
) -> Result<VaReservation, XmemError> {
    if size == 0 {
        return Err(XmemError::InvalidArgument);
    }
    if let Some(host) = carrier
        && let Some(base) = reserve_va_carrier(host, preferred, size, VaReserveMode::Placeholder)?
    {
        return Ok(VaReservation::exact(base, size, VaBacking::Carrier));
    }
    let align = PageGranule::Size64KiB.bytes().max(host_page_size()?);
    reserve_va_aligned(None, preferred, size, align)
}

pub fn replace_va_placeholder(
    carrier: Option<&dyn CarrierHost>,
    base: u64,
    size: u64,
) -> Result<VaReservation, XmemError> {
    if base == 0 || size == 0 {
        return Err(XmemError::InvalidArgument);
    }
    if let Some(host) = carrier
        && let Some(mapped) =
            reserve_va_carrier(host, Some(base), size, VaReserveMode::ReplacePlaceholder)?
    {
        return Ok(VaReservation::exact(mapped, size, VaBacking::Carrier));
    }
    let ptr = addr_to_mut_ptr(base)?;
    let len = u64_to_usize(size)?;
    // SAFETY: Caller has verified `[base, base + size)` lies strictly inside a tracked placeholder VA reservation owned by `XMemArena`; `MAP_FIXED` replaces the subrange atomically with a `PROT_NONE` reservation.
    let mapped = unsafe {
        mmap(
            ptr,
            len,
            PROT_NONE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE,
            -1,
            0,
        )
    };
    if mapped == map_failed_ptr() {
        return Err(os_err(OsOperation::Mmap));
    }
    Ok(VaReservation::exact(base, size, VaBacking::Mmap))
}

fn try_unmap_unused(addr: u64, size: u64, label: &str) -> bool {
    if size == 0 {
        return true;
    }
    let (Ok(ptr), Ok(len)) = (addr_to_mut_ptr(addr), u64_to_usize(size)) else {
        return false;
    };
    // SAFETY: `[addr, addr + size)` is an unused prefix or suffix of the fresh anonymous `mmap` reservation we own.
    if unsafe { munmap(ptr, len) } == 0 {
        return true;
    }
    eprintln!(
        "uvr-hle-xmem: failed to trim VA {label}: {}",
        io::Error::last_os_error()
    );
    false
}

fn trim_mmap_reservation(
    raw_base: u64,
    raw_size: u64,
    aligned_base: u64,
    usable_size: u64,
) -> (u64, u64) {
    let raw_end = raw_base.saturating_add(raw_size);
    let prefix = aligned_base.saturating_sub(raw_base);
    let tracked_start = if try_unmap_unused(raw_base, prefix, "prefix") {
        aligned_base
    } else {
        raw_base
    };
    let suffix_start = aligned_base.saturating_add(usable_size);
    let suffix = raw_end.saturating_sub(suffix_start);
    let tracked_end = if try_unmap_unused(suffix_start, suffix, "suffix") {
        suffix_start
    } else {
        raw_end
    };
    (tracked_start, tracked_end.saturating_sub(tracked_start))
}

pub fn reserve_va_aligned(
    carrier: Option<&dyn CarrierHost>,
    preferred: Option<u64>,
    size: u64,
    align: u64,
) -> Result<VaReservation, XmemError> {
    if size == 0 || align == 0 || !align.is_power_of_two() {
        return Err(XmemError::InvalidArgument);
    }
    if let Some(addr) = preferred {
        if !addr.is_multiple_of(align) {
            return Err(XmemError::InvalidArgument);
        }
        let (raw_base, backing) = reserve_va_raw(carrier, Some(addr), size)?;
        return Ok(VaReservation::exact(raw_base, size, backing));
    }

    let (first_base, first_backing) = reserve_va_raw(carrier, None, size)?;
    if first_base.is_multiple_of(align) {
        return Ok(VaReservation::exact(first_base, size, first_backing));
    }
    release_va(carrier, first_base, size, first_backing)?;

    let over_size = size.checked_add(align).ok_or(XmemError::OutOfMemory)?;
    let (raw_base, backing) = reserve_va_raw(carrier, None, over_size)?;
    let Some(aligned_base) = align_up(raw_base, align) else {
        release_va(carrier, raw_base, over_size, backing)?;
        return Err(XmemError::OutOfMemory);
    };
    if backing == VaBacking::Mmap {
        let (tracked_base, tracked_size) =
            trim_mmap_reservation(raw_base, over_size, aligned_base, size);
        return Ok(VaReservation {
            raw_base: tracked_base,
            raw_size: tracked_size,
            aligned_base,
            usable_size: size,
            backing,
        });
    }
    Ok(VaReservation {
        raw_base,
        raw_size: over_size,
        aligned_base,
        usable_size: size,
        backing,
    })
}

pub fn allocate_heap_va(
    carrier: Option<&dyn CarrierHost>,
    size: u64,
    align: u64,
    zero_init: bool,
) -> Result<VaReservation, XmemError> {
    let reservation = reserve_va_aligned(carrier, None, size, align)?;
    if let Err(err) = map_anonymous_fixed(reservation.aligned_base, size, PROT_READ | PROT_WRITE) {
        if let Err(cleanup_err) = release_va(
            carrier,
            reservation.raw_base,
            reservation.raw_size,
            reservation.backing,
        ) {
            eprintln!("uvr-hle-xmem: heap alloc cleanup failed: {cleanup_err}");
        }
        return Err(err);
    }
    if zero_init {
        let ptr = addr_to_mut_ptr(reservation.aligned_base)?;
        let len = u64_to_usize(size)?;
        // SAFETY: `[reservation.aligned_base, reservation.aligned_base + size)` was just mapped `PROT_READ | PROT_WRITE` above and is exclusively owned before being exposed.
        unsafe { ptr::write_bytes(ptr.cast::<u8>(), 0, len) };
    }
    Ok(reservation)
}

pub fn release_va(
    carrier: Option<&dyn CarrierHost>,
    raw_base: u64,
    raw_size: u64,
    backing: VaBacking,
) -> Result<(), XmemError> {
    let len = u64_to_usize(raw_size)?;
    if backing == VaBacking::Carrier
        && let Some(host) = carrier
    {
        match host.release_va(raw_base, len) {
            Ok(()) => return Ok(()),
            Err(CarrierVmError::Unsupported) => {}
            Err(source) => {
                return Err(XmemError::Carrier {
                    operation: CarrierOperation::ReleaseVa,
                    source,
                });
            }
        }
    }
    let base = addr_to_mut_ptr(raw_base)?;
    // SAFETY: `[raw_base, raw_base + raw_size)` is an owned virtual reservation.
    if unsafe { munmap(base, len) } < 0 {
        return Err(os_err(OsOperation::Munmap));
    }
    Ok(())
}

pub fn map_anonymous_fixed(addr: u64, size: u64, prot: i32) -> Result<(), XmemError> {
    let ptr = addr_to_mut_ptr(addr)?;
    let len = u64_to_usize(size)?;
    // SAFETY: Caller has validated `[addr, addr + size)` lies strictly inside an owned `VaReservation`; `MAP_FIXED` atomically replaces the subrange mapping.
    let mapped = unsafe {
        mmap(
            ptr,
            len,
            prot,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
            -1,
            0,
        )
    };
    if mapped == map_failed_ptr() {
        return Err(os_err(OsOperation::Mmap));
    }
    Ok(())
}

pub fn map_shared_fixed(
    addr: u64,
    size: u64,
    prot: i32,
    fd: RawFd,
    offset: u64,
) -> Result<(), XmemError> {
    let ptr = addr_to_mut_ptr(addr)?;
    let len = u64_to_usize(size)?;
    let off = u64_to_i64(offset)?;
    // SAFETY: Caller has validated `[addr, addr + size)` lies strictly inside an owned `VaReservation` and `[offset, offset + size)` lies inside the open memfd `fd`.
    let mapped = unsafe { mmap(ptr, len, prot, MAP_SHARED | MAP_FIXED, fd, off) };
    if mapped == map_failed_ptr() {
        return Err(os_err(OsOperation::Mmap));
    }
    Ok(())
}

pub fn protect_va(addr: u64, size: u64, prot: i32) -> Result<(), XmemError> {
    let ptr = addr_to_mut_ptr(addr)?;
    let len = u64_to_usize(size)?;
    // SAFETY: Caller has validated `[addr, addr + size)` lies inside an owned `VaReservation` and is page-aligned.
    if unsafe { mprotect(ptr, len, prot) } < 0 {
        return Err(os_err(OsOperation::Mprotect));
    }
    Ok(())
}

pub fn discard_va(addr: u64, size: u64) -> Result<(), XmemError> {
    let ptr = addr_to_mut_ptr(addr)?;
    let len = u64_to_usize(size)?;
    // SAFETY: Caller has validated `[addr, addr + size)` lies inside an owned `VaReservation` and is page-aligned; `MADV_DONTNEED` resets anonymous pages cleanly.
    if unsafe { madvise(ptr, len, MADV_DONTNEED) } < 0 {
        return Err(os_err(OsOperation::Madvise));
    }
    Ok(())
}
