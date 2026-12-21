// SPDX-License-Identifier: MIT

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("uvr-hle-input requires x86_64 Linux");

use std::ffi::c_ulong;
use std::io;
use std::mem::size_of;
use std::os::fd::RawFd;

pub(crate) const KEY_MAX: usize = 0x2FF;
pub(crate) const KEY_BIT_BYTES: usize = (KEY_MAX / 8) + 1;

const EINTR: i32 = 4;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;
const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = 8;
const IOC_SIZESHIFT: u32 = 16;
const IOC_DIRSHIFT: u32 = 30;

pub(crate) const fn linux_ior(ioc_type: u8, nr: u8, size: u32) -> u64 {
    ((IOC_READ as u64) << IOC_DIRSHIFT)
        | ((ioc_type as u64) << IOC_TYPESHIFT)
        | ((nr as u64) << IOC_NRSHIFT)
        | ((size as u64) << IOC_SIZESHIFT)
}

pub(crate) const fn linux_iow(ioc_type: u8, nr: u8, size: u32) -> u64 {
    ((IOC_WRITE as u64) << IOC_DIRSHIFT)
        | ((ioc_type as u64) << IOC_TYPESHIFT)
        | ((nr as u64) << IOC_NRSHIFT)
        | ((size as u64) << IOC_SIZESHIFT)
}

const fn eviocgid() -> u64 {
    linux_ior(b'E', 0x02, 8)
}

const fn eviocgkey(size: u32) -> u64 {
    linux_ior(b'E', 0x18, size)
}

const fn eviocgabs(abs_code: u8) -> u64 {
    linux_ior(b'E', 0x40 + abs_code, 24)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InputId {
    pub(crate) bustype: u16,
    pub(crate) vendor: u16,
    pub(crate) product: u16,
    pub(crate) version: u16,
}

const _: () = assert!(size_of::<InputId>() == 8);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InputAbsInfo {
    pub(crate) value: i32,
    pub(crate) minimum: i32,
    pub(crate) maximum: i32,
    pub(crate) fuzz: i32,
    pub(crate) flat: i32,
    pub(crate) resolution: i32,
}

const _: () = assert!(size_of::<InputAbsInfo>() == 24);

// SAFETY: Standard Linux x86_64 libc `ioctl` linked by std; no safe std API exposes Linux evdev
// `EVIOCGID` / `EVIOCGABS` / `EVIOCGKEY` device queries.
unsafe extern "C" {
    fn ioctl(fd: i32, request: c_ulong, ...) -> i32;
}

/// # Safety
/// `fd` must be an open file descriptor and `ptr` must point to valid memory matching the size
/// and direction encoded in `request`.
pub(crate) unsafe fn ioctl_ptr(fd: RawFd, request: u64, ptr: *mut u8) -> io::Result<()> {
    loop {
        // SAFETY: Caller guarantees `fd`, `request`, and `ptr` satisfy the Linux evdev ioctl
        // contract; raw `ioctl` is unavoidable because std does not wrap evdev UAPI ioctls.
        let rc = unsafe { ioctl(fd, request, ptr) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return Ok(());
    }
}

/// # Safety
/// `fd` must be an open file descriptor and `request` must expect a single integer value argument.
pub(crate) unsafe fn ioctl_int(fd: RawFd, request: u64, value: c_ulong) -> io::Result<()> {
    loop {
        // SAFETY: Caller guarantees `fd` and `request` expect a single `c_ulong` argument;
        // raw `ioctl` is unavoidable because std does not wrap evdev UAPI ioctls.
        let rc = unsafe { ioctl(fd, request, value) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(err);
        }
        return Ok(());
    }
}

pub(crate) fn query_device_id(fd: RawFd) -> io::Result<InputId> {
    let mut id = InputId {
        bustype: 0,
        vendor: 0,
        product: 0,
        version: 0,
    };
    // SAFETY: `id` is valid writable `repr(C)` `InputId` storage matching `EVIOCGID` (8 bytes);
    // raw `ioctl` is unavoidable because std does not expose Linux evdev ioctls.
    unsafe { ioctl_ptr(fd, eviocgid(), (&raw mut id).cast::<u8>()) }?;
    Ok(id)
}

pub(crate) fn query_key_state(fd: RawFd) -> io::Result<[u8; KEY_BIT_BYTES]> {
    let mut buf = [0u8; KEY_BIT_BYTES];
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "key bitmask size overflow"))?;
    // SAFETY: `buf` is valid writable memory of exact byte length `len` matching `EVIOCGKEY(len)`.
    unsafe { ioctl_ptr(fd, eviocgkey(len), buf.as_mut_ptr()) }?;
    Ok(buf)
}

pub(crate) fn query_abs_info(fd: RawFd, code: u16) -> io::Result<InputAbsInfo> {
    let code_u8 = u8::try_from(code)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "abs code out of u8 range"))?;
    let mut info = InputAbsInfo {
        value: 0,
        minimum: 0,
        maximum: 0,
        fuzz: 0,
        flat: 0,
        resolution: 0,
    };
    // SAFETY: `info` is valid writable `repr(C)` `InputAbsInfo` storage matching `EVIOCGABS` (24 bytes).
    unsafe { ioctl_ptr(fd, eviocgabs(code_u8), (&raw mut info).cast::<u8>()) }?;
    Ok(info)
}
