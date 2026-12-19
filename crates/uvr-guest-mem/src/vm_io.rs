// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::ffi::{c_int, c_ulong, c_void};
#[cfg(target_os = "linux")]
use std::io;
#[cfg(target_os = "linux")]
use std::ptr;

use crate::error::GuestMemError;

#[cfg(target_os = "linux")]
#[repr(C)]
struct IoVec {
    iov_base: *mut c_void,
    iov_len: usize,
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn getpid() -> c_int;
    fn process_vm_readv(
        pid: c_int,
        local_iov: *const IoVec,
        liovcnt: c_ulong,
        remote_iov: *const IoVec,
        riovcnt: c_ulong,
        flags: c_ulong,
    ) -> isize;
    fn process_vm_writev(
        pid: c_int,
        local_iov: *const IoVec,
        liovcnt: c_ulong,
        remote_iov: *const IoVec,
        riovcnt: c_ulong,
        flags: c_ulong,
    ) -> isize;
}

#[cfg(target_os = "linux")]
const EINTR: i32 = 4;
#[cfg(target_os = "linux")]
const EFAULT: i32 = 14;
#[cfg(target_os = "linux")]
const EINVAL: i32 = 22;

#[cfg(target_os = "linux")]
pub(crate) const fn map_process_vm_readv_errno(errno: i32) -> GuestMemError {
    match errno {
        EFAULT | EINVAL => GuestMemError::UnreadableMemory,
        _ => GuestMemError::SyscallFailed { errno },
    }
}

#[cfg(target_os = "linux")]
pub(crate) const fn map_process_vm_writev_errno(errno: i32) -> GuestMemError {
    match errno {
        EFAULT => GuestMemError::UnwritableMemory,
        _ => GuestMemError::SyscallFailed { errno },
    }
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
enum VmTransferDirection {
    Read,
    Write,
}

/// # Safety
///
/// For `VmTransferDirection::Read`, `local_base` must point to `total_len` writable bytes.
/// For `VmTransferDirection::Write`, `local_base` must point to `total_len` readable bytes.
#[cfg(target_os = "linux")]
unsafe fn process_vm_transfer(
    remote_raw: usize,
    local_base: *mut u8,
    total_len: usize,
    direction: VmTransferDirection,
) -> Result<usize, GuestMemError> {
    // SAFETY: `getpid` is always safe to call and returns the current process identifier.
    let pid = unsafe { getpid() };
    let mut cursor = 0usize;
    while cursor < total_len {
        let remaining = total_len - cursor;
        let remote_addr = remote_raw
            .checked_add(cursor)
            .ok_or(GuestMemError::AddressOverflow)?;
        // SAFETY: `cursor < total_len` and caller guarantees `local_base` is valid for `total_len` bytes.
        let local_ptr = unsafe { local_base.add(cursor) }.cast::<c_void>();
        let local_iov = IoVec {
            iov_base: local_ptr,
            iov_len: remaining,
        };
        let remote_iov = IoVec {
            iov_base: ptr::with_exposed_provenance_mut::<c_void>(remote_addr),
            iov_len: remaining,
        };
        let transferred = match direction {
            VmTransferDirection::Read => {
                // SAFETY: Unavoidable to read potentially unmapped or `PROT_NONE` guest memory without raising `SIGSEGV`; caller guarantees `local_iov` points to `remaining` writable bytes and the kernel validates `remote_iov` before copying.
                unsafe {
                    process_vm_readv(pid, &raw const local_iov, 1, &raw const remote_iov, 1, 0)
                }
            }
            VmTransferDirection::Write => {
                // SAFETY: Unavoidable to write potentially unmapped or read-only guest memory without raising `SIGSEGV`; caller guarantees `local_iov` points to `remaining` readable bytes that `process_vm_writev` only reads, and the kernel validates `remote_iov` before writing.
                unsafe {
                    process_vm_writev(pid, &raw const local_iov, 1, &raw const remote_iov, 1, 0)
                }
            }
        };
        if transferred < 0 {
            let err = io::Error::last_os_error();
            let errno = err.raw_os_error().unwrap_or(0);
            if errno == EINTR || err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return match direction {
                VmTransferDirection::Read => match map_process_vm_readv_errno(errno) {
                    GuestMemError::UnreadableMemory if cursor > 0 => Ok(cursor),
                    mapped => Err(mapped),
                },
                VmTransferDirection::Write => Err(map_process_vm_writev_errno(errno)),
            };
        }
        let short_err = match direction {
            VmTransferDirection::Read => GuestMemError::UnreadableMemory,
            VmTransferDirection::Write => GuestMemError::UnwritableMemory,
        };
        let Ok(copied) = usize::try_from(transferred) else {
            return if matches!(direction, VmTransferDirection::Read) && cursor > 0 {
                Ok(cursor)
            } else {
                Err(short_err)
            };
        };
        if copied == 0 || copied > remaining {
            return if matches!(direction, VmTransferDirection::Read) && cursor > 0 {
                Ok(cursor)
            } else {
                Err(short_err)
            };
        }
        cursor += copied;
    }
    Ok(cursor)
}

#[cfg(target_os = "linux")]
#[must_use]
pub fn os_page_size() -> usize {
    rustix::param::page_size()
}

#[cfg(not(target_os = "linux"))]
#[must_use]
pub fn os_page_size() -> usize {
    4096
}

#[cfg(target_os = "linux")]
pub(crate) fn try_read_prefix_raw(raw: usize, out: &mut [u8]) -> Result<usize, GuestMemError> {
    // SAFETY: `out.as_mut_ptr()` points to `out.len()` writable bytes for this call.
    unsafe { process_vm_transfer(raw, out.as_mut_ptr(), out.len(), VmTransferDirection::Read) }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn try_read_prefix_raw(_raw: usize, _out: &mut [u8]) -> Result<usize, GuestMemError> {
    Err(GuestMemError::UnreadableMemory)
}

#[cfg(target_os = "linux")]
pub(crate) fn try_write_all_raw(raw: usize, bytes: &[u8]) -> Result<(), GuestMemError> {
    // SAFETY: `bytes.as_ptr()` points to `bytes.len()` readable bytes for this call.
    let written = unsafe {
        process_vm_transfer(
            raw,
            bytes.as_ptr().cast_mut(),
            bytes.len(),
            VmTransferDirection::Write,
        )
    }?;
    if written != bytes.len() {
        return Err(GuestMemError::UnwritableMemory);
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn try_write_all_raw(_raw: usize, _bytes: &[u8]) -> Result<(), GuestMemError> {
    Err(GuestMemError::UnwritableMemory)
}
