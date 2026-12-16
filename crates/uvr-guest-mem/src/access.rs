// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::ffi::{c_int, c_ulong, c_void};
#[cfg(target_os = "linux")]
use std::io;
use std::mem::{align_of, size_of};
use std::ptr;
use std::slice;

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
}

#[must_use]
pub const fn arg_u32(val: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = val.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

#[must_use]
pub fn arg_u32_at(args: &[u64], idx: usize) -> Option<u32> {
    args.get(idx).copied().map(arg_u32)
}

pub fn validate_ptr_alignment<T>(addr: u64) -> Result<usize, GuestMemError> {
    if addr == 0 {
        return Err(GuestMemError::NullPointer);
    }
    let raw = usize::try_from(addr).map_err(|_| GuestMemError::AddressOverflow)?;
    let align = align_of::<T>();
    if !raw.is_multiple_of(align) {
        return Err(GuestMemError::UnalignedPointer { alignment: align });
    }
    if raw.checked_add(size_of::<T>()).is_none() {
        return Err(GuestMemError::AddressOverflow);
    }
    Ok(raw)
}

pub fn validate_range(addr: u64, byte_len: usize) -> Result<usize, GuestMemError> {
    let max_slice = usize::try_from(isize::MAX).map_err(|_| GuestMemError::BufferTooLarge)?;
    if byte_len > max_slice {
        return Err(GuestMemError::BufferTooLarge);
    }
    if byte_len == 0 {
        return Ok(0);
    }
    if addr == 0 {
        return Err(GuestMemError::NullPointer);
    }
    let start = usize::try_from(addr).map_err(|_| GuestMemError::AddressOverflow)?;
    if start.checked_add(byte_len).is_none() {
        return Err(GuestMemError::AddressOverflow);
    }
    Ok(start)
}

/// # Safety
///
/// `addr` must be a non-null, properly aligned pointer to an initialized `T` readable for this call.
pub unsafe fn read_aligned<T: Copy>(addr: u64) -> Result<T, GuestMemError> {
    let raw = validate_ptr_alignment::<T>(addr)?;
    let ptr = ptr::with_exposed_provenance::<T>(raw);
    // SAFETY: Unavoidable across the C/COM FFI boundary because guest pointers arrive as raw integer addresses; non-null, alignment, and non-overflowing bounds were verified above and the caller guarantees an initialized readable `T`.
    Ok(unsafe { ptr::read(ptr) })
}

/// # Safety
///
/// `addr` must be a non-null, properly aligned pointer to writable `T` storage owned by the caller for this call.
pub unsafe fn write_aligned<T: Copy>(addr: u64, value: T) -> Result<(), GuestMemError> {
    let raw = validate_ptr_alignment::<T>(addr)?;
    let ptr = ptr::with_exposed_provenance_mut::<T>(raw);
    // SAFETY: Unavoidable across the C/COM FFI boundary because guest output pointers arrive as raw integer addresses; non-null, alignment, and non-overflowing bounds were verified above and the caller guarantees writable `T` storage.
    unsafe { ptr::write(ptr, value) };
    Ok(())
}

/// # Safety
///
/// `addr` must point to at least `size_of::<T>()` readable bytes valid for this call.
pub unsafe fn read_unaligned<T: Copy>(addr: u64) -> Result<T, GuestMemError> {
    if addr == 0 {
        return Err(GuestMemError::NullPointer);
    }
    let raw = usize::try_from(addr).map_err(|_| GuestMemError::AddressOverflow)?;
    if raw.checked_add(size_of::<T>()).is_none() {
        return Err(GuestMemError::AddressOverflow);
    }
    let ptr = ptr::with_exposed_provenance::<T>(raw);
    // SAFETY: Unavoidable across the C/COM FFI boundary because packed or unaligned guest structures arrive as raw integer addresses; non-null and non-overflowing bounds were verified above and the caller guarantees `size_of::<T>()` readable bytes.
    Ok(unsafe { ptr::read_unaligned(ptr) })
}

/// # Safety
///
/// `addr` must point to at least `size_of::<T>()` writable bytes owned by the caller for this call.
pub unsafe fn write_unaligned<T: Copy>(addr: u64, value: T) -> Result<(), GuestMemError> {
    if addr == 0 {
        return Err(GuestMemError::NullPointer);
    }
    let raw = usize::try_from(addr).map_err(|_| GuestMemError::AddressOverflow)?;
    if raw.checked_add(size_of::<T>()).is_none() {
        return Err(GuestMemError::AddressOverflow);
    }
    let ptr = ptr::with_exposed_provenance_mut::<T>(raw);
    // SAFETY: Unavoidable across the C/COM FFI boundary because packed or unaligned guest output structures arrive as raw integer addresses; non-null and non-overflowing bounds were verified above and the caller guarantees `size_of::<T>()` writable bytes.
    unsafe { ptr::write_unaligned(ptr, value) };
    Ok(())
}

/// # Safety
///
/// `addr` must point to at least 4 readable bytes.
pub unsafe fn read_u32(addr: u64) -> Result<u32, GuestMemError> {
    // SAFETY: Caller guarantees 4 readable bytes at `addr`.
    unsafe { read_unaligned::<u32>(addr) }
}

/// # Safety
///
/// `addr` must point to at least 4 writable bytes.
pub unsafe fn write_u32(addr: u64, value: u32) -> Result<(), GuestMemError> {
    // SAFETY: Caller guarantees 4 writable bytes at `addr`.
    unsafe { write_unaligned::<u32>(addr, value) }
}

/// # Safety
///
/// `addr` must point to at least 8 readable bytes.
pub unsafe fn read_u64(addr: u64) -> Result<u64, GuestMemError> {
    // SAFETY: Caller guarantees 8 readable bytes at `addr`.
    unsafe { read_unaligned::<u64>(addr) }
}

/// # Safety
///
/// `addr` must point to at least 8 writable bytes.
pub unsafe fn write_u64(addr: u64, value: u64) -> Result<(), GuestMemError> {
    // SAFETY: Caller guarantees 8 writable bytes at `addr`.
    unsafe { write_unaligned::<u64>(addr, value) }
}

/// # Safety
///
/// `addr` must point to at least 4 readable bytes representing a little-endian `f32`.
pub unsafe fn read_f32(addr: u64) -> Result<f32, GuestMemError> {
    // SAFETY: Caller guarantees 4 readable bytes at `addr`.
    let bytes = unsafe { read_bytes::<4>(addr) }?;
    Ok(f32::from_le_bytes(bytes))
}

/// # Safety
///
/// `addr` must point to at least 4 writable bytes owned by the caller for this call.
pub unsafe fn write_f32(addr: u64, value: f32) -> Result<(), GuestMemError> {
    let bytes = value.to_le_bytes();
    // SAFETY: Caller guarantees 4 writable bytes at `addr`.
    unsafe { write_bytes::<4>(addr, &bytes) }
}

/// # Safety
///
/// `addr` must be a non-null pointer to at least `N` initialized readable bytes for this call.
pub unsafe fn read_bytes<const N: usize>(addr: u64) -> Result<[u8; N], GuestMemError> {
    if addr == 0 {
        return Err(GuestMemError::NullPointer);
    }
    let raw = validate_range(addr, N)?;
    let mut out = [0u8; N];
    if N > 0 {
        let src = ptr::with_exposed_provenance::<u8>(raw);
        // SAFETY: Unavoidable across the C/COM FFI boundary for packed guest structs; non-null and non-overflowing bounds were verified above and the caller guarantees `N` readable bytes.
        unsafe { ptr::copy_nonoverlapping(src, out.as_mut_ptr(), N) };
    }
    Ok(out)
}

/// # Safety
///
/// `addr` must be a non-null pointer to at least `N` writable bytes owned by the caller for this call.
pub unsafe fn write_bytes<const N: usize>(addr: u64, bytes: &[u8; N]) -> Result<(), GuestMemError> {
    if addr == 0 {
        return Err(GuestMemError::NullPointer);
    }
    let raw = validate_range(addr, N)?;
    if N > 0 {
        let dst = ptr::with_exposed_provenance_mut::<u8>(raw);
        // SAFETY: Unavoidable across the C/COM FFI boundary for packed guest structs; non-null and non-overflowing bounds were verified above and the caller guarantees `N` writable bytes.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, N) };
    }
    Ok(())
}

/// # Safety
///
/// When `len > 0`, `addr` must point to at least `len` readable bytes valid for this call.
pub unsafe fn read_slice(addr: u64, len: usize) -> Result<Vec<u8>, GuestMemError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let raw = validate_range(addr, len)?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| GuestMemError::AllocationFailed)?;
    let src = ptr::with_exposed_provenance::<u8>(raw);
    // SAFETY: Unavoidable across the C/COM FFI boundary; non-null, `isize::MAX`, and non-overflowing bounds were verified above and the caller guarantees `len` readable bytes at `src`.
    let bytes = unsafe { slice::from_raw_parts(src, len) };
    out.extend_from_slice(bytes);
    Ok(out)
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
fn try_read_prefix_raw(raw: usize, out: &mut [u8]) -> Result<usize, GuestMemError> {
    // SAFETY: `getpid` is always safe to call and returns the current process identifier.
    let pid = unsafe { getpid() };
    let mut cursor = 0usize;
    while cursor < out.len() {
        let remaining = out.len() - cursor;
        let remote_addr = raw
            .checked_add(cursor)
            .ok_or(GuestMemError::AddressOverflow)?;
        let local_iov = IoVec {
            iov_base: out[cursor..].as_mut_ptr().cast::<c_void>(),
            iov_len: remaining,
        };
        let remote_iov = IoVec {
            iov_base: ptr::with_exposed_provenance_mut::<c_void>(remote_addr),
            iov_len: remaining,
        };
        // SAFETY: Unavoidable to read potentially unmapped or `PROT_NONE` guest memory without raising `SIGSEGV`; `local_iov` points to `remaining` writable bytes inside `out` and the kernel validates `remote_iov` before copying.
        let transferred =
            unsafe { process_vm_readv(pid, &raw const local_iov, 1, &raw const remote_iov, 1, 0) };
        if transferred < 0 {
            let err = io::Error::last_os_error();
            let errno = err.raw_os_error().unwrap_or(0);
            if errno == EINTR || err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return match map_process_vm_readv_errno(errno) {
                GuestMemError::UnreadableMemory if cursor > 0 => Ok(cursor),
                mapped => Err(mapped),
            };
        }
        let Ok(read_bytes) = usize::try_from(transferred) else {
            return if cursor > 0 {
                Ok(cursor)
            } else {
                Err(GuestMemError::UnreadableMemory)
            };
        };
        if read_bytes == 0 || read_bytes > remaining {
            return if cursor > 0 {
                Ok(cursor)
            } else {
                Err(GuestMemError::UnreadableMemory)
            };
        }
        cursor += read_bytes;
    }
    Ok(cursor)
}

#[cfg(not(target_os = "linux"))]
fn try_read_prefix_raw(raw: usize, out: &mut [u8]) -> Result<usize, GuestMemError> {
    if raw == 0 || out.is_empty() {
        return Err(GuestMemError::NullPointer);
    }
    Err(GuestMemError::UnreadableMemory)
}

/// # Safety
///
/// When `!out.is_empty()`, `addr` must target guest memory in the current process (not arbitrary
/// host memory or MMIO with read side effects), `[addr, addr + out.len())` must not overlap `out`,
/// and any readable bytes in that range must not be concurrently mutated without synchronization.
/// Pages in the range need not be mapped or readable.
pub unsafe fn try_read_into_partial(addr: u64, out: &mut [u8]) -> Result<usize, GuestMemError> {
    if out.is_empty() {
        return Ok(0);
    }
    let raw = validate_range(addr, out.len())?;
    try_read_prefix_raw(raw, out)
}

/// # Safety
///
/// When `!out.is_empty()`, `addr` must target guest memory in the current process (not arbitrary
/// host memory or MMIO with read side effects), `[addr, addr + out.len())` must not overlap `out`,
/// and any readable bytes in that range must not be concurrently mutated without synchronization.
/// Pages in the range need not be mapped or readable.
pub unsafe fn try_read_into(addr: u64, out: &mut [u8]) -> Result<(), GuestMemError> {
    if out.is_empty() {
        return Ok(());
    }
    let raw = validate_range(addr, out.len())?;
    if try_read_prefix_raw(raw, out)? != out.len() {
        return Err(GuestMemError::UnreadableMemory);
    }
    Ok(())
}

/// # Safety
///
/// When `len > 0`, `addr` must target guest memory in the current process (not arbitrary host
/// memory or MMIO with read side effects) and any readable bytes in `[addr, addr + len)` must not
/// be concurrently mutated without synchronization. Pages in the range need not be mapped or
/// readable.
pub unsafe fn try_read_slice(addr: u64, len: usize) -> Result<Vec<u8>, GuestMemError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let raw = validate_range(addr, len)?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| GuestMemError::AllocationFailed)?;
    out.resize(len, 0);
    if try_read_prefix_raw(raw, &mut out)? != len {
        return Err(GuestMemError::UnreadableMemory);
    }
    Ok(out)
}

/// # Safety
///
/// When `!bytes.is_empty()`, `addr` must point to at least `bytes.len()` writable bytes owned by the caller for this call.
pub unsafe fn write_slice(addr: u64, bytes: &[u8]) -> Result<(), GuestMemError> {
    if bytes.is_empty() {
        return Ok(());
    }
    let raw = validate_range(addr, bytes.len())?;
    let dst = ptr::with_exposed_provenance_mut::<u8>(raw);
    // SAFETY: Unavoidable across the C/COM FFI boundary; non-null, `isize::MAX`, and non-overflowing bounds were verified above and the caller guarantees `bytes.len()` writable non-overlapping bytes at `dst`.
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
    Ok(())
}

/// # Safety
///
/// When `count > 0`, `addr` must be a non-null, 8-byte aligned pointer to at least `count` initialized `u64` elements readable for this call.
pub unsafe fn read_u64_slice(addr: u64, count: usize) -> Result<Vec<u64>, GuestMemError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let raw = validate_ptr_alignment::<u64>(addr)?;
    let byte_len = count
        .checked_mul(size_of::<u64>())
        .ok_or(GuestMemError::SizeOverflow)?;
    let validated_start = validate_range(addr, byte_len)?;
    debug_assert_eq!(raw, validated_start);
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| GuestMemError::AllocationFailed)?;
    let ptr = ptr::with_exposed_provenance::<u64>(raw);
    // SAFETY: Non-null, 8-byte alignment, `isize::MAX`, and non-overflowing bounds were verified above, and the caller guarantees `count` initialized `u64` values are readable.
    let values = unsafe { slice::from_raw_parts(ptr, count) };
    out.extend_from_slice(values);
    Ok(out)
}

/// # Safety
///
/// When `!values.is_empty()`, `addr` must be a non-null, 8-byte aligned pointer to at least `values.len()` writable `u64` slots for this call.
pub unsafe fn write_u64_slice(addr: u64, values: &[u64]) -> Result<(), GuestMemError> {
    if values.is_empty() {
        return Ok(());
    }
    let raw = validate_ptr_alignment::<u64>(addr)?;
    let byte_len = values
        .len()
        .checked_mul(size_of::<u64>())
        .ok_or(GuestMemError::SizeOverflow)?;
    let validated_start = validate_range(addr, byte_len)?;
    debug_assert_eq!(raw, validated_start);
    let ptr = ptr::with_exposed_provenance_mut::<u64>(raw);
    // SAFETY: Non-null, 8-byte alignment, `isize::MAX`, and non-overflowing bounds were verified above, and the caller guarantees `values.len()` writable `u64` slots.
    unsafe { ptr::copy_nonoverlapping(values.as_ptr(), ptr, values.len()) };
    Ok(())
}

/// # Safety
///
/// `addr` must be a non-null pointer to `count` initialized little-endian `f32` values readable for this call.
pub unsafe fn read_f32_slice(addr: u64, count: usize) -> Result<Vec<f32>, GuestMemError> {
    if addr == 0 {
        return Err(GuestMemError::NullPointer);
    }
    let byte_len = count
        .checked_mul(size_of::<f32>())
        .ok_or(GuestMemError::SizeOverflow)?;
    let base = validate_range(addr, byte_len)?;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| GuestMemError::AllocationFailed)?;
    for idx in 0..count {
        let elem_raw = base
            .checked_add(idx * size_of::<f32>())
            .ok_or(GuestMemError::AddressOverflow)?;
        let elem_addr = u64::try_from(elem_raw).map_err(|_| GuestMemError::AddressOverflow)?;
        // SAFETY: Non-null and total `byte_len = count * 4` bounds were verified above; caller guarantees `count` readable `f32` values.
        let value = unsafe { read_f32(elem_addr) }?;
        out.push(value);
    }
    Ok(out)
}

/// # Safety
///
/// `addr` must be a non-null pointer to writable storage for `values.len()` little-endian `f32` values.
pub unsafe fn write_f32_slice(addr: u64, values: &[f32]) -> Result<(), GuestMemError> {
    if addr == 0 {
        return Err(GuestMemError::NullPointer);
    }
    let byte_len = values
        .len()
        .checked_mul(size_of::<f32>())
        .ok_or(GuestMemError::SizeOverflow)?;
    let base = validate_range(addr, byte_len)?;
    for (idx, &val) in values.iter().enumerate() {
        let elem_raw = base
            .checked_add(idx * size_of::<f32>())
            .ok_or(GuestMemError::AddressOverflow)?;
        let elem_addr = u64::try_from(elem_raw).map_err(|_| GuestMemError::AddressOverflow)?;
        // SAFETY: Non-null and total `byte_len = values.len() * 4` bounds were verified above; caller guarantees writable storage for `values.len()` `f32` values.
        unsafe { write_f32(elem_addr, val) }?;
    }
    Ok(())
}

/// # Safety
///
/// When `len > 0`, `src` must point to at least `len` readable bytes and `dst` must point to at least `len` exclusively writable bytes that do not overlap `src`.
pub unsafe fn copy_nonoverlapping(dst: u64, src: u64, len: usize) -> Result<(), GuestMemError> {
    if len == 0 {
        return Ok(());
    }
    let dst_raw = validate_range(dst, len)?;
    let src_raw = validate_range(src, len)?;
    let dst_end = dst_raw
        .checked_add(len)
        .ok_or(GuestMemError::AddressOverflow)?;
    let src_end = src_raw
        .checked_add(len)
        .ok_or(GuestMemError::AddressOverflow)?;
    if !(dst_end <= src_raw || src_end <= dst_raw) {
        return Err(GuestMemError::AddressOverflow);
    }
    let dst_ptr = ptr::with_exposed_provenance_mut::<u8>(dst_raw);
    let src_ptr = ptr::with_exposed_provenance::<u8>(src_raw);
    // SAFETY: Non-null, `isize::MAX`, non-overflowing bounds, and disjointness were verified above; caller guarantees readable/writable memory.
    unsafe { ptr::copy_nonoverlapping(src_ptr, dst_ptr, len) };
    Ok(())
}
