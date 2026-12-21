// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicU8, Ordering};

use uvr_guest_mem::{GuestMemError, try_read_into_partial};

use crate::error::{OsOperation, XmemError};
use crate::sys::{VaReservation, host_page_size};

const MADV_FREE: i32 = 8;
const PAGEMAP_PRESENT_BIT: u64 = 1 << 63;

unsafe extern "C" {
    fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
}

fn validate_reservation_subrange(
    reservation: &VaReservation,
    addr: u64,
    size: u64,
    page_size: u64,
) -> Result<(), XmemError> {
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(XmemError::InvalidArgument);
    }
    let res_end = reservation
        .aligned_base
        .checked_add(reservation.usable_size)
        .ok_or(XmemError::InvalidAddress { address: addr })?;
    let end = addr
        .checked_add(size)
        .ok_or(XmemError::InvalidAddress { address: addr })?;
    if size == 0
        || addr < reservation.aligned_base
        || end > res_end
        || !addr.is_multiple_of(page_size)
        || !size.is_multiple_of(page_size)
    {
        return Err(XmemError::InvalidAddress { address: addr });
    }
    Ok(())
}

pub fn advise_free_va(reservation: &VaReservation, addr: u64, size: u64) -> Result<(), XmemError> {
    let page_size = host_page_size()?;
    validate_reservation_subrange(reservation, addr, size, page_size)?;
    let ptr = usize::try_from(addr).map_err(|_| XmemError::InvalidAddress { address: addr })?
        as *mut c_void;
    let len = usize::try_from(size).map_err(|_| XmemError::OutOfMemory)?;
    // SAFETY: `madvise` is a kernel syscall with no safe Rust wrapper; `validate_reservation_subrange` just verified `[addr, addr + size)` is host-page-aligned and lies strictly inside `reservation`, an owned anonymous private VA mapping.
    if unsafe { madvise(ptr, len, MADV_FREE) } < 0 {
        return Err(XmemError::Os {
            operation: OsOperation::Madvise,
            source: io::Error::last_os_error(),
        });
    }
    Ok(())
}

fn map_probe_error(err: GuestMemError) -> XmemError {
    match err {
        GuestMemError::SyscallFailed { errno } => XmemError::Os {
            operation: OsOperation::ProcessVmReadv,
            source: io::Error::from_raw_os_error(errno),
        },
        _ => XmemError::InvalidArgument,
    }
}

pub fn safe_read_va_into(va: u64, out: &mut [u8], page_size: u64) -> Result<bool, XmemError> {
    if out.is_empty() {
        return Ok(false);
    }
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(XmemError::InvalidArgument);
    }
    // SAFETY: `va` belongs to an `XMemArena`-tracked guest range disjoint from `out`, and `try_read_into_partial` probes via `process_vm_readv` without faulting on `PROT_NONE` or unmapped pages.
    let (mut cursor, mut copied_any) = match unsafe { try_read_into_partial(va, out) } {
        Ok(read) if read == out.len() => return Ok(true),
        Ok(read) => (read, read > 0),
        Err(GuestMemError::UnreadableMemory) => (0, false),
        Err(err) => return Err(map_probe_error(err)),
    };
    let page_mask = page_size - 1;
    while cursor < out.len() {
        let cursor_u64 = u64::try_from(cursor).map_err(|_| XmemError::InvalidArgument)?;
        let cur_va = va
            .checked_add(cursor_u64)
            .ok_or(XmemError::InvalidArgument)?;
        let to_page_end = page_size - (cur_va & page_mask);
        let remaining = out.len() - cursor;
        let step = usize::try_from(to_page_end).map_or(remaining, |s| s.min(remaining));
        let dst = &mut out[cursor..cursor + step];
        // SAFETY: `cur_va` lies inside an `XMemArena`-tracked guest range disjoint from `dst`, and `try_read_into_partial` probes via `process_vm_readv` without faulting on `PROT_NONE` or unmapped pages.
        match unsafe { try_read_into_partial(cur_va, dst) } {
            Ok(read) => {
                if read > 0 {
                    copied_any = true;
                }
                if read < step {
                    dst[read..].fill(0);
                }
            }
            Err(GuestMemError::UnreadableMemory) => {
                dst.fill(0);
            }
            Err(err) => return Err(map_probe_error(err)),
        }
        cursor += step;
    }
    Ok(copied_any)
}

pub fn verify_and_cancel_reset_va(
    reservation: &VaReservation,
    addr: u64,
    size: u64,
    writable: bool,
    page_size: u64,
) -> Result<Option<u8>, XmemError> {
    validate_reservation_subrange(reservation, addr, size, page_size)?;
    let page_count = usize::try_from(size / page_size).map_err(|_| XmemError::OutOfMemory)?;
    let pagemap = File::open("/proc/self/pagemap").map_err(|source| XmemError::Os {
        operation: OsOperation::ReadPagemap,
        source,
    })?;
    let mut entry_buf = [0u8; 8];
    let first_vpn = addr / page_size;
    for idx in 0..page_count {
        let vpn = first_vpn
            .checked_add(u64::try_from(idx).map_err(|_| XmemError::OutOfMemory)?)
            .ok_or(XmemError::InvalidAddress { address: addr })?;
        let offset = vpn
            .checked_mul(8)
            .ok_or(XmemError::InvalidAddress { address: addr })?;
        pagemap
            .read_exact_at(&mut entry_buf, offset)
            .map_err(|source| XmemError::Os {
                operation: OsOperation::ReadPagemap,
                source,
            })?;
        let entry = u64::from_le_bytes(entry_buf);
        if (entry & PAGEMAP_PRESENT_BIT) == 0 {
            return Ok(None);
        }
    }
    let mut touched_digest = 0u8;
    if writable {
        for idx in 0..page_count {
            let page_va = addr
                .checked_add(
                    u64::try_from(idx)
                        .map_err(|_| XmemError::OutOfMemory)?
                        .checked_mul(page_size)
                        .ok_or(XmemError::InvalidAddress { address: addr })?,
                )
                .ok_or(XmemError::InvalidAddress { address: addr })?;
            let raw_ptr = usize::try_from(page_va)
                .map_err(|_| XmemError::InvalidAddress { address: page_va })?
                as *const AtomicU8;
            // SAFETY: No safe Rust API clears Linux `MADV_FREE` lazy-free bits without mutating page bytes; we verified `page_va` lies inside the owned writable `reservation` and is resident in `/proc/self/pagemap`, so an atomic no-op `fetch_or(0)` dirties the PTE cleanly without racing concurrent readers or changing data.
            touched_digest ^= unsafe { (*raw_ptr).fetch_or(0, Ordering::Relaxed) };
        }
    }
    Ok(Some(touched_digest))
}
