// SPDX-License-Identifier: MIT

use crate::access::validate_range;
use crate::error::GuestMemError;
use crate::vm_io::try_write_all_raw;

/// # Safety
///
/// When `!bytes.is_empty()`, `addr` must target guest memory in the current process (not arbitrary
/// host memory or MMIO with write side effects), `[addr, addr + bytes.len())` must not overlap
/// `bytes`, and any writable bytes in that range must not be concurrently accessed without
/// synchronization. Pages in the range need not be mapped or writable; if a multi-page write hits
/// an unwritable page partway through, a prefix of bytes may already have been written before
/// `Err(GuestMemError::UnwritableMemory)` is returned.
pub unsafe fn try_write_bytes(addr: u64, bytes: &[u8]) -> Result<(), GuestMemError> {
    if bytes.is_empty() {
        return Ok(());
    }
    let raw = validate_range(addr, bytes.len())?;
    try_write_all_raw(raw, bytes)
}
