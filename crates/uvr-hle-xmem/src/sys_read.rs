// SPDX-License-Identifier: MIT

use std::io;

use uvr_guest_mem::{GuestMemError, try_read_into_partial};

use crate::error::{OsOperation, XmemError};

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
