// SPDX-License-Identifier: MIT

use uvr_guest_mem::{GuestMemError, try_read_into, try_read_slice, validate_range};
use uvr_runtime_core::{ApiStatus, PhysicalPageStore, RuntimeError};

use crate::error::D3D12XError;

fn filter_unreadable_uma_error(err: GuestMemError) -> Result<Option<Vec<u8>>, D3D12XError> {
    match err {
        GuestMemError::UnreadableMemory => Ok(None),
        other => Err(D3D12XError::from(other)),
    }
}

fn map_page_store_read_err(addr: u64, err: &RuntimeError) -> D3D12XError {
    eprintln!("uvr-hle-d3d12x: physical page store read failed for va=0x{addr:x}: {err}");
    if matches!(
        err,
        RuntimeError::Api {
            status: ApiStatus::Fault,
            ..
        }
    ) {
        D3D12XError::StatePoisoned
    } else {
        D3D12XError::InvalidArgument
    }
}

pub(crate) fn read_live_uma_bytes(
    addr: u64,
    len: usize,
    page_store: Option<&dyn PhysicalPageStore>,
) -> Result<Option<Vec<u8>>, D3D12XError> {
    if len == 0 {
        return Ok(None);
    }
    if let Err(err) = validate_range(addr, len) {
        return filter_unreadable_uma_error(err);
    }
    let mut probe = [0u8; 1];
    if let Some(store) = page_store
        && store
            .read_virtual_range(addr, &mut probe)
            .map_err(|err| map_page_store_read_err(addr, &err))?
    {
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| D3D12XError::OutOfMemory)?;
        buf.resize(len, 0);
        return match store.read_virtual_range(addr, &mut buf) {
            Ok(true) => Ok(Some(buf)),
            Ok(false) => Ok(None),
            Err(err) => Err(map_page_store_read_err(addr, &err)),
        };
    }
    // SAFETY: `try_read_into` performs kernel-validated reading (`process_vm_readv` on Linux) on guest UMA address `addr` without faulting on unmapped pages.
    if let Err(err) = unsafe { try_read_into(addr, &mut probe) } {
        return filter_unreadable_uma_error(err);
    }
    // SAFETY: `try_read_slice` performs kernel-validated reading (`process_vm_readv` on Linux) on guest UMA range `[addr, addr + len)`.
    match unsafe { try_read_slice(addr, len) } {
        Ok(bytes) if !bytes.is_empty() => Ok(Some(bytes)),
        Ok(_) => Ok(None),
        Err(err) => filter_unreadable_uma_error(err),
    }
}
