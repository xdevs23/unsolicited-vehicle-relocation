// SPDX-License-Identifier: MIT

use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};

use uvr_bridge_abi::{ComInterfaceId, ComProxyHeader, registered_com_vtbl};

use crate::access::{read_unaligned, validate_ptr_alignment};
use crate::error::GuestMemError;

/// # Safety
///
/// `addr` must point to a NUL-terminated UTF-16 string readable through its terminating NUL code unit.
pub unsafe fn read_utf16_nul(addr: u64) -> Result<String, GuestMemError> {
    if addr == 0 {
        return Err(GuestMemError::NullPointer);
    }
    let base = usize::try_from(addr).map_err(|_| GuestMemError::AddressOverflow)?;
    let mut units = Vec::new();
    let mut byte_off = 0usize;
    loop {
        let unit_addr = base
            .checked_add(byte_off)
            .ok_or(GuestMemError::AddressOverflow)?;
        if unit_addr.checked_add(2).is_none() {
            return Err(GuestMemError::AddressOverflow);
        }
        let unit_ptr = ptr::with_exposed_provenance::<u16>(unit_addr);
        // SAFETY: Non-null and non-overflowing bounds were verified above, and the caller guarantees readable UTF-16 storage through the NUL terminator.
        let unit = unsafe { ptr::read_unaligned(unit_ptr) };
        if unit == 0 {
            break;
        }
        units
            .try_reserve(1)
            .map_err(|_| GuestMemError::AllocationFailed)?;
        units.push(unit);
        byte_off = byte_off.checked_add(2).ok_or(GuestMemError::SizeOverflow)?;
    }
    String::from_utf16(&units).map_err(|_| GuestMemError::InvalidUtf16)
}

/// # Safety
///
/// `addr` must point to a NUL-terminated ASCII C string readable through its terminating NUL byte.
pub unsafe fn read_cstr_ascii(addr: u64) -> Result<String, GuestMemError> {
    if addr == 0 {
        return Err(GuestMemError::NullPointer);
    }
    let mut bytes = Vec::new();
    let mut offset = 0u64;
    loop {
        let byte_addr = addr
            .checked_add(offset)
            .ok_or(GuestMemError::AddressOverflow)?;
        // SAFETY: Caller guarantees readable NUL-terminated ASCII bytes starting at `addr`.
        let byte = unsafe { read_unaligned::<u8>(byte_addr) }?;
        if byte == 0 {
            break;
        }
        if !byte.is_ascii() {
            return Err(GuestMemError::InvalidAscii);
        }
        bytes
            .try_reserve(1)
            .map_err(|_| GuestMemError::AllocationFailed)?;
        bytes.push(byte);
        offset = offset.checked_add(1).ok_or(GuestMemError::SizeOverflow)?;
    }
    String::from_utf8(bytes).map_err(|_| GuestMemError::InvalidAscii)
}

/// # Safety
///
/// `proxy_addr` must be a valid guest COM proxy pointer or null; if non-null it must point to an 8-byte aligned readable `ComProxyHeader` whose `refs` field is accessed atomically and whose remaining fields remain immutable for this call.
pub unsafe fn read_com_proxy_handle(
    proxy_addr: u64,
    expected_iface: ComInterfaceId,
) -> Result<u64, GuestMemError> {
    let raw = validate_ptr_alignment::<ComProxyHeader>(proxy_addr)?;
    let base = ptr::with_exposed_provenance_mut::<ComProxyHeader>(raw);
    // SAFETY: Non-null, 8-byte alignment, and non-overflowing bounds were verified above, and the caller guarantees `vtbl` is readable and immutable.
    let vtbl = unsafe { ptr::read(&raw const (*base).vtbl) };
    if let Some(expected_vtbl) = registered_com_vtbl(expected_iface)
        && vtbl != expected_vtbl
    {
        return Err(GuestMemError::InvalidComProxy);
    }
    // SAFETY: `refs` is 4-byte aligned within `ComProxyHeader` and mutated atomically by the carrier proxy runtime, so `AtomicI32::from_ptr` avoids data races.
    let refs = unsafe { AtomicI32::from_ptr(&raw mut (*base).refs).load(Ordering::Acquire) };
    if refs <= 0 {
        return Err(GuestMemError::InvalidComProxy);
    }
    // SAFETY: `iface_id` is 4-byte aligned within the validated `ComProxyHeader` and immutable after construction.
    let iface_id = unsafe { ptr::read(&raw const (*base).iface_id) };
    // SAFETY: `handle` is 8-byte aligned within the validated `ComProxyHeader` and immutable after construction.
    let handle = unsafe { ptr::read(&raw const (*base).handle) };
    if iface_id == expected_iface.as_u32() && handle != 0 {
        Ok(handle)
    } else {
        Err(GuestMemError::InvalidComProxy)
    }
}
