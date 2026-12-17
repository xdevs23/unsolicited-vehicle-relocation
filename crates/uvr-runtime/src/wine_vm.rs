// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr;

use uvr_runtime_core::{CarrierVmError, UMA_VA_LIMIT, VaReserveMode};

use crate::wine_host::{map_nt_failure, nt_current_process};

const NT_MEM_RESERVE: u32 = 0x2000;
const NT_MEM_REPLACE_PLACEHOLDER: u32 = 0x0000_4000;
const NT_MEM_RELEASE: u32 = 0x8000;
const NT_MEM_RESERVE_PLACEHOLDER: u32 = 0x0004_0000;
const NT_PAGE_NOACCESS: u32 = 0x01;

const MEM_EXTENDED_PARAMETER_ADDRESS_REQUIREMENTS: u64 = 1;
const UMA_VA_MAX_END: usize = usize::from_le_bytes((UMA_VA_LIMIT - 1).to_le_bytes());

pub(crate) type NtAllocateVirtualMemoryFn = unsafe extern "C" fn(
    process: *mut c_void,
    base_address: *mut *mut c_void,
    zero_bits: usize,
    region_size: *mut usize,
    allocation_type: u32,
    protect: u32,
) -> i32;

pub(crate) type NtAllocateVirtualMemoryExFn = unsafe extern "C" fn(
    process: *mut c_void,
    base_address: *mut *mut c_void,
    region_size: *mut usize,
    allocation_type: u32,
    protect: u32,
    extended_parameters: *mut c_void,
    parameter_count: u32,
) -> i32;

pub(crate) type NtFreeVirtualMemoryFn = unsafe extern "C" fn(
    process: *mut c_void,
    base_address: *mut *mut c_void,
    region_size: *mut usize,
    free_type: u32,
) -> i32;

#[repr(C)]
struct MemAddressRequirements {
    lowest_starting_address: *mut c_void,
    highest_ending_address: *mut c_void,
    alignment: usize,
}

#[repr(C)]
struct MemExtendedParameter {
    type_and_reserved: u64,
    pointer: *mut c_void,
}

const _: () = {
    assert!(size_of::<MemAddressRequirements>() == 24);
    assert!(offset_of!(MemAddressRequirements, lowest_starting_address) == 0);
    assert!(offset_of!(MemAddressRequirements, highest_ending_address) == 8);
    assert!(offset_of!(MemAddressRequirements, alignment) == 16);
    assert!(size_of::<MemExtendedParameter>() == 16);
    assert!(offset_of!(MemExtendedParameter, type_and_reserved) == 0);
    assert!(offset_of!(MemExtendedParameter, pointer) == 8);
    assert!((UMA_VA_MAX_END & 0xFFFF) == 0xFFFF);
};

#[derive(Clone, Copy)]
pub(crate) struct WineVmHooks {
    pub(crate) alloc_vm: Option<NtAllocateVirtualMemoryFn>,
    pub(crate) alloc_vm_ex: Option<NtAllocateVirtualMemoryExFn>,
    pub(crate) free_vm: Option<NtFreeVirtualMemoryFn>,
}

const fn fits_uma_va(base: usize, size: usize) -> bool {
    size > 0
        && match base.checked_add(size - 1) {
            Some(end) => end <= UMA_VA_MAX_END,
            None => false,
        }
}

fn call_alloc_vm_ex(
    alloc_vm_ex: NtAllocateVirtualMemoryExFn,
    cur: *mut c_void,
    base: &mut *mut c_void,
    region_size: &mut usize,
    alloc_flag: u32,
) -> i32 {
    if (*base).is_null() {
        let mut req = MemAddressRequirements {
            lowest_starting_address: ptr::null_mut(),
            highest_ending_address: ptr::without_provenance_mut(UMA_VA_MAX_END),
            alignment: 0,
        };
        let mut param = MemExtendedParameter {
            type_and_reserved: MEM_EXTENDED_PARAMETER_ADDRESS_REQUIREMENTS,
            pointer: (&raw mut req).cast::<c_void>(),
        };
        // SAFETY: Direct FFI into Wine's SysV `ntdll.so` `NtAllocateVirtualMemoryEx` is unavoidable because std provides no API for Wine virtual memory views; `alloc_vm_ex` matches Wine's ABI, `base`, `region_size`, `req`, and `param` are valid stack locals for the call duration, and `*base` is null so passing `MemExtendedParameterAddressRequirements` is valid.
        unsafe {
            alloc_vm_ex(
                cur,
                ptr::from_mut(base),
                ptr::from_mut(region_size),
                alloc_flag,
                NT_PAGE_NOACCESS,
                (&raw mut param).cast::<c_void>(),
                1,
            )
        }
    } else {
        // SAFETY: Direct FFI into Wine's SysV `ntdll.so` `NtAllocateVirtualMemoryEx` is unavoidable because std provides no API for Wine virtual memory views; `alloc_vm_ex` matches Wine's ABI, `base` and `region_size` are valid stack locals, and no extended parameters are passed when `*base` is non-null.
        unsafe {
            alloc_vm_ex(
                cur,
                ptr::from_mut(base),
                ptr::from_mut(region_size),
                alloc_flag,
                NT_PAGE_NOACCESS,
                ptr::null_mut(),
                0,
            )
        }
    }
}

fn call_alloc_vm(
    alloc_vm: NtAllocateVirtualMemoryFn,
    cur: *mut c_void,
    base: &mut *mut c_void,
    region_size: &mut usize,
) -> i32 {
    let zero_bits = if (*base).is_null() { UMA_VA_MAX_END } else { 0 };
    // SAFETY: Direct FFI into Wine's SysV `ntdll.so` `NtAllocateVirtualMemory` is unavoidable because std provides no API for Wine virtual memory views; `alloc_vm` matches Wine's ABI, `base` and `region_size` are valid stack locals, `zero_bits` is either `UMA_VA_MAX_END` for unhinted reservations or `0` for hinted reservations, and `NT_MEM_RESERVE | NT_PAGE_NOACCESS` reserves VA without committing pages.
    unsafe {
        alloc_vm(
            cur,
            ptr::from_mut(base),
            zero_bits,
            ptr::from_mut(region_size),
            NT_MEM_RESERVE,
            NT_PAGE_NOACCESS,
        )
    }
}

pub(crate) fn reserve_va_with_hooks(
    hooks: WineVmHooks,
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
    let Some(free_vm) = hooks.free_vm else {
        return Err(CarrierVmError::Unsupported);
    };
    let mut base = if base_hint == 0 {
        ptr::null_mut()
    } else {
        let raw = usize::try_from(base_hint).map_err(|_| CarrierVmError::InvalidAddress)?;
        if !fits_uma_va(raw, size) {
            return Err(CarrierVmError::AddressLimitExceeded);
        }
        ptr::with_exposed_provenance_mut(raw)
    };
    let mut region_size = size;
    let cur = nt_current_process();
    let alloc_flag = match mode {
        VaReserveMode::Standard => NT_MEM_RESERVE,
        VaReserveMode::Placeholder => NT_MEM_RESERVE | NT_MEM_RESERVE_PLACEHOLDER,
        VaReserveMode::ReplacePlaceholder => NT_MEM_RESERVE | NT_MEM_REPLACE_PLACEHOLDER,
    };
    let status = if let Some(alloc_vm_ex) = hooks.alloc_vm_ex {
        call_alloc_vm_ex(alloc_vm_ex, cur, &mut base, &mut region_size, alloc_flag)
    } else if mode == VaReserveMode::Standard {
        let Some(alloc_vm) = hooks.alloc_vm else {
            return Err(CarrierVmError::Unsupported);
        };
        call_alloc_vm(alloc_vm, cur, &mut base, &mut region_size)
    } else {
        return Err(CarrierVmError::Unsupported);
    };
    if status != 0 {
        return Err(map_nt_failure(status));
    }
    if base.is_null() {
        return Err(CarrierVmError::InvalidAddress);
    }
    let addr = base.addr();
    if !fits_uma_va(addr, region_size.max(size)) {
        let mut free_base = base;
        let mut free_size: usize = 0;
        // SAFETY: Direct FFI into Wine's SysV `ntdll.so` `NtFreeVirtualMemory` is unavoidable because std provides no API for Wine virtual memory views; `free_vm` matches Wine's ABI, `free_base` was just reserved above, and `NT_MEM_RELEASE` with `free_size = 0` releases that entire reservation.
        let free_status =
            unsafe { free_vm(cur, &raw mut free_base, &raw mut free_size, NT_MEM_RELEASE) };
        if free_status != 0 {
            eprintln!(
                "uvr-runtime: failed to release out-of-range Wine VA 0x{addr:x}: 0x{:08x}",
                free_status.cast_unsigned()
            );
            return Err(map_nt_failure(free_status));
        }
        return Err(CarrierVmError::AddressLimitExceeded);
    }
    u64::try_from(addr).map_err(|_| CarrierVmError::InvalidAddress)
}

pub(crate) fn release_va_with_hooks(
    free_vm: Option<NtFreeVirtualMemoryFn>,
    base: u64,
    size: usize,
) -> Result<(), CarrierVmError> {
    if base == 0 {
        return Err(CarrierVmError::InvalidAddress);
    }
    if size == 0 {
        return Err(CarrierVmError::InvalidSize);
    }
    let Some(free_vm) = free_vm else {
        return Err(CarrierVmError::Unsupported);
    };
    let raw = usize::try_from(base).map_err(|_| CarrierVmError::InvalidAddress)?;
    let mut base_ptr: *mut c_void = ptr::with_exposed_provenance_mut(raw);
    let mut region_size: usize = 0;
    // SAFETY: Direct FFI into Wine's SysV `ntdll.so` `NtFreeVirtualMemory` is unavoidable because std provides no API for Wine virtual memory views; `free_vm` matches Wine's ABI, `base_ptr` was reserved via `reserve_va`, and `NT_MEM_RELEASE` with `region_size = 0` releases the entire Wine reservation.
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

#[cfg(test)]
#[path = "tests_wine_vm.rs"]
mod tests;
