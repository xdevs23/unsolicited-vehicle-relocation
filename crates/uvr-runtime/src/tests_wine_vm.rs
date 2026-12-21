// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::ptr;

use uvr_actor::{ConsistentCell, OnceInit, Snapshot};
use uvr_runtime_core::{CarrierVmError, UMA_VA_LIMIT, VaReserveMode};

use crate::tests_gate::{TestGate, TestLease};

use super::{
    MEM_EXTENDED_PARAMETER_ADDRESS_REQUIREMENTS, MemAddressRequirements, MemExtendedParameter,
    NT_MEM_RELEASE, NT_MEM_REPLACE_PLACEHOLDER, NT_MEM_RESERVE, NT_MEM_RESERVE_PLACEHOLDER,
    NT_PAGE_NOACCESS, UMA_VA_MAX_END, WineVmHooks, reserve_va_with_hooks,
};

const STATUS_INVALID_PARAMETER: i32 = 0xC000_000Du32.cast_signed();
const STATUS_NO_MEMORY: i32 = 0xC000_0017u32.cast_signed();
const STATUS_CONFLICTING_ADDRESSES: i32 = 0xC000_0018u32.cast_signed();
const STATUS_UNSUCCESSFUL: i32 = 0xC000_0001u32.cast_signed();

#[derive(Clone, Default)]
struct MockVmState {
    alloc_ex_calls: usize,
    alloc_calls: usize,
    free_calls: usize,
    last_alloc_flag: u32,
    last_protect: u32,
    last_param_count: u32,
    last_param_type: Option<u64>,
    last_lowest: Option<usize>,
    last_highest: Option<usize>,
    last_alignment: Option<usize>,
    zero_bits_seen: Vec<usize>,
    last_freed_base: Option<usize>,
    last_free_type: u32,
    next_alloc_base: usize,
    override_region_size: Option<usize>,
    alloc_ex_status: i32,
    free_status: i32,
}

static MOCK_VM_GATE: TestGate = TestGate::new("uvr-test-vm");
static MOCK_VM_STATE: OnceInit<ConsistentCell<MockVmState>> = OnceInit::new();

fn mock_state_cell() -> &'static ConsistentCell<MockVmState> {
    MOCK_VM_STATE.get_or_init(|| ConsistentCell::new(MockVmState::default()))
}

fn read_state() -> Snapshot<MockVmState> {
    mock_state_cell().read()
}

fn modify_state<R>(update: impl FnOnce(&mut MockVmState) -> R) -> R {
    mock_state_cell().modify(|current| {
        let mut next = current.clone();
        let output = update(&mut next);
        (next, output)
    })
}

fn begin_mock_test(next_alloc_base: usize) -> TestLease {
    let lease = MOCK_VM_GATE.acquire();
    let generation = mock_state_cell().store(MockVmState {
        next_alloc_base,
        ..MockVmState::default()
    });
    assert!(generation > 0);
    lease
}

unsafe extern "C" fn mock_alloc_vm_ex(
    _process: *mut c_void,
    base_address: *mut *mut c_void,
    region_size: *mut usize,
    allocation_type: u32,
    protect: u32,
    extended_parameters: *mut c_void,
    parameter_count: u32,
) -> i32 {
    // SAFETY: Mock implements the C ABI `NtAllocateVirtualMemoryEx` signature; `reserve_va_with_hooks` passes a valid stack-owned `base_address` pointer.
    let current = unsafe { *base_address };
    let param_info = if parameter_count > 0 && !extended_parameters.is_null() {
        // SAFETY: Mock implements the C ABI `NtAllocateVirtualMemoryEx` signature; `call_alloc_vm_ex` passes a valid stack-owned `MemExtendedParameter` when `parameter_count > 0`.
        let param = unsafe { &*extended_parameters.cast::<MemExtendedParameter>() };
        let req_info = if param.pointer.is_null() {
            None
        } else {
            // SAFETY: Mock implements the C ABI `NtAllocateVirtualMemoryEx` signature; `call_alloc_vm_ex` sets `param.pointer` to a valid stack-owned `MemAddressRequirements`.
            let req = unsafe { &*param.pointer.cast::<MemAddressRequirements>() };
            Some((
                req.lowest_starting_address.addr(),
                req.highest_ending_address.addr(),
                req.alignment,
            ))
        };
        Some((param.type_and_reserved, req_info))
    } else {
        None
    };

    let (status, override_region_size, next_alloc_base) = modify_state(|state| {
        state.alloc_ex_calls += 1;
        state.last_alloc_flag = allocation_type;
        state.last_protect = protect;
        state.last_param_count = parameter_count;
        if !current.is_null() && parameter_count > 0 {
            return (STATUS_INVALID_PARAMETER, None, 0);
        }
        if let Some((param_type, req_info)) = param_info {
            state.last_param_type = Some(param_type);
            if let Some((lowest, highest, alignment)) = req_info {
                state.last_lowest = Some(lowest);
                state.last_highest = Some(highest);
                state.last_alignment = Some(alignment);
            }
        }
        (
            state.alloc_ex_status,
            state.override_region_size,
            state.next_alloc_base,
        )
    });

    if status != 0 {
        return status;
    }
    if let Some(rounded) = override_region_size {
        // SAFETY: Mock implements the C ABI `NtAllocateVirtualMemoryEx` signature; `reserve_va_with_hooks` passes a valid writable stack-owned `region_size` pointer.
        unsafe {
            *region_size = rounded;
        }
    }
    if current.is_null() {
        // SAFETY: Mock implements the C ABI `NtAllocateVirtualMemoryEx` signature; `reserve_va_with_hooks` passes a valid writable stack-owned `base_address` pointer.
        unsafe {
            *base_address = ptr::without_provenance_mut(next_alloc_base);
        }
    }
    0
}

unsafe extern "C" fn mock_alloc_vm(
    _process: *mut c_void,
    base_address: *mut *mut c_void,
    zero_bits: usize,
    region_size: *mut usize,
    allocation_type: u32,
    protect: u32,
) -> i32 {
    let (override_region_size, next_alloc_base) = modify_state(|state| {
        state.alloc_calls += 1;
        state.last_alloc_flag = allocation_type;
        state.last_protect = protect;
        state.zero_bits_seen.push(zero_bits);
        (state.override_region_size, state.next_alloc_base)
    });
    if let Some(rounded) = override_region_size {
        // SAFETY: Mock implements the C ABI `NtAllocateVirtualMemory` signature; `reserve_va_with_hooks` passes a valid writable stack-owned `region_size` pointer.
        unsafe {
            *region_size = rounded;
        }
    }
    // SAFETY: Mock implements the C ABI `NtAllocateVirtualMemory` signature; `reserve_va_with_hooks` passes a valid stack-owned `base_address` pointer.
    let current = unsafe { *base_address };
    if current.is_null() {
        // SAFETY: Mock implements the C ABI `NtAllocateVirtualMemory` signature; `reserve_va_with_hooks` passes a valid writable stack-owned `base_address` pointer.
        unsafe {
            *base_address = ptr::without_provenance_mut(next_alloc_base);
        }
    }
    0
}

unsafe extern "C" fn mock_free_vm(
    _process: *mut c_void,
    base_address: *mut *mut c_void,
    _region_size: *mut usize,
    free_type: u32,
) -> i32 {
    // SAFETY: Mock implements the C ABI `NtFreeVirtualMemory` signature; `reserve_va_with_hooks` passes a valid stack-owned `base_address` pointer.
    let freed_base = unsafe { *base_address }.addr();
    modify_state(|state| {
        state.free_calls += 1;
        state.last_freed_base = Some(freed_base);
        state.last_free_type = free_type;
        state.free_status
    })
}

#[test]
fn reserve_va_constrains_standard_and_placeholder_to_uma_partition_when_unhinted() {
    let hooks = WineVmHooks {
        alloc_vm: Some(mock_alloc_vm),
        alloc_vm_ex: Some(mock_alloc_vm_ex),
        free_vm: Some(mock_free_vm),
    };

    let guard = begin_mock_test(0x0000_0040_0000_0000);
    let std_va = reserve_va_with_hooks(hooks, 0, 0x10_0000, VaReserveMode::Standard);
    assert_eq!(std_va, Ok(0x0000_0040_0000_0000));
    {
        let state = read_state();
        assert_eq!(state.alloc_ex_calls, 1);
        assert_eq!(state.alloc_calls, 0);
        assert_eq!(state.last_alloc_flag, NT_MEM_RESERVE);
        assert_eq!(state.last_protect, NT_PAGE_NOACCESS);
        assert_eq!(state.last_param_count, 1);
        assert_eq!(
            state.last_param_type,
            Some(MEM_EXTENDED_PARAMETER_ADDRESS_REQUIREMENTS)
        );
        assert_eq!(state.last_lowest, Some(0));
        assert_eq!(state.last_highest, Some(UMA_VA_MAX_END));
        assert_eq!(state.last_alignment, Some(0));
    }
    drop(guard);

    let guard = begin_mock_test(0x0000_0050_0000_0000);
    let ph_va = reserve_va_with_hooks(hooks, 0, 0x20_0000, VaReserveMode::Placeholder);
    assert_eq!(ph_va, Ok(0x0000_0050_0000_0000));
    {
        let state = read_state();
        assert_eq!(state.alloc_ex_calls, 1);
        assert_eq!(state.alloc_calls, 0);
        assert_eq!(
            state.last_alloc_flag,
            NT_MEM_RESERVE | NT_MEM_RESERVE_PLACEHOLDER
        );
        assert_eq!(state.last_param_count, 1);
        assert_eq!(state.last_lowest, Some(0));
        assert_eq!(state.last_highest, Some(UMA_VA_MAX_END));
        assert_eq!(state.last_alignment, Some(0));
    }
    drop(guard);
}

#[test]
fn reserve_va_omits_extended_params_when_base_hint_is_nonzero() {
    let hooks = WineVmHooks {
        alloc_vm: Some(mock_alloc_vm),
        alloc_vm_ex: Some(mock_alloc_vm_ex),
        free_vm: Some(mock_free_vm),
    };

    for (mode, expected_flag) in [
        (VaReserveMode::Standard, NT_MEM_RESERVE),
        (
            VaReserveMode::Placeholder,
            NT_MEM_RESERVE | NT_MEM_RESERVE_PLACEHOLDER,
        ),
        (
            VaReserveMode::ReplacePlaceholder,
            NT_MEM_RESERVE | NT_MEM_REPLACE_PLACEHOLDER,
        ),
    ] {
        let guard = begin_mock_test(0);
        let res = reserve_va_with_hooks(hooks, 0x0000_0020_0000_0000, 0x10_0000, mode);
        assert_eq!(res, Ok(0x0000_0020_0000_0000));
        let state = read_state();
        assert_eq!(state.alloc_ex_calls, 1);
        assert_eq!(state.last_alloc_flag, expected_flag);
        assert_eq!(state.last_param_count, 0);
        assert_eq!(state.last_param_type, None);
        drop(state);
        drop(guard);
    }
}

#[test]
fn reserve_va_propagates_alloc_vm_ex_error_statuses() {
    let hooks = WineVmHooks {
        alloc_vm: Some(mock_alloc_vm),
        alloc_vm_ex: Some(mock_alloc_vm_ex),
        free_vm: Some(mock_free_vm),
    };

    let guard = begin_mock_test(0);
    modify_state(|state| state.alloc_ex_status = STATUS_NO_MEMORY);
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0x10_0000, VaReserveMode::Standard),
        Err(CarrierVmError::OutOfMemory)
    );
    drop(guard);

    let guard = begin_mock_test(0);
    modify_state(|state| state.alloc_ex_status = STATUS_CONFLICTING_ADDRESSES);
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0x10_0000, VaReserveMode::Placeholder),
        Err(CarrierVmError::SystemFailure {
            code: STATUS_CONFLICTING_ADDRESSES,
        })
    );
    drop(guard);
}

#[test]
fn reserve_va_falls_back_to_alloc_vm_with_uma_zero_bits() {
    let hooks = WineVmHooks {
        alloc_vm: Some(mock_alloc_vm),
        alloc_vm_ex: None,
        free_vm: Some(mock_free_vm),
    };

    let guard = begin_mock_test(0x0000_0030_0000_0000);
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0x10_0000, VaReserveMode::Standard),
        Ok(0x0000_0030_0000_0000)
    );
    {
        let state = read_state();
        assert_eq!(state.alloc_calls, 1);
        assert_eq!(state.zero_bits_seen, vec![UMA_VA_MAX_END]);
    }
    drop(guard);

    let guard = begin_mock_test(0);
    assert_eq!(
        reserve_va_with_hooks(
            hooks,
            0x0000_0020_0000_0000,
            0x10_0000,
            VaReserveMode::Standard
        ),
        Ok(0x0000_0020_0000_0000)
    );
    {
        let state = read_state();
        assert_eq!(state.alloc_calls, 1);
        assert_eq!(state.zero_bits_seen, vec![0]);
    }
    drop(guard);

    let guard = begin_mock_test(0x0000_0030_0000_0000);
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0x10_0000, VaReserveMode::Placeholder),
        Err(CarrierVmError::Unsupported)
    );
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0, VaReserveMode::Standard),
        Err(CarrierVmError::InvalidSize)
    );
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0x10_0000, VaReserveMode::ReplacePlaceholder),
        Err(CarrierVmError::InvalidAddress)
    );
    drop(guard);
}

#[test]
fn reserve_va_releases_and_rejects_allocations_exceeding_uma_limit() {
    let hooks = WineVmHooks {
        alloc_vm: Some(mock_alloc_vm),
        alloc_vm_ex: Some(mock_alloc_vm_ex),
        free_vm: Some(mock_free_vm),
    };
    let uma_limit_usize = usize::from_le_bytes(UMA_VA_LIMIT.to_le_bytes());

    let guard = begin_mock_test(uma_limit_usize);
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0x10_0000, VaReserveMode::Standard),
        Err(CarrierVmError::AddressLimitExceeded)
    );
    {
        let state = read_state();
        assert_eq!(state.free_calls, 1);
        assert_eq!(state.last_freed_base, Some(uma_limit_usize));
        assert_eq!(state.last_free_type, NT_MEM_RELEASE);
    }
    drop(guard);

    let edge_base = uma_limit_usize - 0x1_0000;
    let guard = begin_mock_test(edge_base);
    modify_state(|state| state.override_region_size = Some(0x2_0000));
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0x1000, VaReserveMode::Standard),
        Err(CarrierVmError::AddressLimitExceeded)
    );
    {
        let state = read_state();
        assert_eq!(state.free_calls, 1);
        assert_eq!(state.last_freed_base, Some(edge_base));
        assert_eq!(state.last_free_type, NT_MEM_RELEASE);
    }
    drop(guard);

    let guard = begin_mock_test(uma_limit_usize + 0x10_0000);
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0x10_0000, VaReserveMode::Placeholder),
        Err(CarrierVmError::AddressLimitExceeded)
    );
    {
        let state = read_state();
        assert_eq!(state.free_calls, 1);
        assert_eq!(state.last_freed_base, Some(uma_limit_usize + 0x10_0000));
        assert_eq!(state.last_free_type, NT_MEM_RELEASE);
    }
    drop(guard);

    let guard = begin_mock_test(edge_base);
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0x1_0000, VaReserveMode::Standard),
        Ok(UMA_VA_LIMIT - 0x1_0000)
    );
    {
        let state = read_state();
        assert_eq!(state.free_calls, 0);
    }
    drop(guard);

    let guard = begin_mock_test(uma_limit_usize);
    modify_state(|state| state.free_status = STATUS_UNSUCCESSFUL);
    assert_eq!(
        reserve_va_with_hooks(hooks, 0, 0x10_0000, VaReserveMode::Standard),
        Err(CarrierVmError::SystemFailure {
            code: STATUS_UNSUCCESSFUL,
        })
    );
    drop(guard);
}
