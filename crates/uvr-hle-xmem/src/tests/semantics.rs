// SPDX-License-Identifier: MIT

use std::slice;

use uvr_runtime_core::{ApiModule, ApiStatus, CallOutcome};

use crate::abi::{
    MEM_2MB_PAGES, MEM_4MB_PAGES, MEM_COMMIT, MEM_PHYSICAL, MEM_RESERVE, MEM_RESET, MEM_RESET_UNDO,
    PAGE_NOACCESS, PAGE_READWRITE, PageGranule,
};
use crate::sys::host_page_size;
use crate::{XMemAddressSpace, XMemModule};

use super::sym;

fn make_module() -> XMemModule {
    XMemModule::new(XMemAddressSpace::new())
}

fn assert_ok(outcome: CallOutcome) -> u64 {
    assert_eq!(outcome.status, ApiStatus::Ok);
    outcome.return_value
}

fn assert_err(outcome: CallOutcome, expected: ApiStatus) {
    assert_eq!(outcome.status, expected);
    assert_eq!(outcome.return_value, 0);
}

fn checked_host_page_size() -> u64 {
    let Ok(page_size) = host_page_size() else {
        panic!("host page size must be queryable");
    };
    assert!(page_size >= 4096 && page_size.is_power_of_two());
    page_size
}

fn fill_guest_bytes(va: u64, len: usize, byte: u8) {
    let Ok(ptr_addr) = usize::try_from(va) else {
        panic!("VA must fit in usize");
    };
    let ptr = ptr_addr as *mut u8;
    // SAFETY: Test allocates `[va, va + len)` as committed `PAGE_READWRITE` memory and releases it only after this slice ends.
    let buf = unsafe { slice::from_raw_parts_mut(ptr, len) };
    buf.fill(byte);
}

fn read_guest_byte(va: u64) -> u8 {
    let Ok(ptr_addr) = usize::try_from(va) else {
        panic!("VA must fit in usize");
    };
    let ptr = ptr_addr as *const u8;
    // SAFETY: Test allocates `va` as committed readable memory and releases it only after this read.
    unsafe { *ptr }
}

#[test]
fn granule_flags_select_64kib_2mib_and_4mib() {
    assert_eq!(PageGranule::from_flags(0), PageGranule::Size64KiB);
    assert_eq!(
        PageGranule::from_flags(MEM_2MB_PAGES),
        PageGranule::Size2MiB
    );
    assert_eq!(
        PageGranule::from_flags(MEM_4MB_PAGES),
        PageGranule::Size4MiB
    );
}

#[test]
fn mem_reset_validates_protect_flags_and_returns_page_aligned_base() {
    let page_size = checked_host_page_size();
    let module = make_module();
    let alloc_size = page_size * 4;
    let base = assert_ok(module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            alloc_size,
            u64::from(MEM_RESERVE | MEM_COMMIT),
            0,
            u64::from(PAGE_READWRITE),
        ],
    ));
    let Ok(len) = usize::try_from(alloc_size) else {
        panic!("alloc_size fits in usize");
    };
    fill_guest_bytes(base, len, 0x5A);

    assert_err(
        module.invoke(
            &sym("XMemVirtualAlloc"),
            &[base, page_size, u64::from(MEM_RESET), 0, 0],
        ),
        ApiStatus::InvalidArgument,
    );
    assert_err(
        module.invoke(
            &sym("XMemVirtualAlloc"),
            &[
                base,
                page_size,
                u64::from(MEM_RESET | MEM_RESET_UNDO),
                0,
                u64::from(PAGE_READWRITE),
            ],
        ),
        ApiStatus::InvalidArgument,
    );
    assert_err(
        module.invoke(
            &sym("XMemVirtualAlloc"),
            &[
                base,
                page_size,
                u64::from(MEM_RESET | MEM_2MB_PAGES),
                0,
                u64::from(PAGE_READWRITE),
            ],
        ),
        ApiStatus::InvalidArgument,
    );

    let unaligned_va = base + 128;
    let reset_ret = assert_ok(module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            unaligned_va,
            page_size * 2,
            u64::from(MEM_RESET),
            0,
            u64::from(PAGE_READWRITE),
        ],
    ));
    assert_eq!(reset_ret, base);

    let undo_outcome = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            unaligned_va,
            page_size * 2,
            u64::from(MEM_RESET_UNDO),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    match undo_outcome.status {
        ApiStatus::Ok => {
            assert_eq!(undo_outcome.return_value, base);
            assert_eq!(read_guest_byte(base + page_size), 0x5A);
        }
        ApiStatus::IoFailure => {}
        other => panic!("unexpected MEM_RESET_UNDO status: {other:?}"),
    }

    assert!(
        module
            .space
            .with_arena(|a| a.release_region(base, 0))
            .is_ok()
    );
}

#[test]
fn mem_reset_rejects_reserved_pages_and_supports_heap_allocations() {
    let page_size = checked_host_page_size();
    let module = make_module();
    let reserved = assert_ok(module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            page_size * 2,
            u64::from(MEM_RESERVE),
            0,
            u64::from(PAGE_NOACCESS),
        ],
    ));
    assert_err(
        module.invoke(
            &sym("XMemVirtualAlloc"),
            &[
                reserved,
                page_size,
                u64::from(MEM_RESET),
                0,
                u64::from(PAGE_READWRITE),
            ],
        ),
        ApiStatus::InvalidArgument,
    );
    assert!(
        module
            .space
            .with_arena(|a| a.release_region(reserved, 0))
            .is_ok()
    );

    let heap = assert_ok(module.invoke(&sym("XMemAlloc"), &[page_size * 2, 0]));
    let Ok(len) = usize::try_from(page_size * 2) else {
        panic!("heap len fits in usize");
    };
    fill_guest_bytes(heap, len, 0xA5);
    assert_eq!(
        assert_ok(module.invoke(
            &sym("XMemVirtualAlloc"),
            &[
                heap,
                page_size * 2,
                u64::from(MEM_RESET),
                0,
                u64::from(PAGE_READWRITE),
            ],
        )),
        heap
    );
    let undo_outcome = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            heap,
            page_size * 2,
            u64::from(MEM_RESET_UNDO),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert!(matches!(
        undo_outcome.status,
        ApiStatus::Ok | ApiStatus::IoFailure
    ));
    assert_eq!(assert_ok(module.invoke(&sym("XMemFree"), &[heap, 0])), 0);
}

#[test]
fn zero_count_map_physical_pages_validates_target_region() {
    let module = make_module();
    assert_err(
        module.invoke(&sym("XMemMapPhysicalPages"), &[0x10000, 0, 0]),
        ApiStatus::InvalidArgument,
    );
    let base = assert_ok(module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            64 * 1024,
            u64::from(MEM_RESERVE | MEM_PHYSICAL),
            0,
            u64::from(PAGE_READWRITE),
        ],
    ));
    assert_eq!(
        assert_ok(module.invoke(&sym("XMemMapPhysicalPages"), &[base, 0, 0])),
        base
    );
    assert!(
        module
            .space
            .with_arena(|a| a.release_region(base, 0))
            .is_ok()
    );
}
