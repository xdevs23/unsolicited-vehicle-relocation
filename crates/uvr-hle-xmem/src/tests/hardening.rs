// SPDX-License-Identifier: MIT

use std::mem::size_of;
use std::thread;

use uvr_runtime_core::{ApiModule, ApiStatus, MemoryProtect};

use crate::abi::{
    MEM_COMMIT, MEM_FREE, MEM_PHYSICAL, MEM_RESERVE, MemoryBasicInformation,
    PAGE_GRAPHICS_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_NOCACHE, PAGE_READONLY,
    PAGE_READWRITE, PAGE_WRITECOMBINE,
};
use crate::error::{MeminfoField, XmemError};
use crate::pressure::parse_meminfo;
use crate::{XMemAddressSpace, XMemModule};

use super::{len_u64, mut_ptr_u64, ptr_u64, query_mbi, read_u32_at, sym, write_u32_at};

const PAGE_64K: u64 = 64 * 1024;

#[test]
fn partial_release_is_rejected_and_full_size_release_succeeds() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let reserved = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K * 2,
            u64::from(MEM_RESERVE),
            0,
            u64::from(PAGE_NOACCESS),
        ],
    );
    assert_eq!(reserved.status, ApiStatus::Ok);
    let base = reserved.return_value;

    let partial = space.with_arena(|arena| arena.release_region(base, PAGE_64K));
    assert!(matches!(partial, Err(XmemError::InvalidArgument)));
    assert_eq!(query_mbi(&module, base).state, MEM_RESERVE);

    let full = space.with_arena(|arena| arena.release_region(base, PAGE_64K * 2));
    assert!(full.is_ok());
    assert_eq!(query_mbi(&module, base).state, MEM_FREE);
}

#[test]
fn protect_range_validates_all_pages_before_mutating() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let reserved = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K * 2,
            u64::from(MEM_RESERVE),
            0,
            u64::from(PAGE_NOACCESS),
        ],
    );
    assert_eq!(reserved.status, ApiStatus::Ok);
    let base = reserved.return_value;

    assert_eq!(
        module
            .invoke(
                &sym("XMemVirtualAlloc"),
                &[
                    base,
                    PAGE_64K,
                    u64::from(MEM_COMMIT),
                    0,
                    u64::from(PAGE_READWRITE),
                ],
            )
            .status,
        ApiStatus::Ok
    );
    write_u32_at(base, 0x1122_3344);

    let res = space.with_arena(|arena| {
        arena.protect_range(base, PAGE_64K * 2, MemoryProtect::ReadOnly, PAGE_READONLY)
    });
    assert!(matches!(res, Err(XmemError::InvalidAddress { .. })));
    assert_eq!(query_mbi(&module, base).protect, PAGE_READWRITE);
    write_u32_at(base, 0x5566_7788);
    assert_eq!(read_u32_at(base), 0x5566_7788);
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[base, 0]).status,
        ApiStatus::Ok
    );
}

#[test]
fn slab_pfn_ranges_are_reused_after_reclaim() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let mut count = 1u64;
    let mut first = [0u64; 1];
    assert_eq!(
        module
            .invoke(
                &sym("XMemAllocatePhysicalPages"),
                &[
                    0,
                    mut_ptr_u64(&raw mut count),
                    mut_ptr_u64(first.as_mut_ptr())
                ],
            )
            .status,
        ApiStatus::Ok
    );
    assert_eq!(first[0], 16);
    assert_eq!(first[0] % 16, 0);
    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[1, ptr_u64(first.as_ptr())])
            .status,
        ApiStatus::Ok
    );

    let mut second = [0u64; 1];
    assert_eq!(
        module
            .invoke(
                &sym("XMemAllocatePhysicalPages"),
                &[
                    0,
                    mut_ptr_u64(&raw mut count),
                    mut_ptr_u64(second.as_mut_ptr()),
                ],
            )
            .status,
        ApiStatus::Ok
    );
    assert_eq!(second[0], first[0]);
    assert_eq!(
        module
            .invoke(
                &sym("XMemFreePhysicalPages"),
                &[1, ptr_u64(second.as_ptr())],
            )
            .status,
        ApiStatus::Ok
    );
}

#[test]
fn protection_modifiers_are_validated_and_preserved() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let invalid_combo = PAGE_READWRITE | PAGE_NOCACHE | PAGE_WRITECOMBINE;
    assert_eq!(
        module
            .invoke(
                &sym("XMemVirtualAlloc"),
                &[
                    0,
                    PAGE_64K,
                    u64::from(MEM_RESERVE | MEM_COMMIT),
                    0,
                    u64::from(invalid_combo),
                ],
            )
            .status,
        ApiStatus::InvalidArgument
    );
    assert_eq!(
        module
            .invoke(
                &sym("XMemVirtualAlloc"),
                &[
                    0,
                    PAGE_64K,
                    u64::from(MEM_RESERVE | MEM_COMMIT),
                    0,
                    u64::from(PAGE_NOACCESS | PAGE_GUARD),
                ],
            )
            .status,
        ApiStatus::InvalidArgument
    );
    assert_eq!(
        module
            .invoke(
                &sym("XMemVirtualAlloc"),
                &[
                    0,
                    PAGE_64K,
                    u64::from(MEM_RESERVE | MEM_COMMIT),
                    0,
                    u64::from(PAGE_READWRITE | 0x0100_0000),
                ],
            )
            .status,
        ApiStatus::InvalidArgument
    );

    let nocache_rw = PAGE_READWRITE | PAGE_NOCACHE;
    let alloc = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_COMMIT),
            0,
            u64::from(nocache_rw),
        ],
    );
    assert_eq!(alloc.status, ApiStatus::Ok);
    let base = alloc.return_value;
    assert_eq!(query_mbi(&module, base).protect, nocache_rw);

    let guard_rw = PAGE_READWRITE | PAGE_GUARD;
    assert_eq!(
        module
            .invoke(
                &sym("XMemVirtualAlloc"),
                &[
                    base,
                    PAGE_64K,
                    u64::from(MEM_COMMIT),
                    0,
                    u64::from(guard_rw),
                ],
            )
            .status,
        ApiStatus::Ok
    );
    assert_eq!(query_mbi(&module, base).protect, guard_rw);
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[base, 0]).status,
        ApiStatus::Ok
    );
}

#[test]
fn graphics_protection_and_physical_flags_are_validated() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let gfx_rw = PAGE_READWRITE | PAGE_GRAPHICS_READWRITE;
    let gfx_alloc = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_COMMIT),
            0x21,
            u64::from(gfx_rw),
        ],
    );
    assert_eq!(gfx_alloc.status, ApiStatus::Ok);
    assert_eq!(query_mbi(&module, gfx_alloc.return_value).protect, gfx_rw);
    assert_eq!(
        module
            .invoke(&sym("XMemFree"), &[gfx_alloc.return_value, 0])
            .status,
        ApiStatus::Ok
    );

    let physical_reserve_commit = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_PHYSICAL | MEM_COMMIT),
            0x181,
            u64::from(gfx_rw),
        ],
    );
    assert_eq!(physical_reserve_commit.status, ApiStatus::Ok);
    assert_ne!(physical_reserve_commit.return_value, 0);
    assert_eq!(
        module
            .invoke(&sym("XMemFree"), &[physical_reserve_commit.return_value, 0])
            .status,
        ApiStatus::Ok
    );

    let physical_null_commit = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_PHYSICAL | MEM_COMMIT),
            0x283,
            u64::from(gfx_rw),
        ],
    );
    assert_eq!(physical_null_commit.status, ApiStatus::Ok);
    assert_ne!(physical_null_commit.return_value, 0);
    assert_eq!(
        query_mbi(&module, physical_null_commit.return_value).state,
        MEM_COMMIT
    );
    assert_eq!(
        module
            .invoke(&sym("XMemFree"), &[physical_null_commit.return_value, 0])
            .status,
        ApiStatus::Ok
    );

    let invalid_physical_commit = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0x0001_0000_0000,
            PAGE_64K,
            u64::from(MEM_PHYSICAL | MEM_COMMIT),
            0,
            u64::from(gfx_rw),
        ],
    );
    assert_eq!(invalid_physical_commit.status, ApiStatus::InvalidArgument);
}

#[test]
fn meminfo_requires_memavailable_and_huge_guest_counts_return_oom() {
    let missing_avail = parse_meminfo("MemTotal: 16384000 kB\nMemFree: 8192000 kB\n");
    assert!(matches!(
        missing_avail,
        Err(XmemError::MeminfoMissingField {
            field: MeminfoField::MemAvailable
        })
    ));

    let module = XMemModule::new(XMemAddressSpace::new());
    let huge_va = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            u64::MAX / 2,
            u64::from(MEM_RESERVE),
            0,
            u64::from(PAGE_NOACCESS),
        ],
    );
    assert_eq!(huge_va.status, ApiStatus::OutOfMemory);

    let mut huge_count = len_u64(usize::MAX / 16);
    let mut dummy = [0u64; 1];
    let huge_phys = module.invoke(
        &sym("XMemAllocatePhysicalPages"),
        &[
            0,
            mut_ptr_u64(&raw mut huge_count),
            mut_ptr_u64(dummy.as_mut_ptr()),
        ],
    );
    assert_eq!(huge_phys.status, ApiStatus::OutOfMemory);
    assert_eq!(huge_count, 0);

    let huge_slice = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[PAGE_64K, len_u64(usize::MAX / 16), ptr_u64(dummy.as_ptr())],
    );
    assert_eq!(huge_slice.status, ApiStatus::OutOfMemory);
}

#[test]
fn scatter_validation_rejects_duplicates_and_bad_pfns_atomically() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let mut count = 2u64;
    let mut pfns = [0u64; 2];
    assert_eq!(
        module
            .invoke(
                &sym("XMemAllocatePhysicalPages"),
                &[
                    0,
                    mut_ptr_u64(&raw mut count),
                    mut_ptr_u64(pfns.as_mut_ptr())
                ],
            )
            .status,
        ApiStatus::Ok
    );

    let reserved = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K * 2,
            u64::from(MEM_RESERVE | MEM_PHYSICAL),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(reserved.status, ApiStatus::Ok);
    let va = reserved.return_value;

    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[va, 1, ptr_u64(pfns.as_ptr())]
            )
            .status,
        ApiStatus::Ok
    );
    write_u32_at(va, 0xABCD_1234);

    let dup_vas = [va, va];
    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPagesScatter"),
                &[ptr_u64(dup_vas.as_ptr()), 2, ptr_u64(pfns.as_ptr())],
            )
            .status,
        ApiStatus::InvalidArgument
    );

    let scatter_vas = [va, va + PAGE_64K];
    let bad_pfns = [pfns[1], 0xDEAD_BEEF];
    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPagesScatter"),
                &[ptr_u64(scatter_vas.as_ptr()), 2, ptr_u64(bad_pfns.as_ptr())],
            )
            .status,
        ApiStatus::InvalidArgument
    );
    assert_eq!(read_u32_at(va), 0xABCD_1234);

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[va, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[2, ptr_u64(pfns.as_ptr())])
            .status,
        ApiStatus::Ok
    );
}

#[test]
fn poisoned_arena_lock_returns_fault_status() {
    let space = XMemAddressSpace::new();
    let poison_space = space.clone();
    let handle = thread::spawn(move || {
        let outcome: Result<(), XmemError> = poison_space.with_arena(|_| {
            panic!("intentional poison");
        });
        assert!(outcome.is_ok());
    });
    assert!(handle.join().is_err());

    let module = XMemModule::new(space);
    let mut mbi = MemoryBasicInformation {
        base_address: 0,
        allocation_base: 0,
        allocation_protect: 0,
        partition_id: 0,
        reserved_pad: 0,
        region_size: 0,
        state: 0,
        protect: 0,
        mem_type: 0,
        tail_pad: 0,
    };
    let outcome = module.invoke(
        &sym("XMemVirtualQuery"),
        &[
            PAGE_64K,
            mut_ptr_u64(&raw mut mbi),
            len_u64(size_of::<MemoryBasicInformation>()),
        ],
    );
    assert_eq!(outcome.status, ApiStatus::Fault);
}
