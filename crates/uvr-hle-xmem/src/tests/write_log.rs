// SPDX-License-Identifier: MIT

use std::sync::Arc;

use rustix::fs::{Mode, OFlags, open};
use uvr_runtime_core::{ApiModule, ApiStatus, PhysicalPageStore};

use crate::abi::{MEM_PHYSICAL, MEM_RESERVE, PAGE_READWRITE, PageGranule};
use crate::arena::{PageState, XMemArena};
use crate::error::{OsOperation, XmemError};
use crate::phys_io::write_page_targets;
use crate::slab::{PageIoTarget, SlabPageIoTarget};
use crate::sys::create_memfd;
use crate::{XMemAddressSpace, XMemModule};

use super::{len_u64, mut_ptr_u64, ptr_u64, sym};

const PAGE_64K_U64: u64 = PageGranule::Size64KiB.bytes();
const PAGE_64K_USIZE: usize = 64 * 1024;

fn allocate_64k_pfns(module: &XMemModule, count: usize) -> Vec<u64> {
    let mut page_count = len_u64(count);
    let mut pfns = vec![0u64; count];
    let alloc = module.invoke(
        &sym("XMemAllocatePhysicalPages"),
        &[
            0,
            mut_ptr_u64(&raw mut page_count),
            mut_ptr_u64(pfns.as_mut_ptr()),
        ],
    );
    assert_eq!(alloc.status, ApiStatus::Ok);
    assert_eq!(alloc.return_value, 1);
    pfns
}

fn reserve_physical_va(module: &XMemModule, page_count: u64) -> u64 {
    let outcome = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K_U64 * page_count,
            u64::from(MEM_RESERVE | MEM_PHYSICAL),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_ne!(outcome.return_value, 0);
    outcome.return_value
}

fn coalesce_expected(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        if let Some((_, last_end)) = out.last_mut()
            && start <= *last_end
        {
            *last_end = (*last_end).max(end);
        } else {
            out.push((start, end));
        }
    }
    out
}

fn query_aliased(space: &XMemAddressSpace) -> Vec<(u64, u64)> {
    match space.aliased_virtual_ranges() {
        Ok(Some(ranges)) => ranges,
        other => panic!("expected Ok(Some(..)) from aliased_virtual_ranges, got {other:?}"),
    }
}

fn query_written(space: &XMemAddressSpace, cursor: u64) -> (u64, Option<Vec<(u64, u64)>>) {
    space
        .written_virtual_ranges_since(cursor)
        .unwrap_or_else(|err| panic!("written_virtual_ranges_since({cursor}) failed: {err}"))
}

#[test]
fn aliased_virtual_ranges_tracks_transitions_and_notifies_write_log() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 2);
    let va_a = reserve_physical_va(&module, 2);
    let va_b = reserve_physical_va(&module, 1);

    assert_eq!(query_aliased(&space), Vec::new());

    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[va_a, 2, ptr_u64(pfns.as_ptr())]
            )
            .status,
        ApiStatus::Ok
    );
    assert_eq!(query_aliased(&space), Vec::new());
    let (c_single, _) = query_written(&space, 0);

    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[va_b, 1, ptr_u64(pfns.as_ptr())]
            )
            .status,
        ApiStatus::Ok
    );

    let expected_alias = coalesce_expected(vec![
        (va_a, va_a + PAGE_64K_U64),
        (va_b, va_b + PAGE_64K_U64),
    ]);
    assert_eq!(query_aliased(&space), expected_alias);

    let (c_aliased, Some(alias_writes)) = query_written(&space, c_single) else {
        panic!("expected Some write ranges after alias creation");
    };
    assert!(c_aliased > c_single);
    assert!(
        alias_writes
            .iter()
            .any(|&(s, e)| s <= va_a && e >= va_a + PAGE_64K_U64)
    );
    assert!(
        alias_writes
            .iter()
            .any(|&(s, e)| s <= va_b && e >= va_b + PAGE_64K_U64)
    );

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va_b, 1, 0])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(query_aliased(&space), Vec::new());
    let (c_unaliased, Some(unalias_writes)) = query_written(&space, c_aliased) else {
        panic!("expected Some write ranges after alias removal");
    };
    assert!(c_unaliased > c_aliased);
    assert!(
        unalias_writes
            .iter()
            .any(|&(s, e)| s <= va_a && e >= va_a + PAGE_64K_U64)
    );

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va_a, 2, 0])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(query_aliased(&space), Vec::new());

    for va in [va_a, va_b] {
        assert_eq!(
            module.invoke(&sym("XMemFree"), &[va, 0]).status,
            ApiStatus::Ok
        );
    }
    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[2, ptr_u64(pfns.as_ptr())])
            .status,
        ApiStatus::Ok
    );
}

#[test]
fn partial_pwrite_failure_still_counts_attempted_chunk_for_write_log() {
    let writable_fd = Arc::new(
        create_memfd(c"uvr-partial-pwrite-test", PAGE_64K_U64)
            .unwrap_or_else(|err| panic!("create_memfd failed: {err}")),
    );
    let readonly_fd = Arc::new(
        open(
            c"/dev/null",
            OFlags::RDONLY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|err| panic!("open /dev/null failed: {err}")),
    );

    let targets_first_fail = vec![PageIoTarget::Backed(SlabPageIoTarget {
        fd: Arc::clone(&readonly_fd),
        offset: 0,
        page_bytes: PAGE_64K_U64,
    })];
    let payload_small = vec![0xABu8; 4096];
    let (attempted0, err0) = write_page_targets(&targets_first_fail, 128, &payload_small)
        .unwrap_or_else(|err| panic!("unexpected validation error: {err}"));
    assert_eq!(attempted0, 4096);
    assert!(matches!(
        err0,
        Some(XmemError::Os {
            operation: OsOperation::Pwrite,
            ..
        })
    ));

    let targets_second_fail = vec![
        PageIoTarget::Backed(SlabPageIoTarget {
            fd: writable_fd,
            offset: 0,
            page_bytes: PAGE_64K_U64,
        }),
        PageIoTarget::Backed(SlabPageIoTarget {
            fd: readonly_fd,
            offset: 0,
            page_bytes: PAGE_64K_U64,
        }),
    ];
    let payload_two_pages = vec![0xCDu8; PAGE_64K_USIZE + 2048];
    let (attempted1, err1) = write_page_targets(&targets_second_fail, 0, &payload_two_pages)
        .unwrap_or_else(|err| panic!("unexpected validation error: {err}"));
    assert_eq!(attempted1, PAGE_64K_USIZE + 2048);
    assert!(matches!(
        err1,
        Some(XmemError::Os {
            operation: OsOperation::Pwrite,
            ..
        })
    ));

    let mut arena = XMemArena::new();
    let pfns = arena
        .allocate_physical_pages(PageGranule::Size64KiB, 2, None)
        .unwrap_or_else(|err| panic!("allocate_physical_pages failed: {err}"));
    let va0 = 0x0000_2000_0000_0000u64;
    let va1 = va0 + PAGE_64K_U64;
    arena.update_mapped_pfn_index(
        va0,
        PAGE_64K_U64,
        PageState::Reserved,
        PageState::MappedPhysical {
            pfn: pfns[0],
            protect: uvr_runtime_core::MemoryProtect::ReadWrite,
            raw_protect: PAGE_READWRITE,
        },
    );
    arena.update_mapped_pfn_index(
        va1,
        PAGE_64K_U64,
        PageState::Reserved,
        PageState::MappedPhysical {
            pfn: pfns[1],
            protect: uvr_runtime_core::MemoryProtect::ReadWrite,
            raw_protect: PAGE_READWRITE,
        },
    );
    arena.record_physical_page_writes(&pfns, 0, attempted1);
    let (_, Some(recorded)) = arena.written_virtual_ranges_since(0) else {
        panic!("expected recorded ranges");
    };
    assert_eq!(recorded, vec![(va0, va1 + 2048)]);
}

fn query_aliased_versioned(
    space: &XMemAddressSpace,
    since_gen: u64,
) -> (u64, Option<Vec<(u64, u64)>>) {
    match space.aliased_virtual_ranges_versioned(since_gen) {
        Ok(Some(res)) => res,
        other => panic!(
            "expected Ok(Some(..)) from aliased_virtual_ranges_versioned({since_gen}), got {other:?}"
        ),
    }
}

fn query_expand_aliased(space: &XMemAddressSpace, dirty: &[(u64, u64)]) -> Vec<(u64, u64)> {
    match space.expand_aliased_dirty_ranges(dirty) {
        Ok(Some(res)) => res,
        other => panic!("expected Ok(Some(..)) from expand_aliased_dirty_ranges, got {other:?}"),
    }
}

#[test]
fn aliased_virtual_ranges_versioned_tracks_unchanged_and_multi_alias_mutations() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 2);
    let va_a = reserve_physical_va(&module, 2);
    let va_b = reserve_physical_va(&module, 1);
    let va_c = reserve_physical_va(&module, 1);

    let (gen0, initial) = query_aliased_versioned(&space, 0);
    assert!(gen0 >= 1);
    assert_eq!(initial, Some(Vec::new()));
    assert_eq!(query_aliased_versioned(&space, gen0), (gen0, None));

    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[va_a, 2, ptr_u64(pfns.as_ptr())]
            )
            .status,
        ApiStatus::Ok
    );
    assert_eq!(query_aliased_versioned(&space, gen0), (gen0, None));

    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[va_b, 1, ptr_u64(pfns.as_ptr())]
            )
            .status,
        ApiStatus::Ok
    );
    let (gen1, Some(mut ranges1)) = query_aliased_versioned(&space, gen0) else {
        panic!("expected updated alias ranges after adding 2nd alias");
    };
    assert_ne!(gen1, gen0);
    let expected2 = coalesce_expected(vec![
        (va_a, va_a + PAGE_64K_U64),
        (va_b, va_b + PAGE_64K_U64),
    ]);
    ranges1.sort_unstable();
    assert_eq!(ranges1, expected2);
    assert_eq!(query_aliased_versioned(&space, gen1), (gen1, None));

    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[va_c, 1, ptr_u64(pfns.as_ptr())]
            )
            .status,
        ApiStatus::Ok
    );
    let (gen2, Some(ranges2)) = query_aliased_versioned(&space, gen1) else {
        panic!("expected updated alias ranges after adding 3rd alias");
    };
    assert_ne!(gen2, gen1);
    let expected3 = coalesce_expected(vec![
        (va_a, va_a + PAGE_64K_U64),
        (va_b, va_b + PAGE_64K_U64),
        (va_c, va_c + PAGE_64K_U64),
    ]);
    assert_eq!(ranges2, expected3);
    assert_eq!(query_aliased_versioned(&space, gen2), (gen2, None));

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va_c, 1, 0])
            .status,
        ApiStatus::Ok
    );
    let (gen3, Some(ranges3)) = query_aliased_versioned(&space, gen2) else {
        panic!("expected updated alias ranges after removing 3rd alias");
    };
    assert_ne!(gen3, gen2);
    assert_eq!(ranges3, expected2);

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va_b, 1, 0])
            .status,
        ApiStatus::Ok
    );
    let (gen4, Some(ranges4)) = query_aliased_versioned(&space, gen3) else {
        panic!("expected updated alias ranges after removing 2nd alias");
    };
    assert_ne!(gen4, gen3);
    assert_eq!(ranges4, Vec::new());

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va_a, 2, 0])
            .status,
        ApiStatus::Ok
    );
    for va in [va_a, va_b, va_c] {
        assert_eq!(
            module.invoke(&sym("XMemFree"), &[va, 0]).status,
            ApiStatus::Ok
        );
    }
    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[2, ptr_u64(pfns.as_ptr())])
            .status,
        ApiStatus::Ok
    );
}

#[test]
fn expand_aliased_dirty_ranges_returns_siblings_and_skips_non_aliased_pages() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 2);
    let va_a = reserve_physical_va(&module, 2);
    let va_b = reserve_physical_va(&module, 1);

    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[va_a, 2, ptr_u64(pfns.as_ptr())]
            )
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[va_b, 1, ptr_u64(pfns.as_ptr())]
            )
            .status,
        ApiStatus::Ok
    );

    let expected_pair = coalesce_expected(vec![
        (va_a, va_a + PAGE_64K_U64),
        (va_b, va_b + PAGE_64K_U64),
    ]);

    assert_eq!(query_expand_aliased(&space, &[]), Vec::new());
    assert_eq!(
        query_expand_aliased(
            &space,
            &[(va_a + PAGE_64K_U64 + 4096, va_a + PAGE_64K_U64 + 8192)]
        ),
        Vec::new()
    );
    assert_eq!(
        query_expand_aliased(&space, &[(va_b + 4096, va_b + 8192)]),
        expected_pair
    );
    assert_eq!(
        query_expand_aliased(&space, &[(va_a + 8192, va_a + 12288)]),
        expected_pair
    );

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va_b, 1, 0])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va_a, 2, 0])
            .status,
        ApiStatus::Ok
    );
    for va in [va_a, va_b] {
        assert_eq!(
            module.invoke(&sym("XMemFree"), &[va, 0]).status,
            ApiStatus::Ok
        );
    }
    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[2, ptr_u64(pfns.as_ptr())])
            .status,
        ApiStatus::Ok
    );
}
