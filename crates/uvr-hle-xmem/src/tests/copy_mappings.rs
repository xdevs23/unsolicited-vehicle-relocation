// SPDX-License-Identifier: MIT

use uvr_runtime_core::{
    ApiModule, ApiStatus, MemoryProtect, PageMappingBatch, PageMappingRange, PhysicalPageStore,
};

use crate::abi::{
    MEM_COMMIT, MEM_PHYSICAL, MEM_RESERVE, PAGE_GRAPHICS_NOACCESS, PAGE_NOACCESS, PAGE_READWRITE,
};
use crate::{XMemAddressSpace, XMemModule};

use super::{len_u64, mut_ptr_u64, ptr_u64, read_u32_at, slice_from_va_mut, sym, write_u32_at};

pub(super) const PAGE_64K_U64: u64 = 64 * 1024;
const PAGE_64K_USIZE: usize = 64 * 1024;
const PROT_GPU_NOACCESS: u32 = PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS;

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
    assert_eq!(page_count, len_u64(count));
    pfns
}

pub(super) fn reserve_physical_region(module: &XMemModule, pages: u64, protect: u32) -> u64 {
    let alloc = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K_U64 * pages,
            u64::from(MEM_RESERVE | MEM_PHYSICAL),
            0,
            u64::from(protect),
        ],
    );
    assert_eq!(alloc.status, ApiStatus::Ok);
    assert_ne!(alloc.return_value, 0);
    alloc.return_value
}

pub(super) fn setup_mapped_pool(module: &XMemModule, pages: usize) -> (u64, Vec<u64>) {
    let pfns = allocate_64k_pfns(module, pages);
    let pool_va = reserve_physical_region(module, len_u64(pages), PAGE_READWRITE);
    let mapped = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[pool_va, len_u64(pages), ptr_u64(pfns.as_ptr())],
    );
    assert_eq!(mapped.status, ApiStatus::Ok);
    (pool_va, pfns)
}

pub(super) fn free_regions_and_pfns(module: &XMemModule, vas: &[u64], pfns: &[u64]) {
    for &va in vas {
        assert_eq!(
            module.invoke(&sym("XMemFree"), &[va, 0]).status,
            ApiStatus::Ok
        );
    }
    assert_eq!(
        module
            .invoke(
                &sym("XMemFreePhysicalPages"),
                &[len_u64(pfns.len()), ptr_u64(pfns.as_ptr())],
            )
            .status,
        ApiStatus::Ok
    );
}

fn copy_single_batch(
    space: &XMemAddressSpace,
    pool_va: u64,
    pool_pages: u32,
    destination_va: u64,
    ranges: &[PageMappingRange],
) {
    assert!(
        space
            .copy_page_mappings(
                pool_va,
                pool_pages,
                &[PageMappingBatch {
                    destination_va,
                    ranges,
                }],
            )
            .is_ok()
    );
}

#[test]
fn copy_page_mappings_all_range_kinds_into_noaccess_region_and_live_pool_writes() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let (pool_va, pfns) = setup_mapped_pool(&module, 4);

    {
        let pool_bytes = slice_from_va_mut(pool_va, PAGE_64K_USIZE * 4);
        for (idx, fill) in [0x11u8, 0x22, 0x33, 0x44].into_iter().enumerate() {
            pool_bytes[PAGE_64K_USIZE * idx..PAGE_64K_USIZE * idx + 16].fill(fill);
        }
    }

    assert_eq!(PROT_GPU_NOACCESS, 0x801);
    let dst_va = reserve_physical_region(&module, 6, PROT_GPU_NOACCESS);
    copy_single_batch(
        &space,
        pool_va,
        4,
        dst_va + PAGE_64K_U64 * 5,
        &[PageMappingRange::CopyFromPool {
            pool_page_start: 3,
            page_count: 1,
        }],
    );

    let ranges = [
        PageMappingRange::CopyFromPool {
            pool_page_start: 0,
            page_count: 2,
        },
        PageMappingRange::RepeatPoolPage {
            pool_page: 2,
            page_count: 2,
        },
        PageMappingRange::Unmap { page_count: 1 },
        PageMappingRange::LeaveUnchanged { page_count: 1 },
    ];
    copy_single_batch(&space, pool_va, 4, dst_va, &ranges);

    let mut out = vec![0xEEu8; PAGE_64K_USIZE * 6];
    assert!(matches!(
        space.read_virtual_range(dst_va, &mut out),
        Ok(true)
    ));
    for (page, fill) in [(0, 0x11u8), (1, 0x22), (2, 0x33), (3, 0x33), (5, 0x44)] {
        assert_eq!(
            &out[PAGE_64K_USIZE * page..PAGE_64K_USIZE * page + 16],
            &[fill; 16]
        );
    }
    assert!(
        out[PAGE_64K_USIZE * 4..PAGE_64K_USIZE * 5]
            .iter()
            .all(|&b| b == 0)
    );

    {
        let pool_bytes = slice_from_va_mut(pool_va, PAGE_64K_USIZE * 4);
        pool_bytes[0..16].fill(0xAA);
        pool_bytes[PAGE_64K_USIZE * 2..PAGE_64K_USIZE * 2 + 16].fill(0xBB);
    }

    let mut live_out = vec![0u8; PAGE_64K_USIZE * 6];
    assert!(matches!(
        space.read_virtual_range(dst_va, &mut live_out),
        Ok(true)
    ));
    assert_eq!(&live_out[0..16], &[0xAA; 16]);
    assert_eq!(
        &live_out[PAGE_64K_USIZE * 2..PAGE_64K_USIZE * 2 + 16],
        &[0xBB; 16]
    );
    assert_eq!(
        &live_out[PAGE_64K_USIZE * 3..PAGE_64K_USIZE * 3 + 16],
        &[0xBB; 16]
    );

    copy_single_batch(
        &space,
        0,
        0,
        dst_va + PAGE_64K_U64 * 5,
        &[PageMappingRange::Unmap { page_count: 1 }],
    );
    let mut page5 = vec![0xFFu8; 32];
    assert!(matches!(
        space.read_virtual_range(dst_va + PAGE_64K_U64 * 5, &mut page5),
        Ok(false)
    ));

    free_regions_and_pfns(&module, &[dst_va, pool_va], &pfns);
}

#[test]
fn protect_range_upgrades_prot_none_mapped_physical_page_to_readwrite_and_downgrades() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let (pool_va, pfns) = setup_mapped_pool(&module, 2);
    write_u32_at(pool_va, 0xCAFE_1234);
    write_u32_at(pool_va + PAGE_64K_U64, 0xDEAD_5678);

    let dst_va = reserve_physical_region(&module, 2, PROT_GPU_NOACCESS);
    let ranges = [PageMappingRange::CopyFromPool {
        pool_page_start: 0,
        page_count: 2,
    }];
    assert!(
        space
            .copy_page_mappings(
                pool_va,
                2,
                &[PageMappingBatch {
                    destination_va: dst_va,
                    ranges: &ranges,
                }],
            )
            .is_ok()
    );

    let prev = space.protect_range(
        dst_va,
        PAGE_64K_U64 * 2,
        MemoryProtect::ReadWrite,
        PAGE_READWRITE,
    );
    assert_eq!(prev.ok(), Some(MemoryProtect::NoAccess));
    assert_eq!(read_u32_at(dst_va), 0xCAFE_1234);
    assert_eq!(read_u32_at(dst_va + PAGE_64K_U64), 0xDEAD_5678);

    write_u32_at(dst_va, 0x1122_3344);
    write_u32_at(dst_va + PAGE_64K_U64, 0x5566_7788);
    assert_eq!(read_u32_at(pool_va), 0x1122_3344);
    assert_eq!(read_u32_at(pool_va + PAGE_64K_U64), 0x5566_7788);

    let prev_rw = space.protect_range(
        dst_va,
        PAGE_64K_U64 * 2,
        MemoryProtect::NoAccess,
        PAGE_NOACCESS,
    );
    assert_eq!(prev_rw.ok(), Some(MemoryProtect::ReadWrite));

    write_u32_at(pool_va, 0x99AA_BBCC);
    let mut read_back = [0u8; 4];
    assert!(matches!(
        space.read_virtual_range(dst_va, &mut read_back),
        Ok(true)
    ));
    assert_eq!(u32::from_le_bytes(read_back), 0x99AA_BBCC);

    let upgraded = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            dst_va,
            PAGE_64K_U64,
            u64::from(MEM_COMMIT),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(upgraded.status, ApiStatus::Ok);
    assert_eq!(read_u32_at(dst_va), 0x99AA_BBCC);

    free_regions_and_pfns(&module, &[dst_va, pool_va], &pfns);
}

#[test]
fn copy_page_mappings_rejects_invalid_ranges_unaligned_dst_and_unmapped_pool() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let (pool_va, pfns) = setup_mapped_pool(&module, 2);
    let dst_va = reserve_physical_region(&module, 2, PROT_GPU_NOACCESS);

    let single = |p_va, p_cnt, d_va, range| {
        let ranges = [range];
        space.copy_page_mappings(
            p_va,
            p_cnt,
            &[PageMappingBatch {
                destination_va: d_va,
                ranges: &ranges,
            }],
        )
    };

    assert!(
        single(
            pool_va,
            2,
            dst_va,
            PageMappingRange::CopyFromPool {
                pool_page_start: 1,
                page_count: 2,
            },
        )
        .is_err()
    );
    assert!(
        single(
            pool_va,
            2,
            dst_va,
            PageMappingRange::RepeatPoolPage {
                pool_page: 2,
                page_count: 1,
            },
        )
        .is_err()
    );

    let valid = PageMappingRange::CopyFromPool {
        pool_page_start: 0,
        page_count: 1,
    };
    assert!(single(pool_va, 2, dst_va + 4096, valid).is_err());
    assert!(single(0x1000_0000_0000, 2, dst_va, valid).is_err());

    let committed_pool = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K_U64,
            u64::from(MEM_RESERVE | MEM_COMMIT),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(committed_pool.status, ApiStatus::Ok);
    assert!(single(committed_pool.return_value, 1, dst_va, valid).is_err());

    free_regions_and_pfns(
        &module,
        &[committed_pool.return_value, dst_va, pool_va],
        &pfns,
    );
}

#[test]
fn remapping_thousands_of_aliased_pages_keeps_the_write_log_complete_and_coalesced() {
    const REMAPPED: usize = 3200;
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let (pool_va, pfns) = setup_mapped_pool(&module, REMAPPED + 1);
    let pool_pages = u32::try_from(REMAPPED + 1).unwrap_or(0);
    let dst_va = reserve_physical_region(&module, len_u64(REMAPPED * 2), PAGE_READWRITE);
    let spread_from = |pool_start: u32| -> Vec<PageMappingRange> {
        (0..REMAPPED)
            .flat_map(|page| {
                [
                    PageMappingRange::CopyFromPool {
                        pool_page_start: pool_start + u32::try_from(page).unwrap_or(0),
                        page_count: 1,
                    },
                    PageMappingRange::LeaveUnchanged { page_count: 1 },
                ]
            })
            .collect()
    };
    copy_single_batch(&space, pool_va, pool_pages, dst_va, &spread_from(0));

    let written_since = |cursor: u64| {
        space
            .written_virtual_ranges_since(cursor)
            .unwrap_or_else(|err| panic!("written_virtual_ranges_since failed: {err}"))
    };
    let (before, _) = written_since(0);
    copy_single_batch(&space, pool_va, pool_pages, dst_va, &spread_from(1));
    let (after, Some(ranges)) = written_since(before) else {
        panic!("remapping {REMAPPED} pages must not overflow the write log");
    };
    assert_eq!(after, before + 1);
    let mut expected: Vec<(u64, u64)> = (0..REMAPPED)
        .map(|page| {
            let start = dst_va + PAGE_64K_U64 * len_u64(page * 2);
            (start, start + PAGE_64K_U64)
        })
        .collect();
    expected.push((pool_va, pool_va + PAGE_64K_U64 * len_u64(REMAPPED + 1)));
    expected.sort_unstable();
    assert_eq!(ranges, expected);

    free_regions_and_pfns(&module, &[dst_va, pool_va], &pfns);
}
