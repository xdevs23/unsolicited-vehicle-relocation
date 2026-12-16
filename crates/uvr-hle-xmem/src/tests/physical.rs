// SPDX-License-Identifier: MIT

use uvr_runtime_core::{ApiModule, ApiStatus};

use crate::abi::{
    MEM_2MB_PAGES, MEM_COMMIT, MEM_MAPPED, MEM_PHYSICAL, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, PAGE_GRAPHICS_READWRITE, PAGE_NOACCESS, PAGE_READWRITE,
};
use crate::{XMemAddressSpace, XMemModule};

use super::{
    len_u64, mut_ptr_u64, ptr_u64, query_mbi, read_u32_at, slice_from_va, slice_from_va_mut, sym,
    write_u32_at,
};

const PAGE_64K_U64: u64 = 64 * 1024;
const PAGE_64K_USIZE: usize = 64 * 1024;
const PAGE_2M_U64: u64 = 2 * 1024 * 1024;
const MEM_LARGE_PAGES: u32 = 0x2000_0000;

fn reserve_64k_pages(module: &XMemModule, count: u64) -> u64 {
    let outcome = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K_U64 * count,
            u64::from(MEM_RESERVE | MEM_PHYSICAL),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_ne!(outcome.return_value, 0);
    outcome.return_value
}

fn allocate_physical_pages(module: &XMemModule, flags: u32, count: usize) -> Vec<u64> {
    let mut page_count = len_u64(count);
    let mut pfns = vec![0u64; count];
    let alloc = module.invoke(
        &sym("XMemAllocatePhysicalPages"),
        &[
            u64::from(flags),
            mut_ptr_u64(&raw mut page_count),
            mut_ptr_u64(pfns.as_mut_ptr()),
        ],
    );
    assert_eq!(alloc.status, ApiStatus::Ok);
    assert_eq!(alloc.return_value, 1);
    assert_eq!(page_count, len_u64(count));
    pfns
}

#[test]
fn physical_pages_alias_coherence_across_two_virtual_addresses() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let pfns = allocate_physical_pages(&module, 0, 2);
    assert_eq!(pfns[0], 16);
    assert_eq!(pfns[1], 32);
    assert_eq!(pfns[0] & 0xF, 0);
    assert_eq!(pfns[1] & 0xF, 0);
    assert_ne!(pfns[0] >> 4, pfns[1] >> 4);

    let va1 = reserve_64k_pages(&module, 2);
    let va2 = reserve_64k_pages(&module, 2);
    assert_ne!(va1, va2);

    let map1 = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[va1, 2, ptr_u64(pfns.as_ptr())],
    );
    let map2 = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[va2, 2, ptr_u64(pfns.as_ptr())],
    );
    assert_eq!(map1.status, ApiStatus::Ok);
    assert_eq!(map1.return_value, va1);
    assert_eq!(map2.status, ApiStatus::Ok);
    assert_eq!(map2.return_value, va2);

    write_u32_at(va1, 0xCAFE_BABEu32);
    write_u32_at(va1 + PAGE_64K_U64 + 64, 0xA5A5_5A5Au32);
    assert_eq!(read_u32_at(va2), 0xCAFE_BABEu32);
    assert_eq!(read_u32_at(va2 + PAGE_64K_U64 + 64), 0xA5A5_5A5Au32);

    write_u32_at(va2 + 128, 0x0BAD_F00Du32);
    assert_eq!(read_u32_at(va1 + 128), 0x0BAD_F00Du32);

    let mbi = query_mbi(&module, va1);
    assert_eq!(mbi.state, MEM_COMMIT);
    assert_eq!(mbi.mem_type, MEM_MAPPED);
    assert_eq!(mbi.region_size, PAGE_64K_U64 * 2);

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va1, 2, 0])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(read_u32_at(va2), 0xCAFE_BABEu32);
    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va2, 2, 0])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[va1, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[va2, 0]).status,
        ApiStatus::Ok
    );
    let free_phys = module.invoke(&sym("XMemFreePhysicalPages"), &[2, ptr_u64(pfns.as_ptr())]);
    assert_eq!(free_phys.status, ApiStatus::Ok);
    assert_eq!(free_phys.return_value, 1);
}

#[test]
fn physical_pages_scatter_maps_non_contiguous_pages_into_contiguous_va() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let pfns = allocate_physical_pages(&module, 0, 4);

    let staging = reserve_64k_pages(&module, 4);
    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[staging, 4, ptr_u64(pfns.as_ptr())],
            )
            .status,
        ApiStatus::Ok
    );

    for (idx, tag) in [0x11u8, 0x22, 0x33, 0x44].into_iter().enumerate() {
        let offset = len_u64(idx) * PAGE_64K_U64;
        let bytes = slice_from_va_mut(staging + offset, PAGE_64K_USIZE);
        bytes.fill(tag);
        bytes[0] = tag.wrapping_add(1);
        bytes[PAGE_64K_USIZE - 1] = tag.wrapping_add(2);
    }

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[staging, 4, 0])
            .status,
        ApiStatus::Ok
    );

    let dst = reserve_64k_pages(&module, 3);
    let scatter_vas = [dst, dst + PAGE_64K_U64, dst + PAGE_64K_U64 * 2];
    let scatter_pfns = [pfns[3], pfns[0], pfns[2]];
    let scatter = module.invoke(
        &sym("XMemMapPhysicalPagesScatter"),
        &[
            ptr_u64(scatter_vas.as_ptr()),
            3,
            ptr_u64(scatter_pfns.as_ptr()),
        ],
    );
    assert_eq!(scatter.status, ApiStatus::Ok);
    assert_eq!(scatter.return_value, 1);

    let view = slice_from_va(dst, PAGE_64K_USIZE * 3);
    for (slot, expected_tag) in [0x44u8, 0x11, 0x33].into_iter().enumerate() {
        let base = slot * PAGE_64K_USIZE;
        assert_eq!(view[base], expected_tag.wrapping_add(1));
        assert_eq!(view[base + 1], expected_tag);
        assert_eq!(view[base + PAGE_64K_USIZE / 2], expected_tag);
        assert_eq!(view[base + PAGE_64K_USIZE - 2], expected_tag);
        assert_eq!(
            view[base + PAGE_64K_USIZE - 1],
            expected_tag.wrapping_add(2)
        );
    }

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[dst, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[staging, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[4, ptr_u64(pfns.as_ptr())])
            .status,
        ApiStatus::Ok
    );
}

#[test]
fn large_physical_reservation_maps_both_64k_pool_and_2m_pages() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let gfx_rw = PAGE_READWRITE | PAGE_GRAPHICS_READWRITE;
    let large_alloc_type = MEM_RESERVE | MEM_PHYSICAL | MEM_2MB_PAGES;

    let va_sub = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_2M_U64,
            u64::from(large_alloc_type),
            0x21,
            u64::from(gfx_rw),
        ],
    );
    assert_eq!(va_sub.status, ApiStatus::Ok);
    let base_sub = va_sub.return_value;
    assert_ne!(base_sub, 0);
    assert_eq!(base_sub % PAGE_2M_U64, 0);
    assert_eq!(query_mbi(&module, base_sub).allocation_protect, gfx_rw);

    let pfns_64k = allocate_physical_pages(&module, 0x380, 2);
    assert_eq!(pfns_64k[0] % 16, 0);
    assert_eq!(pfns_64k[1] % 16, 0);
    assert_ne!(pfns_64k[0] >> 4, pfns_64k[1] >> 4);

    let map_sub = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[base_sub, 2, ptr_u64(pfns_64k.as_ptr())],
    );
    assert_eq!(map_sub.status, ApiStatus::Ok);
    assert_eq!(map_sub.return_value, base_sub);
    write_u32_at(base_sub, 0x1111_2222);
    write_u32_at(base_sub + PAGE_64K_U64, 0x3333_4444);
    assert_eq!(read_u32_at(base_sub), 0x1111_2222);
    assert_eq!(read_u32_at(base_sub + PAGE_64K_U64), 0x3333_4444);
    assert_eq!(query_mbi(&module, base_sub).protect, gfx_rw);

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[base_sub, 2, 0])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[base_sub, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module
            .invoke(
                &sym("XMemFreePhysicalPages"),
                &[2, ptr_u64(pfns_64k.as_ptr())],
            )
            .status,
        ApiStatus::Ok
    );

    let va_2m = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_2M_U64,
            u64::from(large_alloc_type),
            0x21,
            u64::from(gfx_rw),
        ],
    );
    assert_eq!(va_2m.status, ApiStatus::Ok);
    let base_2m = va_2m.return_value;
    assert_eq!(base_2m % PAGE_2M_U64, 0);

    let pfns_2m = allocate_physical_pages(&module, MEM_2MB_PAGES, 1);
    assert_eq!(pfns_2m[0] % 512, 0);
    assert!(pfns_2m[0] >= 512);

    let map_2m = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[base_2m, 1, ptr_u64(pfns_2m.as_ptr())],
    );
    assert_eq!(map_2m.status, ApiStatus::Ok);
    assert_eq!(map_2m.return_value, base_2m);
    write_u32_at(base_2m + PAGE_2M_U64 - 4, 0xDEAD_C0DE);
    assert_eq!(read_u32_at(base_2m + PAGE_2M_U64 - 4), 0xDEAD_C0DE);

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[base_2m, 1, 0])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[base_2m, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module
            .invoke(
                &sym("XMemFreePhysicalPages"),
                &[1, ptr_u64(pfns_2m.as_ptr())],
            )
            .status,
        ApiStatus::Ok
    );
}

#[test]
fn placeholder_reserve_and_split_replace_maps_physical_pages() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let ph = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K_U64 * 2,
            u64::from(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER),
            0,
            u64::from(PAGE_NOACCESS),
        ],
    );
    assert_eq!(ph.status, ApiStatus::Ok);
    let base = ph.return_value;
    assert_ne!(base, 0);
    assert_eq!(base % PAGE_64K_U64, 0);

    let first_va = base;
    let second_va = base + PAGE_64K_U64;
    let replace_flags = MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_PHYSICAL | MEM_LARGE_PAGES;
    let first = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            first_va,
            PAGE_64K_U64,
            u64::from(replace_flags),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(first.status, ApiStatus::Ok);
    assert_eq!(first.return_value, first_va);

    let second = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            second_va,
            PAGE_64K_U64,
            u64::from(replace_flags),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(second.status, ApiStatus::Ok);
    assert_eq!(second.return_value, second_va);

    let pfns = allocate_physical_pages(&module, MEM_LARGE_PAGES, 2);
    assert_eq!(pfns[0] % 16, 0);
    assert_eq!(pfns[1] % 16, 0);

    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[first_va, 1, ptr_u64(&raw const pfns[0])],
            )
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[second_va, 1, ptr_u64(&raw const pfns[1])],
            )
            .status,
        ApiStatus::Ok
    );

    write_u32_at(first_va, 0x1234_5678);
    write_u32_at(second_va + PAGE_64K_U64 - 4, 0x8765_4321);
    assert_eq!(read_u32_at(first_va), 0x1234_5678);
    assert_eq!(read_u32_at(second_va + PAGE_64K_U64 - 4), 0x8765_4321);

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[first_va, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[second_va, 0]).status,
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
fn scatter_mapping_unmaps_zero_pfn_slots_mixed_with_live_pfns() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let va_res = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K_U64 * 3,
            u64::from(MEM_RESERVE | MEM_PHYSICAL | MEM_LARGE_PAGES),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(va_res.status, ApiStatus::Ok);
    let base = va_res.return_value;
    let pfns = allocate_physical_pages(&module, MEM_LARGE_PAGES, 2);

    let vas = [base, base + PAGE_64K_U64, base + PAGE_64K_U64 * 2];
    let mixed = [pfns[0], 0, pfns[1]];
    let scatter_map = module.invoke(
        &sym("XMemMapPhysicalPagesScatter"),
        &[ptr_u64(vas.as_ptr()), 3, ptr_u64(mixed.as_ptr())],
    );
    assert_eq!(scatter_map.status, ApiStatus::Ok);
    assert_eq!(scatter_map.return_value, 1);

    write_u32_at(vas[0], 0xCAFE_0001);
    write_u32_at(vas[2], 0xCAFE_0002);
    assert_eq!(read_u32_at(vas[0]), 0xCAFE_0001);
    assert_eq!(read_u32_at(vas[2]), 0xCAFE_0002);

    let unmap_first = [0, 0, pfns[1]];
    let scatter_unmap = module.invoke(
        &sym("XMemMapPhysicalPagesScatter"),
        &[ptr_u64(vas.as_ptr()), 3, ptr_u64(unmap_first.as_ptr())],
    );
    assert_eq!(scatter_unmap.status, ApiStatus::Ok);
    assert_eq!(read_u32_at(vas[2]), 0xCAFE_0002);

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[base, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[2, ptr_u64(pfns.as_ptr())])
            .status,
        ApiStatus::Ok
    );
}
