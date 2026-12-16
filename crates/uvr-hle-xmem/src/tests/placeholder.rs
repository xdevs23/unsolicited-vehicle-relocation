// SPDX-License-Identifier: MIT

use uvr_runtime_core::{ApiModule, ApiStatus};

use crate::abi::{
    MEM_COMMIT, MEM_FREE, MEM_PHYSICAL, MEM_PRIVATE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, PAGE_READWRITE,
};
use crate::{XMemAddressSpace, XMemModule};

use super::{mut_ptr_u64, ptr_u64, query_mbi, read_u32_at, sym, write_u32_at};

const PAGE_64K: u64 = 64 * 1024;

#[test]
fn replace_placeholder_rejects_unreserved_and_out_of_bounds_addresses() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let replace_flags = MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER;

    let arbitrary = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0x0001_0000_0000,
            PAGE_64K,
            u64::from(replace_flags),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(arbitrary.status, ApiStatus::InvalidArgument);

    let heap = module.invoke(&sym("XMemAlloc"), &[PAGE_64K, 15u64 << 24]);
    assert_eq!(heap.status, ApiStatus::Ok);
    let heap_base = heap.return_value;
    write_u32_at(heap_base, 0xA1B2_C3D4);

    let on_heap = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            heap_base,
            PAGE_64K,
            u64::from(replace_flags),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(on_heap.status, ApiStatus::InvalidArgument);
    assert_eq!(read_u32_at(heap_base), 0xA1B2_C3D4);

    let normal_reserve = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_RESERVE),
            0,
            u64::from(PAGE_NOACCESS),
        ],
    );
    assert_eq!(normal_reserve.status, ApiStatus::Ok);
    let normal_base = normal_reserve.return_value;

    let on_normal = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            normal_base,
            PAGE_64K,
            u64::from(replace_flags),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(on_normal.status, ApiStatus::InvalidArgument);
    assert_eq!(query_mbi(&module, normal_base).state, MEM_RESERVE);

    let ph = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER),
            0,
            u64::from(PAGE_NOACCESS),
        ],
    );
    assert_eq!(ph.status, ApiStatus::Ok);
    let ph_base = ph.return_value;

    let oversize = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            ph_base,
            PAGE_64K * 2,
            u64::from(replace_flags),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(oversize.status, ApiStatus::InvalidArgument);
    let ph_mbi = query_mbi(&module, ph_base);
    assert_eq!(ph_mbi.state, MEM_RESERVE);
    assert_eq!(ph_mbi.region_size, PAGE_64K);

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[ph_base, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[normal_base, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[heap_base, 0]).status,
        ApiStatus::Ok
    );
}

#[test]
fn placeholder_partial_replace_splits_queries_and_frees_remaining() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let ph = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K * 3,
            u64::from(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER),
            0,
            u64::from(PAGE_NOACCESS),
        ],
    );
    assert_eq!(ph.status, ApiStatus::Ok);
    let base = ph.return_value;

    let initial_mbi = query_mbi(&module, base);
    assert_eq!(initial_mbi.base_address, base);
    assert_eq!(initial_mbi.allocation_base, base);
    assert_eq!(initial_mbi.allocation_protect, PAGE_NOACCESS);
    assert_eq!(initial_mbi.region_size, PAGE_64K * 3);
    assert_eq!(initial_mbi.state, MEM_RESERVE);
    assert_eq!(initial_mbi.protect, PAGE_NOACCESS);
    assert_eq!(initial_mbi.mem_type, MEM_PRIVATE);

    let middle = base + PAGE_64K;
    let right = base + PAGE_64K * 2;
    let replaced = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            middle,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(replaced.status, ApiStatus::Ok);
    assert_eq!(replaced.return_value, middle);
    write_u32_at(middle, 0xCAFE_1337);
    assert_eq!(read_u32_at(middle), 0xCAFE_1337);

    let left_mbi = query_mbi(&module, base);
    assert_eq!(left_mbi.base_address, base);
    assert_eq!(left_mbi.allocation_base, base);
    assert_eq!(left_mbi.region_size, PAGE_64K);
    assert_eq!(left_mbi.state, MEM_RESERVE);
    assert_eq!(left_mbi.protect, PAGE_NOACCESS);

    let middle_mbi = query_mbi(&module, middle);
    assert_eq!(middle_mbi.base_address, middle);
    assert_eq!(middle_mbi.allocation_base, middle);
    assert_eq!(middle_mbi.region_size, PAGE_64K);
    assert_eq!(middle_mbi.state, MEM_COMMIT);
    assert_eq!(middle_mbi.protect, PAGE_READWRITE);

    let right_mbi = query_mbi(&module, right);
    assert_eq!(right_mbi.base_address, right);
    assert_eq!(right_mbi.allocation_base, right);
    assert_eq!(right_mbi.region_size, PAGE_64K);
    assert_eq!(right_mbi.state, MEM_RESERVE);
    assert_eq!(right_mbi.protect, PAGE_NOACCESS);

    let duplicate_replace = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            middle,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(duplicate_replace.status, ApiStatus::InvalidArgument);

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[base, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(query_mbi(&module, base).state, MEM_FREE);

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[right, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(query_mbi(&module, right).state, MEM_FREE);

    assert_eq!(read_u32_at(middle), 0xCAFE_1337);
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[middle, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(query_mbi(&module, middle).state, MEM_FREE);
}

#[test]
fn physical_mapping_rejects_committed_private_and_allows_reserved_or_physical() {
    let module = XMemModule::new(XMemAddressSpace::new());
    let mut count = 1u64;
    let mut pfn = [0u64; 1];
    assert_eq!(
        module
            .invoke(
                &sym("XMemAllocatePhysicalPages"),
                &[
                    0,
                    mut_ptr_u64(&raw mut count),
                    mut_ptr_u64(pfn.as_mut_ptr())
                ],
            )
            .status,
        ApiStatus::Ok
    );

    let private_committed = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_COMMIT),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(private_committed.status, ApiStatus::Ok);
    let priv_va = private_committed.return_value;
    write_u32_at(priv_va, 0xDEAD_BEEF);

    let rejected = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[priv_va, 1, ptr_u64(pfn.as_ptr())],
    );
    assert_eq!(rejected.status, ApiStatus::InvalidArgument);
    assert_eq!(read_u32_at(priv_va), 0xDEAD_BEEF);

    let reserved_only = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_RESERVE),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(reserved_only.status, ApiStatus::Ok);
    let res_va = reserved_only.return_value;
    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[res_va, 1, ptr_u64(pfn.as_ptr())]
            )
            .status,
        ApiStatus::Ok
    );
    write_u32_at(res_va, 0x1357_2468);
    assert_eq!(read_u32_at(res_va), 0x1357_2468);

    let physical_committed = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K,
            u64::from(MEM_RESERVE | MEM_PHYSICAL | MEM_COMMIT),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(physical_committed.status, ApiStatus::Ok);
    let phys_va = physical_committed.return_value;
    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[phys_va, 1, ptr_u64(pfn.as_ptr())],
            )
            .status,
        ApiStatus::Ok
    );
    assert_eq!(read_u32_at(phys_va), 0x1357_2468);

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[priv_va, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[res_va, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[phys_va, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[1, ptr_u64(pfn.as_ptr())])
            .status,
        ApiStatus::Ok
    );
}
