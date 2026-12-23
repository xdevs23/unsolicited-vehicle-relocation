// SPDX-License-Identifier: MIT

use uvr_runtime_core::{ApiModule, ApiStatus, PhysicalPageStore};

use crate::abi::{
    MEM_PHYSICAL, MEM_RESERVE, PAGE_GRAPHICS_READWRITE, PAGE_NOACCESS, PAGE_READWRITE,
};
use crate::{XMemAddressSpace, XMemModule};

use super::{len_u64, mut_ptr_u64, ptr_u64, slice_from_va, slice_from_va_mut, sym};

const PAGE_64K_U64: u64 = 64 * 1024;
const PAGE_64K_USIZE: usize = 64 * 1024;

pub(super) fn allocate_64k_pfns(module: &XMemModule, count: usize) -> Vec<u64> {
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

pub(super) fn reserve_physical_va(module: &XMemModule, page_count: u64) -> u64 {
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

#[test]
fn physical_page_store_writes_and_reads_across_pages_and_aliases_mapped_va() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 3);
    let ordered = [pfns[2], pfns[0], pfns[1]];

    let va = reserve_physical_va(&module, 3);
    let mapped = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[va, 3, ptr_u64(ordered.as_ptr())],
    );
    assert_eq!(mapped.status, ApiStatus::Ok);
    assert_eq!(mapped.return_value, va);

    let first_offset = 12_345usize;
    let payload_len = PAGE_64K_USIZE + 40_000;
    let payload: Vec<u8> = (0..payload_len)
        .map(|idx| u8::try_from((idx * 31 + 7) & 0xFF).unwrap_or(0))
        .collect();

    assert!(space.write_pages(&ordered, first_offset, &payload).is_ok());

    let mapped_view = slice_from_va(va, PAGE_64K_USIZE * 3);
    assert!(mapped_view[..first_offset].iter().all(|&b| b == 0));
    assert_eq!(
        &mapped_view[first_offset..first_offset + payload_len],
        payload.as_slice()
    );
    assert!(
        mapped_view[first_offset + payload_len..]
            .iter()
            .all(|&b| b == 0)
    );

    let mut read_back = vec![0u8; payload_len];
    assert!(
        space
            .read_pages(&ordered, first_offset, &mut read_back)
            .is_ok()
    );
    assert_eq!(read_back, payload);

    let mapped_mut = slice_from_va_mut(va, PAGE_64K_USIZE * 3);
    let patch_offset = PAGE_64K_USIZE - 16;
    let patch = [0xDEu8, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE];
    mapped_mut[patch_offset..patch_offset + patch.len()].copy_from_slice(&patch);

    let mut patched_read = vec![0u8; patch.len()];
    assert!(
        space
            .read_pages(&ordered[..2], patch_offset, &mut patched_read)
            .is_ok()
    );
    assert_eq!(patched_read, patch);

    assert!(space.write_pages(&[], 0, &[]).is_ok());
    assert!(space.read_pages(&[], 0, &mut []).is_ok());

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va, 3, 0])
            .status,
        ApiStatus::Ok
    );
    assert_eq!(
        module.invoke(&sym("XMemFree"), &[va, 0]).status,
        ApiStatus::Ok
    );
    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[3, ptr_u64(pfns.as_ptr())])
            .status,
        ApiStatus::Ok
    );
}

#[test]
fn physical_page_store_rejects_invalid_offsets_overflow_and_freed_pages() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 2);

    let mut buf = vec![0x5Au8; 64];
    assert!(space.write_pages(&pfns, PAGE_64K_USIZE, &buf).is_err());
    assert!(space.read_pages(&pfns, PAGE_64K_USIZE, &mut buf).is_err());
    assert!(space.write_pages(&[], 0, &buf).is_err());
    assert!(space.read_pages(&[], 0, &mut buf).is_err());

    let oversized = vec![0x33u8; PAGE_64K_USIZE * 2];
    assert!(space.write_pages(&pfns, 1, &oversized).is_err());

    let mut oversized_out = vec![0u8; PAGE_64K_USIZE * 2];
    assert!(space.read_pages(&pfns, 1, &mut oversized_out).is_err());

    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[2, ptr_u64(pfns.as_ptr())])
            .status,
        ApiStatus::Ok
    );
    assert!(space.write_pages(&pfns, 0, &buf).is_err());
    assert!(space.read_pages(&pfns, 0, &mut buf).is_err());
}

#[test]
fn read_virtual_range_reads_gpu_only_noaccess_physical_pages_and_handles_reserved_ranges() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 2);

    let payload_a: Vec<u8> = (0..256)
        .map(|i| u8::try_from((i * 17 + 3) & 0xFF).unwrap_or(0))
        .collect();
    let payload_b: Vec<u8> = (0..256)
        .map(|i| u8::try_from((i * 29 + 11) & 0xFF).unwrap_or(0))
        .collect();
    assert!(space.write_pages(&[pfns[0]], 128, &payload_a).is_ok());
    assert!(space.write_pages(&[pfns[1]], 64, &payload_b).is_ok());

    let gpu_only_prot = u64::from(PAGE_NOACCESS | PAGE_GRAPHICS_READWRITE);
    let alloc = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            PAGE_64K_U64 * 3,
            u64::from(MEM_RESERVE | MEM_PHYSICAL),
            0,
            gpu_only_prot,
        ],
    );
    assert_eq!(alloc.status, ApiStatus::Ok);
    let va = alloc.return_value;
    assert_ne!(va, 0);

    let mut reserved_out = vec![0xEEu8; 256];
    assert!(matches!(
        space.read_virtual_range(va, &mut reserved_out),
        Ok(false)
    ));
    assert!(reserved_out.iter().all(|&b| b == 0xEE));

    let mut unmapped_out = vec![0xDDu8; 64];
    assert!(matches!(
        space.read_virtual_range(0x1000, &mut unmapped_out),
        Ok(false)
    ));

    let map_pfns = [pfns[0], 0u64, pfns[1]];
    let mapped = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[va, 3, ptr_u64(map_pfns.as_ptr())],
    );
    assert_eq!(mapped.status, ApiStatus::Ok);

    let mut out = vec![0xFFu8; PAGE_64K_USIZE * 3];
    assert!(matches!(space.read_virtual_range(va, &mut out), Ok(true)));
    assert_eq!(&out[128..128 + payload_a.len()], payload_a.as_slice());
    assert!(
        out[PAGE_64K_USIZE..PAGE_64K_USIZE * 2]
            .iter()
            .all(|&b| b == 0)
    );
    assert_eq!(
        &out[PAGE_64K_USIZE * 2 + 64..PAGE_64K_USIZE * 2 + 64 + payload_b.len()],
        payload_b.as_slice()
    );

    assert_eq!(
        module
            .invoke(&sym("XMemMapPhysicalPages"), &[va, 3, 0])
            .status,
        ApiStatus::Ok
    );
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
fn read_virtual_range_preserves_readable_pages_around_prot_none_and_rejects_wholly_unreadable() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let page_size_u64 = match crate::sys::host_page_size() {
        Ok(sz) => sz,
        Err(err) => panic!("host_page_size failed: {err}"),
    };
    let Ok(page_size) = usize::try_from(page_size_u64) else {
        panic!("host_page_size {page_size_u64} exceeds usize::MAX");
    };
    let total_size = page_size_u64 * 3;
    let alloc = module.invoke(&sym("XMemAlloc"), &[total_size, 0]);
    assert_eq!(alloc.status, ApiStatus::Ok);
    let va = alloc.return_value;
    assert_ne!(va, 0);

    let page0_pattern: Vec<u8> = (0..page_size)
        .map(|i| u8::try_from((i * 7 + 1) & 0xFF).unwrap_or(0))
        .collect();
    let page2_pattern: Vec<u8> = (0..page_size)
        .map(|i| u8::try_from((i * 19 + 3) & 0xFF).unwrap_or(0))
        .collect();
    {
        let dst = slice_from_va_mut(va, page_size * 3);
        dst[..page_size].copy_from_slice(&page0_pattern);
        dst[page_size..page_size * 2].fill(0x99);
        dst[page_size * 2..page_size * 3].copy_from_slice(&page2_pattern);
    }

    assert!(
        crate::sys::protect_va(va + page_size_u64, page_size_u64, crate::sys::PROT_NONE).is_ok()
    );

    let unaligned_off = 37usize;
    let read_len = page_size * 3 - unaligned_off;
    let mut out = vec![0xAAu8; read_len];
    let start_va = va + u64::try_from(unaligned_off).unwrap_or(0);
    assert!(matches!(
        space.read_virtual_range(start_va, &mut out),
        Ok(true)
    ));
    let p0_tail = page_size - unaligned_off;
    assert_eq!(&out[..p0_tail], &page0_pattern[unaligned_off..]);
    assert!(out[p0_tail..p0_tail + page_size].iter().all(|&b| b == 0));
    assert_eq!(
        &out[p0_tail + page_size..p0_tail + page_size * 2],
        page2_pattern.as_slice()
    );

    assert!(crate::sys::protect_va(va, total_size, crate::sys::PROT_NONE).is_ok());
    let mut all_none_out = vec![0xCCu8; page_size * 2];
    assert!(matches!(
        space.read_virtual_range(va, &mut all_none_out),
        Ok(false)
    ));

    let mut overflow_out = [0u8; 64];
    assert!(
        space
            .read_virtual_range(u64::MAX - 16, &mut overflow_out)
            .is_err()
    );

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[va, 0]).status,
        ApiStatus::Ok
    );
}

#[test]
fn physical_page_store_skips_writes_and_zero_fills_reads_for_sparse_null_pfns() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 2);
    let sparse = [pfns[0], 0u64, pfns[1]];

    let first_offset = 1_024usize;
    let first_tail = PAGE_64K_USIZE - first_offset;
    let tail_len = 2_048usize;
    let payload_len = first_tail + PAGE_64K_USIZE + tail_len;
    let payload: Vec<u8> = (0..payload_len)
        .map(|i| u8::try_from(((i * 13) + 5) & 0xFF).unwrap_or(1))
        .collect();

    assert!(space.write_pages(&sparse, first_offset, &payload).is_ok());

    let mut read_back = vec![0xCCu8; payload_len];
    assert!(
        space
            .read_pages(&sparse, first_offset, &mut read_back)
            .is_ok()
    );
    assert_eq!(&read_back[..first_tail], &payload[..first_tail]);
    assert!(
        read_back[first_tail..first_tail + PAGE_64K_USIZE]
            .iter()
            .all(|&b| b == 0)
    );
    assert_eq!(
        &read_back[first_tail + PAGE_64K_USIZE..],
        &payload[first_tail + PAGE_64K_USIZE..]
    );

    let leading_null = [0u64, pfns[1]];
    let lead_offset = PAGE_64K_USIZE - 32;
    let mut lead_out = vec![0xEEu8; 64];
    assert!(
        space
            .read_pages(&leading_null, lead_offset, &mut lead_out)
            .is_ok()
    );
    assert!(lead_out[..32].iter().all(|&b| b == 0));
    assert_eq!(
        &lead_out[32..],
        &payload[first_tail + PAGE_64K_USIZE..first_tail + PAGE_64K_USIZE + 32]
    );

    let bogus_non_zero = [pfns[0], 0xDEAD_BEEF];
    let mut bogus_buf = vec![0u8; 64];
    assert!(space.write_pages(&bogus_non_zero, 0, &bogus_buf).is_err());
    assert!(
        space
            .read_pages(&bogus_non_zero, 0, &mut bogus_buf)
            .is_err()
    );

    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[2, ptr_u64(pfns.as_ptr())])
            .status,
        ApiStatus::Ok
    );
}

fn query_written_ranges(space: &XMemAddressSpace, cursor: u64) -> (u64, Option<Vec<(u64, u64)>>) {
    space
        .written_virtual_ranges_since(cursor)
        .unwrap_or_else(|err| panic!("written_virtual_ranges_since({cursor}) failed: {err}"))
}

#[test]
fn written_virtual_ranges_since_tracks_write_pages_aliases_and_repeated_writes() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 3);
    let va_a = reserve_physical_va(&module, 2);
    let va_b = reserve_physical_va(&module, 1);

    let (c0, init_ranges) = query_written_ranges(&space, 0);
    assert_eq!((c0, init_ranges), (0, Some(Vec::new())));

    assert!(space.write_pages(&[pfns[2]], 0, &[0xAB; 64]).is_ok());
    let (c1, unmapped_ranges) = query_written_ranges(&space, c0);
    assert_eq!((c1, unmapped_ranges), (c0, Some(Vec::new())));

    let pair = [pfns[0], pfns[1]];
    assert_eq!(
        module
            .invoke(
                &sym("XMemMapPhysicalPages"),
                &[va_a, 2, ptr_u64(pair.as_ptr())]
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
    let (c_mapped, Some(map_vec)) = query_written_ranges(&space, c1) else {
        panic!("expected Some mapped ranges");
    };
    assert!(c_mapped > c1);
    assert!(
        map_vec
            .iter()
            .any(|&(s, e)| s <= va_a && e >= va_a + PAGE_64K_U64 * 2)
    );
    assert!(
        map_vec
            .iter()
            .any(|&(s, e)| s <= va_b && e >= va_b + PAGE_64K_U64)
    );

    let payload = vec![0x55u8; PAGE_64K_USIZE];
    assert!(space.write_pages(&pair, 4096, &payload).is_ok());
    let (c_written, Some(ranges)) = query_written_ranges(&space, c_mapped) else {
        panic!("expected Some written ranges");
    };
    assert!(c_written > c_mapped);
    assert!(ranges.contains(&(va_a + 4096, va_a + 4096 + PAGE_64K_U64)));
    assert!(ranges.contains(&(va_b + 4096, va_b + PAGE_64K_U64)));
    assert_eq!(
        query_written_ranges(&space, c_written),
        (c_written, Some(Vec::new()))
    );

    for step in 0..8200usize {
        let byte = u8::try_from(step & 0xFF).unwrap_or(0);
        assert!(space.write_pages(&[pfns[0]], 0, &[byte]).is_ok());
    }
    let (c_repeated, repeated_ranges) = query_written_ranges(&space, c_written);
    assert!(c_repeated > c_written);

    let expected_recent = if va_a < va_b {
        vec![(va_a, va_a + 1), (va_b, va_b + 1)]
    } else {
        vec![(va_b, va_b + 1), (va_a, va_a + 1)]
    };
    assert_eq!(repeated_ranges.as_ref(), Some(&expected_recent));
    assert_eq!(
        query_written_ranges(&space, c_repeated - 1),
        (c_repeated, Some(expected_recent))
    );

    for (va, count) in [(va_a, 2), (va_b, 1)] {
        assert_eq!(
            module
                .invoke(&sym("XMemMapPhysicalPages"), &[va, count, 0])
                .status,
            ApiStatus::Ok
        );
        assert_eq!(
            module.invoke(&sym("XMemFree"), &[va, 0]).status,
            ApiStatus::Ok
        );
    }
    assert_eq!(
        module
            .invoke(&sym("XMemFreePhysicalPages"), &[3, ptr_u64(pfns.as_ptr())])
            .status,
        ApiStatus::Ok
    );
}
