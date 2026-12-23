// SPDX-License-Identifier: MIT

use uvr_runtime_core::{
    ApiModule, ApiStatus, MemoryProtect, PageMappingBatch, PageMappingRange, PhysicalPageStore,
};

use super::copy_mappings::{
    PAGE_64K_U64, free_regions_and_pfns, reserve_physical_region, setup_mapped_pool,
};
use super::{len_u64, ptr_u64, read_u32_at, sym, write_u32_at};
use crate::abi::{PAGE_NOACCESS, PAGE_READWRITE};
use crate::sys::{PROT_READ, protect_va};
use crate::{XMemAddressSpace, XMemModule};

const POOL_PAGES: usize = 4;

struct RemapFixture {
    space: XMemAddressSpace,
    module: XMemModule,
    pool_va: u64,
    pfns: Vec<u64>,
    dst: u64,
}

impl RemapFixture {
    fn new() -> Self {
        let space = XMemAddressSpace::new();
        let module = XMemModule::new(space.clone());
        let (pool_va, pfns) = setup_mapped_pool(&module, POOL_PAGES);
        for page in 0..4u32 {
            write_u32_at(pool_va + PAGE_64K_U64 * u64::from(page), 0x100 + page);
        }
        let dst = reserve_physical_region(&module, len_u64(POOL_PAGES), PAGE_READWRITE);
        Self {
            space,
            module,
            pool_va,
            pfns,
            dst,
        }
    }

    fn tile(&self, index: u64) -> (u64, u64) {
        let start = self.dst + PAGE_64K_U64 * index;
        (start, start + PAGE_64K_U64)
    }

    fn copy(&self, ranges: &[PageMappingRange]) -> Vec<(u64, u64)> {
        self.space
            .copy_page_mappings(
                self.pool_va,
                4,
                &[PageMappingBatch {
                    destination_va: self.dst,
                    ranges,
                }],
            )
            .unwrap_or_else(|err| panic!("copy_page_mappings failed: {err}"))
    }

    fn scatter(&self, vas: &[u64], pfns: &[u64]) {
        let outcome = self.module.invoke(
            &sym("XMemMapPhysicalPagesScatter"),
            &[
                ptr_u64(vas.as_ptr()),
                len_u64(vas.len()),
                ptr_u64(pfns.as_ptr()),
            ],
        );
        assert_eq!(outcome.status, ApiStatus::Ok);
    }

    fn written_since(&self, cursor: u64) -> (u64, Vec<(u64, u64)>) {
        match self.space.written_virtual_ranges_since(cursor) {
            Ok((now, Some(ranges))) => (now, ranges),
            other => panic!("expected retained writes, got {other:?}"),
        }
    }

    fn make_host_read_only(&self, index: u64) {
        assert!(protect_va(self.tile(index).0, PAGE_64K_U64, PROT_READ).is_ok());
        assert!(!host_writable(self.tile(index).0));
    }

    fn release(self) {
        free_regions_and_pfns(&self.module, &[self.dst, self.pool_va], &self.pfns);
    }
}

fn host_writable(va: u64) -> bool {
    let maps = std::fs::read_to_string("/proc/self/maps")
        .unwrap_or_else(|err| panic!("reading maps failed: {err}"));
    for line in maps.lines() {
        let mut fields = line.split_ascii_whitespace();
        let (Some(bounds), Some(perms)) = (fields.next(), fields.next()) else {
            continue;
        };
        if let Some((start, end)) = bounds.split_once('-')
            && let (Ok(start), Ok(end)) =
                (u64::from_str_radix(start, 16), u64::from_str_radix(end, 16))
            && (start..end).contains(&va)
        {
            return perms.as_bytes().get(1) == Some(&b'w');
        }
    }
    panic!("no host mapping at 0x{va:x}")
}

const fn from_pool(pool_page_start: u32, page_count: u32) -> PageMappingRange {
    PageMappingRange::CopyFromPool {
        pool_page_start,
        page_count,
    }
}

#[test]
fn copying_identical_mappings_keeps_host_mapping_and_write_log_untouched() {
    let fx = RemapFixture::new();
    assert_eq!(fx.copy(&[from_pool(0, 4)]), vec![(fx.dst, fx.tile(3).1)]);
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 0);
    let (cursor, _) = fx.written_since(0);

    fx.make_host_read_only(1);
    assert_eq!(fx.copy(&[from_pool(0, 4)]), Vec::new());
    assert!(!host_writable(fx.tile(1).0));
    assert_eq!(fx.written_since(cursor), (cursor, Vec::new()));
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 4);
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 0);

    let changed = fx.copy(&[
        from_pool(0, 1),
        PageMappingRange::RepeatPoolPage {
            pool_page: 3,
            page_count: 1,
        },
        PageMappingRange::LeaveUnchanged { page_count: 1 },
        PageMappingRange::Unmap { page_count: 1 },
    ]);
    assert_eq!(changed, vec![fx.tile(1), fx.tile(3)]);
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 1);
    assert!(host_writable(fx.tile(1).0));
    assert_eq!(read_u32_at(fx.tile(1).0), 0x103);
    let (_, written) = fx.written_since(cursor);
    assert!(written.contains(&fx.tile(1)));
    assert!(written.iter().any(|&(start, end)| {
        let (tile_start, tile_end) = fx.tile(3);
        start <= tile_start && end >= tile_end
    }));
    fx.release();
}

#[test]
fn a_page_changed_and_then_repeated_in_one_call_is_reported_as_remapped() {
    let fx = RemapFixture::new();
    assert_eq!(fx.copy(&[from_pool(0, 1)]), vec![fx.tile(0)]);
    let swap = [from_pool(1, 1)];
    let batch = PageMappingBatch {
        destination_va: fx.dst,
        ranges: &swap,
    };
    let remapped = fx
        .space
        .copy_page_mappings(fx.pool_va, 4, &[batch, batch])
        .unwrap_or_else(|err| panic!("copy_page_mappings failed: {err}"));
    assert_eq!(remapped, vec![fx.tile(0)]);
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 1);
    fx.release();
}

#[test]
fn scatter_skips_identical_pages_but_maps_changed_pfn_or_protection() {
    let fx = RemapFixture::new();
    let vas: Vec<u64> = (0..4).map(|index| fx.tile(index).0).collect();
    fx.scatter(&vas, &fx.pfns);
    let (cursor, _) = fx.written_since(0);

    fx.make_host_read_only(0);
    fx.scatter(&vas, &fx.pfns);
    assert!(!host_writable(vas[0]));
    assert_eq!(fx.written_since(cursor), (cursor, Vec::new()));
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 4);

    let swapped = [fx.pfns[1], fx.pfns[1], fx.pfns[2], fx.pfns[3]];
    fx.scatter(&vas, &swapped);
    assert!(host_writable(vas[0]));
    assert_eq!(read_u32_at(vas[0]), 0x101);
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 3);
    let (cursor, written) = fx.written_since(cursor);
    assert!(
        written
            .iter()
            .any(|&(start, end)| start <= vas[0] && end > vas[0])
    );

    let previous =
        fx.space
            .protect_range(vas[2], PAGE_64K_U64, MemoryProtect::NoAccess, PAGE_NOACCESS);
    assert_eq!(previous.ok(), Some(MemoryProtect::ReadWrite));
    fx.scatter(&vas, &swapped);
    assert_eq!(read_u32_at(vas[2]), 0x102);
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 3);
    let (_, written) = fx.written_since(cursor);
    let pool_alias = fx.pool_va + PAGE_64K_U64 * 2;
    let mut expected = vec![fx.tile(2), (pool_alias, pool_alias + PAGE_64K_U64)];
    expected.sort_unstable();
    assert_eq!(written, expected);
    fx.release();
}

#[test]
fn skipped_remaps_do_not_leak_mapping_references() {
    let fx = RemapFixture::new();
    for _ in 0..3 {
        drop(fx.copy(&[from_pool(0, 4)]));
    }
    let unmapped = fx.copy(&[PageMappingRange::Unmap { page_count: 4 }]);
    assert_eq!(unmapped, vec![(fx.dst, fx.tile(3).1)]);
    let RemapFixture {
        module,
        pool_va,
        pfns,
        dst,
        ..
    } = fx;
    free_regions_and_pfns(&module, &[dst, pool_va], &pfns);
    let (reused_pool, reused) = setup_mapped_pool(&module, POOL_PAGES);
    assert_eq!(reused, pfns);
    assert_eq!(read_u32_at(reused_pool), 0);
    free_regions_and_pfns(&module, &[reused_pool], &reused);
}

#[test]
fn repeated_unmap_on_reserved_pages_is_a_no_op_with_no_write_log_entry() {
    let fx = RemapFixture::new();
    let (cursor, _) = fx.written_since(0);
    assert_eq!(
        fx.copy(&[PageMappingRange::Unmap { page_count: 4 }]),
        Vec::new()
    );
    assert_eq!(fx.written_since(cursor), (cursor, Vec::new()));
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 0);

    assert_eq!(fx.copy(&[from_pool(0, 2)]), vec![(fx.dst, fx.tile(1).1)]);
    assert_eq!(
        fx.copy(&[PageMappingRange::Unmap { page_count: 4 }]),
        vec![(fx.dst, fx.tile(1).1)]
    );
    let (after_unmap, _) = fx.written_since(0);
    assert_eq!(
        fx.copy(&[PageMappingRange::Unmap { page_count: 4 }]),
        Vec::new()
    );
    assert_eq!(fx.written_since(after_unmap), (after_unmap, Vec::new()));
    fx.release();
}

#[test]
fn partial_batch_failure_retains_same_pfn_skips_from_completed_earlier_batches() {
    let fx = RemapFixture::new();
    assert_eq!(fx.copy(&[from_pool(0, 2)]), vec![(fx.dst, fx.tile(1).1)]);
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 0);
    let ok_ranges = [from_pool(0, 2)];
    let bad_ranges = [from_pool(3, 2)];
    let batches = [
        PageMappingBatch {
            destination_va: fx.dst,
            ranges: &ok_ranges,
        },
        PageMappingBatch {
            destination_va: fx.dst + PAGE_64K_U64 * 2,
            ranges: &bad_ranges,
        },
    ];
    assert!(
        fx.space
            .copy_page_mappings(fx.pool_va, 4, &batches)
            .is_err()
    );
    assert_eq!(fx.space.take_same_pfn_skipped_pages(), 2);
    fx.release();
}
