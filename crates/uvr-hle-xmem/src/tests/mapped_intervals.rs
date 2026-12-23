// SPDX-License-Identifier: MIT

use uvr_runtime_core::{MemoryProtect, PageMappingBatch, PageMappingRange};

use crate::abi::{PAGE_NOACCESS, PAGE_READWRITE, PageGranule, memory_protect_to_linux_prot};
use crate::arena::{PageState, VirtualAllocParams, XMemArena};
use crate::arena_heap::TakenRelease;
use crate::sys::{PROT_READ, allocate_heap_va, host_page_size, reserve_va_aligned};

const TILE: u64 = PageGranule::Size64KiB.bytes();
const NO_ACCESS: (MemoryProtect, u32) = (MemoryProtect::NoAccess, PAGE_NOACCESS);

fn ok<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("arena operation failed: {err}"),
    }
}

fn merge_intervals(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

fn walk_whole_page_table(arena: &XMemArena) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = arena
        .heap_allocs
        .iter()
        .map(|(&base, alloc)| (base, base + alloc.reservation.usable_size))
        .collect();
    for region in arena.regions.values() {
        for (idx, &page) in region.pages.iter().enumerate() {
            let readable = match page {
                PageState::Reserved => false,
                PageState::Committed {
                    protect,
                    raw_protect,
                    ..
                } => (memory_protect_to_linux_prot(protect, raw_protect) & PROT_READ) != 0,
                PageState::MappedPhysical { pfn, .. } => {
                    arena.slabs.io_target_for_mapped(pfn).is_some()
                }
            };
            if let (true, Some(start)) = (readable, region.page_va(idx)) {
                ranges.push((start, start + region.step_bytes));
            }
        }
    }
    merge_intervals(ranges)
}

fn walk_reserved_ranges(arena: &XMemArena) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = arena
        .heap_allocs
        .iter()
        .map(|(&base, alloc)| (base, base + alloc.reservation.usable_size))
        .collect();
    ranges.extend(arena.regions.values().map(|r| (r.base(), r.end())));
    ranges.extend(arena.placeholders.values().map(|p| (p.base, p.end())));
    merge_intervals(ranges)
}

struct VersionedArena {
    arena: XMemArena,
    version: u64,
}

impl VersionedArena {
    fn new() -> Self {
        let mut arena = XMemArena::new();
        let version = arena.mapped_virtual_ranges().map_version;
        Self { arena, version }
    }

    fn assert_step(&mut self, step: &str, expect_change: bool) {
        let before = self.version;
        let snapshot = self.arena.mapped_virtual_ranges();
        assert_eq!(
            snapshot.ranges.as_ref(),
            walk_whole_page_table(&self.arena).as_slice(),
            "{step}"
        );
        assert_eq!(
            snapshot.reserved_ranges.as_ref(),
            walk_reserved_ranges(&self.arena).as_slice(),
            "{step}"
        );
        assert_eq!(snapshot.map_version > before, expect_change, "{step}");
        let again = self.arena.mapped_virtual_ranges();
        assert_eq!(again.map_version, snapshot.map_version, "{step}");
        assert!(
            std::sync::Arc::ptr_eq(&again.ranges, &snapshot.ranges),
            "{step}"
        );
        assert!(
            std::sync::Arc::ptr_eq(&again.reserved_ranges, &snapshot.reserved_ranges),
            "{step}"
        );
        self.version = snapshot.map_version;
    }

    fn reserve(&mut self, tiles: u64, is_physical: bool) -> u64 {
        let step = TILE.max(ok(host_page_size()));
        let size = step * tiles;
        let pages = ok(XMemArena::allocate_reserved_pages(size, step));
        let reservation = ok(reserve_va_aligned(None, None, size, step));
        ok(self.arena.insert_region(
            reservation,
            step,
            VirtualAllocParams {
                granule: PageGranule::Size64KiB,
                protect: MemoryProtect::ReadWrite,
                raw_protect: PAGE_READWRITE,
                is_physical,
            },
            pages,
        ))
    }

    fn map(&mut self, vas: &[u64], pfns: &[u64]) {
        let outcome = ok(self.arena.map_physical_pages_scatter(vas, Some(pfns)));
        assert_eq!(outcome.remapped_ranges.len(), vas.len());
    }

    fn protect(&mut self, address: u64, protection: (MemoryProtect, u32), previous: MemoryProtect) {
        let (protect, raw) = protection;
        assert_eq!(
            ok(self.arena.protect_range(address, TILE, protect, raw)),
            previous
        );
    }

    fn copy(&mut self, pool: (u64, u32), destination_va: u64, ranges: &[PageMappingRange]) {
        let outcome = ok(self.arena.copy_page_mappings(
            pool.0,
            pool.1,
            &[PageMappingBatch {
                destination_va,
                ranges,
            }],
        ));
        assert_eq!(outcome.same_pfn_skipped_pages, 0);
    }
}

#[test]
fn physical_mapping_changes_keep_the_interval_set_equal_to_a_full_walk() {
    let mut versioned = VersionedArena::new();
    let pfns = ok(versioned
        .arena
        .allocate_physical_pages(PageGranule::Size64KiB, 6, None));
    let pool = versioned.reserve(6, true);
    let dst = versioned.reserve(8, true);
    versioned.assert_step("reserve only", true);

    let pool_tiles: Vec<u64> = (0..6).map(|tile| pool + TILE * tile).collect();
    versioned.map(&pool_tiles, &pfns);
    versioned.assert_step("map pool", true);

    let scattered = [dst, dst + 2 * TILE, dst + 5 * TILE];
    versioned.map(&scattered, &pfns[..3]);
    versioned.assert_step("scatter map", true);

    versioned.map(&scattered, &pfns[3..]);
    versioned.assert_step("remap to other pfns", false);

    versioned.copy(
        (pool, 6),
        dst + TILE,
        &[
            PageMappingRange::CopyFromPool {
                pool_page_start: 0,
                page_count: 1,
            },
            PageMappingRange::LeaveUnchanged { page_count: 1 },
            PageMappingRange::RepeatPoolPage {
                pool_page: 1,
                page_count: 2,
            },
        ],
    );
    versioned.assert_step("copy mappings fill holes", true);

    versioned.protect(dst + TILE, NO_ACCESS, MemoryProtect::ReadWrite);
    versioned.assert_step("physical page stays readable through its store", false);

    versioned.copy(
        (0, 0),
        dst + 2 * TILE,
        &[PageMappingRange::Unmap { page_count: 2 }],
    );
    versioned.assert_step("unmap splits a run", true);
    versioned.copy(
        (0, 0),
        dst + 2 * TILE,
        &[PageMappingRange::Unmap { page_count: 2 }],
    );
    versioned.assert_step("unmap of reserved pages", false);

    let taken = ok(versioned.arena.take_region(dst, 0));
    versioned.assert_step("region taken", true);
    versioned.arena.restore_region(taken);
    versioned.assert_step("region restored", true);
}

#[test]
fn commit_protect_and_heap_changes_keep_the_interval_set_equal_to_a_full_walk() {
    let mut versioned = VersionedArena::new();
    let region = versioned.reserve(5, false);
    let (protect, raw) = (MemoryProtect::ReadWrite, PAGE_READWRITE);
    ok(versioned
        .arena
        .commit_range(region + TILE, 3 * TILE, protect, raw));
    versioned.assert_step("commit", true);
    ok(versioned
        .arena
        .commit_range(region + TILE, 2 * TILE, protect, raw));
    versioned.assert_step("commit again", false);

    versioned.protect(region + 2 * TILE, NO_ACCESS, MemoryProtect::ReadWrite);
    versioned.assert_step("protect none", true);
    versioned.protect(region + 2 * TILE, NO_ACCESS, MemoryProtect::NoAccess);
    versioned.assert_step("protect none again", false);
    ok(versioned
        .arena
        .commit_or_protect(region + 2 * TILE, TILE, protect, raw));
    versioned.assert_step("protect readable", true);

    let page = ok(host_page_size());
    let heap = ok(versioned
        .arena
        .record_heap(ok(allocate_heap_va(None, page, page, false))));
    versioned.assert_step("heap alloc", true);
    let taken = ok(versioned.arena.take_heap_or_region(heap));
    assert!(matches!(taken, TakenRelease::Heap(_)));
    versioned.assert_step("heap free", true);
    versioned.arena.restore_taken_release(taken);
    versioned.assert_step("heap restored", true);

    for reservation in versioned.arena.drain_all_reservations() {
        crate::arena::release_reservation_or_log(None, reservation, "test drain");
    }
    versioned.assert_step("drain", true);
}
