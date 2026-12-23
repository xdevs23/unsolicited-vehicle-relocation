// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::thread;

use uvr_runtime_core::{ApiModule, ApiStatus, PhysicalPageStore};

use super::page_store::{allocate_64k_pfns, reserve_physical_va};
use super::{ptr_u64, slice_from_va, slice_from_va_mut, sym};
use crate::abi::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
use crate::{XMemAddressSpace, XMemModule};

const PAGE: usize = 64 * 1024;
const PAGE_U64: u64 = 64 * 1024;
const PAGES: usize = 24;
const WORKERS: usize = 8;
const READS_PER_WORKER: usize = 200;

fn pinned(space: &XMemAddressSpace) -> Arc<dyn PhysicalPageStore> {
    match space.snapshot_mapped_virtual_ranges() {
        Ok(Some(snapshot)) => match snapshot.pinned_store {
            Some(store) => store,
            None => panic!("snapshot has no pinned store"),
        },
        Ok(None) => panic!("snapshot missing"),
        Err(err) => panic!("snapshot failed: {err}"),
    }
}

fn map(module: &XMemModule, va: u64, pfns: &[u64]) {
    let count = u64::try_from(pfns.len()).unwrap_or(0);
    let mapped = module.invoke(
        &sym("XMemMapPhysicalPages"),
        &[va, count, ptr_u64(pfns.as_ptr())],
    );
    assert_eq!(mapped.status, ApiStatus::Ok);
}

fn fill_pages(space: &XMemAddressSpace, pfns: &[u64]) {
    for (page, &pfn) in pfns.iter().enumerate() {
        let bytes: Vec<u8> = (0..PAGE)
            .map(|idx| u8::try_from((idx * 7 + page * 31 + idx / 251) % 255 + 1).unwrap_or(1))
            .collect();
        assert!(space.write_pages(&[pfn], 0, &bytes).is_ok());
    }
}

fn expected_bytes(va: u64, mapped: &[bool], start: usize, len: usize) -> Vec<u8> {
    (start..start + len)
        .map(|offset| {
            if mapped[offset / PAGE] {
                let at = va + u64::try_from(offset).unwrap_or(0);
                slice_from_va(at, 1)[0]
            } else {
                0
            }
        })
        .collect()
}

fn assert_parallel_reads_match(store: &dyn PhysicalPageStore, va: u64, mapped: &[bool]) {
    thread::scope(|scope| {
        let read_from_worker = |worker: usize| {
            move || {
                for read in 0..READS_PER_WORKER {
                    let seed = worker * 7_919 + read * 104_729;
                    let len =
                        1 + seed % (3 * PAGE / 16) + if read % 50 == 0 { 2 * PAGE } else { 0 };
                    let start = (seed * 13) % (PAGES * PAGE - len);
                    let covered =
                        (start / PAGE..=(start + len - 1) / PAGE).any(|page| mapped[page]);
                    let mut out = vec![0xEE; len];
                    let at = va + u64::try_from(start).unwrap_or(0);
                    let found = store.read_virtual_range(at, &mut out);
                    assert!(matches!(found, Ok(found) if found == covered));
                    if covered {
                        assert_eq!(out, expected_bytes(va, mapped, start, len));
                    }
                }
            }
        };
        let workers: Vec<_> = (0..WORKERS)
            .map(|worker| scope.spawn(read_from_worker(worker)))
            .collect();
        for worker in workers {
            assert!(worker.join().is_ok());
        }
    });
}

#[test]
fn parallel_reads_of_a_snapshot_make_one_actor_call_across_scatter_remap_and_unmap() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 2 * PAGES);
    fill_pages(&space, &pfns);
    let va = reserve_physical_va(&module, u64::try_from(PAGES).unwrap_or(0));
    let scatter: Vec<u64> = (0..PAGES).map(|page| pfns[(page * 5) % PAGES]).collect();
    let mut holes = scatter.clone();
    for page in [0, 7, 8, 9, 23] {
        holes[page] = 0;
    }
    let half_remapped: Vec<u64> = (0..PAGES)
        .map(|page| {
            if page % 2 == 0 {
                pfns[PAGES + page]
            } else {
                holes[page]
            }
        })
        .collect();

    assert!(space.take_read_actor_calls() <= 1);
    for layout in [&scatter, &holes, &half_remapped] {
        map(&module, va, layout);
        let mapped: Vec<bool> = layout.iter().map(|&pfn| pfn != 0).collect();
        let store = pinned(&space);
        assert_parallel_reads_match(store.as_ref(), va, &mapped);
        assert_eq!(space.take_read_actor_calls(), 1);
    }
}

#[test]
fn a_snapshot_keeps_reading_the_pages_it_was_taken_with() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 2);
    assert!(space.write_pages(&pfns[..1], 0, &vec![1; PAGE]).is_ok());
    assert!(space.write_pages(&pfns[1..], 0, &vec![2; PAGE]).is_ok());
    let va = reserve_physical_va(&module, 1);
    map(&module, va, &pfns[..1]);
    let before = pinned(&space);
    map(&module, va, &pfns[1..]);
    let after = pinned(&space);

    let first_byte = |store: &dyn PhysicalPageStore| {
        let mut out = [0; 1];
        assert!(matches!(store.read_virtual_range(va, &mut out), Ok(true)));
        out[0]
    };
    assert_eq!(first_byte(before.as_ref()), 1);
    assert_eq!(first_byte(after.as_ref()), 2);
    assert_eq!(first_byte(&space), 2);
}

#[test]
fn committed_process_memory_is_read_without_the_actor_and_released_memory_is_unreadable() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let alloc = module.invoke(
        &sym("XMemVirtualAlloc"),
        &[
            0,
            3 * PAGE_U64,
            u64::from(MEM_RESERVE | MEM_COMMIT),
            0,
            u64::from(PAGE_READWRITE),
        ],
    );
    assert_eq!(alloc.status, ApiStatus::Ok);
    let va = alloc.return_value;
    slice_from_va_mut(va, 3 * PAGE).fill(0x42);
    let store = pinned(&space);
    assert_eq!(space.take_read_actor_calls(), 1);

    let mut out = vec![0; 2 * PAGE];
    let middle = va + PAGE_U64 / 2;
    assert!(matches!(
        store.read_virtual_range(middle, &mut out),
        Ok(true)
    ));
    assert_eq!(out, vec![0x42; 2 * PAGE]);
    assert!(matches!(
        store.read_virtual_range(va + 3 * PAGE_U64, &mut [0; 16]),
        Ok(false)
    ));

    assert_eq!(
        module.invoke(&sym("XMemFree"), &[va, 0]).status,
        ApiStatus::Ok
    );
    assert!(store.read_virtual_range(middle, &mut out).is_ok());
    assert!(matches!(
        pinned(&space).read_virtual_range(middle, &mut out),
        Ok(false)
    ));
    assert_eq!(space.take_read_actor_calls(), 1);
}

#[test]
fn pinned_write_log_cursor_excludes_remaps_occurring_after_snapshot() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let pfns = allocate_64k_pfns(&module, 2);
    assert!(space.write_pages(&pfns[..1], 0, &vec![0x11; PAGE]).is_ok());
    assert!(space.write_pages(&pfns[1..], 0, &vec![0x22; PAGE]).is_ok());
    let va = reserve_physical_va(&module, 1);
    map(&module, va, &pfns[..1]);

    let Ok((initial_cursor, _)) = space.written_virtual_ranges_since(0) else {
        panic!("initial write log query failed");
    };
    let snap1 = pinned(&space);
    map(&module, va, &pfns[1..]);

    let mut out1 = [0u8; 64];
    assert!(matches!(snap1.read_virtual_range(va, &mut out1), Ok(true)));
    assert_eq!(out1, [0x11; 64]);

    let Ok((snap1_cursor, Some(snap1_ranges))) = snap1.written_virtual_ranges_since(initial_cursor)
    else {
        panic!("snap1 write log query failed");
    };
    assert_eq!(snap1_cursor, initial_cursor);
    assert_eq!(snap1_ranges, Vec::new());

    let snap2 = pinned(&space);
    let Ok((snap2_cursor, Some(snap2_ranges))) = snap2.written_virtual_ranges_since(snap1_cursor)
    else {
        panic!("snap2 write log query failed");
    };
    assert!(snap2_cursor > snap1_cursor);
    assert_eq!(snap2_ranges, vec![(va, va + PAGE_U64)]);

    let mut out2 = [0u8; 64];
    assert!(matches!(snap2.read_virtual_range(va, &mut out2), Ok(true)));
    assert_eq!(out2, [0x22; 64]);
}

#[test]
fn active_read_snapshot_defers_physical_page_hole_punch_and_reuse_until_dropped() {
    let space = XMemAddressSpace::new();
    let module = XMemModule::new(space.clone());
    let victim = allocate_64k_pfns(&module, 1)[0];
    assert!(space.write_pages(&[victim], 0, &vec![0x11; PAGE]).is_ok());
    let va = reserve_physical_va(&module, 1);
    map(&module, va, &[victim]);

    let snapshot = pinned(&space);
    map(&module, va, &[0]);
    let freed = module.invoke(
        &sym("XMemFreePhysicalPages"),
        &[1, ptr_u64(&raw const victim)],
    );
    assert_eq!(freed.status, ApiStatus::Ok);
    assert!(space.read_pages(&[victim], 0, &mut [0; 16]).is_err());

    let mut replacements = Vec::new();
    for _ in 0..64 {
        let next = allocate_64k_pfns(&module, 1)[0];
        assert_ne!(next, victim);
        assert!(space.write_pages(&[next], 0, &vec![0xBB; PAGE]).is_ok());
        replacements.push(next);
    }

    let mut out = vec![0xEE; PAGE];
    assert!(matches!(
        snapshot.read_virtual_range(va, &mut out),
        Ok(true)
    ));
    assert_eq!(out, vec![0x11; PAGE]);

    drop(snapshot);

    let reused = (0..1024)
        .map(|_| allocate_64k_pfns(&module, 1)[0])
        .find(|&pfn| pfn == victim);
    assert_eq!(reused, Some(victim));
    let mut after_reclaim = vec![0xEE; PAGE];
    assert!(space.read_pages(&[victim], 0, &mut after_reclaim).is_ok());
    assert_eq!(after_reclaim, vec![0; PAGE]);
}
