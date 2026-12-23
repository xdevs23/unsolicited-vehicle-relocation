// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_runtime_core::PhysicalPageStore;

use super::tests::{aligned_base_and_pad, expect_usize, make_patterned_guest_buffer, read_backing};
use super::{PackedBoundedUmaVas, pack_bounded_uma_vas};
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE};
use crate::parallel_work::worker_count;
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
use crate::tests_live_uma_fixture::with_readability;
use crate::tests_page_mappings::MockPageStore;
use crate::tests_uma_dirty_track::CountingLivePageStore;
use crate::uma_readability::probe_live_uma_ranges;

const TEST_MAX_VIEW_BYTES: usize = 4096 * 16;

fn expect_u64(v: usize) -> u64 {
    match u64::try_from(v) {
        Ok(n) => n,
        Err(err) => panic!("usize value {v} out of u64 range: {err}"),
    }
}

fn pack_bounded_or_panic(
    vas: &BTreeSet<u64>,
    max_view_bytes: usize,
    entry_align: usize,
    max_buffer_size: Option<u64>,
    page_store: Option<&dyn PhysicalPageStore>,
    bytes: &mut Vec<u8>,
) -> PackedBoundedUmaVas {
    match with_readability(page_store, |map| {
        pack_bounded_uma_vas(
            vas,
            max_view_bytes,
            entry_align,
            max_buffer_size,
            map,
            bytes,
        )
    }) {
        Ok(packed) => packed,
        Err(err) => panic!("pack_bounded_uma_vas failed: {err:?}"),
    }
}

#[test]
fn overlapping_aligned_root_views_coalesce_into_single_staging_copy() {
    let view_count = 64usize;
    let stride = 256u64;
    let expected_span_len = (view_count - 1) * 256 + TEST_MAX_VIEW_BYTES;
    let backing = make_patterned_guest_buffer(expected_span_len + 4096, 0x3A);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, stride);

    let vas: BTreeSet<u64> = (0..view_count)
        .map(|i| aligned_base + expect_u64(i) * stride)
        .collect();
    let mut bytes = Vec::new();
    let packed = pack_bounded_or_panic(
        &vas,
        TEST_MAX_VIEW_BYTES,
        256,
        Some(134_217_728),
        None,
        &mut bytes,
    );

    assert_eq!(packed.unreadable_vas, Vec::<u64>::new());
    assert_eq!(bytes.len(), expected_span_len);
    assert_eq!(packed.offsets.len(), view_count);
    for i in 0..view_count {
        let rel = i * 256;
        let va = aligned_base + expect_u64(rel);
        let Some(&(offset, view_len)) = packed.offsets.get(&va) else {
            panic!("missing packed root view for va={va:#x}");
        };
        assert_eq!(offset % stride, 0);
        assert_eq!(offset, expect_u64(rel));
        assert_eq!(view_len, expect_u64(TEST_MAX_VIEW_BYTES));
        let start = expect_usize(offset);
        let len = expect_usize(view_len);
        assert_eq!(
            &bytes[start..start + len],
            read_backing(&backing, head_pad + rel, len).as_slice()
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn overlapping_root_views_spanning_prot_none_hole_truncate_report_and_recover_tail() {
    let pages = GuardedPages::new(6);
    let page_size = pages.page_size();
    let page_u64 = expect_u64(page_size);
    let mut page_data = Vec::new();
    for page_idx in 0..6usize {
        let seed = u8::try_from((page_idx + 1) * 29).unwrap_or(1);
        let data: Vec<u8> = (0..page_size)
            .map(|i| u8::try_from((i * 17 + usize::from(seed)) & 0xFF).unwrap_or(0))
            .collect();
        pages.write_page(page_idx, &data);
        page_data.push(data);
    }
    pages.protect_none(2);
    pages.protect_none(5);

    let base = pages.addr();
    let before_0 = base;
    let before_1 = base + page_u64 + 512;
    let hole_0 = base + 2 * page_u64;
    let hole_1 = base + 2 * page_u64 + 256;
    let after_0 = base + 3 * page_u64;
    let after_1 = base + 3 * page_u64 + 512;
    let after_2 = base + 4 * page_u64 + 256;

    let vas: BTreeSet<u64> = [
        before_0, before_1, hole_0, hole_1, after_0, after_1, after_2,
    ]
    .into_iter()
    .collect();
    let mut bytes = Vec::new();
    let packed = pack_bounded_or_panic(
        &vas,
        TEST_MAX_VIEW_BYTES,
        256,
        Some(134_217_728),
        None,
        &mut bytes,
    );

    assert_eq!(packed.unreadable_vas, vec![hole_0, hole_1]);
    assert_eq!(packed.offsets.len(), 5);
    assert_eq!(bytes.len(), 4 * page_size);

    let mut head_expected = Vec::with_capacity(2 * page_size);
    head_expected.extend_from_slice(&page_data[0]);
    head_expected.extend_from_slice(&page_data[1]);
    let mut tail_expected = Vec::with_capacity(2 * page_size);
    tail_expected.extend_from_slice(&page_data[3]);
    tail_expected.extend_from_slice(&page_data[4]);

    let checks: [(u64, &[u8], usize, usize); 5] = [
        (before_0, &head_expected, 0, 2 * page_size),
        (before_1, &head_expected, page_size + 512, page_size - 512),
        (after_0, &tail_expected, 0, 2 * page_size),
        (after_1, &tail_expected, 512, 2 * page_size - 512),
        (after_2, &tail_expected, page_size + 256, page_size - 256),
    ];
    for (va, expected_buf, rel, expected_len) in checks {
        let Some(&(offset, view_len)) = packed.offsets.get(&va) else {
            panic!("missing packed root view for va={va:#x}");
        };
        assert_eq!(offset % 256, 0);
        assert_eq!(view_len, expect_u64(expected_len));
        let start = expect_usize(offset);
        assert_eq!(
            &bytes[start..start + expected_len],
            &expected_buf[rel..rel + expected_len]
        );
    }
}

#[test]
fn overlapping_root_views_spanning_page_store_hole_truncate_report_and_recover_tail() {
    let store = MockPageStore::new();
    let base = 0x0000_2200_0000_0000u64;
    let head: Vec<u8> = (0..0x2000usize)
        .map(|i| u8::try_from((i * 7 + 3) & 0xFF).unwrap_or(0))
        .collect();
    let tail: Vec<u8> = (0..0x2000usize)
        .map(|i| u8::try_from((i * 11 + 9) & 0xFF).unwrap_or(0))
        .collect();
    store.set_virtual_range(base, head.clone());
    store.set_virtual_range(base + 0x3000, tail.clone());

    let hole_va = base + 0x2000;
    let vas: BTreeSet<u64> = [base, base + 0x1200, hole_va, base + 0x3000, base + 0x3400]
        .into_iter()
        .collect();
    let mut bytes = Vec::new();
    let store_ref: &dyn PhysicalPageStore = store.as_ref();
    let packed = pack_bounded_or_panic(
        &vas,
        TEST_MAX_VIEW_BYTES,
        256,
        Some(134_217_728),
        Some(store_ref),
        &mut bytes,
    );

    assert_eq!(packed.unreadable_vas, vec![hole_va]);
    assert_eq!(packed.offsets.len(), 4);
    assert_eq!(bytes.len(), 0x4000);
    let Some(&(head_first_off, head_first_len)) = packed.offsets.get(&base) else {
        panic!("missing head 0");
    };
    let Some(&(head_second_off, head_second_len)) = packed.offsets.get(&(base + 0x1200)) else {
        panic!("missing head 1");
    };
    let Some(&(tail_first_off, tail_first_len)) = packed.offsets.get(&(base + 0x3000)) else {
        panic!("missing tail 0");
    };
    let Some(&(tail_second_off, tail_second_len)) = packed.offsets.get(&(base + 0x3400)) else {
        panic!("missing tail 1");
    };
    assert_eq!((head_first_off % 256, head_first_len), (0, 0x2000));
    assert_eq!(
        (head_second_off - head_first_off, head_second_len),
        (0x1200, 0x0E00)
    );
    assert_eq!((tail_first_off % 256, tail_first_len), (0, 0x2000));
    assert_eq!(
        (tail_second_off - tail_first_off, tail_second_len),
        (0x0400, 0x1C00)
    );
    assert_eq!(
        &bytes[expect_usize(head_first_off)..expect_usize(head_first_off) + 0x2000],
        head.as_slice()
    );
    assert_eq!(
        &bytes[expect_usize(tail_first_off)..expect_usize(tail_first_off) + 0x2000],
        tail.as_slice()
    );
}

#[test]
fn unaligned_root_views_start_aligned_copy_satisfying_entry_align() {
    let backing = make_patterned_guest_buffer(TEST_MAX_VIEW_BYTES + 4096, 0x71);
    let (aligned_base, head_pad) = aligned_base_and_pad(&backing, 256);

    let rels: [u64; 5] = [0, 12, 64, 256, 268];
    let vas: BTreeSet<u64> = rels.iter().map(|&r| aligned_base + r).collect();
    let mut bytes = Vec::new();
    let packed = pack_bounded_or_panic(
        &vas,
        TEST_MAX_VIEW_BYTES,
        256,
        Some(134_217_728),
        None,
        &mut bytes,
    );

    assert_eq!(packed.unreadable_vas, Vec::<u64>::new());
    assert_eq!(packed.offsets.len(), rels.len());
    for &rel in &rels {
        let va = aligned_base + rel;
        let Some(&(offset, view_len)) = packed.offsets.get(&va) else {
            panic!("missing packed entry for rel={rel}");
        };
        assert_eq!(offset % 256, 0);
        assert_eq!(view_len, expect_u64(TEST_MAX_VIEW_BYTES));
        let start = expect_usize(offset);
        assert_eq!(
            &bytes[start..start + TEST_MAX_VIEW_BYTES],
            read_backing(&backing, head_pad + expect_usize(rel), TEST_MAX_VIEW_BYTES).as_slice()
        );
    }
    let Some(&(off_0, _)) = packed.offsets.get(&aligned_base) else {
        panic!("missing rel 0");
    };
    let Some(&(off_256, _)) = packed.offsets.get(&(aligned_base + 256)) else {
        panic!("missing rel 256");
    };
    let Some(&(off_12, _)) = packed.offsets.get(&(aligned_base + 12)) else {
        panic!("missing rel 12");
    };
    let Some(&(off_268, _)) = packed.offsets.get(&(aligned_base + 268)) else {
        panic!("missing rel 268");
    };
    assert_eq!(off_256 - off_0, 256);
    assert_eq!(off_268 - off_12, 256);
}

#[test]
fn range_spanning_page_store_and_host_memory_is_readable_in_small_and_large_batches() {
    let host_backing = make_patterned_guest_buffer(2 * BUFFER_SYNC_PAGE_LEN, 0x51);
    let va = host_backing.addr();
    let store = CountingLivePageStore::new(va, vec![0xAAu8; BUFFER_SYNC_PAGE_LEN]);
    store.set_mapped_ranges(vec![(va, va + BUFFER_SYNC_PAGE_SIZE)]);

    let small_items = [(va, BUFFER_SYNC_PAGE_LEN), (va, 2 * BUFFER_SYNC_PAGE_LEN)];
    let small_flags = with_readability(Some(&store), |map| {
        probe_live_uma_ranges(&small_items, map, |&item| item)
    })
    .unwrap_or_else(|err| panic!("small probe failed: {err:?}"));
    assert_eq!(small_flags, vec![true, true]);
    assert_eq!(store.snapshot_calls(), 1);

    let threshold = worker_count().get().saturating_mul(2).max(64);
    let mut large_items = Vec::with_capacity(threshold + 2);
    for idx in 0..threshold + 2 {
        large_items.push(small_items[idx % 2]);
    }
    let large_flags = with_readability(Some(&store), |map| {
        probe_live_uma_ranges(&large_items, map, |&item| item)
    })
    .unwrap_or_else(|err| panic!("large probe failed: {err:?}"));
    assert_eq!(store.snapshot_calls(), 2);
    for (idx, flag) in large_flags.into_iter().enumerate() {
        assert_eq!(flag, small_flags[idx % 2]);
    }
}

#[test]
fn pack_bounded_uma_vas_skips_page_store_probes_using_readability_snapshot() {
    let base = 0x0000_2F00_0000_0000u64;
    let store = CountingLivePageStore::new(base, vec![0x5Au8; BUFFER_SYNC_PAGE_LEN]);
    store.set_mapped_ranges(vec![(base, base + BUFFER_SYNC_PAGE_SIZE)]);
    let host_backing = make_patterned_guest_buffer(BUFFER_SYNC_PAGE_LEN, 0x42);
    let unmapped = base + 8 * BUFFER_SYNC_PAGE_SIZE;
    let vas: BTreeSet<u64> = [base, host_backing.addr(), unmapped].into_iter().collect();
    let mut bytes = Vec::new();
    let packed = pack_bounded_or_panic(
        &vas,
        TEST_MAX_VIEW_BYTES,
        256,
        Some(134_217_728),
        Some(&store),
        &mut bytes,
    );
    assert_eq!(packed.offsets.len(), 2);
    assert_eq!(packed.unreadable_vas, vec![unmapped]);
    assert_eq!(store.counts(), (1, BUFFER_SYNC_PAGE_LEN));
}

#[cfg(target_os = "linux")]
#[test]
fn probe_live_uma_ranges_small_and_large_agree_on_host_interior_prot_none_hole() {
    let pages = GuardedPages::new(3);
    let page_size = pages.page_size();
    pages.protect_none(1);

    let base = pages.addr();
    let disjoint_store = CountingLivePageStore::new(0x0000_2700_0000_0000, Vec::new());
    disjoint_store.set_mapped_ranges(Vec::new());

    let small_items = [(base, page_size), (base, 3 * page_size)];
    let small_flags = with_readability(Some(&disjoint_store), |map| {
        probe_live_uma_ranges(&small_items, map, |&item| item)
    })
    .unwrap_or_else(|err| panic!("small host probe failed: {err:?}"));
    assert_eq!(small_flags, vec![true, false]);
    assert_eq!(disjoint_store.snapshot_calls(), 1);

    let threshold = worker_count().get().saturating_mul(2).max(64);
    let mut large_items = Vec::with_capacity(threshold + 2);
    for idx in 0..threshold + 2 {
        large_items.push(small_items[idx % 2]);
    }
    let large_flags = with_readability(Some(&disjoint_store), |map| {
        probe_live_uma_ranges(&large_items, map, |&item| item)
    })
    .unwrap_or_else(|err| panic!("large host probe failed: {err:?}"));
    assert_eq!(disjoint_store.snapshot_calls(), 2);
    for (idx, flag) in large_flags.into_iter().enumerate() {
        assert_eq!(flag, small_flags[idx % 2]);
    }
}
