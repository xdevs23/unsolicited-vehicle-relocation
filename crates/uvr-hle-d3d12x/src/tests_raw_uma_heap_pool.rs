// SPDX-License-Identifier: MIT

use std::num::NonZeroU64;

use uvr_gfx_core::BufferHandle;

use super::{
    RawUmaHeapBufferPool, RawUmaHeapSpan, align_slice_to_pages, overlaps_sorted,
    plan_raw_uma_heap_spans,
};

fn test_buf(raw: u64) -> BufferHandle {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("non-zero buffer handle required");
    };
    BufferHandle::new(nz)
}

#[test]
fn align_splits_budget_preserves_oversized_and_separates_adjacent_existing_overlap() {
    assert_eq!(
        align_slice_to_pages(0x10_100, 256),
        Some((0x10_000, 0x11_000))
    );
    assert_eq!(
        align_slice_to_pages(0x10_F00, 512),
        Some((0x10_000, 0x12_000))
    );
    assert_eq!(
        align_slice_to_pages(0x10_000, 4096),
        Some((0x10_000, 0x11_000))
    );
    assert_eq!(align_slice_to_pages(0x500, 64), None);

    let existing = vec![(0x30_000, 0x32_000)];
    let ranges = vec![
        (0x10_000, 0x11_000),
        (0x11_000, 0x12_000),
        (0x12_000, 0x13_000),
        (0x13_000, 0x14_000),
        (0x2F_000, 0x31_000),
        (0x40_000, 0x45_000),
        (0x41_000, 0x42_000),
        (0x45_000, 0x46_000),
    ];
    let planned = plan_raw_uma_heap_spans(ranges, &existing, 0x2000, 0x10_0000);
    assert_eq!(
        planned,
        vec![
            (0x10_000, 0x2000),
            (0x12_000, 0x2000),
            (0x2F_000, 0x2000),
            (0x40_000, 0x5000),
            (0x45_000, 0x1000),
        ]
    );
}

#[test]
fn overlapping_slices_stay_within_max_span_bytes_and_single_large_slice_stays_intact() {
    let max_span_bytes = 0x3000u64;
    let max_buffer_size = 0x10_0000u64;
    let ranges = vec![
        (0x10_000, 0x12_000),
        (0x11_000, 0x13_000),
        (0x12_000, 0x14_000),
        (0x13_000, 0x15_000),
        (0x40_000, 0x46_000),
        (0x41_000, 0x43_000),
        (0x45_000, 0x47_000),
        (0x60_000, 0x61_000),
        (0x60_000, 0x65_000),
        (0x200_000, 0x301_000),
    ];
    let planned = plan_raw_uma_heap_spans(ranges, &[], max_span_bytes, max_buffer_size);
    assert_eq!(
        planned,
        vec![
            (0x10_000, 0x3000),
            (0x12_000, 0x3000),
            (0x40_000, 0x6000),
            (0x45_000, 0x2000),
            (0x60_000, 0x5000),
        ]
    );
}

#[test]
fn existing_intervals_includes_and_coalesces_extra_spans() {
    let mut pool = RawUmaHeapBufferPool::default();
    let span = |base_va, byte_size, raw| RawUmaHeapSpan {
        base_va,
        byte_size,
        buffer: test_buf(raw),
    };
    assert!(pool.try_insert_with_kind(span(0x10_000, 0x4000, 1), true));
    assert!(pool.try_insert_with_kind(span(0x13_000, 0x3000, 2), true));
    assert!(pool.try_insert_with_kind(span(0x12_000, 0x6000, 3), true));
    assert!(pool.try_insert_with_kind(span(0x30_000, 0x2000, 4), true));
    assert!(pool.try_insert_with_kind(span(0x2F_000, 0x3000, 5), true));

    let existing = pool.existing_intervals();
    assert_eq!(existing, vec![(0x10_000, 0x18_000), (0x2F_000, 0x32_000)]);
    assert!(overlaps_sorted(&existing, 0x16_000, 0x19_000));
    assert!(overlaps_sorted(&existing, 0x2E_000, 0x30_000));
    assert!(!overlaps_sorted(&existing, 0x18_000, 0x2F_000));
}

#[test]
fn resource_heap_spans_excludes_bound_only_until_upgraded_and_lru_evicts_cold_bound_only() {
    let mut pool = RawUmaHeapBufferPool::default();
    let span = |base_va, byte_size, raw| RawUmaHeapSpan {
        base_va,
        byte_size,
        buffer: test_buf(raw),
    };
    pool.advance_submit_gen();
    assert!(pool.try_insert_with_kind(span(0x10_000, 0x4000, 1), true));
    assert!(pool.try_insert_with_kind(span(0x20_000, 0x4000, 2), false));
    assert!(pool.try_insert_with_kind(span(0x30_000, 0x4000, 3), false));
    assert_eq!(pool.bound_only_bytes(), 0x8000);

    let heap_bufs: Vec<BufferHandle> = pool.resource_heap_spans().map(|s| s.buffer).collect();
    assert_eq!(heap_bufs, vec![test_buf(1)]);

    pool.advance_submit_gen();
    assert!(pool.resolve_and_touch_span(0x20_000, 0x1000).is_some());
    assert!(pool.try_insert_with_kind(span(0x40_000, 0x4000, 4), false));
    assert_eq!(pool.bound_only_bytes(), 0xC000);

    let evicted = pool.evict_lru_bound_only(0x8000);
    assert_eq!(evicted, vec![test_buf(3)]);
    assert_eq!(pool.bound_only_bytes(), 0x8000);
    assert!(pool.resolve(0x30_000, 0x1000).is_none());
    assert!(pool.resolve(0x20_000, 0x1000).is_some());
    assert!(pool.resolve(0x40_000, 0x1000).is_some());

    pool.advance_submit_gen();
    assert_eq!(
        pool.mark_in_resource_heap(0x20_100, 0x100),
        Some((test_buf(2), 0x100))
    );
    assert_eq!(pool.bound_only_bytes(), 0x4000);
    let mut heap_bufs: Vec<BufferHandle> = pool.resource_heap_spans().map(|s| s.buffer).collect();
    heap_bufs.sort_unstable_by_key(|b| b.get());
    assert_eq!(heap_bufs, vec![test_buf(1), test_buf(2)]);

    let pressure_evicted = pool.evict_lru_bound_only(0);
    assert_eq!(pressure_evicted, vec![test_buf(4)]);
    assert_eq!(pool.bound_only_bytes(), 0);
    assert!(pool.resolve(0x10_000, 0x1000).is_some());
    assert!(pool.resolve(0x20_000, 0x1000).is_some());
    assert!(pool.resolve(0x40_000, 0x1000).is_none());
}

#[test]
fn unmap_removal_evicts_overlapping_bound_only_spans_and_keeps_resource_heap_spans() {
    let mut pool = RawUmaHeapBufferPool::default();
    let span = |base_va, byte_size, raw| RawUmaHeapSpan {
        base_va,
        byte_size,
        buffer: test_buf(raw),
    };
    assert!(pool.try_insert_with_kind(span(0x10_000, 0x4000, 1), true));
    assert!(pool.try_insert_with_kind(span(0x20_000, 0x4000, 2), false));
    assert!(pool.try_insert_with_kind(span(0x22_000, 0x6000, 3), false));
    assert!(pool.try_insert_with_kind(span(0x40_000, 0x4000, 4), false));

    let mut removed =
        pool.remove_bound_only_overlapping(&[(0x10_000, 0x14_000), (0x23_000, 0x25_000)]);
    removed.sort_unstable_by_key(|b| b.get());
    assert_eq!(removed, vec![test_buf(2), test_buf(3)]);
    assert_eq!(pool.bound_only_bytes(), 0x4000);
    assert!(pool.resolve(0x10_000, 0x1000).is_some());
    assert!(pool.resolve(0x20_000, 0x1000).is_none());
    assert!(pool.resolve(0x24_000, 0x1000).is_none());
    assert!(pool.resolve(0x40_000, 0x1000).is_some());
}
