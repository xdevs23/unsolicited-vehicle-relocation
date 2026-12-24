// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_runtime_core::UmaSyncCounter;

use super::UnreadablePages;
use crate::buffer_dirty_track::UmaDirtyTracker;
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun,
    BufferRunData, FlushSourceKind, SourceFlushSnapshot, resolve_source_flushes,
};
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
use crate::tests_live_uma_fixture::{
    RawSpanFixture, SpanSubmit, UniformPageStore, with_readability,
};
use crate::tests_uma_dirty_track::{CountingLivePageStore, buffer_handle, make_mock_device};

fn make_live_uma_snapshot(buf_id: u64, base_addr: u64, page_count: u64) -> SourceFlushSnapshot {
    SourceFlushSnapshot {
        candidates: vec![BufferFlushCandidate {
            source_kind: FlushSourceKind::Resource,
            gpu_device: make_mock_device(),
            gpu_buffer: buffer_handle(buf_id),
            byte_size: page_count * BUFFER_SYNC_PAGE_SIZE,
            dirty_generation: 1,
            remap_seq: 0,
            global_va_write_epoch: 0,
            prev_digests: None,
            armed_runs: Some(Arc::new(Vec::new())),
            diverged_pages: Vec::new(),
            runs: vec![BufferPageRun {
                start_page: 0,
                end_page: page_count,
                upload: true,
                data: BufferRunData::LiveUma { base_addr },
            }],
        }],
        dirty_tracker: Some(Arc::new(UmaDirtyTracker::new())),
    }
}

#[test]
fn unmapped_page_store_hole_produces_no_flush_or_armed_commit_and_snapshots_once_per_submit() {
    let base_va = 0x0000_2600_0000_0000u64;
    let hole_va = base_va + 4 * BUFFER_SYNC_PAGE_SIZE;
    let store = CountingLivePageStore::new(base_va, vec![0x5Au8; 3 * BUFFER_SYNC_PAGE_LEN]);
    store.set_mapped_ranges(vec![(base_va, base_va + 3 * BUFFER_SYNC_PAGE_SIZE)]);

    let hole_snap = make_live_uma_snapshot(20_201, hole_va, 2);
    let hole_res = with_readability(Some(&store), |map| resolve_source_flushes(&hole_snap, map))
        .unwrap_or_else(|err| panic!("unmapped hole resolve failed: {err:?}"));
    assert!(hole_res.flushes.is_empty());
    assert!(hole_res.digest_commits.is_empty());
    assert_eq!(hole_res.armed_commits, Vec::new());
    assert_eq!(store.snapshot_calls(), 1);

    let mapped_snap = make_live_uma_snapshot(20_202, base_va, 3);
    let mapped_res = with_readability(Some(&store), |map| {
        resolve_source_flushes(&mapped_snap, map)
    })
    .unwrap_or_else(|err| panic!("mapped resolve failed: {err:?}"));
    assert_eq!(mapped_res.flushes.len(), 1);
    assert_eq!(
        mapped_res.flushes[0].3,
        vec![0x5Au8; 3 * BUFFER_SYNC_PAGE_LEN]
    );
    assert_eq!(store.snapshot_calls(), 2);
}

#[test]
fn partially_backed_page_store_slice_with_unmapped_tail_is_not_zero_filled_or_committed() {
    let base_va = 0x0000_2700_0000_0000u64;
    let store = CountingLivePageStore::new(base_va, vec![0x6Bu8; BUFFER_SYNC_PAGE_LEN]);
    store.set_mapped_ranges(vec![(base_va, base_va + BUFFER_SYNC_PAGE_SIZE)]);
    let partial_snap = make_live_uma_snapshot(20_203, base_va, 2);
    let res = with_readability(Some(&store), |map| {
        resolve_source_flushes(&partial_snap, map)
    })
    .unwrap_or_else(|err| panic!("partially backed resolve failed: {err:?}"));
    assert!(res.flushes.is_empty());
    assert!(res.digest_commits.is_empty());
    assert_eq!(res.armed_commits, Vec::new());
    assert_eq!(store.snapshot_calls(), 1);
}

const SPAN_PAGES: u64 = 8;

fn span_with_mapped_head(base: u64) -> (RawSpanFixture, UniformPageStore) {
    let byte_size = SPAN_PAGES * BUFFER_SYNC_PAGE_SIZE;
    let head = (base, base + 4 * BUFFER_SYNC_PAGE_SIZE);
    (
        RawSpanFixture::new(base, byte_size, false),
        UniformPageStore::with_reserved(0x5A, &[head], &[(base, base + byte_size)]),
    )
}

fn probed_holes(submit: &SpanSubmit) -> usize {
    let parses = submit.profile.counter(UmaSyncCounter::ProcMapsSnapshots);
    assert_eq!(parses, 0, "a reserved hole never needs the process map");
    submit.newly_unreadable
}

#[test]
fn unreadable_hole_is_not_probed_again_until_the_map_version_advances() {
    let base = 0x0000_2C00_0000_0000u64;
    let (mut span, store) = span_with_mapped_head(base);

    let first = span.submit(Some(&store));
    assert_eq!(first.flushes, [(0, vec![0x5A; 4 * BUFFER_SYNC_PAGE_LEN])]);
    assert_eq!(probed_holes(&first), 1);

    for _ in 0..3 {
        let repeat = span.submit(Some(&store));
        assert_eq!(repeat.flushes, []);
        assert_eq!(probed_holes(&repeat), 0);
    }

    store.publish(&[(base, base + 6 * BUFFER_SYNC_PAGE_SIZE)]);
    let grown = span.submit(Some(&store));
    let mapped_at = 4 * BUFFER_SYNC_PAGE_SIZE;
    assert_eq!(
        grown.flushes,
        [(mapped_at, vec![0x5A; 2 * BUFFER_SYNC_PAGE_LEN])]
    );
    assert_eq!(probed_holes(&grown), 1);
    assert_eq!(probed_holes(&span.submit(Some(&store))), 0);
}

#[test]
fn remapping_a_known_hole_probes_it_again_at_the_same_map_version() {
    let base = 0x0000_2C80_0000_0000u64;
    let (mut span, store) = span_with_mapped_head(base);
    assert_eq!(probed_holes(&span.submit(Some(&store))), 1);
    assert_eq!(probed_holes(&span.submit(Some(&store))), 0);
    let hole = 5 * BUFFER_SYNC_PAGE_SIZE;
    span.remap(&[(base + hole, base + hole + BUFFER_SYNC_PAGE_SIZE)], &[]);
    assert_eq!(probed_holes(&span.submit(Some(&store))), 1);
    assert_eq!(probed_holes(&span.submit(Some(&store))), 0);
}

#[test]
fn a_submit_finishing_late_cannot_replace_holes_of_a_newer_map() {
    let mut unreadable = UnreadablePages::default();
    unreadable.confirm(7, [(0, 2), (4, 6)].into_iter());
    unreadable.confirm(6, [(8, 9)].into_iter());
    assert_eq!(unreadable.confirmed_at(Some(7)), [(0, 2), (4, 6)]);
    assert_eq!(unreadable.confirmed_at(Some(6)), []);
    assert_eq!(unreadable.confirmed_at(None), []);
    unreadable.confirm(8, [(1, 3)].into_iter());
    assert_eq!(unreadable.confirmed_at(Some(8)), [(1, 3)]);
}

#[cfg(target_os = "linux")]
#[test]
fn non_xmem_host_hole_is_not_cached_under_xmem_map_version() {
    let pages = GuardedPages::new(4);
    let page_bytes = pages.page_size();
    let page_u64 = u64::try_from(page_bytes).unwrap_or(0);
    let total_bytes = 4 * page_u64;
    for p in 0..4 {
        pages.write_page(p, &vec![0x11u8; page_bytes]);
    }
    pages.protect_none(1);

    let unrelated_xmem = 0x0000_2D00_0000_0000u64;
    let store = UniformPageStore::with_reserved(
        0xAA,
        &[(unrelated_xmem, unrelated_xmem + BUFFER_SYNC_PAGE_SIZE)],
        &[(unrelated_xmem, unrelated_xmem + 4 * BUFFER_SYNC_PAGE_SIZE)],
    );
    let mut span = RawSpanFixture::new(pages.addr(), total_bytes, false);

    let first = span.submit(Some(&store));
    assert_eq!(
        first.flushes,
        [
            (0, vec![0x11u8; page_bytes]),
            (2 * page_u64, vec![0x11u8; 2 * page_bytes]),
        ]
    );

    pages.protect_rw(1);
    pages.write_page(1, &vec![0x77u8; page_bytes]);

    let second = span.submit(Some(&store));
    assert_eq!(second.flushes, [(page_u64, vec![0x77u8; page_bytes])]);
}
