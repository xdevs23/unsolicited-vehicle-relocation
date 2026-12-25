// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{DxMetricKind, SubmitStage, UmaSyncCounter};

use super::{LiveUmaReadabilityMap, classify_live_uma_ranges, probe_live_uma_ranges};
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun,
    BufferRunData, FlushSourceKind, SourceFlushSnapshot, resolve_source_flushes,
};
use crate::submit_profile::SubmitProfile;
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
use crate::tests_live_uma_fixture::{RecordedProfile, UniformPageStore};
use crate::tests_raw_uma_bound_fixture::PageAlignedGuestBuffer;
use crate::tests_uma_dirty_track::{CountingLivePageStore, buffer_handle, make_mock_device};
use crate::uma_raw_pack::pack_raw_uma_slices;
use crate::uma_read::LiveUmaSource;
use crate::uma_readable_run::probe_readable_runs;

const DIRTY_RANGES: usize = 1200;
const SPAN_PAGES: usize = DIRTY_RANGES * 2;
const SPAN_BYTES: u64 = (SPAN_PAGES * BUFFER_SYNC_PAGE_LEN) as u64;

fn every_other_page() -> impl Iterator<Item = u64> {
    (0u64..).step_by(2).take(DIRTY_RANGES)
}

fn disjoint_dirty_ranges(base_addr: u64) -> SourceFlushSnapshot {
    SourceFlushSnapshot {
        candidates: vec![BufferFlushCandidate {
            source_kind: FlushSourceKind::ProbedRawSpan,
            gpu_device: make_mock_device(),
            gpu_buffer: buffer_handle(501),
            byte_size: SPAN_BYTES,
            dirty_generation: 0,
            remap_seq: 0,
            global_va_write_epoch: 0,
            prev_digests: None,
            armed_runs: None,
            diverged_pages: Vec::new(),
            runs: every_other_page()
                .map(|page| BufferPageRun {
                    start_page: page,
                    end_page: page + 1,
                    upload: true,
                    data: BufferRunData::LiveUma { base_addr },
                })
                .collect(),
        }],
        dirty_tracker: None,
    }
}

fn resolve_and_probe_whole_submit(
    store: &UniformPageStore,
    base_addr: u64,
) -> (RecordedProfile, usize) {
    let profile = SubmitProfile::default();
    let slices: Vec<(u64, usize)> = every_other_page()
        .map(|page| (base_addr + page * BUFFER_SYNC_PAGE_SIZE, 64))
        .collect();
    let flushes = LiveUmaReadabilityMap::snapshot(Some(store), &profile)
        .and_then(|map| {
            let readable = probe_live_uma_ranges(&slices, &map, |&slice| slice)?;
            assert_eq!(readable, vec![true; DIRTY_RANGES]);
            for slice in &slices {
                let one = probe_live_uma_ranges(std::slice::from_ref(slice), &map, |&s| s)?;
                assert_eq!(one, [true]);
            }
            resolve_source_flushes(&disjoint_dirty_ranges(base_addr), &map)
        })
        .unwrap_or_else(|err| panic!("submit failed: {err:?}"))
        .flushes;
    let recorded = RecordedProfile::of_with_flushes(&profile, &flushes);
    (recorded, flushes.len())
}

#[test]
fn thousand_dirty_ranges_covered_by_the_page_store_never_parse_proc_maps() {
    let base = 0x0000_2B00_0000_0000u64;
    let store = UniformPageStore::new(0x5A, &[(base, base + SPAN_BYTES)]);
    let (recorded, flushes) = resolve_and_probe_whole_submit(&store, base);
    assert_eq!(flushes, DIRTY_RANGES);
    assert_eq!(store.snapshots(), 1);
    assert_eq!(recorded.counter(UmaSyncCounter::XmemSnapshots), 1);
    assert_eq!(recorded.counter(UmaSyncCounter::ProcMapsSnapshots), 0);
    let uploaded = u64::try_from(DIRTY_RANGES).unwrap_or(0) * BUFFER_SYNC_PAGE_SIZE;
    assert_eq!(
        recorded.counter(UmaSyncCounter::HeapSpanBytesNoDigest),
        uploaded
    );
    for stage in [SubmitStage::Probe, SubmitStage::ReadHash] {
        assert!(recorded.metric(DxMetricKind::SubmitStageMicros(stage)) > 0);
    }
}

#[test]
fn thousand_dirty_ranges_outside_the_page_store_parse_proc_maps_once() {
    let host = PageAlignedGuestBuffer::new(SPAN_PAGES);
    let base = host.va();
    let store = UniformPageStore::new(0x5A, &[(base, base + SPAN_BYTES / 2)]);
    let (recorded, flushes) = resolve_and_probe_whole_submit(&store, base);
    assert_eq!(flushes, DIRTY_RANGES);
    assert_eq!(store.snapshots(), 1);
    assert_eq!(recorded.counter(UmaSyncCounter::XmemSnapshots), 1);
    assert_eq!(recorded.counter(UmaSyncCounter::ProcMapsSnapshots), 1);
}

#[test]
fn a_range_with_a_gap_in_both_maps_is_unreadable() {
    let base = 0x0000_2B80_0000_0000u64;
    let page = BUFFER_SYNC_PAGE_SIZE;
    let store = UniformPageStore::new(
        1,
        &[(base, base + page), (base + 2 * page, base + 3 * page)],
    );
    let profile = SubmitProfile::default();
    let ranges = [
        (base, BUFFER_SYNC_PAGE_LEN),
        (base, 3 * BUFFER_SYNC_PAGE_LEN),
        (base + 2 * page, 2 * BUFFER_SYNC_PAGE_LEN),
        (base, 0),
    ];
    let readable = LiveUmaReadabilityMap::snapshot(Some(&store), &profile)
        .and_then(|map| probe_live_uma_ranges(&ranges, &map, |&range| range))
        .unwrap_or_else(|err| panic!("probe failed: {err:?}"));
    assert_eq!(readable, [true, false, false, false]);
}

#[cfg(target_os = "linux")]
#[test]
fn mixed_xmem_host_xmem_slice_is_not_classified_as_page_store_or_zero_filled() {
    let pages = GuardedPages::new(3);
    let page_len = pages.page_size();
    let page_u64 = u64::try_from(page_len).unwrap_or(0);
    let base = pages.addr();
    pages.write_page(0, &vec![0x11u8; page_len]);
    pages.write_page(1, &vec![0xCDu8; page_len]);
    pages.write_page(2, &vec![0x22u8; page_len]);
    pages.protect_none(0);
    pages.protect_none(2);

    let store = UniformPageStore::new(
        0xAA,
        &[
            (base, base + page_u64),
            (base + 2 * page_u64, base + 3 * page_u64),
        ],
    );
    let profile = SubmitProfile::default();
    let map = LiveUmaReadabilityMap::snapshot(Some(&store), &profile)
        .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    let ranges = [
        (base, page_len),
        (base + page_u64, page_len),
        (base + 2 * page_u64, page_len),
        (base, 3 * page_len),
    ];
    let sources = classify_live_uma_ranges(&ranges, &map, |&r| r)
        .unwrap_or_else(|err| panic!("classify failed: {err:?}"));
    assert_eq!(
        sources,
        [
            Some(LiveUmaSource::PageStore),
            Some(LiveUmaSource::HostProcess),
            Some(LiveUmaSource::PageStore),
            None,
        ]
    );

    let raw_slices: BTreeSet<(u64, u64)> = [(base, 3 * page_u64)].into_iter().collect();
    let empty = BTreeSet::new();
    let mut packed = Vec::new();
    let offsets = pack_raw_uma_slices(&raw_slices, &empty, 256, None, &map, &mut packed)
        .unwrap_or_else(|err| panic!("pack failed: {err:?}"));
    assert!(offsets.is_empty());
    assert_eq!(packed, Vec::<u8>::new());

    pages.protect_rw(0);
    pages.protect_rw(2);
    let map_rw = LiveUmaReadabilityMap::snapshot(Some(&store), &profile)
        .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    let rw_sources = classify_live_uma_ranges(&[(base, 3 * page_len)], &map_rw, |&r| r)
        .unwrap_or_else(|err| panic!("classify failed: {err:?}"));
    assert_eq!(rw_sources, [Some(LiveUmaSource::HostProcess)]);
    let offsets_rw = pack_raw_uma_slices(&raw_slices, &empty, 256, None, &map_rw, &mut packed)
        .unwrap_or_else(|err| panic!("pack failed: {err:?}"));
    assert_eq!(offsets_rw.get(&(base, 3 * page_u64)), Some(&0));
    assert_eq!(&packed[page_len..2 * page_len], &vec![0xCDu8; page_len]);
}

#[test]
fn pack_raw_uma_slices_does_not_issue_redundant_page_store_probe_reads() {
    let base = 0x0000_2E00_0000_0000u64;
    let total = 4 * BUFFER_SYNC_PAGE_LEN;
    let store = CountingLivePageStore::new(base, vec![0x3Cu8; total]);
    store.set_mapped_ranges(vec![(base, base + 4 * BUFFER_SYNC_PAGE_SIZE)]);
    let profile = SubmitProfile::default();
    let map = LiveUmaReadabilityMap::snapshot(Some(&store), &profile)
        .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    let raw_slices: BTreeSet<(u64, u64)> = [
        (base, 256),
        (base + BUFFER_SYNC_PAGE_SIZE, 256),
        (base + 2 * BUFFER_SYNC_PAGE_SIZE, 256),
    ]
    .into_iter()
    .collect();
    let empty = BTreeSet::new();
    let mut packed = Vec::new();
    let offsets = pack_raw_uma_slices(&raw_slices, &empty, 256, None, &map, &mut packed)
        .unwrap_or_else(|err| panic!("pack failed: {err:?}"));
    assert_eq!(offsets.len(), 3);
    assert_eq!(store.counts(), (3, 3 * 256));
}

#[test]
fn unmapped_reserved_addresses_and_bogus_constants_never_parse_proc_maps() {
    let base = 0x0000_2B90_0000_0000u64;
    let tile = 1u64 << 20;
    let mapped = (base + 16 * BUFFER_SYNC_PAGE_SIZE, base + tile / 2);
    let store = UniformPageStore::with_reserved(0x5A, &[mapped], &[(base, base + 8 * tile)]);
    let profile = SubmitProfile::default();
    let map = LiveUmaReadabilityMap::snapshot(Some(&store), &profile)
        .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    let tile_len = usize::try_from(tile).unwrap_or(0);
    let ranges: Vec<(u64, usize)> = (0..8)
        .map(|idx| (base + idx * tile, tile_len))
        .chain([(mapped.0, BUFFER_SYNC_PAGE_LEN), (base + tile, 64)])
        .collect();
    let sources = classify_live_uma_ranges(&ranges, &map, |&range| range)
        .unwrap_or_else(|err| panic!("classify failed: {err:?}"));
    let readable: Vec<usize> = (0..ranges.len())
        .filter(|&idx| sources[idx].is_some())
        .collect();
    assert_eq!(readable, [8]);

    let runs = probe_readable_runs(base, 2 * tile_len, &map)
        .unwrap_or_else(|err| panic!("probe failed: {err:?}"));
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].skipped_pages, 16);

    let bogus = [
        base + 5 * tile,
        0x3F80_0000_3F80_0000,
        0xFFFF_FFFF_0000_0010,
        0x0000_0007_0001_0000,
        0x1_0000,
    ];
    for va in bogus {
        let bytes = map.read_bounded(va, 64 * 1024);
        assert!(matches!(bytes, Ok(None)), "0x{va:x}");
        let source = map.classify_range(va, 256);
        assert!(matches!(source, Ok(None)), "0x{va:x}");
    }
    let recorded = RecordedProfile::of(&profile);
    assert_eq!(recorded.counter(UmaSyncCounter::ProcMapsSnapshots), 0);
}

#[cfg(target_os = "linux")]
#[test]
fn host_pages_beside_a_reserved_hole_stay_readable() {
    let pages = GuardedPages::new(4);
    let page_len = pages.page_size();
    let page_u64 = u64::try_from(page_len).unwrap_or(0);
    let base = pages.addr();
    pages.protect_none(1);
    pages.protect_none(2);
    pages.write_page(3, &vec![0x33u8; page_len]);
    let store = UniformPageStore::with_reserved(
        0xAA,
        &[(base, base + page_u64)],
        &[(base, base + 3 * page_u64)],
    );
    let profile = SubmitProfile::default();
    let map = LiveUmaReadabilityMap::snapshot(Some(&store), &profile)
        .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    let sync_pages = page_u64 / BUFFER_SYNC_PAGE_SIZE;
    let runs = probe_readable_runs(base, 4 * page_len, &map)
        .unwrap_or_else(|err| panic!("probe failed: {err:?}"));
    let found: Vec<_> = runs
        .iter()
        .map(|run| (run.source, run.skipped_pages, run.pages))
        .collect();
    assert_eq!(
        found,
        [
            (LiveUmaSource::PageStore, 0, sync_pages),
            (LiveUmaSource::HostProcess, 3 * sync_pages, sync_pages),
        ]
    );
    let bytes = map
        .read_bounded(base + 3 * page_u64, page_len)
        .unwrap_or_else(|err| panic!("read failed: {err:?}"));
    assert_eq!(bytes, Some(vec![0x33u8; page_len]));
}

#[cfg(target_os = "linux")]
#[test]
fn readable_host_page_inside_xmem_reserved_range_is_not_skipped_while_unmapped_avoids_proc_maps() {
    let pages = GuardedPages::new(3);
    let page_len = pages.page_size();
    let page_u64 = u64::try_from(page_len).unwrap_or(0);
    let base = pages.addr();
    pages.protect_none(0);
    pages.write_page(1, &vec![0x7Du8; page_len]);
    pages.protect_none(2);

    let store = UniformPageStore::with_reserved(0xAA, &[], &[(base, base + 3 * page_u64)]);
    let unmapped_profile = SubmitProfile::default();
    let unmapped_map = LiveUmaReadabilityMap::snapshot(Some(&store), &unmapped_profile)
        .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    assert_eq!(
        unmapped_map
            .classify_range(base, page_len)
            .unwrap_or_else(|err| panic!("classify failed: {err:?}")),
        None
    );
    assert_eq!(
        unmapped_map
            .read_bounded(base, page_len)
            .unwrap_or_else(|err| panic!("read failed: {err:?}")),
        None
    );
    assert_eq!(
        RecordedProfile::of(&unmapped_profile).counter(UmaSyncCounter::ProcMapsSnapshots),
        0
    );

    let host_page = base + page_u64;
    let host_profile = SubmitProfile::default();
    let host_map = LiveUmaReadabilityMap::snapshot(Some(&store), &host_profile)
        .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    assert_eq!(
        host_map
            .classify_range(host_page, page_len)
            .unwrap_or_else(|err| panic!("classify failed: {err:?}")),
        Some(LiveUmaSource::HostProcess)
    );
    assert_eq!(
        host_map
            .read_bounded(host_page, page_len)
            .unwrap_or_else(|err| panic!("read failed: {err:?}")),
        Some(vec![0x7Du8; page_len])
    );
    let sync_pages = page_u64 / BUFFER_SYNC_PAGE_SIZE;
    let runs = probe_readable_runs(host_page, page_len, &host_map)
        .unwrap_or_else(|err| panic!("probe failed: {err:?}"));
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].source, LiveUmaSource::HostProcess);
    assert_eq!(runs[0].skipped_pages, 0);
    assert_eq!(runs[0].pages, sync_pages);
}

#[path = "tests_host_view_limit.rs"]
mod host_view_limit_tests;
#[path = "tests_uma_pinned_reads.rs"]
mod pinned_read_tests;

#[test]
fn host_views_beyond_the_span_budget_are_unreadable_while_title_memory_is_not_limited() {
    const TITLE_VA: u64 = 0x0000_2F00_0000_0000;
    let heap = GuestBuffer::new_zeroed(8192)
        .unwrap_or_else(|err| panic!("guest buffer alloc failed: {err}"));
    let store = UniformPageStore::new(0xAA, &[(TITLE_VA, TITLE_VA + (1 << 30))]);
    let profile = SubmitProfile::default();
    let map = LiveUmaReadabilityMap::snapshot(Some(&store), &profile)
        .unwrap_or_else(|err| panic!("snapshot failed: {err:?}"));
    let source_of = |va, len| {
        map.classify_range(va, len)
            .unwrap_or_else(|err| panic!("classify failed: {err:?}"))
    };
    assert_eq!(
        source_of(heap.addr(), 8192),
        Some(LiveUmaSource::HostProcess)
    );
    map.limit_host_views(4096);
    assert_eq!(source_of(heap.addr(), 8192), None);
    assert_eq!(
        source_of(heap.addr(), 4096),
        Some(LiveUmaSource::HostProcess)
    );
    assert_eq!(source_of(TITLE_VA, 1 << 30), Some(LiveUmaSource::PageStore));
}
