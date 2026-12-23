// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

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
