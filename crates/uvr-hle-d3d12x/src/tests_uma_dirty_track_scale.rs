// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use uvr_gfx_core::{ContentDigest, DrawVariantKey};
#[cfg(target_os = "linux")]
use uvr_guest_mem::GuestBuffer;

use super::log::{DIRTY_VA_LOG_MAX_EPOCHS, DirtyTrackLogState};
#[cfg(target_os = "linux")]
use super::{ArmedPageSpan, BufferSyncCommits, UmaDirtyTracker, update_armed_spans};
#[cfg(target_os = "linux")]
use crate::tests_live_uma_fixture::with_readability;
use crate::{
    buffer_page_sync::{
        BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun,
        BufferRunData, SourceFlushSnapshot, commit_uma_buffer_sync, resolve_source_flushes,
    },
    descriptor_table_cache::DescriptorTableCache,
    fast_views::FastTableViews,
    queue_flush::snapshot_source_flushes,
    raw_uma_bindings::PooledRawUmaBindings,
    raw_uma_heap_buffers::{
        RawUmaHeapSpan, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables,
    },
    state::{DeviceState, ObjectTables, RecordedCmdOp},
    tests_guarded_pages::GuardedPages,
    tests_raw_uma_heap_buffers::{make_dispatch_op, make_resource_heap},
    tests_uma_dirty_track::{CountingLivePageStore, buffer_handle, make_mock_device},
};

#[cfg(target_os = "linux")]
fn commit_heap_spans(tables: &mut ObjectTables, dev: u64, spans: Vec<RawUmaHeapSpan>) {
    let commit = RawUmaHeapSpanCommit {
        spans: spans.into_iter().map(|s| (s, true)).collect(),
        evict_bound_cap: None,
        heap_span_room: None,
    };
    assert_eq!(
        commit_raw_uma_heap_spans_on_tables(tables, dev, commit),
        Vec::new()
    );
}

#[cfg(target_os = "linux")]
fn snapshot_heap_flushes(
    tables: &ObjectTables,
    dev_handle: u64,
    ops: &[RecordedCmdOp],
) -> SourceFlushSnapshot {
    let mut cache = DescriptorTableCache::new(tables, dev_handle);
    let pooled = PooledRawUmaBindings::default();
    snapshot_source_flushes(tables, dev_handle, ops, true, &pooled, &mut cache, None)
        .unwrap_or_else(|err| panic!("snapshot_source_flushes failed: {err:?}"))
}

#[test]
fn record_armed_ranges_skips_fresh_non_overlapping_spans_and_logs_only_overlaps() {
    let mut log = DirtyTrackLogState::default();
    let base = 0x0000_2000_0000_0000u64;
    let fresh_spans: Vec<(u64, u64)> = (0u64..10_000u64)
        .map(|idx| {
            let start = base + idx * 8192;
            (start, start + 4096)
        })
        .collect();
    log.record_armed_ranges(&fresh_spans);
    assert!(log.epochs.is_empty());
    assert_eq!(log.total_intervals, 0);
    assert_eq!(log.current_epoch, 0);
    assert_eq!(log.min_retained_epoch, 0);
    assert_eq!(log.armed_os_ranges.len(), 10_000);

    let overlap_start = base + 42 * 8192;
    log.record_armed_ranges(&[(overlap_start, overlap_start + 8192)]);
    assert_eq!(log.epochs.len(), 1);
    assert_eq!(log.total_intervals, 1);
    assert_eq!(log.current_epoch, 1);
    assert_eq!(log.min_retained_epoch, 0);
    assert_eq!(log.epochs[0].epoch, 1);
    assert_eq!(
        log.epochs[0].ranges,
        vec![(overlap_start, overlap_start + 4096)]
    );

    let extra_epochs = u64::try_from(DIRTY_VA_LOG_MAX_EPOCHS).unwrap_or(0);
    for idx in 0u64..extra_epochs {
        let va = 0x0000_6000_0000_0000u64 + idx * 8192;
        log.record_ranges(&[(va, va + 4096)]);
    }
    assert_eq!(log.epochs.len(), DIRTY_VA_LOG_MAX_EPOCHS);
    assert_eq!(log.total_intervals, DIRTY_VA_LOG_MAX_EPOCHS);
    assert_eq!(log.min_retained_epoch, 1);
}

#[cfg(target_os = "linux")]
#[test]
fn scale_live_uma_spans_dirty_one_page_reads_only_one_page_without_clean_commit_churn() {
    let span_count = 2048usize;
    let page_len = BUFFER_SYNC_PAGE_LEN;
    let page_len_u64 = u64::try_from(page_len).unwrap_or(0);
    let total_bytes = span_count * page_len;
    let guest_buf = GuestBuffer::new_zeroed(total_bytes + page_len)
        .unwrap_or_else(|err| panic!("GuestBuffer alloc failed: {err}"));
    let align_rem = guest_buf.addr() % page_len_u64;
    let base_offset_u64 = if align_rem == 0 {
        0
    } else {
        page_len_u64 - align_rem
    };
    let base_offset = usize::try_from(base_offset_u64).unwrap_or(0);
    let aligned_base_va = guest_buf.addr() + base_offset_u64;
    let init = vec![0x2Au8; total_bytes];
    assert!(guest_buf.write_at(base_offset, &init));
    let store = CountingLivePageStore::new(aligned_base_va, init);

    let gpu_dev = make_mock_device();
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    let digest = ContentDigest::from_bytes([0xE1; 32]);
    let variant = DrawVariantKey::default();
    let mut dev = DeviceState::new(Some(gpu_dev), None);
    dev.resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);
    tables.devices.extend([(dev_handle, dev)]);
    tables
        .descriptor_heaps
        .extend([(heap_handle, make_resource_heap(dev_handle, 8))]);

    let spans: Vec<RawUmaHeapSpan> = (0..span_count)
        .map(|idx| RawUmaHeapSpan {
            base_va: aligned_base_va + u64::try_from(idx * page_len).unwrap_or(0),
            byte_size: page_len_u64,
            buffer: buffer_handle(10_000 + u64::try_from(idx).unwrap_or(0)),
        })
        .collect();
    commit_heap_spans(&mut tables, dev_handle, spans);

    let ops = [make_dispatch_op(digest, variant, heap_handle)];
    let run_submit = |tables: &mut ObjectTables| {
        let snap = snapshot_heap_flushes(tables, dev_handle, &ops);
        let resolved = with_readability(Some(&store), |map| resolve_source_flushes(&snap, map))
            .unwrap_or_else(|err| panic!("resolve_source_flushes failed: {err:?}"));
        let armed_count = resolved.armed_commits.len();
        let flushes: Vec<_> = resolved
            .flushes
            .into_iter()
            .map(|(_, buf, off, data, _)| (buf, off, data))
            .collect();
        commit_uma_buffer_sync(
            tables,
            dev_handle,
            &BufferSyncCommits {
                digests: resolved.digest_commits,
                armed: resolved.armed_commits,
                unreadable: resolved.unreadable_commits,
                possibly_gpu_written: Vec::new(),
                used_global_va_table: false,
            },
        );
        (flushes, armed_count)
    };

    let (f1, armed1) = run_submit(&mut tables);
    assert_eq!(f1.len(), span_count);
    assert_eq!(armed1, span_count);

    store.reset_counts();
    let (f2, armed2) = run_submit(&mut tables);
    assert_eq!(f2.len(), 0);
    assert_eq!(armed2, 0);
    assert_eq!(store.counts(), (0, 0));

    for (round, &target) in [0usize, 17, 513, 1024, 1537, 2047].iter().enumerate() {
        let mut edited = vec![0x2Au8; page_len];
        edited[128] = u8::try_from(0xA0 + round).unwrap_or(0xFF);
        assert!(guest_buf.write_at(base_offset + target * page_len, &edited));
        store.sync_cpu_write(target * page_len, &edited);
        store.reset_counts();

        let (flushes, armed_commits) = run_submit(&mut tables);
        assert_eq!(flushes.len(), 1);
        assert_eq!(
            flushes[0].0,
            buffer_handle(10_000 + u64::try_from(target).unwrap_or(0))
        );
        assert_eq!(flushes[0].1, 0);
        assert_eq!(flushes[0].2, edited);
        assert!(store.counts().1 <= page_len + 2);
        assert_eq!(armed_commits, 1);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn batched_arm_failure_falls_back_to_individual_sub_runs() {
    let pages = GuardedPages::new(3);
    let page_bytes = pages.page_size();
    let page_u64 = u64::try_from(page_bytes).unwrap_or(0);
    pages.write_page(0, &vec![0x11u8; page_bytes]);
    pages.map_ro_file_page(1);
    pages.write_page(2, &vec![0x22u8; page_bytes]);

    let gpu_dev = make_mock_device();
    let tracker = Arc::new(UmaDirtyTracker::new());
    let (b0, b1, b2) = (
        buffer_handle(20_001),
        buffer_handle(20_002),
        buffer_handle(20_003),
    );
    let make_cand = |buf, page_idx: u64, armed| BufferFlushCandidate {
        source_kind: crate::buffer_page_sync::FlushSourceKind::Resource,
        gpu_device: Arc::clone(&gpu_dev),
        gpu_buffer: buf,
        byte_size: page_u64,
        dirty_generation: 1,
        remap_seq: 0,
        global_va_write_epoch: 0,
        prev_digests: None,
        armed_runs: Some(Arc::new(armed)),
        diverged_pages: Vec::new(),
        runs: vec![BufferPageRun {
            start_page: 0,
            end_page: 1,
            upload: true,
            data: BufferRunData::LiveUma {
                base_addr: pages.addr() + page_idx * page_u64,
            },
        }],
    };

    let snap1 = SourceFlushSnapshot {
        candidates: vec![
            make_cand(b0, 0, Vec::new()),
            make_cand(b1, 1, Vec::new()),
            make_cand(b2, 2, Vec::new()),
        ],
        dirty_tracker: Some(Arc::clone(&tracker)),
    };
    let res1 = with_readability(None, |map| resolve_source_flushes(&snap1, map))
        .unwrap_or_else(|err| panic!("initial mixed batch resolve failed: {err:?}"));
    let mut armed0 = Vec::new();
    let mut armed2 = Vec::new();
    for commit in &res1.armed_commits {
        assert_ne!(commit.buffer, b1);
        if commit.buffer == b0 {
            update_armed_spans(
                &mut armed0,
                commit.start_page,
                commit.end_page,
                commit.synced_epoch,
            );
        } else if commit.buffer == b2 {
            update_armed_spans(
                &mut armed2,
                commit.start_page,
                commit.end_page,
                commit.synced_epoch,
            );
        }
    }
    assert_eq!(armed0.len(), 1);
    assert_eq!(armed2.len(), 1);

    let mut edit2 = vec![0x22u8; page_bytes];
    edit2[64] = 0xFE;
    pages.write_page(2, &edit2);

    let snap2 = SourceFlushSnapshot {
        candidates: vec![make_cand(b0, 0, armed0), make_cand(b2, 2, armed2)],
        dirty_tracker: Some(tracker),
    };
    let res2 = with_readability(None, |map| resolve_source_flushes(&snap2, map))
        .unwrap_or_else(|err| panic!("post-fallback resolve failed: {err:?}"));
    assert_eq!(res2.flushes.len(), 1);
    assert_eq!(res2.flushes[0].1, b2);
    assert_eq!(res2.flushes[0].3[64], 0xFE);
}

#[cfg(target_os = "linux")]
fn setup_single_span_table(
    base_va: u64,
    byte_size: u64,
    span_buf: uvr_gfx_core::BufferHandle,
) -> (ObjectTables, u64, [crate::state::RecordedCmdOp; 1]) {
    let gpu_dev = make_mock_device();
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    let digest = ContentDigest::from_bytes([0xE2; 32]);
    let variant = DrawVariantKey::default();
    let mut dev = DeviceState::new(Some(gpu_dev), None);
    dev.resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);
    tables.devices.extend([(dev_handle, dev)]);
    tables
        .descriptor_heaps
        .extend([(heap_handle, make_resource_heap(dev_handle, 8))]);
    commit_heap_spans(
        &mut tables,
        dev_handle,
        vec![RawUmaHeapSpan {
            base_va,
            byte_size,
            buffer: span_buf,
        }],
    );
    (
        tables,
        dev_handle,
        [make_dispatch_op(digest, variant, heap_handle)],
    )
}

#[cfg(target_os = "linux")]
#[test]
fn sparse_live_uma_span_arms_readable_pages_leaving_only_hole_unarmed() {
    let page_count = 8usize;
    let hole_page = 3usize;
    let pages = GuardedPages::new(page_count);
    let page_bytes = pages.page_size();
    let page_u64 = u64::try_from(page_bytes).unwrap_or(0);
    let sync_per_os = page_u64 / BUFFER_SYNC_PAGE_SIZE;
    let total_bytes = page_count * page_bytes;
    let total_sync_pages = u64::try_from(page_count).unwrap_or(0) * sync_per_os;
    let hole_lo = u64::try_from(hole_page).unwrap_or(0) * sync_per_os;
    let hole_hi = hole_lo + sync_per_os;

    for p in 0..page_count {
        let byte = u8::try_from(0x20 + p).unwrap_or(0xFF);
        pages.write_page(p, &vec![byte; page_bytes]);
    }
    pages.protect_none(hole_page);

    let span_buf = buffer_handle(20_101);
    let (mut tables, dev_handle, ops) = setup_single_span_table(
        pages.addr(),
        u64::try_from(total_bytes).unwrap_or(0),
        span_buf,
    );
    let submit = |tables: &mut ObjectTables| {
        let snap = snapshot_heap_flushes(tables, dev_handle, &ops);
        let resolved = with_readability(None, |map| resolve_source_flushes(&snap, map))
            .unwrap_or_else(|err| panic!("resolve_source_flushes failed: {err:?}"));
        let armed_commits = resolved.armed_commits.clone();
        let digest_count = resolved.digest_commits.len();
        let flushes: Vec<_> = resolved
            .flushes
            .into_iter()
            .map(|(_, buf, off, data, _)| (buf, off, data))
            .collect();
        commit_uma_buffer_sync(
            tables,
            dev_handle,
            &BufferSyncCommits {
                digests: resolved.digest_commits,
                armed: resolved.armed_commits,
                unreadable: resolved.unreadable_commits,
                possibly_gpu_written: Vec::new(),
                used_global_va_table: false,
            },
        );
        (flushes, armed_commits, digest_count)
    };
    let armed_spans = |tables: &ObjectTables| -> Vec<ArmedPageSpan> {
        tables
            .devices
            .get(&dev_handle)
            .and_then(|d| d.buffer_sync.get(&span_buf))
            .map(|s| s.armed_runs.as_ref().clone())
            .unwrap_or_default()
    };

    let (f1, armed1, digests1) = submit(&mut tables);
    assert_eq!(f1.len(), 2);
    assert_eq!(f1[0].1, 0);
    assert_eq!(f1[0].2.len(), hole_page * page_bytes);
    assert_eq!(
        f1[1].1,
        u64::try_from((hole_page + 1) * page_bytes).unwrap_or(0)
    );
    assert_eq!(f1[1].2.len(), (page_count - hole_page - 1) * page_bytes);
    assert_eq!(armed1.len(), 2);
    assert_eq!(
        digests1,
        usize::try_from(total_sync_pages - sync_per_os).unwrap_or(0)
    );
    let spans_after_1 = armed_spans(&tables);
    assert_eq!(spans_after_1.len(), 2);
    assert_eq!(
        (spans_after_1[0].start_page, spans_after_1[0].end_page),
        (0, hole_lo)
    );
    assert_eq!(
        (spans_after_1[1].start_page, spans_after_1[1].end_page),
        (hole_hi, total_sync_pages)
    );

    let (f2, armed2, digests2) = submit(&mut tables);
    assert_eq!(f2.len(), 0);
    assert_eq!(armed2.len(), 0);
    assert_eq!(digests2, 0);
    assert_eq!(armed_spans(&tables), spans_after_1);

    pages.protect_rw(hole_page);
    let mut hole_data = vec![0x99u8; page_bytes];
    hole_data[42] = 0xAB;
    pages.write_page(hole_page, &hole_data);

    let (f3, armed3, digests3) = submit(&mut tables);
    assert_eq!(f3.len(), 1);
    assert_eq!(f3[0].1, u64::try_from(hole_page * page_bytes).unwrap_or(0));
    assert_eq!(f3[0].2, hole_data);
    assert_eq!(armed3.len(), 1);
    assert_eq!(
        (armed3[0].start_page, armed3[0].end_page),
        (hole_lo, hole_hi)
    );
    assert_eq!(digests3, usize::try_from(sync_per_os).unwrap_or(0));
}

#[test]
fn record_armed_ranges_already_covered_keeps_armed_ranges_unchanged_and_logs_overlap() {
    let mut log = DirtyTrackLogState::default();
    let base = 0x0000_2800_0000_0000u64;
    log.record_armed_ranges(&[(base, base + 4 * 4096)]);
    log.record_non_wp_split(base + 4096);
    log.record_non_wp_split(base + 3 * 4096);
    let armed_before = log.armed_os_ranges.clone();
    let ptr_before = log.armed_os_ranges.as_ptr();
    let cap_before = log.armed_os_ranges.capacity();
    log.record_armed_ranges(&[(base + 4096, base + 2 * 4096)]);
    assert_eq!(log.armed_os_ranges, armed_before);
    assert_eq!(log.armed_os_ranges.as_ptr(), ptr_before);
    assert_eq!(log.armed_os_ranges.capacity(), cap_before);
    assert_eq!(log.current_epoch, 1);
    assert_eq!(log.epochs.len(), 1);
    assert_eq!(log.epochs[0].ranges, vec![(base + 4096, base + 2 * 4096)]);
    assert_eq!(log.non_wp_split_vas, vec![base + 3 * 4096]);
}

#[cfg(target_os = "linux")]
#[test]
fn dirty_log_evictions_counts_evicted_epochs_accurately() {
    let pages = GuardedPages::new(1);
    let byte_len = u64::try_from(pages.page_size()).unwrap_or(0);
    let tracker = UmaDirtyTracker::new();
    let armed = tracker.arm_va_range(pages.addr(), byte_len);
    let Some(armed_epoch) = armed else {
        panic!("arming a private page must succeed");
    };
    let scan_since = |epoch| {
        tracker
            .scan_va_range_since(pages.addr(), byte_len, epoch, None)
            .unwrap_or_else(|err| panic!("scan failed: {err:?}"))
    };
    let elsewhere = pages.addr() + 64 * byte_len;
    for _ in 0..DIRTY_VA_LOG_MAX_EPOCHS {
        tracker.record_dirty_va_ranges(&[(elsewhere, elsewhere + byte_len)]);
    }
    let Some((full_log_epoch, _)) = scan_since(armed_epoch) else {
        panic!("a full log without evictions must still answer");
    };
    assert_eq!(tracker.telemetry().take_log_evictions(), 0);

    for _ in 0..2 {
        tracker.record_dirty_va_ranges(&[(elsewhere, elsewhere + byte_len)]);
    }
    assert_eq!(scan_since(armed_epoch), None);
    assert!(scan_since(full_log_epoch).is_some());
    assert_eq!(tracker.telemetry().take_log_evictions(), 2);
    assert_eq!(tracker.telemetry().take_log_evictions(), 0);
}
