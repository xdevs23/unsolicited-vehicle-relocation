// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use uvr_gfx_core::{ContentDigest, DrawVariantKey};
#[cfg(target_os = "linux")]
use uvr_guest_mem::GuestBuffer;

#[cfg(target_os = "linux")]
use super::{BufferSyncCommits, UmaDirtyTracker, update_armed_spans};
use super::{DIRTY_VA_LOG_MAX_EPOCHS, DirtyTrackLogState};
#[cfg(target_os = "linux")]
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_LEN, BufferFlushCandidate, BufferPageRun, BufferRunData, SourceFlushSnapshot,
    commit_uma_buffer_sync, resolve_source_flushes,
};
#[cfg(target_os = "linux")]
use crate::descriptor_table_cache::DescriptorTableCache;
#[cfg(target_os = "linux")]
use crate::fast_views::FastTableViews;
#[cfg(target_os = "linux")]
use crate::queue_flush::snapshot_source_flushes;
#[cfg(target_os = "linux")]
use crate::raw_uma_heap_buffers::{RawUmaHeapSpan, commit_raw_uma_heap_spans_on_tables};
#[cfg(target_os = "linux")]
use crate::state::{DeviceState, ObjectTables};
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
#[cfg(target_os = "linux")]
use crate::tests_raw_uma_heap_buffers::{make_dispatch_op, make_resource_heap};
#[cfg(target_os = "linux")]
use crate::tests_uma_dirty_track::{CountingLivePageStore, buffer_handle, make_mock_device};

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
        .map(|idx| {
            let offset = u64::try_from(idx * page_len).unwrap_or(0);
            RawUmaHeapSpan {
                base_va: aligned_base_va + offset,
                byte_size: page_len_u64,
                buffer: buffer_handle(10_000 + u64::try_from(idx).unwrap_or(0)),
            }
        })
        .collect();
    let redundant = commit_raw_uma_heap_spans_on_tables(&mut tables, dev_handle, spans);
    assert_eq!(redundant, Vec::new());

    let ops = [make_dispatch_op(digest, variant, heap_handle)];
    let run_submit = |tables: &mut ObjectTables| {
        let mut cache = DescriptorTableCache::new(tables, dev_handle);
        let snap = snapshot_source_flushes(tables, dev_handle, &ops, true, &mut cache)
            .unwrap_or_else(|err| panic!("snapshot_source_flushes failed: {err:?}"));
        let resolved = resolve_source_flushes(&snap, Some(&store))
            .unwrap_or_else(|err| panic!("resolve_source_flushes failed: {err:?}"));
        let armed_count = resolved.armed_commits.len();
        let flushes: Vec<_> = resolved
            .flushes
            .into_iter()
            .map(|(_, buf, off, data)| (buf, off, data))
            .collect();
        commit_uma_buffer_sync(
            tables,
            dev_handle,
            &BufferSyncCommits {
                digests: resolved.digest_commits,
                armed: resolved.armed_commits,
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
        gpu_device: Arc::clone(&gpu_dev),
        gpu_buffer: buf,
        byte_size: page_u64,
        dirty_generation: 1,
        prev_digests: None,
        armed_runs: Some(Arc::new(armed)),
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
    let res1 = resolve_source_flushes(&snap1, None)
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
    let res2 = resolve_source_flushes(&snap2, None)
        .unwrap_or_else(|err| panic!("post-fallback resolve failed: {err:?}"));
    assert_eq!(res2.flushes.len(), 1);
    assert_eq!(res2.flushes[0].1, b2);
    assert_eq!(res2.flushes[0].3[64], 0xFE);
}
