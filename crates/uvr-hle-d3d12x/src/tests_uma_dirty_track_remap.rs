// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use uvr_gfx_core::BufferHandle;

#[cfg(target_os = "linux")]
use super::super::{ArmedPageSpan, BufferSyncCommits, UmaDirtyTracker};
#[cfg(target_os = "linux")]
use super::{apply_armed_commits, build_candidates, u64_from_usize};
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun, BufferRunData, SourceFlushSnapshot,
    commit_uma_buffer_sync, resolve_source_flushes,
};
#[cfg(target_os = "linux")]
use crate::fast_views::FastTableViews;
#[cfg(target_os = "linux")]
use crate::queue_page_mappings::{
    PageMappingEvent, RemappedVaSpans, invalidate_remapped_uma_resources_on_tables,
};
#[cfg(target_os = "linux")]
use crate::state::{DeviceState, ObjectTables};
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
#[cfg(target_os = "linux")]
use crate::tests_live_uma_fixture::with_readability;
#[cfg(target_os = "linux")]
use crate::tests_uma_dirty_track::{buffer_handle, make_mock_device};
#[cfg(target_os = "linux")]
use crate::va_map::GpuVaEntry;

#[cfg(target_os = "linux")]
#[test]
fn record_and_rearm_remapped_va_ranges_marks_only_remapped_page_dirty_and_keeps_wp_armed() {
    let pages = GuardedPages::new(4);
    let page_bytes = pages.page_size();
    let page_u64 = u64_from_usize(page_bytes);
    for p in 0..4 {
        pages.write_page(p, &vec![u8::try_from(0x40 + p).unwrap_or(0xFF); page_bytes]);
    }

    let gpu_dev = make_mock_device();
    let tracker = Arc::new(UmaDirtyTracker::new());
    let buf = buffer_handle(30_301);
    let specs = vec![(buf, pages.addr(), 4 * page_u64)];
    let mut armed_map: HashMap<BufferHandle, Vec<ArmedPageSpan>> = HashMap::new();

    let snap1 = SourceFlushSnapshot {
        candidates: build_candidates(&gpu_dev, &specs, &armed_map),
        dirty_tracker: Some(Arc::clone(&tracker)),
    };
    let res1 = with_readability(None, |map| resolve_source_flushes(&snap1, map))
        .unwrap_or_else(|err| panic!("initial resolve failed: {err:?}"));
    apply_armed_commits(&mut armed_map, &res1.armed_commits);
    assert_eq!(res1.flushes.len(), 1);
    assert_eq!(res1.flushes[0].3.len(), 4 * page_bytes);

    let snap_clean = SourceFlushSnapshot {
        candidates: build_candidates(&gpu_dev, &specs, &armed_map),
        dirty_tracker: Some(Arc::clone(&tracker)),
    };
    let res_clean = with_readability(None, |map| resolve_source_flushes(&snap_clean, map))
        .unwrap_or_else(|err| panic!("clean resolve failed: {err:?}"));
    assert!(res_clean.flushes.is_empty());

    pages.remap_page_fixed(1);
    let p1_v2 = vec![0x91u8; page_bytes];
    pages.write_page(1, &p1_v2);
    let remap_va = pages.addr() + page_u64;
    tracker.record_and_rearm_remapped_va_ranges(&[(remap_va, remap_va + page_u64)]);

    let snap2 = SourceFlushSnapshot {
        candidates: build_candidates(&gpu_dev, &specs, &armed_map),
        dirty_tracker: Some(Arc::clone(&tracker)),
    };
    let res2 = with_readability(None, |map| resolve_source_flushes(&snap2, map))
        .unwrap_or_else(|err| panic!("post-remap resolve failed: {err:?}"));
    apply_armed_commits(&mut armed_map, &res2.armed_commits);
    assert_eq!(res2.flushes.len(), 1);
    assert_eq!(res2.flushes[0].1, buf);
    assert_eq!(res2.flushes[0].2, page_u64);
    assert_eq!(res2.flushes[0].3, p1_v2);

    let snap3 = SourceFlushSnapshot {
        candidates: build_candidates(&gpu_dev, &specs, &armed_map),
        dirty_tracker: Some(Arc::clone(&tracker)),
    };
    let res3 = with_readability(None, |map| resolve_source_flushes(&snap3, map))
        .unwrap_or_else(|err| panic!("post-rearm clean resolve failed: {err:?}"));
    assert!(res3.flushes.is_empty());

    let p1_v3 = vec![0xD7u8; page_bytes];
    pages.write_page(1, &p1_v3);
    let snap4 = SourceFlushSnapshot {
        candidates: build_candidates(&gpu_dev, &specs, &armed_map),
        dirty_tracker: Some(tracker),
    };
    let res4 = with_readability(None, |map| resolve_source_flushes(&snap4, map))
        .unwrap_or_else(|err| panic!("subsequent write resolve failed: {err:?}"));
    assert_eq!(res4.flushes.len(), 1);
    assert_eq!(res4.flushes[0].1, buf);
    assert_eq!(res4.flushes[0].2, page_u64);
    assert_eq!(res4.flushes[0].3, p1_v3);
}

#[cfg(target_os = "linux")]
fn snapshot_buffer_from_tables(
    tables: &ObjectTables,
    dev_handle: u64,
    gpu_dev: &Arc<dyn uvr_gfx_core::GraphicsDevice>,
    tracker: &Arc<UmaDirtyTracker>,
    buf: BufferHandle,
    base_addr: u64,
    total_bytes: u64,
) -> SourceFlushSnapshot {
    let sync = tables
        .devices
        .get(&dev_handle)
        .and_then(|d| d.buffer_sync.get(&buf));
    SourceFlushSnapshot {
        candidates: vec![BufferFlushCandidate {
            source_kind: crate::buffer_page_sync::FlushSourceKind::Resource,
            gpu_device: Arc::clone(gpu_dev),
            gpu_buffer: buf,
            byte_size: total_bytes,
            dirty_generation: sync.map_or(0, |s| s.dirty_generation),
            remap_seq: sync.map_or(0, |s| s.remap_seq),
            global_va_write_epoch: 0,
            prev_digests: sync.map(|s| Arc::clone(&s.page_digests)),
            armed_runs: sync.map(|s| Arc::clone(&s.armed_runs)),
            diverged_pages: Vec::new(),
            runs: vec![BufferPageRun {
                start_page: 0,
                end_page: total_bytes / BUFFER_SYNC_PAGE_SIZE,
                upload: true,
                data: BufferRunData::LiveUma { base_addr },
            }],
        }],
        dirty_tracker: Some(Arc::clone(tracker)),
    }
}

#[cfg(target_os = "linux")]
#[test]
fn concurrent_submit_armed_and_digest_commit_cannot_suppress_remapped_tile() {
    let pages = GuardedPages::new(4);
    let page_bytes = pages.page_size();
    let page_u64 = u64_from_usize(page_bytes);
    let total_bytes = 4 * page_u64;
    for p in 0..4 {
        pages.write_page(p, &vec![u8::try_from(0x40 + p).unwrap_or(0xFF); page_bytes]);
    }
    let gpu_dev = make_mock_device();
    let dev_handle = 1u64;
    let buf = buffer_handle(30_401);
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let mut dev = DeviceState::new(Some(Arc::clone(&gpu_dev)), None);
    let tracker = Arc::clone(&dev.uma_dirty_tracker);
    dev.buffer_refcounts.extend([(buf, 1)]);
    assert!(
        dev.va_map
            .insert_placed(GpuVaEntry {
                resource_handle: 100,
                buffer: Some(buf),
                base_va: pages.addr(),
                size: total_bytes,
            })
            .is_ok()
    );
    tables.devices.extend([(dev_handle, dev)]);

    let snap = |t: &ObjectTables| {
        snapshot_buffer_from_tables(
            t,
            dev_handle,
            &gpu_dev,
            &tracker,
            buf,
            pages.addr(),
            total_bytes,
        )
    };
    let res1 = with_readability(None, |map| resolve_source_flushes(&snap(&tables), map))
        .unwrap_or_else(|err| panic!("initial resolve failed: {err:?}"));
    commit_uma_buffer_sync(
        &mut tables,
        dev_handle,
        &BufferSyncCommits {
            digests: res1.digest_commits,
            armed: res1.armed_commits,
            unreadable: res1.unreadable_commits,
            possibly_gpu_written: Vec::new(),
            used_global_va_table: false,
        },
    );

    let p0_v2 = vec![0xA0u8; page_bytes];
    let p1_pre = vec![0xA1u8; page_bytes];
    pages.write_page(0, &p0_v2);
    pages.write_page(1, &p1_pre);
    let stale_res = with_readability(None, |map| resolve_source_flushes(&snap(&tables), map))
        .unwrap_or_else(|err| panic!("stale submit resolve failed: {err:?}"));

    pages.remap_page_fixed(1);
    let p1_post = vec![0xE1u8; page_bytes];
    pages.write_page(1, &p1_post);
    let remap_va = pages.addr() + page_u64;
    tracker.record_and_rearm_remapped_va_ranges(&[(remap_va, remap_va + page_u64)]);
    let evicted = invalidate_remapped_uma_resources_on_tables(
        &mut tables,
        dev_handle,
        &RemappedVaSpans {
            events: vec![PageMappingEvent::Mapped(remap_va, remap_va + page_u64)],
        },
    );
    assert!(evicted.is_none());

    commit_uma_buffer_sync(
        &mut tables,
        dev_handle,
        &BufferSyncCommits {
            digests: stale_res.digest_commits,
            armed: stale_res.armed_commits,
            unreadable: stale_res.unreadable_commits,
            possibly_gpu_written: Vec::new(),
            used_global_va_table: false,
        },
    );

    let post_res = with_readability(None, |map| resolve_source_flushes(&snap(&tables), map))
        .unwrap_or_else(|err| panic!("post-remap resolve failed: {err:?}"));
    assert_eq!(post_res.flushes.len(), 1);
    assert_eq!(post_res.flushes[0].1, buf);
    assert_eq!(post_res.flushes[0].2, page_u64);
    assert_eq!(post_res.flushes[0].3, p1_post);
    commit_uma_buffer_sync(
        &mut tables,
        dev_handle,
        &BufferSyncCommits {
            digests: post_res.digest_commits,
            armed: post_res.armed_commits,
            unreadable: post_res.unreadable_commits,
            possibly_gpu_written: Vec::new(),
            used_global_va_table: false,
        },
    );

    let clean_res = with_readability(None, |map| resolve_source_flushes(&snap(&tables), map))
        .unwrap_or_else(|err| panic!("post-commit clean resolve failed: {err:?}"));
    assert!(clean_res.flushes.is_empty());
}
