// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::{collections::HashSet, sync::Arc};

#[cfg(target_os = "linux")]
use super::{CountingLivePageStore, buffer_handle, make_mock_device, resolve_and_commit};
use crate::abi::XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS;
use crate::tests_live_uma_fixture::with_readability;
#[cfg(target_os = "linux")]
use crate::{
    buffer_dirty_track::{ArmedPageSpan, UmaDirtyTracker},
    buffer_page_sync::{
        BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun, BufferRunData,
        SourceFlushSnapshot, resolve_source_flushes,
    },
    descriptor_mem::encode_tagged_descriptor_bytes,
    fast_views::FastTableViews,
    raw_uma_heap_buffers::{
        RawUmaHeapSpan, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables,
    },
    resource_heap_sync::refresh_resource_heap_slots,
    state::{CbvSrvUavDescriptor, DeviceState, ObjectTables},
    tests_buffer_element::raw_element,
    tests_guarded_pages::{GuardedPages, SharedMemfdAlias},
    tests_raw_uma_heap_buffers::{make_dispatch_op, make_resource_heap},
};
#[cfg(target_os = "linux")]
use uvr_actor::reply_channel;
#[cfg(target_os = "linux")]
use uvr_gfx_core::{ContentDigest, DrawVariantKey};

#[cfg(target_os = "linux")]
fn u64_from_usize(v: usize) -> u64 {
    u64::try_from(v).unwrap_or_else(|err| panic!("usize {v} out of u64 range: {err}"))
}

#[cfg(target_os = "linux")]
fn setup_raw_uma_table(
    base_va: u64,
    total_bytes: usize,
    span_buf: uvr_gfx_core::BufferHandle,
) -> (ObjectTables, u64, Vec<crate::state::RecordedCmdOp>) {
    let gpu_dev = make_mock_device();
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    let digest = ContentDigest::from_bytes([0xCD; 32]);
    let variant = DrawVariantKey::default();
    let mut dev = DeviceState::new(Some(gpu_dev), None);
    dev.resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);
    tables.devices.extend([(dev_handle, dev)]);
    tables
        .descriptor_heaps
        .extend([(heap_handle, make_resource_heap(dev_handle, 8))]);
    let span = RawUmaHeapSpan {
        base_va,
        byte_size: u64_from_usize(total_bytes),
        buffer: span_buf,
    };
    let commit = RawUmaHeapSpanCommit {
        spans: vec![(span, true)],
        evict_bound_cap: None,
        heap_span_room: None,
    };
    assert_eq!(
        commit_raw_uma_heap_spans_on_tables(&mut tables, dev_handle, commit),
        Vec::new()
    );
    (
        tables,
        dev_handle,
        vec![make_dispatch_op(digest, variant, heap_handle)],
    )
}

#[cfg(target_os = "linux")]
#[test]
fn physical_alias_write_via_second_va_is_detected_for_buffers_and_descriptor_heaps() {
    let page_count = 8usize;
    let alias = SharedMemfdAlias::new(page_count);
    let page_bytes = alias.page_size();
    let total_bytes = page_count * page_bytes;
    let init = vec![0x24u8; total_bytes];
    alias.write_via_a(0, &init);

    let store = CountingLivePageStore::new(alias.addr_a(), init);
    let aliased_page = 3usize;
    let alias_va_start = alias.addr_a() + u64_from_usize(aliased_page * page_bytes);
    let alias_va_end = alias_va_start + u64_from_usize(page_bytes);
    store.set_aliased_ranges(vec![(alias_va_start, alias_va_end)]);

    let span_buf = buffer_handle(401);
    let (mut tables, dev_handle, ops) = setup_raw_uma_table(alias.addr_a(), total_bytes, span_buf);

    let f1 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
    assert_eq!(f1.len(), 1);
    assert_eq!(f1[0].2.len(), total_bytes);

    store.reset_counts();
    let f2 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
    assert_eq!(f2.len(), 0);
    assert!(store.counts().1 <= page_bytes + 2);

    let mut edited = vec![0x24u8; page_bytes];
    edited[96] = 0xFE;
    alias.write_via_b(aliased_page * page_bytes, &edited);
    store.sync_cpu_write(aliased_page * page_bytes, &edited);
    store.reset_counts();

    let f3 = resolve_and_commit(&mut tables, dev_handle, &ops, Some(&store));
    assert_eq!(f3.len(), 1);
    assert_eq!(f3[0].1, u64_from_usize(aliased_page * page_bytes));
    assert_eq!(f3[0].2, edited);
    assert!(store.counts().1 <= page_bytes + 2);

    let heap_alias = SharedMemfdAlias::new(4);
    let heap_slots = u32::try_from((4 * page_bytes) / 32).unwrap_or(0);
    let heap_store = CountingLivePageStore::new(heap_alias.addr_a(), vec![0u8; 4 * page_bytes]);
    let heap_aliased_va = heap_alias.addr_a() + u64_from_usize(2 * page_bytes);
    heap_store.set_aliased_ranges(vec![(
        heap_aliased_va,
        heap_aliased_va + u64_from_usize(page_bytes),
    )]);
    let heap_handle = 55u64;
    let mut heap = make_resource_heap(dev_handle, heap_slots);
    heap.cpu_start = heap_alias.addr_a();
    heap.cpu_end = heap_alias.addr_a() + u64::from(heap_slots) * 32;
    heap.gpu_start = heap_alias.addr_a();
    heap.host_alloc = Some((heap_alias.addr_a(), XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS));
    tables.descriptor_heaps.extend([(heap_handle, heap)]);

    refresh_resource_heap_slots(
        &mut tables,
        dev_handle,
        heap_handle,
        true,
        Some(&heap_store),
    )
    .unwrap_or_else(|err| panic!("initial aliased heap refresh failed: {err:?}"));
    if let Some(h) = tables.descriptor_heaps.get_mut(&heap_handle) {
        h.dirty_resource_slots.clear();
    }

    let desc = CbvSrvUavDescriptor::RawUmaBuffer {
        gpu_va: 0x7000_0000,
        size: 512,
        is_uav: false,
        element: raw_element(16),
    };
    let raw_desc = encode_tagged_descriptor_bytes(Some(desc));
    let slot_idx = u32::try_from((2 * page_bytes + 64) / 32).unwrap_or(0);
    heap_alias.write_via_b(2 * page_bytes + 64, &raw_desc);

    refresh_resource_heap_slots(
        &mut tables,
        dev_handle,
        heap_handle,
        true,
        Some(&heap_store),
    )
    .unwrap_or_else(|err| panic!("aliased heap write refresh failed: {err:?}"));
    let Some(h) = tables.descriptor_heaps.get(&heap_handle) else {
        panic!("heap missing");
    };
    assert_eq!(h.decoded_guest_slots.get(&slot_idx), Some(&desc));
    assert_eq!(h.dirty_resource_slots, HashSet::from([slot_idx]));
}

#[cfg(target_os = "linux")]
fn armed_runs_for(
    tables: &ObjectTables,
    dev_handle: u64,
    span_buf: uvr_gfx_core::BufferHandle,
) -> Vec<ArmedPageSpan> {
    tables
        .devices
        .get(&dev_handle)
        .and_then(|d| d.buffer_sync.get(&span_buf))
        .map(|s| s.armed_runs.as_ref().clone())
        .unwrap_or_default()
}

#[cfg(target_os = "linux")]
fn make_live_cand(
    gpu_dev: &Arc<dyn uvr_gfx_core::GraphicsDevice>,
    buf: uvr_gfx_core::BufferHandle,
    base_addr: u64,
    prev_digests: Option<Arc<std::collections::HashMap<u64, [u8; 32]>>>,
    armed: Vec<ArmedPageSpan>,
) -> BufferFlushCandidate {
    BufferFlushCandidate {
        source_kind: crate::buffer_page_sync::FlushSourceKind::Resource,
        gpu_device: Arc::clone(gpu_dev),
        gpu_buffer: buf,
        byte_size: 2048,
        dirty_generation: 1,
        remap_seq: 0,
        global_va_write_epoch: 0,
        prev_digests,
        armed_runs: Some(Arc::new(armed)),
        diverged_pages: Vec::new(),
        runs: vec![BufferPageRun {
            start_page: 0,
            end_page: 1,
            upload: true,
            data: BufferRunData::LiveUma { base_addr },
        }],
    }
}

#[cfg(target_os = "linux")]
fn assert_split_armed_around_hole(
    spans: &[ArmedPageSpan],
    hole_range: (u64, u64),
    total_pages: u64,
    prev_epoch: u64,
) -> u64 {
    assert_eq!(spans.len(), 3);
    assert_eq!(spans[0].start_page, 0);
    assert_eq!(spans[0].end_page, hole_range.0);
    assert!(spans[0].synced_epoch > prev_epoch);
    assert_eq!(
        spans[1],
        ArmedPageSpan {
            start_page: hole_range.0,
            end_page: hole_range.1,
            synced_epoch: prev_epoch,
        }
    );
    assert_eq!(spans[2].start_page, hole_range.1);
    assert_eq!(spans[2].end_page, total_pages);
    assert_eq!(spans[2].synced_epoch, spans[0].synced_epoch);
    spans[0].synced_epoch
}

#[cfg(target_os = "linux")]
#[test]
fn partial_read_failure_does_not_advance_synced_epoch_until_page_is_readable() {
    let page_count = 8usize;
    let pages = GuardedPages::new(page_count);
    let page_bytes = pages.page_size();
    let total_bytes = page_count * page_bytes;
    for p in 0..page_count {
        pages.write_page(p, &vec![0x11u8; page_bytes]);
    }
    let span_buf = buffer_handle(402);
    let (mut tables, dev_handle, ops) = setup_raw_uma_table(pages.addr(), total_bytes, span_buf);

    let f1 = resolve_and_commit(&mut tables, dev_handle, &ops, None);
    assert_eq!(f1.len(), 1);
    let epoch_after_init = armed_runs_for(&tables, dev_handle, span_buf);
    assert_eq!(epoch_after_init.len(), 1);
    let sync_per_os = u64_from_usize(page_bytes) / BUFFER_SYNC_PAGE_SIZE;
    let hole = (3 * sync_per_os, 4 * sync_per_os);
    let total_sync_pages = u64_from_usize(page_count) * sync_per_os;

    let mut dirty3 = vec![0x11u8; page_bytes];
    dirty3[17] = 0xAA;
    pages.write_page(3, &dirty3);
    pages.protect_none(3);

    let f2 = resolve_and_commit(&mut tables, dev_handle, &ops, None);
    assert_eq!(f2.len(), 0);
    let ep_after_f2 = assert_split_armed_around_hole(
        &armed_runs_for(&tables, dev_handle, span_buf),
        hole,
        total_sync_pages,
        epoch_after_init[0].synced_epoch,
    );

    pages.protect_rw(3);
    let f3 = resolve_and_commit(&mut tables, dev_handle, &ops, None);
    assert_eq!(f3.len(), 1);
    assert_eq!(f3[0].1, u64_from_usize(3 * page_bytes));
    assert_eq!(f3[0].2, dirty3);

    let epoch_before_interior_fail = armed_runs_for(&tables, dev_handle, span_buf);
    assert_eq!(epoch_before_interior_fail.len(), 1);
    assert_eq!(epoch_before_interior_fail[0].synced_epoch, ep_after_f2);

    let mut dirty2 = vec![0x11u8; page_bytes];
    let mut dirty3_b = dirty3;
    let mut dirty4 = vec![0x11u8; page_bytes];
    dirty2[10] = 0xB2;
    dirty3_b[10] = 0xB3;
    dirty4[10] = 0xB4;
    pages.write_page(2, &dirty2);
    pages.write_page(3, &dirty3_b);
    pages.write_page(4, &dirty4);
    pages.protect_none(3);

    let f4 = resolve_and_commit(&mut tables, dev_handle, &ops, None);
    assert_eq!(f4.len(), 2);
    let ep_after_f4 = assert_split_armed_around_hole(
        &armed_runs_for(&tables, dev_handle, span_buf),
        hole,
        total_sync_pages,
        epoch_before_interior_fail[0].synced_epoch,
    );

    pages.protect_rw(3);
    let f5 = resolve_and_commit(&mut tables, dev_handle, &ops, None);
    assert_eq!(f5.len(), 1);
    assert_eq!(f5[0].1, u64_from_usize(3 * page_bytes));
    assert_eq!(f5[0].2, dirty3_b);
    let armed_after_f5 = armed_runs_for(&tables, dev_handle, span_buf);
    assert_eq!(armed_after_f5.len(), 1);
    assert_eq!(armed_after_f5[0].synced_epoch, ep_after_f4);
}

#[cfg(target_os = "linux")]
#[test]
fn failed_arm_and_overflow_rearm_preserve_coresident_dirty_bits() {
    let pages = GuardedPages::new(2);
    let page_bytes = pages.page_size();
    let page_u64 = u64_from_usize(page_bytes);
    pages.write_page(0, &vec![0x30u8; page_bytes]);
    pages.map_ro_file_page(1);

    let tracker = Arc::new(UmaDirtyTracker::new());
    assert!(tracker.is_available());
    let Some(epoch0) = tracker.arm_va_range(pages.addr(), 2048) else {
        panic!("initial arm failed");
    };

    assert_eq!(tracker.arm_va_range(pages.addr(), page_u64 * 2), None);
    let scan = tracker
        .scan_va_range_since(pages.addr(), 2048, epoch0, None)
        .unwrap_or_else(|err| panic!("scan failed: {err:?}"));
    let Some((_, dirty)) = scan else {
        panic!("expected Some scan result");
    };
    assert_eq!(dirty, vec![(pages.addr(), pages.addr() + 2048)]);

    let overflow_pages = GuardedPages::new(6);
    for p in 0..6 {
        overflow_pages.write_page(p, &vec![0x40u8; page_bytes]);
    }
    let gpu_dev = make_mock_device();
    let (buf_a, buf_b) = (buffer_handle(403), buffer_handle(404));
    let tracker2 = Arc::new(UmaDirtyTracker::new());
    let Some(ep_a) = tracker2.arm_va_range(overflow_pages.addr(), 2048) else {
        panic!("arm buf_a failed");
    };
    for idx in 0..8190u64 {
        let va = 0x0000_5000_0000_0000u64 + idx * 4096;
        tracker2.record_dirty_va_ranges(&[(va, va + 4096)]);
    }
    let Some(ep_b) = tracker2.arm_va_range(overflow_pages.addr() + 2048, 2048) else {
        panic!("arm buf_b failed");
    };
    let mut page_edit = vec![0x40u8; page_bytes];
    page_edit[2048 + 32] = 0xEE;
    overflow_pages.write_page(0, &page_edit);

    let mut overflow_cands = vec![make_live_cand(
        &gpu_dev,
        buf_a,
        overflow_pages.addr(),
        None,
        vec![ArmedPageSpan {
            start_page: 0,
            end_page: 1,
            synced_epoch: ep_a,
        }],
    )];
    for extra in 1usize..=4usize {
        overflow_cands.push(make_live_cand(
            &gpu_dev,
            buffer_handle(410 + u64_from_usize(extra)),
            overflow_pages.addr() + u64_from_usize(extra * page_bytes),
            None,
            Vec::new(),
        ));
    }
    let snap_a = SourceFlushSnapshot {
        candidates: overflow_cands,
        dirty_tracker: Some(Arc::clone(&tracker2)),
    };
    let res_a = with_readability(None, |map| resolve_source_flushes(&snap_a, map))
        .unwrap_or_else(|err| panic!("overflow re-arm resolve failed: {err:?}"));
    assert_eq!(res_a.flushes.len(), 5);

    let snap_b = SourceFlushSnapshot {
        candidates: vec![make_live_cand(
            &gpu_dev,
            buf_b,
            overflow_pages.addr() + 2048,
            None,
            vec![ArmedPageSpan {
                start_page: 0,
                end_page: 1,
                synced_epoch: ep_b,
            }],
        )],
        dirty_tracker: Some(tracker2),
    };
    let res_b = with_readability(None, |map| resolve_source_flushes(&snap_b, map))
        .unwrap_or_else(|err| panic!("co-resident buf_b resolve failed: {err:?}"));
    assert_eq!(res_b.flushes.len(), 1);
    assert_eq!(res_b.flushes[0].3[32], 0xEE);
}

#[cfg(target_os = "linux")]
#[test]
fn concurrent_planners_sharing_uma_dirty_tracker_never_lose_dirty_bits() {
    let pages = GuardedPages::new(2);
    let page_bytes = pages.page_size();
    let gpu_dev = make_mock_device();
    let tracker = Arc::new(UmaDirtyTracker::new());
    let (buf_a, buf_b) = (buffer_handle(405), buffer_handle(406));

    let mut buf_bytes = vec![0x10u8; page_bytes];
    pages.write_page(0, &buf_bytes);

    let mut digests_a = std::collections::HashMap::new();
    let mut digests_b = std::collections::HashMap::new();
    let mut armed_a = Vec::new();
    let mut armed_b = Vec::new();

    for round in 0u8..24u8 {
        if round > 0 {
            buf_bytes[16] = round;
            buf_bytes[2048 + 16] = round.wrapping_add(100);
            pages.write_page(0, &buf_bytes);
        }
        let snap_a = SourceFlushSnapshot {
            candidates: vec![make_live_cand(
                &gpu_dev,
                buf_a,
                pages.addr(),
                Some(Arc::new(digests_a.clone())),
                armed_a.clone(),
            )],
            dirty_tracker: Some(Arc::clone(&tracker)),
        };
        let snap_b = SourceFlushSnapshot {
            candidates: vec![make_live_cand(
                &gpu_dev,
                buf_b,
                pages.addr() + 2048,
                Some(Arc::new(digests_b.clone())),
                armed_b.clone(),
            )],
            dirty_tracker: Some(Arc::clone(&tracker)),
        };

        let (ready_tx, ready_rx) = reply_channel::<()>();
        let (go_tx, go_rx) = reply_channel::<()>();
        let (res_a, res_b) = std::thread::scope(|s| {
            let t_b = s.spawn(move || {
                ready_tx.send(());
                assert!(go_rx.recv().is_ok());
                with_readability(None, |map| resolve_source_flushes(&snap_b, map))
                    .unwrap_or_else(|err| panic!("thread B resolve failed: {err:?}"))
            });
            assert!(ready_rx.recv().is_ok());
            go_tx.send(());
            let res_a = with_readability(None, |map| resolve_source_flushes(&snap_a, map))
                .unwrap_or_else(|err| panic!("thread A resolve failed: {err:?}"));
            let res_b = t_b
                .join()
                .unwrap_or_else(|_| panic!("thread B panicked during concurrent resolve"));
            (res_a, res_b)
        });

        assert_eq!(res_a.flushes.len(), 1, "round {round}: buf_a missed write");
        assert_eq!(res_b.flushes.len(), 1, "round {round}: buf_b missed write");
        if round > 0 {
            assert_eq!(res_a.flushes[0].3[16], round);
            assert_eq!(res_b.flushes[0].3[16], round.wrapping_add(100));
        }
        for c in res_a.digest_commits {
            digests_a.extend([(c.page_idx, c.digest)]);
        }
        for c in res_b.digest_commits {
            digests_b.extend([(c.page_idx, c.digest)]);
        }
        for a in res_a.armed_commits {
            crate::buffer_dirty_track::update_armed_spans(
                &mut armed_a,
                a.start_page,
                a.end_page,
                a.synced_epoch,
            );
        }
        for b in res_b.armed_commits {
            crate::buffer_dirty_track::update_armed_spans(
                &mut armed_b,
                b.start_page,
                b.end_page,
                b.synced_epoch,
            );
        }
    }
}
