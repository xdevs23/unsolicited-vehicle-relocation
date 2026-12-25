// SPDX-License-Identifier: MIT

#[path = "tests_buffer_page_sync_batch.rs"]
mod batch_tests;

use std::collections::HashMap;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use uvr_gfx_core::{BufferHandle, DeviceOpenRequest, GraphicsBackend, GraphicsDevice};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::PhysicalPageStore;

use super::collect::{CollectedSyncWork, collect_sync_chunks};
use super::resolve::ResolvedChunk;
use super::{
    BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageDigestCommit, BufferPageRun,
    BufferRunData, ResolvedSourceFlushes, SourceFlushSnapshot, coalesce_chunk_flushes,
    commit_uma_buffer_digests, record_gpu_written_buffer_pages, resolve_chunk,
    resolve_source_flushes,
};
use crate::state::{DeviceState, ObjectTables};
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
use crate::tests_live_uma_fixture::with_readability;

fn expect_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or_else(|err| panic!("u64 value {v} out of usize range: {err}"))
}

fn expect_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or_else(|err| panic!("usize value {v} out of u64 range: {err}"))
}

fn expect_u8(v: usize) -> u8 {
    u8::try_from(v).unwrap_or_else(|err| panic!("byte value {v} out of u8 range: {err}"))
}

fn non_zero_workers(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap_or_else(|| panic!("non-zero worker count required"))
}

fn resolve_ok(
    snap: &SourceFlushSnapshot,
    page_store: Option<&dyn PhysicalPageStore>,
) -> ResolvedSourceFlushes {
    with_readability(page_store, |map| resolve_source_flushes(snap, map))
        .unwrap_or_else(|err| panic!("resolve_source_flushes failed: {err:?}"))
}

fn resolve_chunks_with_workers(
    snap: &SourceFlushSnapshot,
    page_store: Option<&dyn PhysicalPageStore>,
    workers: usize,
) -> Vec<ResolvedChunk> {
    let CollectedSyncWork { chunks, .. } = with_readability(page_store, |map| {
        let tracker = snap.dirty_tracker.as_deref();
        collect_sync_chunks(&snap.candidates, tracker, map, non_zero_workers(workers), 0)
    })
    .unwrap_or_else(|err| panic!("collect_sync_chunks failed: {err:?}"));
    let batch_max_bytes = super::resolve::detect_live_uma_batch_max_bytes();
    chunks
        .iter()
        .map(|chunk| {
            resolve_chunk(chunk, page_store, batch_max_bytes)
                .unwrap_or_else(|err| panic!("resolve_chunk failed: {err:?}"))
        })
        .collect()
}

fn resolve_with_workers(
    snap: &SourceFlushSnapshot,
    page_store: Option<&dyn PhysicalPageStore>,
    workers: usize,
) -> (usize, ResolvedSourceFlushes) {
    let per_chunk = resolve_chunks_with_workers(snap, page_store, workers);
    (
        per_chunk.len(),
        coalesce_chunk_flushes(per_chunk, Vec::new(), Vec::new()),
    )
}

fn make_mock_device() -> Arc<dyn GraphicsDevice> {
    let state = MockGpuHandle::new();
    let backend = MockGraphicsBackend { state };
    let request = DeviceOpenRequest {
        preferred_device_uuid: None,
        enable_presentation: false,
        run_pipeline_cache_probe: false,
    };
    backend
        .open_device(&request)
        .unwrap_or_else(|err| panic!("mock open_device failed: {err:?}"))
}

fn buffer_handle(raw: u64) -> BufferHandle {
    BufferHandle::new(
        NonZeroU64::new(raw).unwrap_or_else(|| panic!("non-zero buffer handle required")),
    )
}

fn pattern_bytes(len: usize, mul: usize, page_mul: usize, bias: usize) -> Vec<u8> {
    (0..len)
        .map(|i| expect_u8((i * mul + (i >> 12) * page_mul + bias) & 0xFF))
        .collect()
}

fn make_guest_pages(total_bytes: usize) -> GuestBuffer {
    let buf = GuestBuffer::new_zeroed(total_bytes)
        .unwrap_or_else(|err| panic!("guest buffer alloc failed: {err}"));
    assert!(buf.write_at(0, &pattern_bytes(total_bytes, 13, 7, 0)));
    buf
}

fn read_guest(guest_mem: &GuestBuffer, offset: usize, len: usize) -> Vec<u8> {
    guest_mem
        .read_at(offset, len)
        .unwrap_or_else(|| panic!("guest read failed at {offset} len {len}"))
}

fn make_live_snapshot(
    gpu_device: &Arc<dyn GraphicsDevice>,
    gpu_buffer: BufferHandle,
    base_addr: u64,
    byte_size: u64,
    prev_digests: Option<Arc<HashMap<u64, [u8; 32]>>>,
) -> SourceFlushSnapshot {
    let end_page = byte_size.div_ceil(BUFFER_SYNC_PAGE_SIZE);
    SourceFlushSnapshot {
        candidates: vec![BufferFlushCandidate {
            source_kind: crate::buffer_page_sync::FlushSourceKind::Resource,
            gpu_device: Arc::clone(gpu_device),
            gpu_buffer,
            byte_size,
            dirty_generation: 1,
            remap_seq: 0,
            global_va_write_epoch: 0,
            prev_digests,
            armed_runs: None,
            diverged_pages: Vec::new(),
            runs: vec![BufferPageRun {
                start_page: 0,
                end_page,
                upload: true,
                data: BufferRunData::LiveUma { base_addr },
            }],
        }],
        dirty_tracker: None,
    }
}

fn collect_digests(commits: &[BufferPageDigestCommit]) -> HashMap<u64, [u8; 32]> {
    commits.iter().map(|c| (c.page_idx, c.digest)).collect()
}

fn bump_guest_byte(guest_mem: &GuestBuffer, offset: usize, delta: u8) {
    let cur = read_guest(guest_mem, offset, 1);
    assert!(guest_mem.write_at(offset, &[cur[0].wrapping_add(delta)]));
}

#[test]
fn large_single_buffer_parallel_sync_skips_unchanged_and_uploads_single_byte_edit() {
    let gpu_device = make_mock_device();
    let gpu_buffer = buffer_handle(7);
    let page_count = 256u64;
    let total_bytes = expect_usize(page_count * BUFFER_SYNC_PAGE_SIZE);
    let guest_mem = make_guest_pages(total_bytes);
    let byte_size = expect_u64(total_bytes);

    let initial_snap =
        make_live_snapshot(&gpu_device, gpu_buffer, guest_mem.addr(), byte_size, None);
    let initial = resolve_ok(&initial_snap, None);
    assert_eq!(initial.flushes.len(), 1);
    assert_eq!(initial.flushes[0].1, gpu_buffer);
    assert_eq!(initial.flushes[0].2, 0);
    assert_eq!(initial.flushes[0].3, read_guest(&guest_mem, 0, total_bytes));
    assert_eq!(initial.digest_commits.len(), expect_usize(page_count));

    let digest_arc = Arc::new(collect_digests(&initial.digest_commits));
    let unchanged_snap = make_live_snapshot(
        &gpu_device,
        gpu_buffer,
        guest_mem.addr(),
        byte_size,
        Some(Arc::clone(&digest_arc)),
    );
    let unchanged = resolve_ok(&unchanged_snap, None);
    assert!(unchanged.flushes.is_empty());
    assert!(unchanged.digest_commits.is_empty());

    let modified_page = 137u64;
    bump_guest_byte(
        &guest_mem,
        expect_usize(modified_page * BUFFER_SYNC_PAGE_SIZE + 519),
        1,
    );

    let single_edit_snap = make_live_snapshot(
        &gpu_device,
        gpu_buffer,
        guest_mem.addr(),
        byte_size,
        Some(digest_arc),
    );
    let single_edit = resolve_ok(&single_edit_snap, None);
    assert_eq!(single_edit.flushes.len(), 1);
    assert_eq!(
        single_edit.flushes[0].2,
        modified_page * BUFFER_SYNC_PAGE_SIZE
    );
    assert_eq!(
        single_edit.flushes[0].3,
        read_guest(
            &guest_mem,
            expect_usize(modified_page * BUFFER_SYNC_PAGE_SIZE),
            4096
        )
    );
    assert_eq!(single_edit.digest_commits.len(), 1);
    assert_eq!(single_edit.digest_commits[0].page_idx, modified_page);
}

#[test]
fn large_single_buffer_coalesces_adjacent_dirty_pages_across_chunk_boundaries() {
    let gpu_device = make_mock_device();
    let gpu_buffer = buffer_handle(8);
    let page_count = 256u64;
    let total_bytes = expect_usize(page_count * BUFFER_SYNC_PAGE_SIZE);
    let guest_mem = make_guest_pages(total_bytes);
    let byte_size = expect_u64(total_bytes);

    let initial_snap =
        make_live_snapshot(&gpu_device, gpu_buffer, guest_mem.addr(), byte_size, None);
    let baseline = Arc::new(collect_digests(
        &resolve_ok(&initial_snap, None).digest_commits,
    ));

    for boundary_page in 15u64..=18u64 {
        bump_guest_byte(
            &guest_mem,
            expect_usize(boundary_page * BUFFER_SYNC_PAGE_SIZE + 7),
            5,
        );
    }
    for boundary_page in 126u64..=130u64 {
        bump_guest_byte(
            &guest_mem,
            expect_usize(boundary_page * BUFFER_SYNC_PAGE_SIZE + 3),
            9,
        );
    }

    let boundary_snap = make_live_snapshot(
        &gpu_device,
        gpu_buffer,
        guest_mem.addr(),
        byte_size,
        Some(baseline),
    );
    let boundary = resolve_ok(&boundary_snap, None);
    assert_eq!(boundary.flushes.len(), 2);
    assert_eq!(boundary.flushes[0].2, 15 * BUFFER_SYNC_PAGE_SIZE);
    assert_eq!(boundary.flushes[0].3.len(), 4 * 4096);
    assert_eq!(boundary.flushes[1].2, 126 * BUFFER_SYNC_PAGE_SIZE);
    assert_eq!(boundary.flushes[1].3.len(), 5 * 4096);
    assert_eq!(boundary.digest_commits.len(), 9);

    let per_chunk = resolve_chunks_with_workers(&boundary_snap, None, 16);
    assert_eq!(per_chunk.len(), 16);
    assert_eq!(per_chunk[0].flushes.len(), 1);
    assert_eq!(per_chunk[1].flushes.len(), 1);
    assert_eq!(per_chunk[7].flushes.len(), 1);
    assert_eq!(per_chunk[8].flushes.len(), 1);
    let merged = coalesce_chunk_flushes(per_chunk, Vec::new(), Vec::new());
    assert_eq!(merged.flushes.len(), 2);
    assert_eq!(merged.flushes[0].2, boundary.flushes[0].2);
    assert_eq!(merged.flushes[0].3, boundary.flushes[0].3);
    assert_eq!(merged.flushes[1].2, boundary.flushes[1].2);
    assert_eq!(merged.flushes[1].3, boundary.flushes[1].3);
    assert_eq!(merged.digest_commits.len(), 9);
}

#[test]
fn non_page_multiple_tail_and_unreadable_tail_behave_accurately() {
    let gpu_device = make_mock_device();
    let gpu_buffer = buffer_handle(9);
    let total_bytes = 200 * 4096 + 333;
    let guest_mem = make_guest_pages(total_bytes);
    let byte_size = expect_u64(total_bytes);

    let snap = make_live_snapshot(&gpu_device, gpu_buffer, guest_mem.addr(), byte_size, None);
    let resolved = resolve_ok(&snap, None);
    assert_eq!(resolved.flushes.len(), 1);
    assert_eq!(resolved.flushes[0].3.len(), total_bytes);
    assert_eq!(resolved.digest_commits.len(), 201);

    let huge_oob = u64::from(u32::MAX) * 64;
    let oob_snap = make_live_snapshot(&gpu_device, gpu_buffer, guest_mem.addr(), huge_oob, None);
    let oob = resolve_ok(&oob_snap, None);
    assert!(oob.flushes.is_empty());
    assert!(oob.digest_commits.is_empty());
}

#[test]
fn pre_read_run_with_nonzero_start_page_split_across_chunks_preserves_offsets_and_coalesces() {
    let gpu_device = make_mock_device();
    let gpu_buffer = buffer_handle(11);
    let page_bytes = expect_usize(BUFFER_SYNC_PAGE_SIZE);
    let start_page = 5u64;
    let end_page = 13u64;
    let byte_size = 12 * BUFFER_SYNC_PAGE_SIZE + 777;
    let pre_len = expect_usize(byte_size - start_page * BUFFER_SYNC_PAGE_SIZE);
    let pre_bytes = pattern_bytes(pre_len, 19, 11, 3);

    let make_pre_snap = |prev_digests| SourceFlushSnapshot {
        candidates: vec![BufferFlushCandidate {
            source_kind: crate::buffer_page_sync::FlushSourceKind::Resource,
            gpu_device: Arc::clone(&gpu_device),
            gpu_buffer,
            byte_size,
            dirty_generation: 2,
            remap_seq: 0,
            global_va_write_epoch: 0,
            prev_digests,
            armed_runs: None,
            diverged_pages: Vec::new(),
            runs: vec![BufferPageRun {
                start_page,
                end_page,
                upload: true,
                data: BufferRunData::PreRead(pre_bytes.clone()),
            }],
        }],
        dirty_tracker: None,
    };

    let full_snap = make_pre_snap(None);
    let (chunk_count, split_full) = resolve_with_workers(&full_snap, None, 4);
    assert_eq!(chunk_count, 4);
    assert_eq!(split_full.flushes.len(), 1);
    assert_eq!(split_full.flushes[0].2, start_page * BUFFER_SYNC_PAGE_SIZE);
    assert_eq!(split_full.flushes[0].3, pre_bytes);
    assert_eq!(split_full.digest_commits.len(), 8);

    let page8_off = 3 * page_bytes;
    let skip_page8 = HashMap::from([(
        8u64,
        *blake3::hash(&pre_bytes[page8_off..page8_off + page_bytes]).as_bytes(),
    )]);
    let filtered_snap = make_pre_snap(Some(Arc::new(skip_page8)));
    let e2e = resolve_ok(&filtered_snap, None);
    let (_, split_filtered) = resolve_with_workers(&filtered_snap, None, 4);
    for out in [&e2e, &split_filtered] {
        assert_eq!(out.flushes.len(), 2);
        assert_eq!(out.flushes[0].2, 5 * BUFFER_SYNC_PAGE_SIZE);
        assert_eq!(out.flushes[0].3, pre_bytes[..3 * page_bytes]);
        assert_eq!(out.flushes[1].2, 9 * BUFFER_SYNC_PAGE_SIZE);
        assert_eq!(out.flushes[1].3, pre_bytes[4 * page_bytes..]);
        let commit_pages: Vec<u64> = out.digest_commits.iter().map(|c| c.page_idx).collect();
        assert_eq!(commit_pages, vec![5, 6, 7, 9, 10, 11, 12]);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn host_process_unreadable_middle_page_skips_only_hole_deterministically() {
    let gpu_device = make_mock_device();
    let gpu_buffer = buffer_handle(12);
    let os_pages = 20usize;
    let hole_os_page = 5usize;
    let pages = GuardedPages::new(os_pages);
    let os_page_size = pages.page_size();
    let sync_page_bytes = expect_usize(BUFFER_SYNC_PAGE_SIZE);
    assert_eq!(os_page_size % sync_page_bytes, 0);
    let sync_pages_per_os = os_page_size / sync_page_bytes;

    let mut expected_head = Vec::with_capacity(hole_os_page * os_page_size);
    let mut expected_tail = Vec::with_capacity((os_pages - hole_os_page - 1) * os_page_size);
    for p in 0..os_pages {
        let page_data = vec![expect_u8((p * 17 + 5) & 0xFF); os_page_size];
        pages.write_page(p, &page_data);
        if p < hole_os_page {
            expected_head.extend_from_slice(&page_data);
        } else if p > hole_os_page {
            expected_tail.extend_from_slice(&page_data);
        }
    }
    pages.protect_none(hole_os_page);

    let total_bytes = expect_u64(os_pages * os_page_size);
    let snap = make_live_snapshot(&gpu_device, gpu_buffer, pages.addr(), total_bytes, None);
    let e2e = resolve_ok(&snap, None);
    let (_, w1) = resolve_with_workers(&snap, None, 1);
    let (_, w4) = resolve_with_workers(&snap, None, 4);
    let (_, w8) = resolve_with_workers(&snap, None, 8);

    let hole_sync_lo = expect_u64(hole_os_page * sync_pages_per_os);
    let hole_sync_hi = expect_u64((hole_os_page + 1) * sync_pages_per_os);
    let tail_offset = expect_u64((hole_os_page + 1) * os_page_size);
    for out in [&e2e, &w1, &w4, &w8] {
        assert_eq!(out.flushes.len(), 2);
        assert_eq!(out.flushes[0].2, 0);
        assert_eq!(out.flushes[0].3, expected_head);
        assert_eq!(out.flushes[1].2, tail_offset);
        assert_eq!(out.flushes[1].3, expected_tail);
        assert_eq!(out.digest_commits.len(), (os_pages - 1) * sync_pages_per_os);
        assert!(
            out.digest_commits
                .iter()
                .all(|c| c.page_idx < hole_sync_lo || c.page_idx >= hole_sync_hi)
        );
    }
}

fn test_digest_commit(buffer: BufferHandle, page_idx: u64, byte: u8) -> BufferPageDigestCommit {
    BufferPageDigestCommit {
        buffer,
        dirty_generation: 0,
        remap_seq: 0,
        global_va_write_epoch: 0,
        page_idx,
        digest: [byte; 32],
        uploaded: true,
    }
}

#[test]
fn commit_digests_updates_in_place_when_unshared_and_cow_when_snapshot_held() {
    let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    let dev_handle = 1u64;
    let gpu_buffer = buffer_handle(3);
    let mut dev = DeviceState::new(None, None);
    dev.buffer_refcounts.extend([(gpu_buffer, 1)]);
    tables.devices.extend([(dev_handle, dev)]);

    let sync_arc = |tables: &ObjectTables| {
        let sync = tables
            .devices
            .get(&dev_handle)
            .and_then(|d| d.buffer_sync.get(&gpu_buffer))
            .unwrap_or_else(|| panic!("missing sync state"));
        sync.page_digests.shared()
    };
    let make_commit = |page_idx, byte| [test_digest_commit(gpu_buffer, page_idx, byte)];

    commit_uma_buffer_digests(&mut tables, dev_handle, &make_commit(0, 0x11));
    let ptr_before = Arc::as_ptr(&sync_arc(&tables));

    commit_uma_buffer_digests(&mut tables, dev_handle, &make_commit(1, 0x22));
    let held_snapshot = sync_arc(&tables);
    assert_eq!(Arc::as_ptr(&held_snapshot), ptr_before);
    assert_eq!(held_snapshot.len(), 2);

    commit_uma_buffer_digests(&mut tables, dev_handle, &make_commit(2, 0x33));
    assert_eq!(held_snapshot.len(), 2);
    assert!(!held_snapshot.contains_key(&2));
    let after = sync_arc(&tables);
    assert_ne!(Arc::as_ptr(&after), Arc::as_ptr(&held_snapshot));
    assert_eq!(after.len(), 3);
}

#[test]
fn record_gpu_written_buffer_pages_preserves_dirty_gen_and_armed_runs() {
    let mut tables = ObjectTables::with_fast_views(crate::fast_views::FastTableViews::new());
    let (dev_handle, gpu_buffer) = (1u64, buffer_handle(9));
    let mut dev = DeviceState::new(None, None);
    dev.buffer_refcounts.extend([(gpu_buffer, 1)]);
    let sync = dev.buffer_sync.entry(gpu_buffer).or_default();
    sync.page_digests.extend([(1, [0x11; 32]), (2, [0x22; 32])]);
    Arc::make_mut(&mut sync.armed_runs).push(crate::buffer_dirty_track::ArmedPageSpan {
        start_page: 0,
        end_page: 4,
        synced_epoch: 10,
    });
    tables.devices.extend([(dev_handle, dev)]);

    record_gpu_written_buffer_pages(&mut tables, dev_handle, gpu_buffer, &[(1, 2)]);
    let commits = [
        test_digest_commit(gpu_buffer, 1, 0xAA),
        test_digest_commit(gpu_buffer, 3, 0xBB),
    ];
    commit_uma_buffer_digests(&mut tables, dev_handle, &commits);

    let sync = tables.devices[&dev_handle].buffer_sync.get(&gpu_buffer);
    let Some(sync) = sync else {
        panic!("missing sync");
    };
    assert_eq!((sync.dirty_generation, sync.armed_runs.len()), (0, 1));
    assert_eq!(sync.page_digests.shared().get(&1), None);
    assert_eq!(sync.page_digests.shared().get(&2), Some(&[0x22; 32]));
    assert_eq!(sync.page_digests.shared().get(&3), Some(&[0xBB; 32]));
}
