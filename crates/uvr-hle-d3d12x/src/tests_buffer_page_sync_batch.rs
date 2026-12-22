// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;

use uvr_actor::ConsistentCell;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{PageMappingBatch, PhysicalPageStore, RuntimeError};

use super::{
    BUFFER_SYNC_PAGE_SIZE, BufferFlushCandidate, BufferPageRun, BufferRunData, SourceFlushSnapshot,
    buffer_handle, collect_digests, expect_u8, expect_u64, expect_usize, make_guest_pages,
    make_live_snapshot, make_mock_device, pattern_bytes, resolve_ok, resolve_with_workers,
};
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;

struct CountingPageStore {
    ranges: BTreeMap<u64, Vec<u8>>,
    read_calls: ConsistentCell<usize>,
    max_read_len: ConsistentCell<usize>,
}

impl CountingPageStore {
    fn new() -> Self {
        Self {
            ranges: BTreeMap::new(),
            read_calls: ConsistentCell::new(0),
            max_read_len: ConsistentCell::new(0),
        }
    }

    fn insert(&mut self, va: u64, bytes: Vec<u8>) {
        self.ranges.extend([(va, bytes)]);
    }

    fn read_calls(&self) -> usize {
        *self.read_calls.read()
    }

    fn max_read_len(&self) -> usize {
        *self.max_read_len.read()
    }

    fn reset_counters(&self) {
        self.read_calls.modify(|_| (0, ()));
        self.max_read_len.modify(|_| (0, ()));
    }
}

impl PhysicalPageStore for CountingPageStore {
    fn write_pages(
        &self,
        _pfns: &[u64],
        _first_page_offset: usize,
        _data: &[u8],
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_pages(
        &self,
        _pfns: &[u64],
        _first_page_offset: usize,
        _out: &mut [u8],
    ) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_virtual_range(&self, va: u64, out: &mut [u8]) -> Result<bool, RuntimeError> {
        self.read_calls.modify(|&n| (n + 1, ()));
        self.max_read_len.modify(|&n| (n.max(out.len()), ()));
        let Ok(out_len_u64) = u64::try_from(out.len()) else {
            return Ok(false);
        };
        let Some(req_end) = va.checked_add(out_len_u64) else {
            return Ok(false);
        };
        let mut any_backed = false;
        let mut filled = false;
        for (&base, bytes) in &self.ranges {
            let Ok(bytes_len_u64) = u64::try_from(bytes.len()) else {
                continue;
            };
            let Some(range_end) = base.checked_add(bytes_len_u64) else {
                continue;
            };
            let overlap_start = va.max(base);
            let overlap_end = req_end.min(range_end);
            if overlap_start >= overlap_end {
                continue;
            }
            if !filled {
                out.fill(0);
                filled = true;
            }
            let Ok(src_off) = usize::try_from(overlap_start - base) else {
                continue;
            };
            let Ok(dst_off) = usize::try_from(overlap_start - va) else {
                continue;
            };
            let Ok(copy_len) = usize::try_from(overlap_end - overlap_start) else {
                continue;
            };
            out[dst_off..dst_off + copy_len].copy_from_slice(&bytes[src_off..src_off + copy_len]);
            any_backed = true;
        }
        Ok(any_backed)
    }

    fn copy_page_mappings(
        &self,
        _pool_va: u64,
        _pool_page_count: u32,
        _batches: &[PageMappingBatch<'_>],
    ) -> Result<(), RuntimeError> {
        Ok(())
    }
}

fn assert_resolved_equal(lhs: &super::ResolvedSourceFlushes, rhs: &super::ResolvedSourceFlushes) {
    assert_eq!(lhs.flushes.len(), rhs.flushes.len());
    for ((_, lb, lo, ld), (_, rb, ro, rd)) in lhs.flushes.iter().zip(&rhs.flushes) {
        assert_eq!(lb, rb);
        assert_eq!(lo, ro);
        assert_eq!(ld, rd);
    }
    assert_eq!(lhs.digest_commits.len(), rhs.digest_commits.len());
    for (lc, rc) in lhs.digest_commits.iter().zip(&rhs.digest_commits) {
        assert_eq!(lc.buffer, rc.buffer);
        assert_eq!(lc.dirty_generation, rc.dirty_generation);
        assert_eq!(lc.page_idx, rc.page_idx);
        assert_eq!(lc.digest, rc.digest);
    }
}

#[test]
fn page_store_unbacked_middle_page_zero_fills_without_host_fallback() {
    let gpu_device = make_mock_device();
    let gpu_buffer = buffer_handle(10);
    let page_bytes = expect_usize(BUFFER_SYNC_PAGE_SIZE);
    let total_bytes = 4 * page_bytes;
    let host_mem = GuestBuffer::new_zeroed(total_bytes)
        .unwrap_or_else(|err| panic!("guest buffer alloc failed: {err}"));
    assert!(host_mem.write_at(0, &vec![0xEEu8; total_bytes]));
    let base_va = host_mem.addr();

    let mut store = CountingPageStore::new();
    let p0 = vec![0x11u8; page_bytes];
    let p2 = vec![0x33u8; page_bytes];
    let p3 = vec![0x44u8; page_bytes];
    store.insert(base_va, p0.clone());
    store.insert(base_va + 2 * BUFFER_SYNC_PAGE_SIZE, p2.clone());
    store.insert(base_va + 3 * BUFFER_SYNC_PAGE_SIZE, p3.clone());
    let store_ref: &dyn PhysicalPageStore = &store;

    let snap = make_live_snapshot(
        &gpu_device,
        gpu_buffer,
        base_va,
        expect_u64(total_bytes),
        None,
    );
    let mut expected = Vec::with_capacity(total_bytes);
    expected.extend_from_slice(&p0);
    expected.extend_from_slice(&vec![0u8; page_bytes]);
    expected.extend_from_slice(&p2);
    expected.extend_from_slice(&p3);

    let resolved = resolve_ok(&snap, Some(store_ref));
    let (single_chunks, single_resolved) = resolve_with_workers(&snap, Some(store_ref), 1);
    assert_eq!(single_chunks, 1);
    let (chunk_count, split_resolved) = resolve_with_workers(&snap, Some(store_ref), 4);
    assert_eq!(chunk_count, 4);
    for out in [&resolved, &single_resolved, &split_resolved] {
        assert_eq!(out.flushes.len(), 1);
        assert_eq!(out.flushes[0].2, 0);
        assert_eq!(out.flushes[0].3, expected);
        assert_eq!(out.digest_commits.len(), 4);
        assert_eq!(out.digest_commits[1].page_idx, 1);
        assert_eq!(
            out.digest_commits[1].digest,
            *blake3::hash(&vec![0u8; page_bytes]).as_bytes()
        );
    }

    let digests = Arc::new(collect_digests(&resolved.digest_commits));
    let repeat_snap = make_live_snapshot(
        &gpu_device,
        gpu_buffer,
        base_va,
        expect_u64(total_bytes),
        Some(digests),
    );
    let repeat = resolve_ok(&repeat_snap, Some(store_ref));
    assert!(repeat.flushes.is_empty());
    assert!(repeat.digest_commits.is_empty());
}

#[test]
fn page_store_multi_page_chunk_batches_reads_and_matches_single_page_output() {
    let gpu_device = make_mock_device();
    let gpu_buffer = buffer_handle(41);
    let page_bytes = expect_usize(BUFFER_SYNC_PAGE_SIZE);
    let total_bytes = 64 * page_bytes + 513;
    let payload = pattern_bytes(total_bytes, 29, 13, 7);
    let base_va = 0x0000_2200_0000_0000u64;

    let mut store = CountingPageStore::new();
    store.insert(base_va, payload.clone());

    let snap = make_live_snapshot(
        &gpu_device,
        gpu_buffer,
        base_va,
        expect_u64(total_bytes),
        None,
    );

    let (batched_chunks, batched) = resolve_with_workers(&snap, Some(&store), 1);
    assert_eq!(batched_chunks, 1);
    assert_eq!(store.read_calls(), 3);
    assert_eq!(store.max_read_len(), total_bytes);

    store.reset_counters();
    let (single_page_chunks, single_page) = resolve_with_workers(&snap, Some(&store), 65);
    assert_eq!(single_page_chunks, 65);
    assert_eq!(store.read_calls(), 67);
    assert_resolved_equal(&batched, &single_page);

    let mut edited = payload;
    let edited_page = 37usize;
    edited[edited_page * page_bytes + 99] ^= 0x5A;
    store.insert(base_va, edited.clone());
    store.reset_counters();

    let baseline = Arc::new(collect_digests(&batched.digest_commits));
    let edit_snap = make_live_snapshot(
        &gpu_device,
        gpu_buffer,
        base_va,
        expect_u64(total_bytes),
        Some(baseline),
    );
    let (_, edit_batched) = resolve_with_workers(&edit_snap, Some(&store), 1);
    assert_eq!(store.read_calls(), 3);
    assert_eq!(edit_batched.flushes.len(), 1);
    assert_eq!(
        edit_batched.flushes[0].2,
        expect_u64(edited_page * page_bytes)
    );
    assert_eq!(
        edit_batched.flushes[0].3,
        edited[edited_page * page_bytes..(edited_page + 1) * page_bytes]
    );
    assert_eq!(edit_batched.digest_commits.len(), 1);
    assert_eq!(
        edit_batched.digest_commits[0].page_idx,
        expect_u64(edited_page)
    );
}

#[test]
fn page_store_large_chunk_splits_at_cache_batches_and_zero_fills_unbacked_middle_batch() {
    let gpu_device = make_mock_device();
    let gpu_buffer = buffer_handle(42);
    let page_bytes = expect_usize(BUFFER_SYNC_PAGE_SIZE);
    let batch_pages = expect_usize(
        crate::buffer_page_sync::resolve::detect_live_uma_batch_max_bytes() / BUFFER_SYNC_PAGE_SIZE,
    );
    let tail_pages = 16usize;
    let total_pages = batch_pages * 2 + tail_pages;
    let total_bytes = total_pages * page_bytes;
    let base_va = 0x0000_2400_0000_0000u64;

    let head = pattern_bytes(batch_pages * page_bytes, 11, 3, 1);
    let tail = pattern_bytes(tail_pages * page_bytes, 17, 5, 9);
    let mut store = CountingPageStore::new();
    store.insert(base_va, head.clone());
    store.insert(
        base_va + expect_u64(batch_pages * 2 * page_bytes),
        tail.clone(),
    );

    let snap = make_live_snapshot(
        &gpu_device,
        gpu_buffer,
        base_va,
        expect_u64(total_bytes),
        None,
    );
    let (chunks, resolved) = resolve_with_workers(&snap, Some(&store), 1);
    assert_eq!(chunks, 1);
    assert_eq!(store.read_calls(), 5);
    assert_eq!(store.max_read_len(), batch_pages * page_bytes);
    assert_eq!(resolved.flushes.len(), 1);
    assert_eq!(resolved.flushes[0].2, 0);
    assert_eq!(resolved.flushes[0].3.len(), total_bytes);
    assert_eq!(&resolved.flushes[0].3[..head.len()], head.as_slice());
    assert!(
        resolved.flushes[0].3[head.len()..batch_pages * 2 * page_bytes]
            .iter()
            .all(|&b| b == 0)
    );
    assert_eq!(
        &resolved.flushes[0].3[batch_pages * 2 * page_bytes..],
        tail.as_slice()
    );
    assert_eq!(resolved.digest_commits.len(), total_pages);
}

#[cfg(target_os = "linux")]
#[test]
fn host_process_multi_page_sparse_batches_fall_back_and_preserve_readable_pages() {
    let gpu_device = make_mock_device();
    let gpu_buffer = buffer_handle(43);
    let os_pages = 32usize;
    let holes = [3usize, 17usize, 29usize];
    let pages = GuardedPages::new(os_pages);
    let os_page_size = pages.page_size();
    let sync_page_bytes = expect_usize(BUFFER_SYNC_PAGE_SIZE);
    let sync_pages_per_os = os_page_size / sync_page_bytes;

    let mut page_payloads = Vec::with_capacity(os_pages);
    for p in 0..os_pages {
        let data = vec![expect_u8((p * 23 + 11) & 0xFF); os_page_size];
        pages.write_page(p, &data);
        page_payloads.push(data);
    }
    for hole in holes {
        pages.protect_none(hole);
    }

    let total_bytes = expect_u64(os_pages * os_page_size);
    let snap = make_live_snapshot(&gpu_device, gpu_buffer, pages.addr(), total_bytes, None);
    let (_, w1) = resolve_with_workers(&snap, None, 1);
    let (_, w4) = resolve_with_workers(&snap, None, 4);
    let (_, w16) = resolve_with_workers(&snap, None, 16);
    let e2e = resolve_ok(&snap, None);

    assert_resolved_equal(&w1, &w4);
    assert_resolved_equal(&w1, &w16);
    assert_resolved_equal(&w1, &e2e);
    assert_eq!(w1.flushes.len(), holes.len() + 1);
    assert_eq!(
        w1.digest_commits.len(),
        (os_pages - holes.len()) * sync_pages_per_os
    );
    assert_eq!(w1.flushes[0].2, 0);
    assert_eq!(w1.flushes[0].3.len(), 3 * os_page_size);
    assert_eq!(
        &w1.flushes[0].3[..os_page_size],
        page_payloads[0].as_slice()
    );
}

#[test]
fn parallel_probing_across_many_mixed_candidates_matches_single_worker() {
    let gpu_device = make_mock_device();
    let page_bytes = expect_usize(BUFFER_SYNC_PAGE_SIZE);
    let mut store = CountingPageStore::new();
    let mut host_bufs = Vec::new();
    let mut candidates = Vec::new();

    for idx in 0..24usize {
        let handle = buffer_handle(expect_u64(100 + idx));
        let pages = expect_u64((idx % 5) + 1);
        let byte_size = pages * BUFFER_SYNC_PAGE_SIZE;
        match idx % 4 {
            0 => {
                let va = 0x0000_3000_0000_0000u64 + expect_u64(idx) * 0x0010_0000;
                store.insert(va, pattern_bytes(expect_usize(byte_size), 7 + idx, 3, idx));
                candidates.push(BufferFlushCandidate {
                    gpu_device: Arc::clone(&gpu_device),
                    gpu_buffer: handle,
                    byte_size,
                    dirty_generation: 1,
                    prev_digests: None,
                    armed_runs: None,
                    runs: vec![BufferPageRun {
                        start_page: 0,
                        end_page: pages,
                        upload: true,
                        data: BufferRunData::LiveUma { base_addr: va },
                    }],
                });
            }
            1 => {
                let gb = make_guest_pages(expect_usize(byte_size));
                let addr = gb.addr();
                host_bufs.push(gb);
                candidates.push(BufferFlushCandidate {
                    gpu_device: Arc::clone(&gpu_device),
                    gpu_buffer: handle,
                    byte_size,
                    dirty_generation: 1,
                    prev_digests: None,
                    armed_runs: None,
                    runs: vec![BufferPageRun {
                        start_page: 0,
                        end_page: pages,
                        upload: true,
                        data: BufferRunData::LiveUma { base_addr: addr },
                    }],
                });
            }
            2 => {
                let unmapped_va = 0x0000_4000_0000_0000u64 + expect_u64(idx) * 0x0010_0000;
                candidates.push(BufferFlushCandidate {
                    gpu_device: Arc::clone(&gpu_device),
                    gpu_buffer: handle,
                    byte_size,
                    dirty_generation: 1,
                    prev_digests: None,
                    armed_runs: None,
                    runs: vec![BufferPageRun {
                        start_page: 0,
                        end_page: pages,
                        upload: true,
                        data: BufferRunData::LiveUma {
                            base_addr: unmapped_va,
                        },
                    }],
                });
            }
            _ => {
                let pre = pattern_bytes(expect_usize(byte_size), 19, 5, idx);
                candidates.push(BufferFlushCandidate {
                    gpu_device: Arc::clone(&gpu_device),
                    gpu_buffer: handle,
                    byte_size,
                    dirty_generation: 1,
                    prev_digests: None,
                    armed_runs: None,
                    runs: vec![BufferPageRun {
                        start_page: 0,
                        end_page: pages,
                        upload: true,
                        data: BufferRunData::PreRead(pre),
                    }],
                });
            }
        }
    }

    let snap = SourceFlushSnapshot {
        candidates,
        dirty_tracker: None,
    };
    let (_, w1) = resolve_with_workers(&snap, Some(&store), 1);
    let (_, w8) = resolve_with_workers(&snap, Some(&store), 8);
    let e2e = resolve_ok(&snap, Some(&store));
    assert_resolved_equal(&w1, &w8);
    assert_resolved_equal(&w1, &e2e);
    assert_eq!(w1.flushes.len(), 18);
    assert!(w1.flushes.iter().all(|(_, _, _, d)| d.len() >= page_bytes));
    drop(host_bufs);
}
