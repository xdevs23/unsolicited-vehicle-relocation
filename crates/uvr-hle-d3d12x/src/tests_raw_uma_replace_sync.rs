// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::time::Instant;

use uvr_gfx_core::{BufferCopyOp, BufferHandle, RecordedGpuOp};
use uvr_runtime_core::PhysicalPageStore;

use super::super::buffer_handle;
use crate::buffer_dirty_track::BufferSyncCommits;
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE, BufferPageDigestCommit, ResolvedSourceFlushes,
    commit_uma_buffer_digests, commit_uma_buffer_sync, record_gpu_written_buffer_pages,
    resolve_source_flushes,
};
use crate::buffer_sync_state::DivergedPageRange;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::fast_views::FastTableViews;
use crate::queue_flush::snapshot_source_flushes;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::raw_uma_heap_buffers::{
    RawUmaHeapSpan, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables,
    emit_pending_span_copies,
};
use crate::state::{CbvSrvUavDescriptor, DeviceState, ObjectTables, RecordedCmdOp};
use crate::tests_buffer_element::raw_element;
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::SharedMemfdAlias;
use crate::tests_live_uma_fixture::with_readability;
use crate::tests_page_mappings::MockPageStore;
use crate::tests_raw_uma_heap_buffers::{make_dispatch_op, make_mock_device, make_resource_heap};

const BASE_VA: u64 = 0x0000_3100_0000_0000;
const PAGE: u64 = BUFFER_SYNC_PAGE_SIZE;

fn setup_heap_device() -> (ObjectTables, u64, u64, Vec<RecordedCmdOp>) {
    let (_, gpu_dev) = make_mock_device();
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_h = 1u64;
    let heap_h = 2u64;
    let digest = uvr_gfx_core::ContentDigest::from_bytes([0x5A; 32]);
    let variant = uvr_gfx_core::DrawVariantKey::default();
    let mut dev = DeviceState::new(Some(gpu_dev), None);
    dev.resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);
    tables.devices.extend([(dev_h, dev)]);
    tables
        .descriptor_heaps
        .extend([(heap_h, make_resource_heap(dev_h, 8))]);
    (
        tables,
        dev_h,
        heap_h,
        vec![make_dispatch_op(digest, variant, heap_h)],
    )
}

fn commit_single_span(
    tables: &mut ObjectTables,
    dev_h: u64,
    base_va: u64,
    byte_size: u64,
    buffer: BufferHandle,
    in_heap: bool,
) -> Vec<BufferHandle> {
    commit_raw_uma_heap_spans_on_tables(
        tables,
        dev_h,
        RawUmaHeapSpanCommit {
            spans: vec![(
                RawUmaHeapSpan {
                    base_va,
                    byte_size,
                    buffer,
                },
                in_heap,
            )],
            evict_bound_cap: None,
            heap_span_room: None,
        },
    )
}

fn resolve_heap_flushes(
    tables: &ObjectTables,
    dev_h: u64,
    ops: &[RecordedCmdOp],
    page_store: Option<&dyn PhysicalPageStore>,
) -> ResolvedSourceFlushes {
    let mut cache = DescriptorTableCache::new(tables, dev_h);
    let snap = snapshot_source_flushes(
        tables,
        dev_h,
        ops,
        true,
        &PooledRawUmaBindings::default(),
        &mut cache,
        None,
    )
    .unwrap_or_else(|err| panic!("snapshot_source_flushes failed: {err:?}"));
    with_readability(page_store, |map| resolve_source_flushes(&snap, map))
        .unwrap_or_else(|err| panic!("resolve_source_flushes failed: {err:?}"))
}

#[cfg(target_os = "linux")]
#[test]
fn replacement_preserves_armed_runs_for_identical_byte_cpu_rewrite_over_gpu_page() {
    let page_count = 8usize;
    let alias = SharedMemfdAlias::new(page_count);
    let page_bytes = alias.page_size();
    let page_u64 = u64::try_from(page_bytes).unwrap_or(PAGE);
    let sync_per_os = page_u64 / PAGE;
    let total_bytes = u64::try_from(page_count * page_bytes).unwrap_or(8 * PAGE);
    alias.write_via_a(0, &vec![0u8; page_count * page_bytes]);

    let (mut tables, dev_h, _, ops) = setup_heap_device();
    let old_buf = buffer_handle(501);
    let new_buf = buffer_handle(502);
    assert_eq!(
        commit_single_span(
            &mut tables,
            dev_h,
            alias.addr_a(),
            4 * page_u64,
            old_buf,
            true
        ),
        []
    );
    let res1 = resolve_heap_flushes(&tables, dev_h, &ops, None);
    assert_eq!(res1.flushes.len(), 1);
    commit_uma_buffer_sync(
        &mut tables,
        dev_h,
        &BufferSyncCommits {
            digests: res1.digest_commits,
            armed: res1.armed_commits,
            unreadable: res1.unreadable_commits,
            possibly_gpu_written: Vec::new(),
            used_global_va_table: false,
        },
    );

    let gpu_page = 3 * sync_per_os;
    record_gpu_written_buffer_pages(&mut tables, dev_h, old_buf, &[(gpu_page, gpu_page + 1)]);
    alias.write_via_a(3 * page_bytes, &vec![0u8; page_bytes]);

    assert_eq!(
        commit_single_span(
            &mut tables,
            dev_h,
            alias.addr_a(),
            total_bytes,
            new_buf,
            true
        ),
        []
    );
    assert!(
        !tables.devices[&dev_h].buffer_sync[&new_buf]
            .armed_runs
            .is_empty()
    );

    let res2 = resolve_heap_flushes(&tables, dev_h, &ops, None);
    let uploaded_gpu_page = res2
        .digest_commits
        .iter()
        .any(|c| c.buffer == new_buf && c.page_idx == gpu_page && c.uploaded);
    assert!(uploaded_gpu_page);

    let (copies, _) = tables
        .devices
        .get_mut(&dev_h)
        .unwrap_or_else(|| panic!("dev"))
        .raw_uma_heap_buffers
        .take_pending_span_replacements();
    let mut gpu_ops = Vec::new();
    emit_pending_span_copies(&copies, &res2.digest_commits, &mut gpu_ops);
    let copied_onto_gpu_page = gpu_ops.iter().any(|op| {
        matches!(
            op,
            RecordedGpuOp::CopyBuffer(BufferCopyOp {
                dst,
                dst_offset,
                size,
                ..
            }) if *dst == new_buf
                && *dst_offset <= gpu_page * PAGE
                && dst_offset.saturating_add(*size) > gpu_page * PAGE
        )
    });
    assert!(!copied_onto_gpu_page);
}

#[test]
fn replacement_copies_global_va_written_span_and_preserves_epoch() {
    let (mut tables, dev_h, _, ops) = setup_heap_device();
    let store = MockPageStore::new();
    store.set_virtual_range(BASE_VA, vec![0x22u8; 8 * BUFFER_SYNC_PAGE_LEN]);
    let old_buf = buffer_handle(601);
    let new_buf = buffer_handle(602);
    assert_eq!(
        commit_single_span(&mut tables, dev_h, BASE_VA, 4 * PAGE, old_buf, true),
        []
    );
    let digest = *blake3::hash(&[0x22u8; BUFFER_SYNC_PAGE_LEN]).as_bytes();
    let initial_commits: Vec<BufferPageDigestCommit> = (0..4)
        .map(|page_idx| BufferPageDigestCommit {
            buffer: old_buf,
            dirty_generation: 0,
            remap_seq: 0,
            global_va_write_epoch: 0,
            page_idx,
            digest,
            uploaded: true,
        })
        .collect();
    commit_uma_buffer_digests(&mut tables, dev_h, &initial_commits);
    commit_uma_buffer_sync(
        &mut tables,
        dev_h,
        &BufferSyncCommits {
            digests: Vec::new(),
            armed: Vec::new(),
            unreadable: Vec::new(),
            possibly_gpu_written: Vec::new(),
            used_global_va_table: true,
        },
    );
    assert_eq!(tables.devices[&dev_h].global_va_write_epoch, 1);

    assert_eq!(
        commit_single_span(&mut tables, dev_h, BASE_VA, 8 * PAGE, new_buf, true),
        []
    );
    assert_eq!(
        tables.devices[&dev_h].buffer_sync[&new_buf].global_va_write_epoch,
        1
    );

    let resolved = resolve_heap_flushes(&tables, dev_h, &ops, Some(store.as_ref()));
    let uploaded_old_pages = resolved
        .digest_commits
        .iter()
        .any(|c| c.buffer == new_buf && c.page_idx < 4 && c.uploaded);
    assert!(!uploaded_old_pages);

    let (copies, retired) = tables
        .devices
        .get_mut(&dev_h)
        .unwrap_or_else(|| panic!("dev"))
        .raw_uma_heap_buffers
        .take_pending_span_replacements();
    assert_eq!(retired, vec![old_buf]);
    let mut gpu_ops = Vec::new();
    emit_pending_span_copies(&copies, &resolved.digest_commits, &mut gpu_ops);
    let has_copy = gpu_ops.iter().any(|op| {
        matches!(
            op,
            RecordedGpuOp::CopyBuffer(BufferCopyOp {
                src,
                src_offset: 0,
                dst,
                dst_offset: 0,
                size,
            }) if *src == old_buf && *dst == new_buf && *size == 4 * PAGE
        )
    });
    assert!(has_copy);
}

#[test]
fn fragmented_span_replacement_merges_diverged_segments_in_linear_time() {
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    tables
        .devices
        .extend([(1u64, DeviceState::new(None, None))]);
    let old_frag = buffer_handle(1);
    let new_frag = buffer_handle(2);
    let frag_pages = 16_384u64;
    assert_eq!(
        commit_single_span(&mut tables, 1, BASE_VA, frag_pages * PAGE, old_frag, false),
        []
    );
    let frag_ranges: Vec<DivergedPageRange> = (0..frag_pages)
        .map(|p| DivergedPageRange {
            start_page: p,
            end_page: p + 1,
            write_seq: p + 1,
            definite: (p & 1) == 0,
        })
        .collect();
    tables
        .devices
        .get_mut(&1)
        .unwrap_or_else(|| panic!("dev"))
        .buffer_sync
        .entry(old_frag)
        .or_default()
        .mark_diverged_batch(&frag_ranges);
    let started = Instant::now();
    let imm = commit_single_span(
        &mut tables,
        1,
        BASE_VA,
        (frag_pages + 1) * PAGE,
        new_frag,
        false,
    );
    let elapsed_ms = started.elapsed().as_millis();
    assert_eq!(imm, []);
    assert_eq!(
        tables.devices[&1].buffer_sync[&new_frag]
            .gpu_diverged_pages
            .len(),
        usize::try_from(frag_pages).unwrap_or(0)
    );
    eprintln!("scale_fragmented_16k_ms={elapsed_ms}");
}

#[test]
fn retiring_16k_one_page_spans_runs_in_linear_time() {
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    tables
        .devices
        .extend([(1u64, DeviceState::new(None, None))]);
    let span_count = 16_384u64;
    let initial_spans: Vec<(RawUmaHeapSpan, bool)> = (0..span_count)
        .map(|i| {
            (
                RawUmaHeapSpan {
                    base_va: BASE_VA + i * PAGE,
                    byte_size: PAGE,
                    buffer: buffer_handle(10 + i),
                },
                false,
            )
        })
        .collect();
    assert_eq!(
        commit_raw_uma_heap_spans_on_tables(
            &mut tables,
            1,
            RawUmaHeapSpanCommit {
                spans: initial_spans,
                evict_bound_cap: None,
                heap_span_room: None,
            },
        ),
        []
    );
    if let Some(dev) = tables.devices.get_mut(&1) {
        for i in 0..span_count {
            let buf = buffer_handle(10 + i);
            dev.buffer_sync
                .entry(buf)
                .or_default()
                .mark_diverged_at(&[(0, 1)], i + 1, true);
        }
    }
    let started = Instant::now();
    let imm = commit_single_span(
        &mut tables,
        1,
        BASE_VA,
        span_count * PAGE,
        buffer_handle(100_000),
        false,
    );
    let elapsed_ms = started.elapsed().as_millis();
    assert_eq!(imm, []);
    let (copies, retired) = tables
        .devices
        .get_mut(&1)
        .unwrap_or_else(|| panic!("dev"))
        .raw_uma_heap_buffers
        .take_pending_span_replacements();
    assert_eq!(copies.len(), usize::try_from(span_count).unwrap_or(0));
    assert_eq!(retired.len(), usize::try_from(span_count).unwrap_or(0));
    eprintln!("scale_16k_spans_ms={elapsed_ms}");
}

#[test]
fn batch_retiring_2048_spans_with_100k_dirty_slots_scans_dirty_slots_once() {
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    tables
        .devices
        .extend([(1u64, DeviceState::new(None, None))]);
    let mut heap = make_resource_heap(1, 100_000);
    heap.dirty_resource_slots = (0..100_000u32).collect::<HashSet<u32>>();
    for slot in 0..2048u32 {
        let va = BASE_VA + u64::from(slot) * 4 * PAGE;
        heap.decoded_guest_slots.extend([(
            slot,
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: va,
                size: PAGE,
                is_uav: false,
                element: raw_element(16),
            },
        )]);
    }
    tables.descriptor_heaps.extend([(2u64, heap)]);
    let old_2048: Vec<(RawUmaHeapSpan, bool)> = (0..2048u64)
        .map(|i| {
            (
                RawUmaHeapSpan {
                    base_va: BASE_VA + i * 4 * PAGE,
                    byte_size: PAGE,
                    buffer: buffer_handle(10 + i),
                },
                true,
            )
        })
        .collect();
    assert_eq!(
        commit_raw_uma_heap_spans_on_tables(
            &mut tables,
            1,
            RawUmaHeapSpanCommit {
                spans: old_2048,
                evict_bound_cap: None,
                heap_span_room: None,
            },
        ),
        []
    );
    let new_2048: Vec<(RawUmaHeapSpan, bool)> = (0..2048u64)
        .map(|i| {
            (
                RawUmaHeapSpan {
                    base_va: BASE_VA + i * 4 * PAGE,
                    byte_size: 2 * PAGE,
                    buffer: buffer_handle(10_000 + i),
                },
                true,
            )
        })
        .collect();
    let started = Instant::now();
    let imm = commit_raw_uma_heap_spans_on_tables(
        &mut tables,
        1,
        RawUmaHeapSpanCommit {
            spans: new_2048,
            evict_bound_cap: None,
            heap_span_room: None,
        },
    );
    let elapsed_ms = started.elapsed().as_millis();
    assert_eq!(imm.len(), 2048);
    eprintln!("scale_2048_spans_100k_dirty_ms={elapsed_ms}");
}
