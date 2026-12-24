// SPDX-License-Identifier: MIT

use uvr_gfx_core::BufferHandle;
use uvr_guest_mem::GuestBuffer;

use crate::buffer_dirty_track::BufferSyncCommits;
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, commit_uma_buffer_sync, record_gpu_written_buffer_pages,
    resolve_source_flushes,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::guest_address::tests::{HEAP, STRUCTURE_VA, TraceDevice, buffer_handle, lookup};
use crate::queue_flush::snapshot_source_flushes;
use crate::queue_ops::WrittenResources;
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::state::RecordedCmdOp;
use crate::tests_live_uma_fixture::with_readability;

pub(super) const PAGE_BYTES: usize = 4096;

pub(super) fn aligned_guest_pages(pages: usize) -> (GuestBuffer, u64, usize) {
    let Ok(memory) = GuestBuffer::new_zeroed((pages + 1) * PAGE_BYTES) else {
        panic!("guest memory must allocate");
    };
    let Some(base_va) = memory
        .addr()
        .checked_next_multiple_of(BUFFER_SYNC_PAGE_SIZE)
    else {
        panic!("aligned guest page required");
    };
    let skipped = usize::try_from(base_va - memory.addr()).unwrap_or(0);
    (memory, base_va, skipped)
}

fn flush_and_commit_full(
    fixture: &mut TraceDevice,
    ops: &[RecordedCmdOp],
) -> Vec<(BufferHandle, u64, Vec<u8>)> {
    let tables = &mut fixture.direct.tables;
    let mut cache = DescriptorTableCache::new(tables, fixture.dev_handle);
    let snapshot = match snapshot_source_flushes(
        tables,
        fixture.dev_handle,
        ops,
        true,
        &PooledRawUmaBindings::default(),
        &mut cache,
        None,
    ) {
        Ok(snapshot) => snapshot,
        Err(err) => panic!("flush snapshot failed: {err}"),
    };
    let resolved = match with_readability(None, |map| resolve_source_flushes(&snapshot, map)) {
        Ok(resolved) => resolved,
        Err(err) => panic!("flush resolution failed: {err}"),
    };
    let commits = BufferSyncCommits {
        digests: resolved.digest_commits,
        armed: resolved.armed_commits,
        unreadable: resolved.unreadable_commits,
        possibly_gpu_written: Vec::new(),
        used_global_va_table: false,
    };
    commit_uma_buffer_sync(tables, fixture.dev_handle, &commits);
    resolved
        .flushes
        .into_iter()
        .map(|(_, buf, off, data, _)| (buf, off / BUFFER_SYNC_PAGE_SIZE, data))
        .collect()
}

#[test]
fn per_page_write_seq_keeps_older_span_page_from_overriding_newer_overlap() {
    let (span_a, span_b) = (buffer_handle(10), buffer_handle(20));
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    fixture.add_bound_only_span(STRUCTURE_VA, 4 * BUFFER_SYNC_PAGE_SIZE, span_b);
    fixture.add_bound_only_span(STRUCTURE_VA, 8 * BUFFER_SYNC_PAGE_SIZE, span_a);
    let dev = fixture.dev_handle;

    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev, span_a, &[(0, 1)]);
    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev, span_b, &[(0, 4)]);
    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev, span_a, &[(7, 8)]);

    let ops = [fixture.trace(HEAP)];
    let entries = fixture.table_entries(&ops);
    let host_a = fixture.host_address(span_a);
    let host_b = fixture.host_address(span_b);
    assert_eq!(lookup(&entries, STRUCTURE_VA), Some(host_b));
    assert_eq!(
        lookup(&entries, STRUCTURE_VA + BUFFER_SYNC_PAGE_SIZE),
        Some(host_b + BUFFER_SYNC_PAGE_SIZE)
    );
    assert_eq!(
        lookup(&entries, STRUCTURE_VA + 7 * BUFFER_SYNC_PAGE_SIZE),
        Some(host_a + 7 * BUFFER_SYNC_PAGE_SIZE)
    );
}

#[test]
fn overlapping_writes_in_one_submit_resolve_deterministically_by_stream_order() {
    for run in 0..250u64 {
        let (span_a, span_b) = if run % 2 == 0 {
            (buffer_handle(100 + 2 * run), buffer_handle(101 + 2 * run))
        } else {
            (buffer_handle(1000 + run), buffer_handle(10 + run))
        };
        let mut fixture = TraceDevice::new();
        fixture.add_heap(HEAP, &[]);
        fixture.add_bound_only_span(STRUCTURE_VA, 4 * BUFFER_SYNC_PAGE_SIZE, span_b);
        fixture.add_bound_only_span(STRUCTURE_VA, 8 * BUFFER_SYNC_PAGE_SIZE, span_a);

        let mut written = WrittenResources::default();
        written.push_buffer_range(span_a, 0, BUFFER_SYNC_PAGE_SIZE);
        written.push_buffer_range(span_b, 0, 4 * BUFFER_SYNC_PAGE_SIZE);
        written.push_buffer_range(span_a, 7 * BUFFER_SYNC_PAGE_SIZE, BUFFER_SYNC_PAGE_SIZE);
        let translated = written.into_translated(Vec::new(), 0, false);

        let dev = fixture.dev_handle;
        for (buf, pages) in &translated.written_buffer_pages {
            record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev, *buf, pages);
        }

        let ops = [fixture.trace(HEAP)];
        let entries = fixture.table_entries(&ops);
        let host_a = fixture.host_address(span_a);
        let host_b = fixture.host_address(span_b);
        assert_eq!(lookup(&entries, STRUCTURE_VA), Some(host_b), "run {run}");
        assert_eq!(
            lookup(&entries, STRUCTURE_VA + 7 * BUFFER_SYNC_PAGE_SIZE),
            Some(host_a + 7 * BUFFER_SYNC_PAGE_SIZE),
            "run {run}"
        );
    }
}

#[test]
fn definite_gpu_write_strictly_outranks_possible_resource_heap_write() {
    let (span_a, span_b) = (buffer_handle(30), buffer_handle(31));
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    fixture.add_bound_only_span(STRUCTURE_VA, 4 * BUFFER_SYNC_PAGE_SIZE, span_a);
    fixture.add_span(STRUCTURE_VA, 6 * BUFFER_SYNC_PAGE_SIZE, span_b, true);
    let dev = fixture.dev_handle;

    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev, span_a, &[(0, 4)]);
    commit_uma_buffer_sync(
        &mut fixture.direct.tables,
        dev,
        &BufferSyncCommits {
            possibly_gpu_written: vec![(span_b, vec![(0, 6)])],
            ..BufferSyncCommits::default()
        },
    );

    let ops = [fixture.trace(HEAP)];
    let entries = fixture.table_entries(&ops);
    let host_a = fixture.host_address(span_a);
    let host_b = fixture.host_address(span_b);
    assert_eq!(lookup(&entries, STRUCTURE_VA), Some(host_a));

    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev, span_b, &[(0, 6)]);
    let after_definite_b = fixture.table_entries(&ops);
    assert_eq!(lookup(&after_definite_b, STRUCTURE_VA), Some(host_b));
}

#[test]
fn gpu_written_pages_preserved_after_dirty_log_overflow_for_bound_and_heap_spans() {
    for in_resource_heap in [false, true] {
        let (memory, base_va, skipped) = aligned_guest_pages(4);
        assert!(memory.write_at(skipped, &vec![0x33; 4 * PAGE_BYTES]));
        let span_buf = buffer_handle(if in_resource_heap { 41 } else { 40 });
        let mut fixture = TraceDevice::new();
        fixture.add_heap(HEAP, &[]);
        fixture.add_span(
            base_va,
            4 * BUFFER_SYNC_PAGE_SIZE,
            span_buf,
            in_resource_heap,
        );
        let ops = [fixture.trace(HEAP)];

        let initial = flush_and_commit_full(&mut fixture, &ops);
        assert_eq!(initial.len(), 1);
        assert_eq!(initial[0].1, 0);
        assert_eq!(initial[0].2.len(), 4 * PAGE_BYTES);

        let dev = fixture.dev_handle;
        record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev, span_buf, &[(1, 3)]);

        let tracker = fixture.device().uma_dirty_tracker.clone();
        for epoch in 0..4200u64 {
            let va = 0x7000_0000_0000u64 + epoch * BUFFER_SYNC_PAGE_SIZE;
            tracker.record_dirty_va_ranges(&[(va, va + BUFFER_SYNC_PAGE_SIZE)]);
        }

        let after_overflow = flush_and_commit_full(&mut fixture, &ops);
        assert_eq!(
            after_overflow,
            [],
            "in_resource_heap={in_resource_heap} must not upload unchanged GPU-written pages after dirty-log overflow"
        );
        let diverged = &fixture.device().buffer_sync[&span_buf].gpu_diverged_pages;
        assert_eq!(diverged.len(), 1);
        assert_eq!((diverged[0].start_page, diverged[0].end_page), (1, 3));
        assert!(diverged[0].definite);
    }
}

#[test]
fn cpu_rewrite_after_gpu_write_on_unbaselined_unarmed_page_uploads_next_flush() {
    let (memory, base_va, skipped) = aligned_guest_pages(4);
    assert!(memory.write_at(skipped, &vec![0x44; 4 * PAGE_BYTES]));
    let span_buf = buffer_handle(55);
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    fixture.add_bound_only_span(base_va, 4 * BUFFER_SYNC_PAGE_SIZE, span_buf);
    let dev = fixture.dev_handle;
    let ops = [fixture.trace(HEAP)];

    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev, span_buf, &[(1, 2)]);
    assert!(memory.write_at(skipped + PAGE_BYTES, &vec![0xEE; PAGE_BYTES]));

    let uploaded = flush_and_commit_full(&mut fixture, &ops);
    assert_eq!(uploaded.len(), 1);
    assert_eq!(uploaded[0].0, span_buf);
    assert_eq!(uploaded[0].1, 0);
    assert_eq!(uploaded[0].2.len(), 4 * PAGE_BYTES);
    assert_eq!(
        &uploaded[0].2[PAGE_BYTES..2 * PAGE_BYTES],
        &vec![0xEE; PAGE_BYTES]
    );
    assert_eq!(
        fixture.device().buffer_sync[&span_buf].gpu_diverged_pages,
        []
    );
}
