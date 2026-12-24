// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Instant;

use uvr_gfx_core::{
    BufferHandle, ContentDigest, DescriptorResourceRef, DrawVariantKey, GLOBAL_VA_TABLE_BINDING,
    GLOBAL_VA_TABLE_DESCRIPTOR_SET, GlobalVaTableEntry, PipelineHandle, RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;

use super::{HEAP, OTHER_HEAP, STRUCTURE_VA, TraceDevice, buffer_handle, lookup, raw_view};
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, record_gpu_written_buffer_pages};
use crate::buffer_stride_table::BufferStrideBatch;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::global_va_table::{
    GlobalVaTableReservation, collect_raw_uma_global_va_candidates,
    heaps_of_heap_guest_address_pipelines, sync_global_va_table,
};
use crate::pso_resolve::PendingAsyncPipelines;
use crate::queue_ops::{TranslateOpsCtx, translate_recorded_ops};
use crate::raw_uma_bindings::PooledRawUmaBindings;
use crate::raw_uma_heap_buffers::{
    BoundSpanCap, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables,
};
use crate::state::{BundleRootConstantOverlay, RecordedCmdOp, RecordedDispatchState};
use crate::state_services::D3D12XServices;
use crate::tests_raw_uma_heap_buffers::make_dispatch_op;
use crate::uma_mirror::{PackedUmaStaging, UmaStagingPrep};
use crate::uma_upload_metrics::SubmitStagingBytes;

#[test]
fn older_smaller_span_does_not_hide_gpu_written_bvh_span_and_newer_gpu_write_wins() {
    let (header_buf, bvh_buf) = (buffer_handle(10), buffer_handle(20));
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    fixture.add_bound_only_span(STRUCTURE_VA, BUFFER_SYNC_PAGE_SIZE, header_buf);
    fixture.add_bound_only_span(STRUCTURE_VA, 8 * BUFFER_SYNC_PAGE_SIZE, bvh_buf);

    let dev_handle = fixture.dev_handle;
    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev_handle, bvh_buf, &[(0, 8)]);
    let ops = [fixture.trace(HEAP)];
    let entries = fixture.table_entries(&ops);
    let bvh_host = fixture.host_address(bvh_buf);
    assert_eq!(lookup(&entries, STRUCTURE_VA), Some(bvh_host));
    assert_eq!(
        lookup(&entries, STRUCTURE_VA + BUFFER_SYNC_PAGE_SIZE),
        Some(bvh_host + BUFFER_SYNC_PAGE_SIZE)
    );

    record_gpu_written_buffer_pages(
        &mut fixture.direct.tables,
        dev_handle,
        header_buf,
        &[(0, 1)],
    );
    let entries_after = fixture.table_entries(&ops);
    let header_host = fixture.host_address(header_buf);
    assert_eq!(lookup(&entries_after, STRUCTURE_VA), Some(header_host));
    assert_eq!(
        lookup(&entries_after, STRUCTURE_VA + BUFFER_SYNC_PAGE_SIZE),
        Some(bvh_host + BUFFER_SYNC_PAGE_SIZE)
    );
}

#[test]
fn live_gpu_written_span_outranks_staged_root_constant_and_is_excluded_from_staging() {
    let (bvh_buf, staging_buf) = (buffer_handle(50), buffer_handle(99));
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    fixture.add_bound_only_span(STRUCTURE_VA, 4 * BUFFER_SYNC_PAGE_SIZE, bvh_buf);
    let dev_handle = fixture.dev_handle;
    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev_handle, bvh_buf, &[(0, 4)]);

    let [lo, hi] = [
        u32::try_from(STRUCTURE_VA & u64::from(u32::MAX)).unwrap_or(0),
        u32::try_from(STRUCTURE_VA >> 32).unwrap_or(0),
    ];
    let op = RecordedCmdOp::Dispatch(Box::new(RecordedDispatchState {
        pipeline_digest: fixture.digest,
        variant: DrawVariantKey::default(),
        pso_root_layout: None,
        root_constants: vec![lo, hi],
        root_constant_overlay: BundleRootConstantOverlay::default(),
        root_views: Vec::new(),
        root_tables: Vec::new(),
        root_signature: None,
        bound_sampler_heap: None,
        bound_resource_heap: Some(HEAP),
        group_x: 1,
        group_y: 1,
        group_z: 1,
        use_thread_dimensions: false,
    }));
    let ops = [op];
    assert!(
        collect_raw_uma_global_va_candidates(&fixture.direct.tables, dev_handle, &ops, true)
            .is_empty()
    );

    let Some(gpu_device) = fixture.device().gpu_device.as_ref().map(Arc::clone) else {
        panic!("mock GPU must be attached");
    };
    let mut global_va_raw_offsets = HashMap::new();
    global_va_raw_offsets.extend([(STRUCTURE_VA, (0u64, 4 * BUFFER_SYNC_PAGE_SIZE))]);
    let prep = UmaStagingPrep {
        gpu_device,
        packed: PackedUmaStaging {
            bytes: Vec::new(),
            source_bytes: SubmitStagingBytes::default(),
            offsets: HashMap::new(),
            root_view_offsets: HashMap::new(),
            global_va_raw_offsets,
            rectlist_draws: HashMap::new(),
            query_resolves: HashMap::new(),
            copy_scratch: None,
            image_uploads: Vec::new(),
            image_digest_commits: Vec::new(),
            image_unreadable_commits: Vec::new(),
            background_image_staged_bytes: 0,
        },
    };
    let mut flushes = Vec::new();
    let synced = match sync_global_va_table(
        &mut fixture.direct.tables,
        dev_handle,
        &ops,
        Some(staging_buf),
        Some(&prep),
        &PooledRawUmaBindings::default(),
        &mut flushes,
    ) {
        Ok(synced) => synced,
        Err(err) => panic!("global VA table sync failed: {err}"),
    };
    let entries = synced.reservations[0]
        .uploaded_entries
        .clone()
        .unwrap_or_default();
    let token = synced.reservations[0].release_token();
    fixture.device().global_va_table.release_reservation(token);
    let bvh_host = fixture.host_address(bvh_buf);
    let staging_host = fixture.host_address(staging_buf);
    assert_ne!(bvh_host, staging_host);
    assert_eq!(lookup(&entries, STRUCTURE_VA), Some(bvh_host));
}

#[test]
fn resource_heap_span_preserves_unbaselined_gpu_written_pages_and_uploads_only_cpu_pages() {
    let page_bytes = usize::try_from(BUFFER_SYNC_PAGE_SIZE).unwrap_or(0);
    let Ok(memory) = GuestBuffer::new_zeroed(5 * page_bytes) else {
        panic!("guest memory must allocate");
    };
    let Some(base_va) = memory
        .addr()
        .checked_next_multiple_of(BUFFER_SYNC_PAGE_SIZE)
    else {
        panic!("aligned page required");
    };
    let skipped = usize::try_from(base_va - memory.addr()).unwrap_or(0);
    assert!(memory.write_at(skipped, &vec![0x22; 4 * page_bytes]));

    let span_buf = buffer_handle(60);
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    fixture.add_span(base_va, 4 * BUFFER_SYNC_PAGE_SIZE, span_buf, true);
    let dev_handle = fixture.dev_handle;
    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev_handle, span_buf, &[(1, 3)]);
    let ops = [fixture.trace(HEAP)];

    assert_eq!(
        fixture.uploaded_pages(&ops),
        [(span_buf, 0, 1), (span_buf, 3, 1)]
    );
    assert_eq!(fixture.uploaded_pages(&ops), []);

    assert!(memory.write_at(skipped + page_bytes + 4, &[0xCC; 16]));
    assert_eq!(fixture.uploaded_pages(&ops), [(span_buf, 1, 1)]);
}

#[test]
fn two_bound_heaps_with_conflicting_slot_each_observe_their_own_guest_address() {
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[(1, raw_view(0x1_0000)), (2, raw_view(0x2_0000))]);
    fixture.add_heap(
        OTHER_HEAP,
        &[(1, raw_view(0x1_0000)), (2, raw_view(0x3_0000))],
    );
    let ops = [fixture.trace(HEAP), fixture.trace(OTHER_HEAP)];
    let mut flushes = Vec::new();
    let synced = match sync_global_va_table(
        &mut fixture.direct.tables,
        fixture.dev_handle,
        &ops,
        None,
        None,
        &PooledRawUmaBindings::default(),
        &mut flushes,
    ) {
        Ok(synced) => synced,
        Err(err) => panic!("global VA table sync failed: {err}"),
    };
    assert_eq!(synced.reservations.len(), 2);

    let services = D3D12XServices::new();
    let pending_async = PendingAsyncPipelines::new();
    let mut desc_cache = DescriptorTableCache::new(&fixture.direct.tables, fixture.dev_handle);
    let mut stride_batch = BufferStrideBatch::new(4);
    let translated = translate_recorded_ops(
        &mut fixture.direct.tables,
        TranslateOpsCtx {
            dev_handle: fixture.dev_handle,
            services: &services,
            page_store: None,
            uma_staging: None,
            pooled_raw_uma: &PooledRawUmaBindings::default(),
            query_staging: None,
            global_va_table: Some(&synced.bindings),
            uploaded_images: &[],
            live_guest_mem: false,
            pending_async: &pending_async,
        },
        &ops,
        &mut desc_cache,
        &mut stride_batch,
    );
    let bound_buffers: Vec<BufferHandle> = translated
        .ops
        .iter()
        .filter_map(|op| match op {
            RecordedGpuOp::BindDescriptors(bind) => bind.writes.iter().find_map(|write| {
                (write.set == GLOBAL_VA_TABLE_DESCRIPTOR_SET
                    && write.binding == GLOBAL_VA_TABLE_BINDING)
                    .then_some(write.resource)
                    .and_then(|res| match res {
                        DescriptorResourceRef::Buffer { buffer, .. } => Some(buffer),
                        _ => None,
                    })
            }),
            _ => None,
        })
        .collect();
    assert_eq!(bound_buffers.len(), 2);
    assert_ne!(bound_buffers[0], bound_buffers[1]);

    let entries_for = |buf: BufferHandle| -> Vec<GlobalVaTableEntry> {
        synced
            .reservations
            .iter()
            .find(|r| r.buffer == buf)
            .and_then(|r| r.uploaded_entries.clone())
            .unwrap_or_default()
    };
    assert_eq!(
        entries_for(bound_buffers[0]),
        [
            GlobalVaTableEntry::heap_slot(1, 0x1_0000),
            GlobalVaTableEntry::heap_slot(2, 0x2_0000),
        ]
    );
    assert_eq!(
        entries_for(bound_buffers[1]),
        [
            GlobalVaTableEntry::heap_slot(1, 0x1_0000),
            GlobalVaTableEntry::heap_slot(2, 0x3_0000),
        ]
    );
    let tokens: Vec<_> = synced
        .reservations
        .iter()
        .map(GlobalVaTableReservation::release_token)
        .collect();
    for token in tokens {
        fixture.device().global_va_table.release_reservation(token);
    }
}

#[test]
fn gpu_written_span_survives_keep_current_submit_and_old_frames_without_tracing() {
    let (bvh_buf, idle_buf) = (buffer_handle(80), buffer_handle(81));
    let mut fixture = TraceDevice::new();
    fixture.add_bound_only_span(STRUCTURE_VA, 4 * BUFFER_SYNC_PAGE_SIZE, bvh_buf);
    fixture.add_bound_only_span(
        STRUCTURE_VA + 0x10_0000,
        4 * BUFFER_SYNC_PAGE_SIZE,
        idle_buf,
    );
    let dev_handle = fixture.dev_handle;
    record_gpu_written_buffer_pages(&mut fixture.direct.tables, dev_handle, bvh_buf, &[(0, 4)]);

    for _ in 0..16 {
        fixture.device().raw_uma_heap_buffers.advance_frame();
    }
    fixture.device().raw_uma_heap_buffers.advance_submit_gen();
    let evicted_old = commit_raw_uma_heap_spans_on_tables(
        &mut fixture.direct.tables,
        dev_handle,
        RawUmaHeapSpanCommit {
            spans: Vec::new(),
            evict_bound_cap: Some(BoundSpanCap::KeepRecentFrames {
                soft_cap_bytes: 0,
                vram_share_bytes: 0,
            }),
            heap_span_room: None,
        },
    );
    assert_eq!(evicted_old, [idle_buf]);
    assert!(
        fixture
            .device()
            .raw_uma_heap_buffers
            .resolve(STRUCTURE_VA, BUFFER_SYNC_PAGE_SIZE)
            .is_some()
    );

    fixture.device().raw_uma_heap_buffers.advance_submit_gen();
    let evicted_pressure = commit_raw_uma_heap_spans_on_tables(
        &mut fixture.direct.tables,
        dev_handle,
        RawUmaHeapSpanCommit {
            spans: Vec::new(),
            evict_bound_cap: Some(BoundSpanCap::KeepCurrentSubmit),
            heap_span_room: None,
        },
    );
    assert_eq!(evicted_pressure, []);
    assert!(
        fixture
            .device()
            .raw_uma_heap_buffers
            .resolve(STRUCTURE_VA, BUFFER_SYNC_PAGE_SIZE)
            .is_some()
    );
}

#[test]
fn heap_guest_address_cache_reuses_unchanged_heap_and_non_heap_address_pipeline_skips_slots() {
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[(3, raw_view(STRUCTURE_VA + 0x300))]);
    fixture.add_bound_only_span(STRUCTURE_VA, BUFFER_SYNC_PAGE_SIZE, buffer_handle(31));

    let non_heap_digest = ContentDigest::from_bytes([0x6B; 32]);
    let non_heap_pipe = PipelineHandle::new(NonZeroU64::MIN.saturating_add(1));
    {
        let dev = fixture.device();
        dev.resolved_pipelines
            .extend([((non_heap_digest, DrawVariantKey::default()), non_heap_pipe)]);
        dev.pipeline_uses_global_va_table
            .extend([(non_heap_pipe, true)]);
        dev.pipeline_uses_heap_guest_address
            .extend([(non_heap_pipe, false)]);
        dev.resource_heap_variants
            .extend([(non_heap_digest, vec![DrawVariantKey::default()])]);
    }
    let non_heap_ops = [make_dispatch_op(
        non_heap_digest,
        DrawVariantKey::default(),
        HEAP,
    )];
    assert!(
        heaps_of_heap_guest_address_pipelines(
            &fixture.direct.tables,
            fixture.dev_handle,
            &non_heap_ops
        )
        .is_empty()
    );
    let non_heap_entries = fixture.table_entries(&non_heap_ops);
    assert!(non_heap_entries.iter().all(|e| !e.is_heap_slot()));
    assert!(
        fixture
            .direct
            .tables
            .descriptor_heaps
            .get(&HEAP)
            .is_some_and(|h| h.guest_address_cache.is_none())
    );

    let heap_ops = [fixture.trace(HEAP)];
    let first = fixture.table_entries(&heap_ops);
    let second = fixture.table_entries(&heap_ops);
    assert_eq!(first, second);
    assert_eq!(
        fixture
            .direct
            .tables
            .descriptor_heaps
            .get(&HEAP)
            .and_then(|h| h.guest_address_cache.as_ref())
            .map(|c| c.rebuilds),
        Some(1)
    );

    if let Some(heap) = fixture.direct.tables.descriptor_heaps.get_mut(&HEAP) {
        heap.decoded_guest_slots
            .extend([(5, raw_view(STRUCTURE_VA + 0x500))]);
        heap.note_decoded_guest_slots_changed();
    }
    let third = fixture.table_entries(&heap_ops);
    assert_eq!(
        fixture
            .direct
            .tables
            .descriptor_heaps
            .get(&HEAP)
            .and_then(|h| h.guest_address_cache.as_ref())
            .map(|c| c.rebuilds),
        Some(2)
    );
    assert_eq!(third.iter().filter(|e| e.is_heap_slot()).count(), 2);
}

#[test]
fn four_thousand_overlapping_raw_spans_resolve_in_linearithmic_time() {
    let mut fixture = TraceDevice::new();
    fixture.add_heap(HEAP, &[]);
    for idx in 0..4000u64 {
        let base_va = 0x10_0000_0000u64 + idx * BUFFER_SYNC_PAGE_SIZE;
        fixture.add_bound_only_span(
            base_va,
            64 * BUFFER_SYNC_PAGE_SIZE,
            buffer_handle(1000 + idx),
        );
    }
    let ops = [fixture.trace(HEAP)];
    let start = Instant::now();
    let entries = fixture.table_entries(&ops);
    let elapsed = start.elapsed();
    assert!(
        elapsed.as_millis() < 2000,
        "4,000 overlapping spans took {elapsed:?}"
    );
    assert_ne!(entries, Vec::new());
    assert!(
        entries
            .windows(2)
            .all(|w| w[0].guest_end <= w[1].guest_start)
    );
    assert_eq!(entries.first().map(|e| e.guest_start), Some(0x10_0000_0000));
    assert_eq!(
        entries.last().map(|e| e.guest_end),
        Some(0x10_0000_0000 + (3999 + 64) * BUFFER_SYNC_PAGE_SIZE)
    );
}
