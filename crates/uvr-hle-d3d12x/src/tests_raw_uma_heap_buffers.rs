// SPDX-License-Identifier: MIT

#[path = "tests_raw_uma_heap_spans.rs"]
mod spans_tests;

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, ContentDigest, DeviceOpenRequest, DrawVariantKey, GraphicsBackend,
    GraphicsDevice, ResourceHeapSlot, ResourceHeapUpdate,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::ComDispatcher;

use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12DescriptorHeapDesc,
};
use crate::buffer_page_sync::{
    BUFFER_SYNC_PAGE_SIZE, commit_uma_buffer_digests, resolve_source_flushes,
};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::fast_views::FastTableViews;
use crate::queue_flush::snapshot_source_flushes;
use crate::raw_uma_heap_buffers::{
    RawUmaHeapBufferPool, RawUmaHeapSpan, align_slice_to_pages, coalesce_page_spans,
    commit_raw_uma_heap_spans_on_tables,
};
use crate::resource_heap_sync::collect_resource_heap_diff;
use crate::state::{
    BundleRootConstantOverlay, CbvSrvUavDescriptor, DescriptorHeapState, DeviceState, ObjectMeta,
    ObjectTables, RecordedCmdOp, RecordedDispatchState,
};
use crate::state_services::D3D12XServices;
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::render_present_tests::ok_slot;
use crate::tests_resource_heap_sync::{
    HEAP_MARKER, bind_heap_on_cmd, create_comp_pso, create_live_resource_heap,
    create_queue_alloc_cmd, setup_module, submit_list_live, write_cbv_live,
};
use crate::uma_mirror::{UmaStagingView, snapshot_uma_staging};

fn buffer_handle(raw: u64) -> BufferHandle {
    let Some(nz) = NonZeroU64::new(raw) else {
        panic!("non-zero buffer handle required");
    };
    BufferHandle::new(nz)
}

fn make_mock_device() -> (MockGpuHandle, Arc<dyn GraphicsDevice>) {
    let state = MockGpuHandle::new();
    let backend = MockGraphicsBackend {
        state: state.clone(),
    };
    let request = DeviceOpenRequest {
        preferred_device_uuid: None,
        enable_presentation: false,
        run_pipeline_cache_probe: false,
    };
    let dev = backend
        .open_device(&request)
        .unwrap_or_else(|err| panic!("mock open_device failed: {err:?}"));
    (state, dev)
}

pub(crate) fn make_resource_heap(dev_handle: u64, num_descriptors: u32) -> DescriptorHeapState {
    DescriptorHeapState {
        meta: ObjectMeta::default(),
        device_handle: dev_handle,
        desc: D3D12DescriptorHeapDesc {
            heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 1,
        },
        cpu_start: 0x1000_0000,
        cpu_end: 0x1000_0000 + u64::from(num_descriptors) * 32,
        gpu_start: 0x2000_0000,
        host_alloc: None,
        gpu_device: None,
        gpu_sampler_heap_set: None,
        synced_samplers: Vec::new(),
        gpu_resource_heap_set: None,
        synced_resources: HashMap::new(),
        buffer_to_synced_slots: HashMap::new(),
        image_to_synced_slots: HashMap::new(),
        raw_heap_shadow: Vec::new(),
        decoded_guest_slots: HashMap::new(),
        explicit_null_slots: HashSet::new(),
        uav_image_slots: HashMap::new(),
        buffer_slots: HashMap::new(),
        uncovered_raw_uma_slots: HashSet::new(),
        pending_uma_image_resources: HashSet::new(),
        dirty_resource_slots: HashSet::new(),
        pending_unmaterialized_slots: HashSet::new(),
        unresolved_guest_slots: HashSet::new(),
        synced_views_generation: None,
        raw_heap_shadow_initialized: false,
        raw_heap_wp_epoch: None,
        last_unresolved_retry_va_gen: 0,
    }
}

pub(crate) fn make_dispatch_op(
    digest: ContentDigest,
    variant: DrawVariantKey,
    heap_handle: u64,
) -> RecordedCmdOp {
    RecordedCmdOp::Dispatch(Box::new(RecordedDispatchState {
        pipeline_digest: digest,
        variant,
        pso_root_layout: None,
        root_constants: Vec::new(),
        root_constant_overlay: BundleRootConstantOverlay::default(),
        root_views: Vec::new(),
        root_tables: Vec::new(),
        root_signature: None,
        bound_sampler_heap: None,
        bound_resource_heap: Some(heap_handle),
        group_x: 1,
        group_y: 1,
        group_z: 1,
        use_thread_dimensions: false,
    }))
}

fn new_guest_buf(len: usize) -> GuestBuffer {
    GuestBuffer::new_zeroed(len).unwrap_or_else(|err| panic!("guest buffer alloc failed: {err}"))
}

fn new_page_aligned_guest_buf(pages: usize) -> (GuestBuffer, u64, usize) {
    let page_bytes = usize::try_from(BUFFER_SYNC_PAGE_SIZE).unwrap_or(4096);
    let buf = new_guest_buf((pages + 1) * page_bytes);
    let aligned_va = buf
        .addr()
        .checked_next_multiple_of(BUFFER_SYNC_PAGE_SIZE)
        .unwrap_or_else(|| panic!("aligned va overflow"));
    let aligned_off = usize::try_from(aligned_va - buf.addr())
        .unwrap_or_else(|err| panic!("aligned offset overflow: {err}"));
    (buf, aligned_va, aligned_off)
}

#[test]
fn pool_resolve_and_overlaps_boundary_checks() {
    let mut pool = RawUmaHeapBufferPool::default();
    let (b1, b2, b3) = (buffer_handle(1), buffer_handle(2), buffer_handle(3));
    let span = |base_va, byte_size, buffer| RawUmaHeapSpan {
        base_va,
        byte_size,
        buffer,
    };

    assert!(pool.try_insert(span(0x10_000, 0x4000, b1)));
    assert!(pool.try_insert(span(0x20_000, 0x2000, b2)));
    assert!(!pool.try_insert(span(0x11_000, 0x2000, b3)));
    assert!(pool.try_insert(RawUmaHeapSpan {
        base_va: 0x13_000,
        byte_size: 0x2000,
        buffer: b3,
    }));
    assert_eq!(pool.resolve(0x13_500, 0x1000), Some((b3, 0x500)));
    assert_eq!(pool.resolve(0x13_FFF, 2), Some((b3, 0xFFF)));
    assert!(!pool.try_insert(RawUmaHeapSpan {
        base_va: 0x10_100,
        byte_size: 0x1000,
        buffer: b3,
    }));
    assert!(!pool.try_insert(RawUmaHeapSpan {
        base_va: 0,
        byte_size: 0x1000,
        buffer: b3,
    }));

    assert_eq!(pool.resolve(0x10_000, 0x4000), Some((b1, 0)));
    assert_eq!(pool.resolve(0x10_123, 0x200), Some((b1, 0x123)));
    assert_eq!(pool.resolve(0x13_FFF, 1), Some((b1, 0x3FFF)));
    assert_eq!(pool.resolve(0x14_FFF, 2), None);
    assert_eq!(pool.resolve(0x15_000, 1), None);
    assert_eq!(pool.resolve(0x0F_FFF, 0x100), None);
    assert_eq!(pool.resolve(0x20_000, 0x2000), Some((b2, 0)));
    assert_eq!(pool.resolve(0x20_000, 0), None);
    assert_eq!(pool.resolve(u64::MAX - 10, 20), None);

    assert!(!pool.overlaps_any(0x0E_000, 0x10_000));
    assert!(!pool.overlaps_any(0x14_000, 0x20_000));
    assert!(!pool.overlaps_any(0x22_000, 0x24_000));
    assert!(pool.overlaps_any(0x0F_000, 0x11_000));
    assert!(pool.overlaps_any(0x13_000, 0x15_000));
    assert!(pool.overlaps_any(0x00_000, 0x30_000));
}

#[test]
fn coalesce_aligns_splits_budget_preserves_oversized_and_skips_existing_overlap() {
    assert_eq!(
        align_slice_to_pages(0x10_100, 256),
        Some((0x10_000, 0x11_000))
    );
    assert_eq!(
        align_slice_to_pages(0x10_F00, 512),
        Some((0x10_000, 0x12_000))
    );
    assert_eq!(
        align_slice_to_pages(0x10_000, 4096),
        Some((0x10_000, 0x11_000))
    );
    assert_eq!(align_slice_to_pages(0x500, 64), None);

    let existing = vec![(0x30_000, 0x32_000)];
    let mut ranges = vec![
        (0x10_000, 0x11_000),
        (0x11_000, 0x12_000),
        (0x12_000, 0x13_000),
        (0x13_000, 0x14_000),
        (0x2F_000, 0x31_000),
        (0x40_000, 0x45_000),
        (0x41_000, 0x42_000),
        (0x45_000, 0x46_000),
    ];
    let planned = coalesce_page_spans(&mut ranges, &existing, 0x2000, 0x10_0000);
    assert_eq!(
        planned,
        vec![
            (0x10_000, 0x2000),
            (0x12_000, 0x2000),
            (0x40_000, 0x5000),
            (0x45_000, 0x1000),
        ]
    );
}

#[test]
fn dirty_page_sync_commits_digests_and_uploads_only_modified_page() {
    let (_, gpu_dev) = make_mock_device();
    let (guest_mem, base_va, base_off) = new_page_aligned_guest_buf(4);
    assert!(guest_mem.write_at(base_off, &[0x11u8; 4 * 4096]));
    let span_size = 4 * BUFFER_SYNC_PAGE_SIZE;

    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    let span_buf = buffer_handle(77);
    let digest = ContentDigest::from_bytes([0xAA; 32]);
    let variant = DrawVariantKey::default();
    let mut dev = DeviceState::new(Some(Arc::clone(&gpu_dev)), None);
    dev.resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);
    tables.devices.extend([(dev_handle, dev)]);
    tables
        .descriptor_heaps
        .extend([(heap_handle, make_resource_heap(dev_handle, 8))]);

    let redundant = commit_raw_uma_heap_spans_on_tables(
        &mut tables,
        dev_handle,
        vec![RawUmaHeapSpan {
            base_va,
            byte_size: span_size,
            buffer: span_buf,
        }],
    );
    assert_eq!(redundant, Vec::new());

    let ops = [make_dispatch_op(digest, variant, heap_handle)];
    let mut desc_cache = DescriptorTableCache::new(&tables, dev_handle);
    let snap1 = snapshot_source_flushes(&tables, dev_handle, &ops, true, &mut desc_cache)
        .unwrap_or_else(|err| panic!("first snapshot_source_flushes failed: {err:?}"));
    let resolved1 = resolve_source_flushes(&snap1, None)
        .unwrap_or_else(|err| panic!("first resolve_source_flushes failed: {err:?}"));
    assert_eq!(resolved1.flushes.len(), 1);
    assert_eq!(resolved1.flushes[0].1, span_buf);
    assert_eq!(resolved1.flushes[0].2, 0);
    assert_eq!(
        u64::try_from(resolved1.flushes[0].3.len()).unwrap_or(0),
        span_size
    );
    commit_uma_buffer_digests(&mut tables, dev_handle, &resolved1.digest_commits);

    let snap2 = snapshot_source_flushes(&tables, dev_handle, &ops, true, &mut desc_cache)
        .unwrap_or_else(|err| panic!("second snapshot_source_flushes failed: {err:?}"));
    let resolved2 = resolve_source_flushes(&snap2, None)
        .unwrap_or_else(|err| panic!("second resolve_source_flushes failed: {err:?}"));
    assert!(resolved2.flushes.is_empty());
    assert!(resolved2.digest_commits.is_empty());

    let mod_rel = usize::try_from(2 * BUFFER_SYNC_PAGE_SIZE).unwrap_or(0);
    assert!(guest_mem.write_at(base_off + mod_rel + 17, &[0xFEu8]));
    let expected_page_idx = 2u64;

    let snap3 = snapshot_source_flushes(&tables, dev_handle, &ops, true, &mut desc_cache)
        .unwrap_or_else(|err| panic!("third snapshot_source_flushes failed: {err:?}"));
    let resolved3 = resolve_source_flushes(&snap3, None)
        .unwrap_or_else(|err| panic!("third resolve_source_flushes failed: {err:?}"));
    assert_eq!(resolved3.flushes.len(), 1);
    assert_eq!(resolved3.flushes[0].1, span_buf);
    assert_eq!(
        resolved3.flushes[0].2,
        expected_page_idx * BUFFER_SYNC_PAGE_SIZE
    );
    assert_eq!(resolved3.flushes[0].3.len(), 4096);
    assert_eq!(resolved3.digest_commits.len(), 1);
    assert_eq!(resolved3.digest_commits[0].page_idx, expected_page_idx);
}

fn setup_covered_and_uncovered_heap_tables(
    dev_handle: u64,
    heap_handle: u64,
    covered_va: u64,
    uncovered_va: u64,
    digest: ContentDigest,
    variant: &DrawVariantKey,
) -> ObjectTables {
    let (_, gpu_dev) = make_mock_device();
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let mut dev = DeviceState::new(Some(gpu_dev), None);
    dev.resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);
    tables.devices.extend([(dev_handle, dev)]);

    let mut heap = make_resource_heap(dev_handle, 8);
    heap.decoded_guest_slots.extend([
        (
            0,
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: covered_va,
                size: 256,
                stride: 16,
            },
        ),
        (
            1,
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: uncovered_va,
                size: 128,
                stride: 8,
            },
        ),
    ]);
    heap.uncovered_raw_uma_slots.extend([0, 1]);
    tables.descriptor_heaps.extend([(heap_handle, heap)]);
    tables
}

#[test]
fn covered_slots_skipped_in_uma_staging_snapshot_and_resource_heap_diff() {
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    let span_buf = buffer_handle(10);
    let staging_buf = buffer_handle(20);
    let digest = ContentDigest::from_bytes([0xBB; 32]);
    let variant = DrawVariantKey::default();
    let covered_va = 0x50_200u64;
    let uncovered_va = 0x90_100u64;
    let mut tables = setup_covered_and_uncovered_heap_tables(
        dev_handle,
        heap_handle,
        covered_va,
        uncovered_va,
        digest,
        &variant,
    );

    let redundant = commit_raw_uma_heap_spans_on_tables(
        &mut tables,
        dev_handle,
        vec![
            RawUmaHeapSpan {
                base_va: 0x50_000,
                byte_size: 0x2000,
                buffer: span_buf,
            },
            RawUmaHeapSpan {
                base_va: 0x51_000,
                byte_size: 0x1000,
                buffer: buffer_handle(99),
            },
        ],
    );
    assert_eq!(redundant, vec![buffer_handle(99)]);
    if let Some(h) = tables.descriptor_heaps.get(&heap_handle) {
        assert!(h.dirty_resource_slots.contains(&0));
        assert!(!h.dirty_resource_slots.contains(&1));
    }

    let ops = [make_dispatch_op(digest, variant, heap_handle)];
    let services = D3D12XServices::new();
    let mut desc_cache = DescriptorTableCache::new(&tables, dev_handle);
    let snap = snapshot_uma_staging(&services, &tables, dev_handle, &ops, true, &mut desc_cache)
        .unwrap_or_else(|err| panic!("snapshot_uma_staging failed: {err:?}"));
    let Some(uma_snap) = snap else {
        panic!("expected uncovered raw UMA slot to produce uma_staging snapshot");
    };
    let staging_offsets = HashMap::from([((uncovered_va, 128), 64u64)]);
    let empty_roots = HashMap::new();
    let empty_rects = HashMap::new();
    let uma_view = UmaStagingView {
        buffer: staging_buf,
        offsets: &staging_offsets,
        root_view_offsets: &empty_roots,
        rectlist_draws: &empty_rects,
    };

    if let Some(h) = tables.descriptor_heaps.get_mut(&heap_handle) {
        h.dirty_resource_slots.clear();
        h.synced_resources.extend([(
            0,
            ResourceHeapSlot::Buffer {
                buffer: span_buf,
                offset: 0x200,
                range: 256,
                stride: 16,
            },
        )]);
    }
    let Some(heap_ref) = tables.descriptor_heaps.get(&heap_handle) else {
        panic!("missing descriptor heap");
    };
    let (updates, still_pending) =
        collect_resource_heap_diff(&tables, dev_handle, heap_ref, 8, Some(uma_view));
    assert!(still_pending.is_empty());
    assert_eq!(
        updates,
        vec![ResourceHeapUpdate {
            index: 1,
            slot: ResourceHeapSlot::Buffer {
                buffer: staging_buf,
                offset: 64,
                range: 128,
                stride: 8,
            },
        }]
    );

    if let Some(h) = tables.descriptor_heaps.get_mut(&heap_handle) {
        h.uncovered_raw_uma_slots.retain(|&idx| idx != 1);
    }
    let covered_only =
        snapshot_uma_staging(&services, &tables, dev_handle, &ops, true, &mut desc_cache)
            .unwrap_or_else(|err| panic!("covered-only snapshot_uma_staging failed: {err:?}"));
    assert!(covered_only.is_none());
    drop(uma_snap);

    if let Some(dev_mut) = tables.devices.get_mut(&dev_handle) {
        dev_mut.destroy_uma_staging();
        assert!(dev_mut.raw_uma_heap_buffers.is_empty());
        assert!(!dev_mut.buffer_refcounts.contains_key(&span_buf));
        assert!(!dev_mut.buffer_sync.contains_key(&span_buf));
    }
}

#[test]
fn live_resource_heap_raw_uma_uses_persistent_span_with_dirty_page_sync_and_clean_teardown() {
    let (module, mock, dev) = setup_module();
    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let (raw_mem, raw_va, raw_off) = new_page_aligned_guest_buf(3);
    assert!(raw_mem.write_at(raw_off, &[0x42u8; 3 * 4096]));
    write_cbv_live(&module, dev, raw_va, 4096, heap_cpu);
    write_cbv_live(&module, dev, raw_va + 4096, 4096, heap_cpu + 32);

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    submit_list_live(&module, queue, cmd);
    let snap1 = mock.snapshot();
    assert_eq!(snap1.created_buffers, 1);
    assert_eq!(snap1.resource_heap_updates.len(), 1);
    assert_eq!(snap1.resource_heap_updates[0].1.len(), 2);
    let uploads_after_first = snap1.uploads.len();
    assert_eq!(uploads_after_first, 1);

    mock.set_completed_point(1);
    submit_list_live(&module, queue, cmd);
    let snap2 = mock.snapshot();
    assert_eq!(snap2.created_buffers, 1);
    assert_eq!(snap2.resource_heap_updates.len(), 1);
    assert_eq!(snap2.uploads.len(), uploads_after_first);

    mock.set_completed_point(2);
    assert!(raw_mem.write_at(raw_off + 4096 + 64, &[0x99u8]));
    submit_list_live(&module, queue, cmd);
    let snap3 = mock.snapshot();
    assert_eq!(snap3.created_buffers, 1);
    assert_eq!(snap3.resource_heap_updates.len(), 1);
    assert_eq!(snap3.uploads.len(), uploads_after_first + 1);
    assert_eq!(snap3.uploads[uploads_after_first].2.len(), 4096);

    for obj in [cmd, alloc, queue, pso, res_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    let final_snap = mock.snapshot();
    assert_eq!(final_snap.created_buffers, final_snap.destroyed_buffers);
}
