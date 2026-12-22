// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::sync::Arc;

use uvr_gfx_core::{ContentDigest, DrawVariantKey, ResourceHeapSlot, ResourceHeapUpdate};
use uvr_runtime_core::{ComDispatcher, PhysicalPageStore, PhysicalPageStoreConsumer};

use super::{buffer_handle, make_dispatch_op, make_mock_device, make_resource_heap, new_guest_buf};
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_LEN, BUFFER_SYNC_PAGE_SIZE};
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::fast_views::FastTableViews;
use crate::parallel_work::worker_count;
use crate::raw_uma_heap_buffers::{
    RawUmaHeapBufferPool, RawUmaHeapSpan, UncoveredHeapStaging, coalesce_page_spans,
    commit_raw_uma_heap_spans_on_tables, intervals_overlap_any,
    prepare_raw_uma_heap_spans_on_tables, raw_uma_span_limits,
};
use crate::resource_heap_sync::collect_resource_heap_diff;
use crate::state::{CbvSrvUavDescriptor, DeviceState, ObjectTables};
use crate::state_services::D3D12XServices;
use crate::tests::render_present_tests::ok_slot;
use crate::tests_resource_heap_sync::{
    HEAP_MARKER, bind_heap_on_cmd, create_comp_pso, create_live_resource_heap,
    create_queue_alloc_cmd, setup_module, submit_list_live, write_cbv_live,
};
use crate::tests_uma_dirty_track::CountingLivePageStore;
use crate::uma_mirror::{UmaStagingView, snapshot_uma_staging};

#[test]
fn overlapping_slices_stay_within_max_span_bytes_and_single_large_slice_stays_intact() {
    let max_span_bytes = 0x3000u64;
    let max_buffer_size = 0x10_0000u64;
    let mut ranges = vec![
        (0x10_000, 0x12_000),
        (0x11_000, 0x13_000),
        (0x12_000, 0x14_000),
        (0x13_000, 0x15_000),
        (0x40_000, 0x46_000),
        (0x41_000, 0x43_000),
        (0x45_000, 0x47_000),
        (0x60_000, 0x61_000),
        (0x60_000, 0x65_000),
        (0x200_000, 0x301_000),
    ];
    let planned = coalesce_page_spans(&mut ranges, &[], max_span_bytes, max_buffer_size);
    assert_eq!(
        planned,
        vec![
            (0x10_000, 0x3000),
            (0x12_000, 0x3000),
            (0x40_000, 0x6000),
            (0x45_000, 0x2000),
            (0x60_000, 0x5000),
        ]
    );
}

#[test]
fn existing_intervals_includes_and_coalesces_extra_spans() {
    let mut pool = RawUmaHeapBufferPool::default();
    let span = |base_va, byte_size, raw| RawUmaHeapSpan {
        base_va,
        byte_size,
        buffer: buffer_handle(raw),
    };
    assert!(pool.try_insert(span(0x10_000, 0x4000, 1)));
    assert!(pool.try_insert(span(0x13_000, 0x3000, 2)));
    assert!(pool.try_insert(span(0x12_000, 0x6000, 3)));
    assert!(pool.try_insert(span(0x30_000, 0x2000, 4)));
    assert!(pool.try_insert(span(0x2F_000, 0x3000, 5)));

    let existing = pool.existing_intervals();
    assert_eq!(existing, vec![(0x10_000, 0x18_000), (0x2F_000, 0x32_000)]);
    assert!(intervals_overlap_any(&existing, 0x16_000, 0x19_000));
    assert!(intervals_overlap_any(&existing, 0x2E_000, 0x30_000));
    assert!(!intervals_overlap_any(&existing, 0x18_000, 0x2F_000));
}

#[test]
fn oversized_and_unalignable_raw_uma_slots_are_skipped_without_snapshot() {
    let (_, gpu_dev) = make_mock_device();
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    let digest = ContentDigest::from_bytes([0xCC; 32]);
    let variant = DrawVariantKey::default();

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
                gpu_va: 0x10_0000,
                size: 69u64 << 40,
                stride: 16,
            },
        ),
        (
            1,
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: u64::MAX - 0x800,
                size: 0x1000,
                stride: 16,
            },
        ),
        (
            2,
            CbvSrvUavDescriptor::RawUmaBuffer {
                gpu_va: 0x200,
                size: 64,
                stride: 16,
            },
        ),
    ]);
    heap.uncovered_raw_uma_slots.extend([0, 1, 2]);
    tables.descriptor_heaps.extend([(heap_handle, heap)]);

    let ops = [make_dispatch_op(digest, variant, heap_handle)];
    assert!(prepare_raw_uma_heap_spans_on_tables(&tables, dev_handle, &ops).is_none());

    let services = D3D12XServices::new();
    let mut desc_cache = DescriptorTableCache::new(&tables, dev_handle);
    let staging = snapshot_uma_staging(
        &services,
        &tables,
        dev_handle,
        &ops,
        true,
        UncoveredHeapStaging::Collect,
        &mut desc_cache,
    )
    .unwrap_or_else(|err| panic!("snapshot_uma_staging failed: {err:?}"));
    assert!(staging.is_none());

    let (module, mock, dev_obj) = setup_module();
    let base_va = 0x0000_2400_0000_0000u64;
    let store = Arc::new(CountingLivePageStore::new(
        base_va,
        vec![0x55u8; 2 * BUFFER_SYNC_PAGE_LEN],
    ));
    store.set_mapped_ranges(vec![(base_va, base_va + 2 * BUFFER_SYNC_PAGE_SIZE)]);
    module.attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev_obj, 8, &heap_mem);
    write_cbv_live(&module, dev_obj, base_va, u32::MAX, heap_cpu);

    let pso = create_comp_pso(&module, dev_obj, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev_obj, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    submit_list_live(&module, queue, cmd);
    assert_eq!(mock.snapshot().created_buffers, 0);
    assert_eq!(store.snapshot_calls(), 0);
    assert_eq!(store.counts().0, 0);

    for obj in [cmd, alloc, queue, pso, res_heap, dev_obj] {
        module.release_com(obj.iface_id, obj.handle);
    }
    let final_snap = mock.snapshot();
    assert_eq!(final_snap.created_buffers, final_snap.destroyed_buffers);
}

#[test]
fn small_batch_raw_uma_heap_materialization_probes_endpoints_without_snapshot() {
    let (module, mock, dev) = setup_module();
    let base_va = 0x0000_2500_0000_0000u64;
    let store = Arc::new(CountingLivePageStore::new(
        base_va,
        vec![0x33u8; 4 * BUFFER_SYNC_PAGE_LEN],
    ));
    store.set_mapped_ranges(vec![(base_va, base_va + 4 * BUFFER_SYNC_PAGE_SIZE)]);
    module.attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let heap_mem = new_guest_buf(8 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);
    write_cbv_live(&module, dev, base_va, 4096, heap_cpu);
    write_cbv_live(
        &module,
        dev,
        base_va + BUFFER_SYNC_PAGE_SIZE,
        4096,
        heap_cpu + 32,
    );
    write_cbv_live(
        &module,
        dev,
        base_va + 64 * BUFFER_SYNC_PAGE_SIZE,
        4096,
        heap_cpu + 64,
    );

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    submit_list_live(&module, queue, cmd);
    assert_eq!(mock.snapshot().created_buffers, 1);
    assert_eq!(store.snapshot_calls(), 0);
    assert!(store.counts().0 > 0);

    mock.set_completed_point(1);
    submit_list_live(&module, queue, cmd);
    assert_eq!(mock.snapshot().created_buffers, 1);
    assert_eq!(store.snapshot_calls(), 0);

    for obj in [cmd, alloc, queue, pso, res_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    let final_snap = mock.snapshot();
    assert_eq!(final_snap.created_buffers, final_snap.destroyed_buffers);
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

fn collect_staging_snapshot(
    services: &D3D12XServices,
    tables: &ObjectTables,
    dev_handle: u64,
    ops: &[crate::state::RecordedCmdOp],
    desc_cache: &mut DescriptorTableCache,
) -> Option<crate::uma_mirror::UmaStagingSnapshot> {
    snapshot_uma_staging(
        services,
        tables,
        dev_handle,
        ops,
        true,
        UncoveredHeapStaging::Collect,
        desc_cache,
    )
    .unwrap_or_else(|err| panic!("snapshot_uma_staging failed: {err:?}"))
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
    let Some(uma_snap) =
        collect_staging_snapshot(&services, &tables, dev_handle, &ops, &mut desc_cache)
    else {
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
    assert!(
        collect_staging_snapshot(&services, &tables, dev_handle, &ops, &mut desc_cache).is_none()
    );
    drop(uma_snap);

    if let Some(dev_mut) = tables.devices.get_mut(&dev_handle) {
        dev_mut.destroy_uma_staging();
        assert!(dev_mut.raw_uma_heap_buffers.is_empty());
        assert!(!dev_mut.buffer_refcounts.contains_key(&span_buf));
        assert!(!dev_mut.buffer_sync.contains_key(&span_buf));
    }
}

#[test]
fn exact_byte_slice_near_max_buffer_size_stays_in_staging_when_page_span_overflows() {
    let (_, gpu_dev) = make_mock_device();
    let (_, max_buffer_size) = raw_uma_span_limits(gpu_dev.capabilities());
    let dev_handle = 1u64;
    let heap_handle = 2u64;
    let digest = ContentDigest::from_bytes([0xDD; 32]);
    let variant = DrawVariantKey::default();

    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let mut dev = DeviceState::new(Some(gpu_dev), None);
    dev.resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);
    tables.devices.extend([(dev_handle, dev)]);

    let mut heap = make_resource_heap(dev_handle, 4);
    heap.decoded_guest_slots.extend([(
        0,
        CbvSrvUavDescriptor::RawUmaBuffer {
            gpu_va: 0x10_100,
            size: max_buffer_size,
            stride: 16,
        },
    )]);
    heap.uncovered_raw_uma_slots.extend([0]);
    tables.descriptor_heaps.extend([(heap_handle, heap)]);

    let ops = [make_dispatch_op(digest, variant, heap_handle)];
    assert!(prepare_raw_uma_heap_spans_on_tables(&tables, dev_handle, &ops).is_none());

    let services = D3D12XServices::new();
    let mut desc_cache = DescriptorTableCache::new(&tables, dev_handle);
    let staging = snapshot_uma_staging(
        &services,
        &tables,
        dev_handle,
        &ops,
        true,
        UncoveredHeapStaging::Collect,
        &mut desc_cache,
    )
    .unwrap_or_else(|err| panic!("snapshot_uma_staging failed: {err:?}"));
    assert!(staging.is_some());
}

#[test]
fn dead_unreadable_resource_heap_slots_are_not_reprobed_in_staging_after_materialize() {
    let (module, mock, dev) = setup_module();
    let base_va = 0x0000_2600_0000_0000u64;
    let store = Arc::new(CountingLivePageStore::new(base_va, Vec::new()));
    store.set_mapped_ranges(Vec::new());
    module.attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let slot_count = worker_count().get().saturating_mul(2).max(64) + 16;
    let slot_count_u32 = u32::try_from(slot_count).unwrap_or(128);
    let heap_mem = new_guest_buf(slot_count * 32);
    let (res_heap, heap_cpu, _) =
        create_live_resource_heap(&module, dev, slot_count_u32, &heap_mem);
    for idx in 0..slot_count {
        let idx_u64 = u64::try_from(idx).unwrap_or(0);
        write_cbv_live(
            &module,
            dev,
            base_va + (idx_u64 + 1) * BUFFER_SYNC_PAGE_SIZE,
            256,
            heap_cpu + idx_u64 * 32,
        );
    }

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    submit_list_live(&module, queue, cmd);
    assert_eq!(mock.snapshot().created_buffers, 0);
    assert_eq!(store.snapshot_calls(), 1);

    for obj in [cmd, alloc, queue, pso, res_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    let final_snap = mock.snapshot();
    assert_eq!(final_snap.created_buffers, final_snap.destroyed_buffers);
}
