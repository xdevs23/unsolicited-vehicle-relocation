// SPDX-License-Identifier: MIT

#[path = "tests_raw_uma_heap_spans.rs"]
mod spans_tests;

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_gfx_core::{
    BufferHandle, ContentDigest, DeviceOpenRequest, DrawVariantKey, GraphicsBackend, GraphicsDevice,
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
    RawUmaHeapBufferPool, RawUmaHeapSpan, RawUmaHeapSpanCommit,
    commit_raw_uma_heap_spans_on_tables, plan_raw_uma_heap_spans,
};
use crate::state::{
    BundleRootConstantOverlay, DescriptorHeapState, DeviceState, ObjectMeta, ObjectTables,
    RecordedCmdOp, RecordedDispatchState,
};
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
use crate::tests::render_present_tests::ok_slot;
use crate::tests_live_uma_fixture::with_readability;
use crate::tests_resource_heap_sync::{
    HEAP_MARKER, bind_heap_on_cmd, create_comp_pso, create_live_resource_heap,
    create_queue_alloc_cmd, setup_module, submit_list_live, write_cbv_live,
};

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
        pending_storage_companion_slots: HashSet::new(),
        uav_buffer_slots: HashSet::new(),
        buffer_slots: HashMap::new(),
        uncovered_raw_uma_slots: HashSet::new(),
        pending_uma_image_resources: HashSet::new(),
        dirty_resource_slots: HashSet::new(),
        pending_unmaterialized_slots: HashSet::new(),
        unresolved_guest_slots: HashSet::new(),
        imperfect_tsharp_slots: HashMap::new(),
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

    assert!(pool.try_insert_with_kind(span(0x10_000, 0x4000, b1), true));
    assert!(pool.try_insert_with_kind(span(0x20_000, 0x2000, b2), true));
    assert!(!pool.try_insert_with_kind(span(0x11_000, 0x2000, b3), true));
    assert!(pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: 0x13_000,
            byte_size: 0x2000,
            buffer: b3,
        },
        true,
    ));
    assert_eq!(pool.resolve(0x13_500, 0x1000), Some((b3, 0x500)));
    assert_eq!(pool.resolve(0x13_FFF, 2), Some((b3, 0xFFF)));
    assert!(!pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: 0x10_100,
            byte_size: 0x1000,
            buffer: b3,
        },
        true,
    ));
    assert!(!pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: 0,
            byte_size: 0x1000,
            buffer: b3,
        },
        true,
    ));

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
fn plan_raw_uma_heap_spans_covers_slices_overlapping_overflow_straddlers() {
    let existing = vec![(0x1_b000, 0x1_c000)];
    let readable = vec![(0x2000, 0x5000), (0x4000, 0x1_b000), (0x1_a000, 0x1_c000)];
    let planned = plan_raw_uma_heap_spans(readable.clone(), &existing, 0x1_0000, 0x0010_0000);
    assert_eq!(
        planned,
        vec![(0x2000, 0x3000), (0x4000, 0x1_7000), (0x1_a000, 0x2000)]
    );

    let mut pool = RawUmaHeapBufferPool::default();
    assert!(pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: 0x1_b000,
            byte_size: 0x1000,
            buffer: buffer_handle(1),
        },
        true,
    ));
    for (idx, &(base_va, byte_size)) in planned.iter().enumerate() {
        let id = u64::try_from(idx + 2).unwrap_or(2);
        assert!(pool.try_insert_with_kind(
            RawUmaHeapSpan {
                base_va,
                byte_size,
                buffer: buffer_handle(id),
            },
            true,
        ));
    }
    for (s, e) in readable {
        assert!(pool.resolve(s, e - s).is_some());
    }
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
        RawUmaHeapSpanCommit {
            spans: vec![(
                RawUmaHeapSpan {
                    base_va,
                    byte_size: span_size,
                    buffer: span_buf,
                },
                true,
            )],
            evict_bound_cap: None,
        },
    );
    assert_eq!(redundant, Vec::new());

    let ops = [make_dispatch_op(digest, variant, heap_handle)];
    let mut desc_cache = DescriptorTableCache::new(&tables, dev_handle);
    let snap1 = snapshot_source_flushes(
        &tables,
        dev_handle,
        &ops,
        true,
        &crate::raw_uma_bindings::PooledRawUmaBindings::default(),
        &mut desc_cache,
        None,
    )
    .unwrap_or_else(|err| panic!("first snapshot_source_flushes failed: {err:?}"));
    let resolved1 = with_readability(None, |map| resolve_source_flushes(&snap1, map))
        .unwrap_or_else(|err| panic!("first resolve_source_flushes failed: {err:?}"));
    assert_eq!(resolved1.flushes.len(), 1);
    assert_eq!(resolved1.flushes[0].1, span_buf);
    assert_eq!(resolved1.flushes[0].2, 0);
    assert_eq!(
        u64::try_from(resolved1.flushes[0].3.len()).unwrap_or(0),
        span_size
    );
    commit_uma_buffer_digests(&mut tables, dev_handle, &resolved1.digest_commits);

    let snap2 = snapshot_source_flushes(
        &tables,
        dev_handle,
        &ops,
        true,
        &crate::raw_uma_bindings::PooledRawUmaBindings::default(),
        &mut desc_cache,
        None,
    )
    .unwrap_or_else(|err| panic!("second snapshot_source_flushes failed: {err:?}"));
    let resolved2 = with_readability(None, |map| resolve_source_flushes(&snap2, map))
        .unwrap_or_else(|err| panic!("second resolve_source_flushes failed: {err:?}"));
    assert!(resolved2.flushes.is_empty());
    assert!(resolved2.digest_commits.is_empty());

    let mod_rel = usize::try_from(2 * BUFFER_SYNC_PAGE_SIZE).unwrap_or(0);
    assert!(guest_mem.write_at(base_off + mod_rel + 17, &[0xFEu8]));
    let expected_page_idx = 2u64;

    let snap3 = snapshot_source_flushes(
        &tables,
        dev_handle,
        &ops,
        true,
        &crate::raw_uma_bindings::PooledRawUmaBindings::default(),
        &mut desc_cache,
        None,
    )
    .unwrap_or_else(|err| panic!("third snapshot_source_flushes failed: {err:?}"));
    let resolved3 = with_readability(None, |map| resolve_source_flushes(&snap3, map))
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

#[test]
fn plan_raw_uma_heap_spans_eliminates_duplicate_overlapping_spans_and_extra_span_duplicates() {
    let existing = vec![(0x10_000, 0x14_000)];
    let readable = vec![
        (0x13_000, 0x20_000),
        (0x15_000, 0x18_000),
        (0x18_000, 0x24_000),
        (0x30_000, 0x34_000),
    ];
    let mut planned = plan_raw_uma_heap_spans(readable, &existing, 0x40_000, 0x100_000);
    planned.sort_unstable();
    assert_eq!(planned, vec![(0x13_000, 0x11_000), (0x30_000, 0x4000)]);

    let mut pool = RawUmaHeapBufferPool::default();
    assert!(pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: 0x10_000,
            byte_size: 0x4000,
            buffer: buffer_handle(1),
        },
        true,
    ));
    assert!(pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: 0x13_000,
            byte_size: 0x11_000,
            buffer: buffer_handle(2),
        },
        true,
    ));
    assert!(!pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: 0x15_000,
            byte_size: 0x3000,
            buffer: buffer_handle(3),
        },
        true,
    ));
}

#[test]
fn copy_memory_flushes_raw_uma_heap_source_without_bound_resource_heap() {
    let (module, mock, dev) = setup_module();
    let heap_mem = new_guest_buf(4 * 32);
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 4, &heap_mem);
    let (raw_mem, raw_va, raw_off) = new_page_aligned_guest_buf(2);
    assert!(raw_mem.write_at(raw_off, &[0x41u8; 4096]));
    write_cbv_live(&module, dev, raw_va, 4096, heap_cpu);

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);
    submit_list_live(&module, queue, cmd);

    let dst_mem = new_guest_buf(4096);
    let dst_desc = crate::abi::D3D12ResourceDesc {
        dimension: crate::abi::D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 4096,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: crate::abi::DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..crate::abi::D3D12ResourceDesc::default()
    };
    let mut out = 0u64;
    let dst_res = crate::tests::create_com_obj(
        &module,
        dev,
        133,
        &[
            dst_mem.addr(),
            crate::tests::ptr_u64(&raw const dst_desc),
            0,
            0,
            0,
            crate::tests::ptr_u64(&raw mut out),
        ],
    );

    let uploads_before = mock.snapshot().uploads.len();
    assert!(raw_mem.write_at(raw_off, &[0x7Cu8; 64]));
    let alloc_p = crate::tests::make_proxy(
        uvr_bridge_abi::ComInterfaceId::D3D12CommandAllocator,
        alloc.handle,
    );
    let alloc_ptr = crate::tests::ptr_u64(&raw const alloc_p);
    ok_slot(&module, cmd, 10, &[alloc_ptr, 0]);
    ok_slot(&module, cmd, 62, &[dst_mem.addr(), raw_va, 64, 0]);
    ok_slot(&module, cmd, 9, &[]);
    submit_list_live(&module, queue, cmd);

    let snap = mock.snapshot();
    assert!(
        snap.uploads[uploads_before..]
            .iter()
            .any(|(_, off, data)| *off == 0 && data.starts_with(&[0x7Cu8; 64]))
    );
    for obj in [dst_res, cmd, alloc, queue, pso, res_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    module.shutdown();
}
