// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{
    BufferHandle, ContentDigest, DescriptorResourceRef, DrawVariantKey, RecordedGpuOp,
};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ApiStatus, ComDispatcher, PhysicalPageStore, PhysicalPageStoreConsumer};

use super::{
    BoundRawUmaSlices, PooledRawUmaBindings, ROOT_VIEW_WINDOW_BYTES, TILE_BYTES, buffer_handle,
};
use crate::abi::{D3D12_RESOURCE_DIMENSION_BUFFER, D3D12ResourceDesc, DxgiSampleDesc};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_LEN;
use crate::descriptor_table_cache::DescriptorTableCache;
use crate::fast_views::FastTableViews;
use crate::queue_flush::snapshot_source_flushes;
use crate::queue_page_mappings::{D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw};
use crate::raw_uma_heap_buffers::{
    RawUmaHeapBufferPool, RawUmaHeapSpan, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables,
};
use crate::srv_decode::{
    D3D12_SRV_DIMENSION_BUFFER, D3D12PlacementUavDescRaw, D3D12UnorderedAccessViewDescRaw,
};
use crate::state::{DeviceState, ObjectTables};
use crate::tests::mock_gfx::MockGpuState;
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
use crate::tests_page_mappings::MockPageStore;
use crate::tests_raw_uma_bound_fixture::PageAlignedGuestBuffer;
use crate::tests_raw_uma_heap_buffers::{make_dispatch_op, make_resource_heap};
use crate::tests_resource_heap_sync::write_cbv_live;
use crate::tests_srv_views::{DrawHarness, create_live_cbv_heap, ok_live};

fn write_placed_buffer_uav_live(h: &DrawHarness, gpu_va: u64, byte_size: u64, dest_cpu: u64) {
    let res_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: byte_size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        ..D3D12ResourceDesc::default()
    };
    let uav_desc = D3D12PlacementUavDescRaw {
        gpu_va,
        uav: D3D12UnorderedAccessViewDescRaw {
            format: 0,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            payload_u64: 0,
            payload_w2: u32::try_from(byte_size / 4).unwrap_or(1),
            payload_w3: 4,
            payload_w4: 0,
            payload_w5: 0,
            payload_w6: 0,
            pad0: 0,
        },
    };
    ok_live(
        &h.module,
        h.dev,
        71,
        &[
            ptr_u64(&raw const res_desc),
            ptr_u64(&raw const uav_desc),
            dest_cpu,
        ],
    );
}

fn descriptor_buffer_bindings(snap: &MockGpuState) -> Vec<(u32, BufferHandle, u64, u64)> {
    let Some(writes) = snap.submitted_ops.iter().rev().find_map(|op| match op {
        RecordedGpuOp::BindDescriptors(bind) => Some(&bind.writes),
        _ => None,
    }) else {
        return Vec::new();
    };
    writes
        .iter()
        .filter_map(|write| match write.resource {
            DescriptorResourceRef::Buffer {
                buffer,
                offset,
                range,
            } => Some((write.binding, buffer, offset, range)),
            _ => None,
        })
        .collect()
}

fn submit_cmd(h: &DrawHarness) -> MockGpuState {
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    h.mock.snapshot()
}

fn reset_and_record_draw(h: &DrawHarness, record: impl FnOnce()) {
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, h.alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, h.pso.handle);
    ok_slot(
        &h.module,
        h.cmd,
        10,
        &[ptr_u64(&raw const alloc_p), ptr_u64(&raw const pso_p)],
    );
    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    record();
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
}

#[cfg(target_os = "linux")]
#[test]
fn cpu_rewrite_of_identical_bytes_over_raw_root_and_table_uav_reuploads() {
    let h = DrawHarness::new(b"raw_uav_rewrite_identical_vs");
    let heap_mem = GuestBuffer::new_zeroed(4 * 32)
        .unwrap_or_else(|err| panic!("descriptor heap alloc failed: {err}"));
    let (heap, slots_cpu, table_base) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);
    let memory = PageAlignedGuestBuffer::new(32);
    let init = vec![0x3Au8; 32 * BUFFER_SYNC_PAGE_LEN];
    assert!(memory.write_at(0, &init));
    let table_uav_va = memory.va();
    let root_uav_va = memory.va() + 4 * 4096;
    write_placed_buffer_uav_live(&h, table_uav_va, 4096, slots_cpu);

    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 36, &[0, table_base]);
    ok_slot(&h.module, h.cmd, 46, &[5, root_uav_va]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);

    let first = submit_cmd(&h);
    let uploads_after_first = first.uploads.len();
    assert!(uploads_after_first >= 1);

    let untouched = submit_cmd(&h);
    assert_eq!(untouched.uploads.len(), uploads_after_first);

    assert!(memory.write_at(0, &[0x3Au8; 16]));
    assert!(memory.write_at(4 * BUFFER_SYNC_PAGE_LEN, &[0x3Au8; 16]));
    let rewritten = submit_cmd(&h);
    let new_uploads = &rewritten.uploads[uploads_after_first..];
    let new_bytes: usize = new_uploads.iter().map(|(_, _, data)| data.len()).sum();
    assert_eq!(new_bytes, 2 * BUFFER_SYNC_PAGE_LEN);

    h.module.release_com(heap.iface_id, heap.handle);
    h.release();
}

#[test]
fn overlapping_raw_uav_and_srv_windows_across_tile_boundary_share_one_buffer_handle() {
    let mut pool = RawUmaHeapBufferPool::default();
    let boundary = 0x0000_2C00_0000_0000u64 + TILE_BYTES;
    let va = boundary - 0x8000;
    assert!(pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: va,
            byte_size: ROOT_VIEW_WINDOW_BYTES,
            buffer: buffer_handle(1),
        },
        false,
    ));
    let mut bound = BoundRawUmaSlices::new(256);
    bound.push_descriptor(crate::state::CbvSrvUavDescriptor::RawUmaBuffer {
        gpu_va: va,
        size: ROOT_VIEW_WINDOW_BYTES,
        is_uav: true,
        element: uvr_gfx_core::BufferElement::UNSPECIFIED,
    });
    bound.push_descriptor(crate::state::CbvSrvUavDescriptor::RawUmaBuffer {
        gpu_va: va + 0x8000,
        size: ROOT_VIEW_WINDOW_BYTES,
        is_uav: false,
        element: uvr_gfx_core::BufferElement::UNSPECIFIED,
    });
    assert_eq!(bound.into_uncovered(&mut pool), vec![(va, 0x1_8000)]);

    let mut descs = BTreeSet::from([
        (va, ROOT_VIEW_WINDOW_BYTES),
        (va + 0x8000, ROOT_VIEW_WINDOW_BYTES),
    ]);
    let mut streams = BTreeSet::new();
    let mut roots = BTreeSet::new();
    let unresolved =
        PooledRawUmaBindings::take_from(&pool, 256, &mut descs, &mut streams, &mut roots);
    assert!(unresolved.is_empty());
    assert_eq!(descs.len(), 2);

    assert!(pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: va,
            byte_size: 0x1_8000,
            buffer: buffer_handle(2),
        },
        false,
    ));
    let pooled = PooledRawUmaBindings::take_from(&pool, 256, &mut descs, &mut streams, &mut roots);
    assert!(descs.is_empty());
    assert_eq!(
        pooled.resolve_descriptor(va, ROOT_VIEW_WINDOW_BYTES),
        Some((buffer_handle(2), 0))
    );
    assert_eq!(
        pooled.resolve_descriptor(va + 0x8000, ROOT_VIEW_WINDOW_BYTES),
        Some((buffer_handle(2), 0x8000))
    );

    let h = DrawHarness::new(b"overlap_uav_srv_e2e_vs");
    let store = MockPageStore::new();
    h.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);
    store.set_virtual_range(va, vec![0x55u8; 0x1_8000]);

    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 46, &[1, va]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let first = submit_cmd(&h);
    assert_eq!(descriptor_buffer_bindings(&first).len(), 1);

    reset_and_record_draw(&h, || {
        ok_slot(&h.module, h.cmd, 46, &[1, va]);
        ok_slot(&h.module, h.cmd, 44, &[2, va + 0x8000]);
    });
    let second = submit_cmd(&h);
    let binds = descriptor_buffer_bindings(&second);
    let Some((_, uav_buf, uav_off, _)) = binds.iter().copied().find(|&(b, ..)| b == 1) else {
        panic!("root UAV binding missing in submit 2");
    };
    let Some((_, srv_buf, srv_off, _)) = binds.iter().copied().find(|&(b, ..)| b == 2) else {
        panic!("root SRV binding missing in submit 2");
    };
    assert_eq!(uav_buf, srv_buf);
    assert_eq!(srv_off - uav_off, 0x8000);
    h.release();
}

#[cfg(target_os = "linux")]
#[test]
fn unreadable_bound_slice_in_pooled_span_is_omitted_from_descriptor_bindings() {
    let h = DrawHarness::new(b"unreadable_pooled_omit_vs");
    let heap_mem = GuestBuffer::new_zeroed(4 * 32)
        .unwrap_or_else(|err| panic!("descriptor heap alloc failed: {err}"));
    let (heap, slots_cpu, table_base) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);
    let pages = GuardedPages::new(4);
    pages.write_page(0, &vec![0x11u8; pages.page_size()]);
    pages.write_page(1, &vec![0x22u8; pages.page_size()]);
    let page_len = u64::try_from(pages.page_size()).unwrap_or(4096);
    write_cbv_live(&h.module, h.dev, pages.addr(), 256, slots_cpu);
    write_cbv_live(
        &h.module,
        h.dev,
        pages.addr() + page_len,
        256,
        slots_cpu + 32,
    );

    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 36, &[0, table_base]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let first = submit_cmd(&h);
    assert_eq!(descriptor_buffer_bindings(&first).len(), 2);

    pages.protect_none(1);
    let second = submit_cmd(&h);
    let binds = descriptor_buffer_bindings(&second);
    assert_eq!(binds.len(), 1);
    assert_eq!(binds[0].0, 0);

    h.module.release_com(heap.iface_id, heap.handle);
    h.release();
}

#[test]
fn bindless_submit_skips_bound_only_spans_and_unmap_destroys_bound_only_spans() {
    let h = DrawHarness::new(b"unmap_evict_bound_span_vs");
    let store = MockPageStore::new();
    h.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);
    let va = 0x0000_2D00_0000_0000u64;
    store.set_virtual_range(va, vec![0x77u8; 0x1_0000]);

    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    ok_slot(&h.module, h.cmd, 42, &[1, va]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let after_submit = submit_cmd(&h);
    let created = after_submit.created_buffers;
    let destroyed_before = after_submit.destroyed_buffers;
    assert!(created >= 1);

    let unmap = [D3D12PageMappingRangeRaw {
        range_type: 2,
        pool_page_start: 0,
        page_count: 1,
    }];
    let batches = [D3D12PageMappingBatchRaw {
        destination: va,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(unmap.as_ptr()),
    }];
    let outcome = h.module.invoke_com(
        h.queue.iface_id,
        h.queue.handle,
        31,
        &[1, ptr_u64(batches.as_ptr()), 0x0000_7000_0000_0000, 4],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    let after_unmap = h.mock.snapshot();
    assert_eq!(after_unmap.destroyed_buffers, destroyed_before + 1);
    h.release();

    let gpu_dev = crate::tests_uma_dirty_track::make_mock_device();
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    let (dev_h, heap_h) = (1u64, 2u64);
    let digest = ContentDigest::from_bytes([0x99; 32]);
    let variant = DrawVariantKey::default();
    let mut dev = DeviceState::new(Some(gpu_dev), None);
    dev.resource_heap_variants
        .extend([(digest, vec![variant.clone()])]);
    tables.devices.extend([(dev_h, dev)]);
    tables
        .descriptor_heaps
        .extend([(heap_h, make_resource_heap(dev_h, 4))]);
    let heap_buf = BufferHandle::new(NonZeroU64::new(10).unwrap_or(NonZeroU64::MIN));
    let bound_buf = BufferHandle::new(NonZeroU64::new(11).unwrap_or(NonZeroU64::MIN));
    let redundant = commit_raw_uma_heap_spans_on_tables(
        &mut tables,
        dev_h,
        RawUmaHeapSpanCommit {
            spans: vec![
                (
                    RawUmaHeapSpan {
                        base_va: 0x10_000,
                        byte_size: 0x1000,
                        buffer: heap_buf,
                    },
                    true,
                ),
                (
                    RawUmaHeapSpan {
                        base_va: 0x20_000,
                        byte_size: 0x1000,
                        buffer: bound_buf,
                    },
                    false,
                ),
            ],
            evict_bound_cap: None,
        },
    );
    assert_eq!(redundant, Vec::new());
    let ops = [make_dispatch_op(digest, variant, heap_h)];
    let mut cache = DescriptorTableCache::new(&tables, dev_h);
    let snap = snapshot_source_flushes(
        &tables,
        dev_h,
        &ops,
        true,
        &PooledRawUmaBindings::default(),
        &mut cache,
    )
    .unwrap_or_else(|err| panic!("snapshot_source_flushes failed: {err:?}"));
    let flushed_bufs: Vec<BufferHandle> = snap.candidates.iter().map(|c| c.gpu_buffer).collect();
    assert_eq!(flushed_bufs, vec![heap_buf]);
}
