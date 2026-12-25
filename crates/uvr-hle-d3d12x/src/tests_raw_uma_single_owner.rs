// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{BufferCopyOp, BufferHandle, RecordedGpuOp};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, PhysicalPageStore, PhysicalPageStoreConsumer};

use super::super::{
    MAX_ROOT_VIEW_EXTENT_BYTES, PooledRawUmaBindings, TILE_BYTES, buffer_handle,
    desired_root_view_bytes, root_view_alloc_range,
};
use super::{descriptor_buffer_bindings, submit_cmd};
use crate::abi::D3D12VertexBufferView;
use crate::buffer_page_sync::{BUFFER_SYNC_PAGE_SIZE, record_gpu_written_buffer_pages};
use crate::fast_views::FastTableViews;
use crate::raw_uma_heap_buffers::{
    PendingSpanCopy, RawUmaHeapSpan, RawUmaHeapSpanCommit, commit_raw_uma_heap_spans_on_tables,
};
use crate::state::{DeviceState, ObjectTables};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_live_uma_fixture::UniformPageStore;
use crate::tests_raw_uma_bound_fixture::write_placed_buffer_uav_live;
use crate::tests_srv_views::{DrawHarness, create_live_cbv_heap};
use crate::va_map::GpuVaEntry;

const HEAP_VA: u64 = 0x0000_2E00_0000_0000;

fn reset_and_begin_draw(h: &DrawHarness) {
    ok_slot(&h.module, h.alloc, 8, &[]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, h.alloc.handle);
    let pso_proxy = make_proxy(ComInterfaceId::D3D12PipelineState, h.pso.handle);
    ok_slot(
        &h.module,
        h.cmd,
        10,
        &[
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const pso_proxy),
        ],
    );
    begin_draw(h);
}

fn begin_draw(h: &DrawHarness) {
    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_cpu), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
}

#[test]
fn sliding_root_srv_across_16_submits_reuses_single_16_mib_span_without_reupload() {
    let h = DrawHarness::new(b"sliding_root_srv_vs");
    let store = Arc::new(UniformPageStore::new(
        0x31,
        &[(HEAP_VA, HEAP_VA + (256 << 20))],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);

    let mut first_buf: Option<BufferHandle> = None;
    let mut first_uploads = 0usize;
    for step in 0..16u64 {
        if step == 0 {
            begin_draw(&h);
        } else {
            reset_and_begin_draw(&h);
        }
        let va = HEAP_VA + step * BUFFER_SYNC_PAGE_SIZE;
        ok_slot(&h.module, h.cmd, 44, &[2, va]);
        ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
        ok_slot(&h.module, h.cmd, 9, &[]);
        let snap = submit_cmd(&h);
        assert_eq!(
            snap.created_buffers, 1,
            "step {step} must reuse 16 MiB span"
        );
        if step == 0 {
            first_uploads = snap.uploads.len();
        } else {
            assert_eq!(
                snap.uploads.len(),
                first_uploads,
                "step {step} must not re-upload unchanged span"
            );
        }
        let binds = descriptor_buffer_bindings(&snap);
        let Some(&(binding, buf, offset, range)) = binds.last() else {
            panic!("step {step} missing root SRV bind");
        };
        assert_eq!(binding, 2);
        assert_eq!(offset, step * BUFFER_SYNC_PAGE_SIZE);
        assert_eq!(range, MAX_ROOT_VIEW_EXTENT_BYTES - offset);
        if let Some(expected) = first_buf {
            assert_eq!(buf, expected, "step {step} must bind same host buffer");
        } else {
            first_buf = Some(buf);
        }
    }
    h.release();
}

#[test]
fn prior_tile_upgrades_on_offset_root_srv_and_retires_covered_tile() {
    const MAPPED_BYTES: u64 = 5 << 20;
    let h = DrawHarness::new(b"offset_upgrade_root_srv_vs");
    let store = Arc::new(UniformPageStore::new(
        0x32,
        &[(HEAP_VA, HEAP_VA + MAPPED_BYTES)],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);

    let vbv = D3D12VertexBufferView {
        buffer_location: HEAP_VA,
        size_in_bytes: 64,
        stride_in_bytes: 16,
    };
    begin_draw(&h);
    ok_slot(&h.module, h.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let first = submit_cmd(&h);
    assert_eq!(first.created_buffers, 1);

    reset_and_begin_draw(&h);
    let offset = 512 * 1024;
    ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA + offset]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let second = submit_cmd(&h);
    assert_eq!(second.created_buffers, 2);
    assert_eq!(second.destroyed_buffers, 1);
    let binds = descriptor_buffer_bindings(&second);
    assert_eq!(binds.len(), 1);
    assert_eq!(binds[0].0, 2);
    assert_eq!(binds[0].2, offset);
    assert_eq!(binds[0].3, MAPPED_BYTES - offset);
    h.release();
}

#[test]
fn root_uav_then_offset_root_srv_on_256_mib_reuses_same_buffer() {
    let h = DrawHarness::new(b"uav_then_offset_srv_vs");
    let store = Arc::new(UniformPageStore::new(
        0x33,
        &[(HEAP_VA, HEAP_VA + (256 << 20))],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);

    begin_draw(&h);
    ok_slot(&h.module, h.cmd, 46, &[1, HEAP_VA]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let first = submit_cmd(&h);
    assert_eq!(first.created_buffers, 1);
    let uav_buf = descriptor_buffer_bindings(&first)[0].1;
    let uploads_after_first = first.uploads.len();

    reset_and_begin_draw(&h);
    ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA + 0x8000]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let second = submit_cmd(&h);
    assert_eq!(second.created_buffers, 1);
    assert_eq!(second.uploads.len(), uploads_after_first);
    let srv_bind = *descriptor_buffer_bindings(&second)
        .last()
        .unwrap_or_else(|| panic!("second submit missing root SRV bind"));
    assert_eq!((srv_bind.0, srv_bind.1, srv_bind.2), (2, uav_buf, 0x8000));
    h.release();
}

#[test]
fn small_uav_descriptor_write_then_root_srv_gpu_copies_and_retires_old_span() {
    let h = DrawHarness::new(b"uav_desc_then_root_srv_vs");
    let store = Arc::new(UniformPageStore::new(
        0x34,
        &[(HEAP_VA, HEAP_VA + (256 << 20))],
    ));
    h.module
        .attach_physical_page_store(store as Arc<dyn PhysicalPageStore>);
    let Ok(heap_mem) = GuestBuffer::new_zeroed(256) else {
        panic!("descriptor heap memory must allocate");
    };
    let (heap, cpu_base, gpu_base) = create_live_cbv_heap(&h.module, h.dev, 4, &heap_mem);
    write_placed_buffer_uav_live(&h.module, h.dev, HEAP_VA, BUFFER_SYNC_PAGE_SIZE, cpu_base);

    begin_draw(&h);
    ok_slot(&h.module, h.cmd, 36, &[0, gpu_base]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let first = submit_cmd(&h);
    assert_eq!(first.created_buffers, 1);
    let old_buf = descriptor_buffer_bindings(&first)[0].1;
    let first_ops = first.submitted_ops.len();
    let first_uploads = first.uploads.len();

    reset_and_begin_draw(&h);
    ok_slot(&h.module, h.cmd, 44, &[2, HEAP_VA]);
    ok_slot(&h.module, h.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
    let second = submit_cmd(&h);
    assert_eq!(second.created_buffers, 2);
    let new_buf = descriptor_buffer_bindings(&second)
        .last()
        .unwrap_or_else(|| panic!("second submit missing root SRV bind"))
        .1;
    assert_ne!(new_buf, old_buf);
    let second_ops = &second.submitted_ops[first_ops..];
    let copy_pos = second_ops.iter().position(|op| {
        matches!(
            op,
            RecordedGpuOp::CopyBuffer(BufferCopyOp {
                src,
                src_offset: 0,
                dst,
                dst_offset: 0,
                size,
            }) if *src == old_buf && *dst == new_buf && *size == BUFFER_SYNC_PAGE_SIZE
        )
    });
    let draw_pos = second_ops
        .iter()
        .position(|op| matches!(op, RecordedGpuOp::Draw(_)));
    assert!(
        copy_pos.is_some() && draw_pos.is_some() && copy_pos < draw_pos,
        "GPU copy from old_buf to new_buf must run before draw: ops={second_ops:?}"
    );
    let new_buf_uploaded_page0 = second.uploads[first_uploads..]
        .iter()
        .any(|(buf, off, data)| {
            *buf == new_buf && *off < BUFFER_SYNC_PAGE_SIZE && !data.is_empty()
        });
    assert!(
        !new_buf_uploaded_page0,
        "GPU-written page 0 must not be overwritten by CPU upload on new_buf"
    );
    assert_eq!(
        second.destroyed_buffers, 1,
        "covered old_buf must be retired after submit"
    );

    h.module.release_com(heap.iface_id, heap.handle);
    h.release();
}

#[test]
fn partially_overlapping_span_gpu_copies_and_prefers_newer_gpu_writes() {
    let mut tables = ObjectTables::with_fast_views(FastTableViews::new());
    tables.devices.extend([(1, DeviceState::new(None, None))]);
    let old_buf = buffer_handle(10);
    let new_buf = buffer_handle(11);
    let old_span = RawUmaHeapSpan {
        base_va: HEAP_VA,
        byte_size: TILE_BYTES,
        buffer: old_buf,
    };
    let redundant_first = commit_raw_uma_heap_spans_on_tables(
        &mut tables,
        1,
        RawUmaHeapSpanCommit {
            spans: vec![(old_span, false)],
            evict_bound_cap: None,
            heap_span_room: None,
        },
    );
    assert_eq!(redundant_first, []);
    record_gpu_written_buffer_pages(&mut tables, 1, old_buf, &[(128, 132)]);

    let overlap_start = HEAP_VA + 128 * BUFFER_SYNC_PAGE_SIZE;
    let new_span = RawUmaHeapSpan {
        base_va: overlap_start,
        byte_size: 2 * TILE_BYTES,
        buffer: new_buf,
    };
    let redundant_second = commit_raw_uma_heap_spans_on_tables(
        &mut tables,
        1,
        RawUmaHeapSpanCommit {
            spans: vec![(new_span, false)],
            evict_bound_cap: None,
            heap_span_room: None,
        },
    );
    assert_eq!(redundant_second, []);
    let dev = tables.devices.get_mut(&1).unwrap_or_else(|| panic!("dev"));
    assert_eq!(
        dev.raw_uma_heap_buffers
            .resolve(HEAP_VA, BUFFER_SYNC_PAGE_SIZE),
        Some((old_buf, 0))
    );
    assert_eq!(
        dev.raw_uma_heap_buffers
            .resolve(overlap_start, BUFFER_SYNC_PAGE_SIZE),
        Some((new_buf, 0))
    );
    let (copies, retired) = dev.raw_uma_heap_buffers.take_pending_span_replacements();
    assert_eq!(retired, []);
    assert_eq!(
        copies,
        vec![PendingSpanCopy {
            src: old_buf,
            src_offset: 128 * BUFFER_SYNC_PAGE_SIZE,
            dst: new_buf,
            dst_offset: 0,
            size: 4 * BUFFER_SYNC_PAGE_SIZE,
        }]
    );
    let new_diverged = &dev.buffer_sync[&new_buf].gpu_diverged_pages;
    assert_eq!(new_diverged.len(), 1);
    assert_eq!(
        (new_diverged[0].start_page, new_diverged[0].end_page),
        (0, 4)
    );
    assert!(new_diverged[0].definite);
}

#[test]
fn root_view_stops_before_distinct_placed_resource_in_va_map() {
    use std::collections::BTreeSet;
    use uvr_guest_mem::ReadableVmaMap;

    use crate::raw_uma_heap_buffers::RawUmaHeapBufferPool;
    use crate::va_map::GpuVaMap;

    let mapped = ReadableVmaMap::from_coalesced(Arc::from([(HEAP_VA, HEAP_VA + (256 << 20))]));
    let mut va_map = GpuVaMap::new();
    if let Err(err) = va_map.insert_placed(GpuVaEntry {
        resource_handle: 999,
        buffer: Some(buffer_handle(999)),
        base_va: HEAP_VA + TILE_BYTES,
        size: TILE_BYTES,
    }) {
        panic!("insert_placed failed: {err}");
    }
    assert_eq!(
        desired_root_view_bytes(HEAP_VA, Some(&mapped), Some(&va_map)),
        TILE_BYTES
    );
    assert_eq!(
        root_view_alloc_range(HEAP_VA, Some(&mapped), Some(&va_map)),
        (HEAP_VA, TILE_BYTES)
    );

    let mut pool = RawUmaHeapBufferPool::default();
    assert!(pool.try_insert_with_kind(
        RawUmaHeapSpan {
            base_va: HEAP_VA,
            byte_size: 4 * TILE_BYTES,
            buffer: buffer_handle(42),
        },
        false,
    ));
    let mut roots = BTreeSet::from([HEAP_VA]);
    let mut pooled = PooledRawUmaBindings::take_from(
        &pool,
        256,
        &mut BTreeSet::new(),
        &mut BTreeSet::new(),
        &mut roots,
    );
    pooled.extend_unsized_root_views(&BTreeSet::from([HEAP_VA]), &mapped, Some(&va_map), None);
    let slices: Vec<(u64, u64)> = pooled
        .root_view_slices()
        .map(|(_, va, len)| (va, len))
        .collect();
    assert_eq!(slices, vec![(HEAP_VA, TILE_BYTES)]);
}
