// SPDX-License-Identifier: MIT

#[path = "tests_page_mapping_invalidation_granular.rs"]
mod granular_tests;

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::RecordedGpuOp;
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, CreatedComObject, PhysicalPageStore, PhysicalPageStoreConsumer,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12ResourceDesc, D3D12VertexBufferView, DxgiSampleDesc,
};
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::queue_page_mappings::{D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw};
use crate::tests::render_present_tests::ok_slot;
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_page_mappings::MockPageStore;
use crate::tests_resource_heap_sync::{
    HEAP_MARKER, bind_heap_on_cmd, create_comp_pso, create_live_resource_heap,
    create_queue_alloc_cmd, setup_module, submit_list_live, write_cbv_live,
};
use crate::tests_uma_image_sync_state::{
    create_placed_tex, execute_cmd, guest_buf, placed_tex_desc, release_all, reset_cmd,
    setup_sync_harness, take_ops,
};

fn invoke_single_page_remap(module: &D3D12XModule, queue: CreatedComObject, dst_va: u64) {
    let ranges = [D3D12PageMappingRangeRaw {
        range_type: 0,
        pool_page_start: 0,
        page_count: 1,
    }];
    let batches = [D3D12PageMappingBatchRaw {
        destination: dst_va,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(ranges.as_ptr()),
    }];
    let outcome = module.invoke_com(
        queue.iface_id,
        queue.handle,
        31,
        &[1, ptr_u64(batches.as_ptr()), 0x0000_7000_0000_0000, 4],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
}

fn create_placed_buffer(
    module: &D3D12XModule,
    dev: CreatedComObject,
    va: u64,
    width: u64,
) -> CreatedComObject {
    let buf_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width,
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
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        133,
        &[
            va,
            ptr_u64(&raw const buf_desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    )
}

fn new_page_aligned_guest_buf(pages: usize) -> (GuestBuffer, u64, usize) {
    let page_bytes = usize::try_from(BUFFER_SYNC_PAGE_SIZE).unwrap_or(4096);
    let buf = GuestBuffer::new_zeroed((pages + 1) * page_bytes)
        .unwrap_or_else(|err| panic!("guest buffer alloc failed: {err}"));
    let aligned_va = buf
        .addr()
        .checked_next_multiple_of(BUFFER_SYNC_PAGE_SIZE)
        .unwrap_or_else(|| panic!("aligned va overflow"));
    let aligned_off = usize::try_from(aligned_va - buf.addr())
        .unwrap_or_else(|err| panic!("aligned offset overflow: {err}"));
    (buf, aligned_va, aligned_off)
}

#[test]
fn copy_page_mappings_error_still_invalidates_overlapping_buffer_and_image_sync() {
    let hx = setup_sync_harness(true, None);
    let store = MockPageStore::new();
    let buf_va = 0x0000_6000_0001_0000u64;
    let bytes_v1 = vec![0x33u8; 64];
    let bytes_v2 = vec![0xAAu8; 64];
    store.set_virtual_range(buf_va, bytes_v1);
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let tex_region = guest_buf(128 * 1024);
    let tex_va = (tex_region.addr() + 0xFFFFu64) & !0xFFFFu64;
    let Ok(tex_off) = usize::try_from(tex_va - tex_region.addr()) else {
        panic!("aligned offset overflow");
    };
    assert!(tex_region.write_at(tex_off, &[0x55; 64]));

    let buf_res = create_placed_buffer(&hx.module, hx.dev, buf_va, 64);
    let tex_res = create_placed_tex(
        &hx.module,
        hx.dev,
        tex_va,
        &placed_tex_desc(16, 4, 61, 0x100, 0),
    );
    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, tex_res.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        18,
        &[ptr_u64(&raw const tex_proxy), 0, hx.srv_host],
    );

    let draw_once = || {
        let vbv = [D3D12VertexBufferView {
            buffer_location: buf_va,
            size_in_bytes: 64,
            stride_in_bytes: 16,
        }];
        ok_slot(
            &hx.module,
            hx.cmd,
            50,
            &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
        );
        ok_slot(&hx.module, hx.cmd, 36, &[0, hx.srv_shader]);
        ok_slot(&hx.module, hx.cmd, 20, &[4]);
        ok_slot(&hx.module, hx.cmd, 48, &[0, 1, ptr_u64(vbv.as_ptr())]);
        ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
        ok_slot(&hx.module, hx.cmd, 9, &[]);
        assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
        reset_cmd(&hx);
        take_ops(&hx.mock)
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
    };

    assert!(draw_once());
    let uploads_after_first = hx.mock.snapshot().uploads.len();
    assert!(!draw_once());
    assert_eq!(hx.mock.snapshot().uploads.len(), uploads_after_first);

    store.set_fail_copy(true);
    let ranges = [D3D12PageMappingRangeRaw {
        range_type: 0,
        pool_page_start: 0,
        page_count: 1,
    }];
    let batches = [
        D3D12PageMappingBatchRaw {
            destination: buf_va,
            range_count: 1,
            pad0: 0,
            ranges_ptr: ptr_u64(ranges.as_ptr()),
        },
        D3D12PageMappingBatchRaw {
            destination: tex_va,
            range_count: 1,
            pad0: 0,
            ranges_ptr: ptr_u64(ranges.as_ptr()),
        },
    ];
    let err_out = hx.module.invoke_com(
        hx.queue.iface_id,
        hx.queue.handle,
        31,
        &[2, ptr_u64(batches.as_ptr()), 0x0000_7000_0000_0000, 4],
    );
    assert_eq!(err_out.return_value, HRESULT_E_INVALIDARG);

    store.set_virtual_range(buf_va, bytes_v2.clone());
    assert!(draw_once());
    let snap = hx.mock.snapshot();
    assert!(
        snap.uploads[uploads_after_first..]
            .iter()
            .any(|(_, _, data)| data == &bytes_v2)
    );

    release_all(&hx.module, [tex_res, buf_res]);
    release_all(&hx.module, hx.owned);
    drop(tex_region);
}

#[test]
fn copy_page_mappings_invalidates_placed_buffer_digests_for_remapped_va_only() {
    let hx = setup_sync_harness(true, None);
    let store = MockPageStore::new();
    let remapped_va = 0x0000_6000_0001_0000u64;
    let untouched_va = 0x0000_6000_0004_0000u64;
    let remapped_bytes_v1 = vec![0x33u8; 64];
    let remapped_bytes_v2 = vec![0xAAu8; 64];
    let untouched_bytes = vec![0x77u8; 64];
    store.set_virtual_range(remapped_va, remapped_bytes_v1.clone());
    store.set_virtual_range(untouched_va, untouched_bytes.clone());
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let remapped_buf = create_placed_buffer(&hx.module, hx.dev, remapped_va, 64);
    let untouched_buf = create_placed_buffer(&hx.module, hx.dev, untouched_va, 64);

    let draw_once = || {
        let vbvs = [
            D3D12VertexBufferView {
                buffer_location: remapped_va,
                size_in_bytes: 64,
                stride_in_bytes: 16,
            },
            D3D12VertexBufferView {
                buffer_location: untouched_va,
                size_in_bytes: 64,
                stride_in_bytes: 16,
            },
        ];
        ok_slot(
            &hx.module,
            hx.cmd,
            50,
            &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
        );
        ok_slot(&hx.module, hx.cmd, 20, &[4]);
        ok_slot(&hx.module, hx.cmd, 48, &[0, 2, ptr_u64(vbvs.as_ptr())]);
        ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
        ok_slot(&hx.module, hx.cmd, 9, &[]);
        assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
        reset_cmd(&hx);
    };

    draw_once();
    let snap1 = hx.mock.snapshot();
    let count_after_first = snap1.uploads.len();
    assert!(
        snap1
            .uploads
            .iter()
            .any(|(_, _, b)| b == &remapped_bytes_v1)
    );
    assert!(snap1.uploads.iter().any(|(_, _, b)| b == &untouched_bytes));

    draw_once();
    assert_eq!(hx.mock.snapshot().uploads.len(), count_after_first);

    invoke_single_page_remap(&hx.module, hx.queue, remapped_va);

    draw_once();
    let snap3 = hx.mock.snapshot();
    let new_after_remap = &snap3.uploads[count_after_first..];
    assert_eq!(new_after_remap.len(), 1);
    assert_eq!(new_after_remap[0].2, remapped_bytes_v1);
    let count_after_third = snap3.uploads.len();

    store.set_virtual_range(remapped_va, remapped_bytes_v2.clone());
    invoke_single_page_remap(&hx.module, hx.queue, remapped_va);

    draw_once();
    let snap4 = hx.mock.snapshot();
    let new_after_second = &snap4.uploads[count_after_third..];
    assert_eq!(new_after_second.len(), 1);
    assert_eq!(new_after_second[0].2, remapped_bytes_v2);

    release_all(&hx.module, [untouched_buf, remapped_buf]);
    release_all(&hx.module, hx.owned);
}

#[test]
fn copy_page_mappings_invalidates_raw_uma_heap_buffer_digests_on_remap() {
    let (module, mock, dev) = setup_module();
    let store = MockPageStore::new();
    module.attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);

    let heap_mem = GuestBuffer::new_zeroed(8 * 32)
        .unwrap_or_else(|err| panic!("heap buffer alloc failed: {err}"));
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let (raw_mem, raw_va, raw_off) = new_page_aligned_guest_buf(2);
    assert!(raw_mem.write_at(raw_off, &[0x5Au8; 2 * 4096]));
    write_cbv_live(&module, dev, raw_va, 4096, heap_cpu);
    write_cbv_live(&module, dev, raw_va + 4096, 4096, heap_cpu + 32);

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    submit_list_live(&module, queue, cmd);
    let uploads_after_first = mock.snapshot().uploads.len();
    assert_eq!(uploads_after_first, 1);

    mock.set_completed_point(1);
    submit_list_live(&module, queue, cmd);
    assert_eq!(mock.snapshot().uploads.len(), uploads_after_first);

    invoke_single_page_remap(&module, queue, raw_va & !0xFFFFu64);

    mock.set_completed_point(2);
    submit_list_live(&module, queue, cmd);
    let snap_after_remap = mock.snapshot();
    assert_eq!(snap_after_remap.uploads.len(), uploads_after_first + 1);
    assert_eq!(snap_after_remap.uploads[uploads_after_first].2.len(), 8192);

    for obj in [cmd, alloc, queue, pso, res_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
    module.shutdown();
}
