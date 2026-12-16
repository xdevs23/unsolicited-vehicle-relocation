// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::RecordedGpuOp;
use uvr_guest_mem::{GuestBuffer, GuestMemError};
use uvr_runtime_core::{
    ApiStatus, ComDispatcher, ComInvokeContext, ComInvokeOutcome, PhysicalPageStore,
    PhysicalPageStoreConsumer,
};

use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    D3D12PlacedSubresourceFootprint, D3D12ResourceDesc, D3D12SamplerDesc,
    D3D12SubresourceFootprint, D3D12TextureCopyLocationRaw, DxgiSampleDesc,
};
use crate::error::{
    D3D12XError, HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOTIMPL, HRESULT_S_OK,
};
use crate::queue_page_mappings::{D3D12PageMappingBatchRaw, D3D12PageMappingRangeRaw};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::{make_proxy, ptr_u64};
use crate::tests_page_mappings::MockPageStore;
use crate::tests_srv_views::{DrawHarness, ok_live};
use crate::tests_uma_image_sync_state::{
    create_placed_tex, execute_cmd, guest_buf, placed_tex_desc, release_all, setup_sync_harness,
};
use crate::uma_read::read_live_uma_bytes;

fn invoke_copy_region(
    h: &DrawHarness,
    dst: &D3D12TextureCopyLocationRaw,
    src: &D3D12TextureCopyLocationRaw,
) -> u64 {
    h.module
        .invoke_com(
            h.cmd.iface_id,
            h.cmd.handle,
            16,
            &[ptr_u64(dst), 0, 0, 0, ptr_u64(src), 0],
        )
        .return_value
}

#[test]
fn copy_texture_region_rejects_unaligned_pitch_unknown_type_and_handles_stencil_plane() {
    let h = DrawHarness::new(b"copy_err_vs");
    let ds_desc = tex2d_desc(32, 32, 45, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let ds = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_DEFAULT, &ds_desc);
    let buf_desc = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 4096,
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
    let buf = committed_resource(&h.module, h.dev, D3D12_HEAP_TYPE_UPLOAD, &buf_desc);
    let ds_p = make_proxy(ComInterfaceId::D3D12Resource, ds.handle);
    let buf_p = make_proxy(ComInterfaceId::D3D12Resource, buf.handle);

    let bad_pitch_src = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const buf_p),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint {
            offset: 0,
            footprint: D3D12SubresourceFootprint {
                format: 28,
                width: 8,
                height: 8,
                depth: 1,
                row_pitch: 33,
            },
            pad0: 0,
        },
    };
    let mut sub_dst = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const ds_p),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint::default(),
    };
    assert_eq!(
        invoke_copy_region(&h, &sub_dst, &bad_pitch_src),
        HRESULT_E_INVALIDARG
    );

    let unknown_type = D3D12TextureCopyLocationRaw {
        resource_ptr: ptr_u64(&raw const buf_p),
        copy_type: 99,
        pad0: 0,
        placed_footprint: D3D12PlacedSubresourceFootprint::default(),
    };
    assert_eq!(
        invoke_copy_region(&h, &sub_dst, &unknown_type),
        HRESULT_E_INVALIDARG
    );

    sub_dst.placed_footprint.offset = 1;
    assert_eq!(invoke_copy_region(&h, &sub_dst, &sub_dst), HRESULT_S_OK);

    sub_dst.placed_footprint.offset = 2;
    assert_eq!(
        invoke_copy_region(&h, &sub_dst, &sub_dst),
        HRESULT_E_INVALIDARG
    );

    ok_slot(&h.module, h.cmd, 9, &[]);
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    ok_live(&h.module, h.queue, 10, &[1, ptr_u64(lists.as_ptr())]);
    let ops = {
        let Ok(g) = h.mock.lock() else {
            panic!("mock poisoned");
        };
        g.submitted_ops.clone()
    };
    assert_eq!(ops.len(), 1);
    assert!(matches!(
        ops[0],
        RecordedGpuOp::CopyImage(c) if c.src_mip == 0 && c.src_layer == 0 && c.dst_layer == 0
    ));

    for obj in [buf, ds] {
        h.module.release_com(obj.iface_id, obj.handle);
    }
    h.release();
}

#[test]
fn page_mapping_marks_writable_texture_dirty_and_errors_without_page_store() {
    let hx = setup_sync_harness(true, None);
    let ranges = [D3D12PageMappingRangeRaw {
        range_type: 2,
        pool_page_start: 0,
        page_count: 1,
    }];
    let tex_buf = guest_buf(64 * 1024);
    assert!(tex_buf.write_at(0, &[0x33u8; 64]));
    let batch = [D3D12PageMappingBatchRaw {
        destination: tex_buf.addr() & !0xFFFFu64,
        range_count: 1,
        pad0: 0,
        ranges_ptr: ptr_u64(ranges.as_ptr()),
    }];

    let no_store = hx.module.invoke_com(
        hx.queue.iface_id,
        hx.queue.handle,
        31,
        &[1, ptr_u64(batch.as_ptr()), 0x0000_7000_0000_0000, 1],
    );
    assert_eq!(no_store.return_value, HRESULT_E_NOTIMPL);
    assert_eq!(no_store.status, ApiStatus::NotImplemented);

    let store = MockPageStore::new();
    hx.module
        .attach_physical_page_store(Arc::clone(&store) as Arc<dyn PhysicalPageStore>);
    let rt_desc = placed_tex_desc(16, 4, 28, 0x100, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = create_placed_tex(&hx.module, hx.dev, tex_buf.addr(), &rt_desc);
    let remap = hx.module.invoke_com(
        hx.queue.iface_id,
        hx.queue.handle,
        31,
        &[1, ptr_u64(batch.as_ptr()), 0x0000_7000_0000_0000, 1],
    );
    assert_eq!(remap.return_value, HRESULT_S_OK);

    let tex_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt_tex.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        18,
        &[ptr_u64(&raw const tex_proxy), 0, hx.srv_host],
    );
    ok_slot(
        &hx.module,
        hx.cmd,
        50,
        &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
    );
    ok_slot(&hx.module, hx.cmd, 36, &[0, hx.srv_shader]);
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    let has_upload = {
        let Ok(g) = hx.mock.lock() else {
            panic!("mock poisoned");
        };
        g.submitted_ops
            .iter()
            .any(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
    };
    assert!(has_upload);

    release_all(&hx.module, [rt_tex]);
    release_all(&hx.module, hx.owned);
    drop(tex_buf);
}

#[test]
fn guest_mem_syscall_and_poison_map_to_fault_and_overflow_is_not_swallowed() {
    let syscall_err = D3D12XError::from(GuestMemError::SyscallFailed { errno: 1 });
    assert_eq!(syscall_err.to_api_status(), ApiStatus::Fault);
    assert_eq!(syscall_err.to_hresult(), HRESULT_E_FAIL);
    assert_eq!(D3D12XError::StatePoisoned.to_api_status(), ApiStatus::Fault);
    assert_eq!(D3D12XError::StatePoisoned.to_hresult(), HRESULT_E_FAIL);

    assert_eq!(
        read_live_uma_bytes(u64::MAX - 8, 64, None),
        Err(D3D12XError::InvalidArgument)
    );
    assert_eq!(
        read_live_uma_bytes(0x0000_7F00_0000_0000, 64, None),
        Ok(None)
    );

    let Ok(live_buf) = GuestBuffer::new_zeroed(16) else {
        panic!("guest buf failed");
    };
    let h = DrawHarness::new(b"ctx_check_vs");
    let ctx = ComInvokeContext::default();
    let bad_sampler = D3D12SamplerDesc {
        filter: 0x95,
        comparison_func: 99,
        ..D3D12SamplerDesc::default()
    };
    let out = h.module.invoke_com_with_context(
        h.dev.iface_id,
        h.dev.handle,
        22,
        &[ptr_u64(&raw const bad_sampler), live_buf.addr()],
        ctx,
    );
    let ComInvokeOutcome::Completed(done) = out else {
        panic!("expected completed outcome");
    };
    assert_eq!(done.return_value, HRESULT_E_INVALIDARG);
    h.release();
}
