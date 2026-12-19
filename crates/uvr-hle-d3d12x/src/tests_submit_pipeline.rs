// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::ComInterfaceId;
use uvr_gfx_core::{MemoryRole, RecordedGpuOp};
use uvr_runtime_core::CreatedComObject;

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12HeapProperties, D3D12ResourceDesc,
    D3D12VertexBufferView, DxgiSampleDesc, descriptor_increment_size,
};
use crate::error::HRESULT_S_OK;
use crate::pso_abi::D3D12ComputePipelineStateDescRaw;
use crate::resource_image::map_memory_role;
use crate::tests::mock_gfx::MockGpuState;
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot};
use crate::tests::{create_com_obj, make_proxy, ptr_u64};
use crate::tests_uma_image_sync_state::{
    create_placed_tex, execute_cmd, guest_buf, placed_tex_desc, release_all, reset_cmd,
    setup_sync_harness,
};

pub(crate) fn buf_desc(size: u64, flags: u32) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        flags,
        ..D3D12ResourceDesc::default()
    }
}

fn create_placed_buf(
    module: &D3D12XModule,
    dev: CreatedComObject,
    va: u64,
    size: u64,
    flags: u32,
) -> CreatedComObject {
    let desc = buf_desc(size, flags);
    let mut out = 0u64;
    create_com_obj(
        module,
        dev,
        133,
        &[va, ptr_u64(&raw const desc), 0, 0, 0, ptr_u64(&raw mut out)],
    )
}

fn take_uploads(mock: &Arc<Mutex<MockGpuState>>) -> Vec<(u64, Vec<u8>)> {
    let mut guard = match mock.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock lock poisoned: {err}"),
    };
    std::mem::take(&mut guard.uploads)
        .into_iter()
        .map(|(_, off, bytes)| (off, bytes))
        .collect()
}

#[test]
fn map_memory_role_places_uma_default_and_custom_buffers_in_gpu_only_and_preserves_upload_readback()
{
    let props = |heap_type| D3D12HeapProperties {
        heap_type,
        ..D3D12HeapProperties::default()
    };
    assert_eq!(
        map_memory_role(&props(D3D12_HEAP_TYPE_DEFAULT)),
        MemoryRole::GpuOnly
    );
    assert_eq!(
        map_memory_role(&props(D3D12_HEAP_TYPE_CUSTOM)),
        MemoryRole::GpuOnly
    );
    assert_eq!(
        map_memory_role(&props(D3D12_HEAP_TYPE_UPLOAD)),
        MemoryRole::Upload
    );
    assert_eq!(
        map_memory_role(&props(D3D12_HEAP_TYPE_READBACK)),
        MemoryRole::Readback
    );

    let hx = setup_sync_harness(true, None);
    let mem = guest_buf(256);
    let uma_buf = create_placed_buf(&hx.module, hx.dev, mem.addr(), 256, 0);
    let upload_buf = committed_resource(
        &hx.module,
        hx.dev,
        D3D12_HEAP_TYPE_UPLOAD,
        &buf_desc(256, 0),
    );
    let readback_buf = committed_resource(
        &hx.module,
        hx.dev,
        D3D12_HEAP_TYPE_READBACK,
        &buf_desc(256, 0),
    );
    let uma_p = make_proxy(ComInterfaceId::D3D12Resource, uma_buf.handle);
    let up_p = make_proxy(ComInterfaceId::D3D12Resource, upload_buf.handle);
    let rb_p = make_proxy(ComInterfaceId::D3D12Resource, readback_buf.handle);
    ok_slot(
        &hx.module,
        hx.cmd,
        15,
        &[
            ptr_u64(&raw const uma_p),
            0,
            ptr_u64(&raw const up_p),
            0,
            64,
        ],
    );
    ok_slot(
        &hx.module,
        hx.cmd,
        15,
        &[
            ptr_u64(&raw const rb_p),
            0,
            ptr_u64(&raw const uma_p),
            0,
            64,
        ],
    );
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);

    let roles = {
        let Ok(tables) = hx.module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Ok(guard) = hx.mock.lock() else {
            panic!("mock lock poisoned");
        };
        let role_of = |res_h: u64| {
            let Some(gb) = tables.resources.get(&res_h).and_then(|r| r.gpu_buffer) else {
                panic!("missing gpu_buffer for resource {res_h}");
            };
            guard
                .created_buffer_roles
                .iter()
                .find(|&&(bh, _)| bh == gb)
                .map(|&(_, role)| role)
        };
        (
            role_of(uma_buf.handle),
            role_of(upload_buf.handle),
            role_of(readback_buf.handle),
        )
    };
    assert_eq!(
        roles,
        (
            Some(MemoryRole::GpuOnly),
            Some(MemoryRole::Upload),
            Some(MemoryRole::Readback),
        )
    );
    release_all(&hx.module, [readback_buf, upload_buf, uma_buf]);
    release_all(&hx.module, hx.owned);
    drop(mem);
}

#[test]
fn uma_buffer_flush_dedups_unchanged_preserves_uav_and_picks_up_cpu_writes() {
    let hx = setup_sync_harness(true, None);
    let vb_mem = guest_buf(64);
    assert!(vb_mem.write_at(0, &[0x11u8; 64]));
    let vb_res = create_placed_buf(&hx.module, hx.dev, vb_mem.addr(), 64, 0);

    let vbv = D3D12VertexBufferView {
        buffer_location: vb_mem.addr(),
        size_in_bytes: 64,
        stride_in_bytes: 16,
    };
    ok_slot(
        &hx.module,
        hx.cmd,
        50,
        &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
    );
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), vec![(0, vec![0x11u8; 64])]);

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), Vec::new());

    assert!(vb_mem.write_at(0, &[0x22u8; 64]));
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), vec![(0, vec![0x22u8; 64])]);

    let uav_mem = guest_buf(64);
    assert!(uav_mem.write_at(0, &[0xAAu8; 64]));
    let uav_res = create_placed_buf(
        &hx.module,
        hx.dev,
        uav_mem.addr(),
        64,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let uav_proxy = make_proxy(ComInterfaceId::D3D12Resource, uav_res.handle);
    ok_slot(
        &hx.module,
        hx.dev,
        19,
        &[ptr_u64(&raw const uav_proxy), 0, 0, hx.srv_host],
    );

    let cs_bc = make_dummy_dxbc(&[(b"SHEX", b"uav_cs")]);
    let cs_desc = D3D12ComputePipelineStateDescRaw {
        cs: bytecode_ref(&cs_bc),
        ..D3D12ComputePipelineStateDescRaw::default()
    };
    let mut out = 0u64;
    let cs_pso = create_com_obj(
        &hx.module,
        hx.dev,
        11,
        &[ptr_u64(&raw const cs_desc), 0, ptr_u64(&raw mut out)],
    );
    let cs_pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, cs_pso.handle);
    reset_cmd(&hx);
    ok_slot(&hx.module, hx.cmd, 25, &[ptr_u64(&raw const cs_pso_p)]);
    ok_slot(&hx.module, hx.cmd, 35, &[0, hx.srv_shader]);
    ok_slot(&hx.module, hx.cmd, 14, &[1, 1, 1]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), vec![(0, vec![0xAAu8; 64])]);

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), Vec::new());

    assert!(uav_mem.write_at(0, &[0xBBu8; 64]));
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), vec![(0, vec![0xBBu8; 64])]);

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), Vec::new());

    release_all(&hx.module, [cs_pso, uav_res, vb_res]);
    release_all(&hx.module, hx.owned);
    drop((uav_mem, vb_mem));
}

#[test]
fn copy_buffer_region_seeds_baseline_without_clobbering_and_reuploads_on_cpu_write() {
    let hx = setup_sync_harness(true, None);
    let src_mem = guest_buf(64);
    let dst_mem = guest_buf(64);
    assert!(src_mem.write_at(0, &[0x55u8; 64]));
    assert!(dst_mem.write_at(0, &[0x66u8; 64]));
    let src_res = create_placed_buf(&hx.module, hx.dev, src_mem.addr(), 64, 0);
    let dst_res = create_placed_buf(&hx.module, hx.dev, dst_mem.addr(), 64, 0);
    let src_p = make_proxy(ComInterfaceId::D3D12Resource, src_res.handle);
    let dst_p = make_proxy(ComInterfaceId::D3D12Resource, dst_res.handle);
    ok_slot(
        &hx.module,
        hx.cmd,
        15,
        &[
            ptr_u64(&raw const dst_p),
            0,
            ptr_u64(&raw const src_p),
            0,
            64,
        ],
    );
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), vec![(0, vec![0x55u8; 64])]);

    let dst_vbv = D3D12VertexBufferView {
        buffer_location: dst_mem.addr(),
        size_in_bytes: 64,
        stride_in_bytes: 16,
    };
    reset_cmd(&hx);
    ok_slot(
        &hx.module,
        hx.cmd,
        50,
        &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
    );
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 48, &[0, 1, ptr_u64(&raw const dst_vbv)]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), Vec::new());

    assert!(dst_mem.write_at(0, &[0x77u8; 64]));
    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), vec![(0, vec![0x77u8; 64])]);

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), Vec::new());

    release_all(&hx.module, [dst_res, src_res]);
    release_all(&hx.module, hx.owned);
    drop((dst_mem, src_mem));
}

#[test]
fn ring_buffer_page_digests_stay_bounded_across_distinct_slice_bindings() {
    let hx = setup_sync_harness(true, None);
    let ring_size = 8192usize;
    let ring_mem = guest_buf(ring_size);
    assert!(ring_mem.write_at(0, &vec![0x33u8; ring_size]));
    let ring_res = create_placed_buf(&hx.module, hx.dev, ring_mem.addr(), 8192, 0);

    for step in 0..24u64 {
        let off = (step * 256) % 8192;
        let vbv = D3D12VertexBufferView {
            buffer_location: ring_mem.addr() + off,
            size_in_bytes: 128 + u32::try_from((step % 4) * 32).unwrap_or(0),
            stride_in_bytes: 16,
        };
        if step > 0 {
            reset_cmd(&hx);
        }
        ok_slot(
            &hx.module,
            hx.cmd,
            50,
            &[1, ptr_u64(&raw const hx.rtv_h), 1, 0],
        );
        ok_slot(&hx.module, hx.cmd, 20, &[4]);
        ok_slot(&hx.module, hx.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
        ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
        ok_slot(&hx.module, hx.cmd, 9, &[]);
        assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    }

    let page_digest_count = {
        let Ok(tables) = hx.module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(gbuf) = tables
            .resources
            .get(&ring_res.handle)
            .and_then(|r| r.gpu_buffer)
        else {
            panic!("missing gpu_buffer");
        };
        tables
            .devices
            .get(&hx.dev.handle)
            .and_then(|d| d.buffer_sync.get(&gbuf))
            .map_or(0, |s| s.page_digests.len())
    };
    assert!(page_digest_count <= 2);
    assert_eq!(page_digest_count, 2);

    release_all(&hx.module, [ring_res]);
    release_all(&hx.module, hx.owned);
    drop(ring_mem);
}

#[test]
fn parallel_uma_images_and_buffers_pack_deterministically_outside_tables_lock() {
    let hx = setup_sync_harness(true, None);
    let inc = u64::from(descriptor_increment_size(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    ));
    let tex_desc = placed_tex_desc(16, 4, 61, 0x100, 0);
    let mut mems = Vec::new();
    let mut resources = Vec::new();
    for idx in 0..3u64 {
        let marker = u8::try_from(0x31 + idx).unwrap_or(0);
        let mem = guest_buf(4096);
        assert!(mem.write_at(0, &[marker; 16]));
        let tex = create_placed_tex(&hx.module, hx.dev, mem.addr(), &tex_desc);
        let proxy = make_proxy(ComInterfaceId::D3D12Resource, tex.handle);
        ok_slot(
            &hx.module,
            hx.dev,
            18,
            &[ptr_u64(&raw const proxy), 0, hx.srv_host + idx * inc],
        );
        mems.push(mem);
        resources.push(tex);
    }
    let vb0_mem = guest_buf(64);
    let vb1_mem = guest_buf(64);
    assert!(vb0_mem.write_at(0, &[0x41u8; 64]));
    assert!(vb1_mem.write_at(0, &[0x42u8; 64]));
    let vb0 = create_placed_buf(&hx.module, hx.dev, vb0_mem.addr(), 64, 0);
    let vb1 = create_placed_buf(&hx.module, hx.dev, vb1_mem.addr(), 64, 0);
    let vbvs = [
        D3D12VertexBufferView {
            buffer_location: vb0_mem.addr(),
            size_in_bytes: 64,
            stride_in_bytes: 16,
        },
        D3D12VertexBufferView {
            buffer_location: vb1_mem.addr(),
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
    ok_slot(&hx.module, hx.cmd, 36, &[0, hx.srv_shader]);
    ok_slot(&hx.module, hx.cmd, 20, &[4]);
    ok_slot(&hx.module, hx.cmd, 48, &[0, 2, ptr_u64(vbvs.as_ptr())]);
    ok_slot(&hx.module, hx.cmd, 12, &[3, 1, 0, 0]);
    ok_slot(&hx.module, hx.cmd, 9, &[]);

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    let (copy_count, uploads) = {
        let mut guard = match hx.mock.lock() {
            Ok(g) => g,
            Err(err) => panic!("mock lock poisoned: {err}"),
        };
        let copies = guard
            .submitted_ops
            .iter()
            .filter(|op| matches!(op, RecordedGpuOp::CopyBufferToImage(_)))
            .count();
        guard.submitted_ops.clear();
        let uploads = std::mem::take(&mut guard.uploads);
        (copies, uploads)
    };
    assert_eq!(copy_count, 3);
    assert_eq!(uploads.len(), 3);
    assert_eq!(uploads[0].2, vec![0x41u8; 64]);
    assert_eq!(uploads[1].2, vec![0x42u8; 64]);

    assert_eq!(execute_cmd(&hx, true), HRESULT_S_OK);
    assert_eq!(take_uploads(&hx.mock), Vec::new());

    release_all(&hx.module, [vb1, vb0]);
    release_all(&hx.module, resources);
    release_all(&hx.module, hx.owned);
    drop((vb1_mem, vb0_mem, mems));
}
