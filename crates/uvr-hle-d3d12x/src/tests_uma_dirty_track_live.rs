// SPDX-License-Identifier: MIT

#[cfg(target_os = "linux")]
use std::num::NonZeroU64;

#[cfg(target_os = "linux")]
use uvr_bridge_abi::ComInterfaceId;
#[cfg(target_os = "linux")]
use uvr_gfx_core::{ContentDigest, DrawVariantKey, PipelineHandle};
#[cfg(target_os = "linux")]
use uvr_guest_mem::GuestBuffer;
#[cfg(target_os = "linux")]
use uvr_runtime_core::ComDispatcher;

#[cfg(target_os = "linux")]
use super::{CountingLivePageStore, buffer_handle, resolve_and_commit};
#[cfg(target_os = "linux")]
use crate::abi::{D3D12ResourceDesc, D3D12VertexBufferView, DxgiSampleDesc};
#[cfg(target_os = "linux")]
use crate::buffer_page_sync::BUFFER_SYNC_PAGE_SIZE;
#[cfg(target_os = "linux")]
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
#[cfg(target_os = "linux")]
use crate::state::{BundleRootConstantOverlay, RecordedCmdOp, RecordedDispatchState};
#[cfg(target_os = "linux")]
use crate::tests::direct::DirectTables;
#[cfg(target_os = "linux")]
use crate::tests::mock_gfx::{MockGpuHandle, MockGraphicsBackend};
#[cfg(target_os = "linux")]
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
#[cfg(target_os = "linux")]
use crate::tests::render_present_tests::ok_slot;
#[cfg(target_os = "linux")]
use crate::tests::{make_proxy, ptr_u64};
#[cfg(target_os = "linux")]
use crate::tests_guarded_pages::GuardedPages;
#[cfg(target_os = "linux")]
use crate::tests_resource_heap_sync::{
    HEAP_MARKER, bind_heap_on_cmd, create_comp_pso, create_live_resource_heap,
    create_queue_alloc_cmd, setup_module, submit_list_live, write_cbv_live,
};

#[cfg(target_os = "linux")]
fn buffer_desc_bytes(width: u64) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
        dimension: 1,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        layout: 1,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        ..D3D12ResourceDesc::default()
    }
}

#[cfg(target_os = "linux")]
pub(super) fn record_vb_draw(
    dt: &mut DirectTables,
    cmd: uvr_runtime_core::CreatedComObject,
    alloc_handle: u64,
    pso_handle: u64,
    first: bool,
    vas: &[u64],
) -> Vec<RecordedCmdOp> {
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc_handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso_handle);
    if !first {
        dt.ok_slot(
            cmd,
            10,
            &[ptr_u64(&raw const alloc_p), ptr_u64(&raw const pso_p)],
        );
    }
    dt.ok_slot(cmd, 20, &[4]);
    for (slot, &va) in vas.iter().enumerate() {
        let vbv = D3D12VertexBufferView {
            buffer_location: va,
            size_in_bytes: 2048,
            stride_in_bytes: 16,
        };
        dt.ok_slot(
            cmd,
            48,
            &[u64::try_from(slot).unwrap_or(0), 1, ptr_u64(&raw const vbv)],
        );
    }
    dt.ok_slot(cmd, 12, &[3, 1, 0, 0]);
    dt.ok_slot(cmd, 9, &[]);
    dt.tables
        .command_lists
        .get(&cmd.handle)
        .map(|c| c.recorded_ops.clone())
        .unwrap_or_default()
}

#[cfg(target_os = "linux")]
pub(super) fn create_direct_uma_buffer(
    dt: &mut DirectTables,
    dev: uvr_runtime_core::CreatedComObject,
    va: u64,
    byte_size: u64,
    gbuf: uvr_gfx_core::BufferHandle,
) -> uvr_runtime_core::CreatedComObject {
    let mut out = 0u64;
    let desc = buffer_desc_bytes(byte_size);
    let res = dt.create_com_obj(
        dev,
        133,
        &[va, ptr_u64(&raw const desc), 0, 0, 0, ptr_u64(&raw mut out)],
    );
    if let Some(r) = dt.tables.resources.get_mut(&res.handle) {
        r.gpu_buffer = Some(gbuf);
    }
    if let Some(d) = dt.tables.devices.get_mut(&dev.handle) {
        d.buffer_refcounts.extend([(gbuf, 1)]);
    }
    res
}

#[cfg(target_os = "linux")]
#[test]
fn explicit_and_aliased_live_uma_buffers_preserve_intra_frame_writes() {
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::new(),
    };
    let mut dt = DirectTables::new();
    let dev = dt.create_device(Some(&backend), None);
    let mut out = 0u64;
    let vs = make_dummy_dxbc(&[(b"SHEX", b"dirty_track_vs")]);
    let pso_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let pso = dt.create_com_obj(
        dev,
        10,
        &[ptr_u64(&raw const pso_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = dt.create_com_obj(dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let pso_p = make_proxy(ComInterfaceId::D3D12PipelineState, pso.handle);
    let cmd = dt.create_com_obj(
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const pso_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );

    let shared_pages = GuardedPages::new(2);
    let page_bytes = shared_pages.page_size();
    shared_pages.write_page(0, &vec![0x11u8; page_bytes]);
    let (buf_a, buf_b) = (buffer_handle(101), buffer_handle(102));
    let res_a = create_direct_uma_buffer(&mut dt, dev, shared_pages.addr(), 2048, buf_a);
    let res_b = create_direct_uma_buffer(&mut dt, dev, shared_pages.addr() + 2048, 2048, buf_b);

    let ops_both = record_vb_draw(
        &mut dt,
        cmd,
        alloc.handle,
        pso.handle,
        true,
        &[shared_pages.addr(), shared_pages.addr() + 2048],
    );
    assert_eq!(
        resolve_and_commit(&mut dt.tables, dev.handle, &ops_both, None).len(),
        2
    );

    let mut page0 = vec![0x11u8; page_bytes];
    page0[2048 + 32] = 0xEE;
    shared_pages.write_page(0, &page0);

    let ops_a = record_vb_draw(
        &mut dt,
        cmd,
        alloc.handle,
        pso.handle,
        false,
        &[shared_pages.addr()],
    );
    assert_eq!(
        resolve_and_commit(&mut dt.tables, dev.handle, &ops_a, None).len(),
        0
    );

    let ops_b = record_vb_draw(
        &mut dt,
        cmd,
        alloc.handle,
        pso.handle,
        false,
        &[shared_pages.addr() + 2048],
    );
    let flushes_b = resolve_and_commit(&mut dt.tables, dev.handle, &ops_b, None);
    assert_eq!(flushes_b.len(), 1);
    assert_eq!(flushes_b[0].0, buf_b);
    assert_eq!(flushes_b[0].2[32], 0xEE);

    for obj in [res_b, res_a, cmd, alloc, pso, dev] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn global_va_table_uma_buffer_skips_clean_reads_and_uploads_only_dirty_page() {
    let backend = MockGraphicsBackend {
        state: MockGpuHandle::new(),
    };
    let mut dt = DirectTables::new();
    let dev = dt.create_device(Some(&backend), None);
    let mut out = 0u64;

    let page_count = 16usize;
    let pages = GuardedPages::new(page_count);
    let page_bytes = pages.page_size();
    let total_bytes = page_count * page_bytes;
    for p in 0..page_count {
        pages.write_page(p, &vec![0x77u8; page_bytes]);
    }
    let store = CountingLivePageStore::new(pages.addr(), vec![0x77u8; total_bytes]);

    let desc = buffer_desc_bytes(u64::try_from(total_bytes).unwrap_or(0));
    let res = dt.create_com_obj(
        dev,
        133,
        &[
            pages.addr(),
            ptr_u64(&raw const desc),
            0,
            0,
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let gbuf = buffer_handle(202);
    if let Some(r) = dt.tables.resources.get_mut(&res.handle) {
        r.gpu_buffer = Some(gbuf);
    }
    let digest = ContentDigest::from_bytes([0xDD; 32]);
    let variant = DrawVariantKey::default();
    let Some(nz) = NonZeroU64::new(55) else {
        panic!("non-zero pipeline handle required");
    };
    let pipe = PipelineHandle::new(nz);
    if let Some(d) = dt.tables.devices.get_mut(&dev.handle) {
        d.buffer_refcounts.extend([(gbuf, 1)]);
        d.va_map.set_buffer(pages.addr(), res.handle, true, gbuf);
        d.resolved_pipelines
            .extend([((digest, variant.clone()), pipe)]);
        d.pipeline_uses_global_va_table.extend([(pipe, true)]);
    }

    let ops = [RecordedCmdOp::Dispatch(Box::new(RecordedDispatchState {
        pipeline_digest: digest,
        variant,
        pso_root_layout: None,
        root_constants: Vec::new(),
        root_constant_overlay: BundleRootConstantOverlay::default(),
        root_views: Vec::new(),
        root_tables: Vec::new(),
        root_signature: None,
        bound_sampler_heap: None,
        bound_resource_heap: None,
        group_x: 1,
        group_y: 1,
        group_z: 1,
        use_thread_dimensions: false,
    }))];

    let f1 = resolve_and_commit(&mut dt.tables, dev.handle, &ops, Some(&store));
    assert_eq!(f1.len(), 1);
    assert_eq!(f1[0].2.len(), total_bytes);

    store.reset_counts();
    let f2 = resolve_and_commit(&mut dt.tables, dev.handle, &ops, Some(&store));
    assert_eq!(f2.len(), 0);
    assert_eq!(store.counts(), (0, 0));

    let dirty_page = 11usize;
    let mut edited = vec![0x77u8; page_bytes];
    edited[42] = 0xA5;
    pages.write_page(dirty_page, &edited);
    store.sync_cpu_write(dirty_page * page_bytes, &edited);
    store.reset_counts();

    let f3 = resolve_and_commit(&mut dt.tables, dev.handle, &ops, Some(&store));
    assert_eq!(f3.len(), 1);
    assert_eq!(f3[0].0, gbuf);
    assert_eq!(f3[0].1, u64::try_from(dirty_page * page_bytes).unwrap_or(0));
    assert_eq!(f3[0].2, edited);
    assert!(store.counts().1 <= page_bytes + 2);

    for obj in [res, dev] {
        dt.release_com(obj.iface_id, obj.handle);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn live_submit_pipeline_tracks_and_uploads_intra_frame_raw_uma_edits() {
    let (module, mock, dev) = setup_module();
    let heap_mem = GuestBuffer::new_zeroed(8 * 32)
        .unwrap_or_else(|err| panic!("heap_mem alloc failed: {err}"));
    let (res_heap, heap_cpu, _) = create_live_resource_heap(&module, dev, 8, &heap_mem);

    let pages = GuardedPages::new(8);
    let page_bytes = pages.page_size();
    for p in 0..8 {
        pages.write_page(p, &vec![0x55u8; page_bytes]);
    }
    write_cbv_live(&module, dev, pages.addr(), 8 * 4096, heap_cpu);

    let pso = create_comp_pso(&module, dev, HEAP_MARKER);
    let (queue, alloc, cmd) = create_queue_alloc_cmd(&module, dev, pso);
    bind_heap_on_cmd(&module, cmd, res_heap);
    ok_slot(&module, cmd, 14, &[1, 1, 1]);
    ok_slot(&module, cmd, 9, &[]);

    submit_list_live(&module, queue, cmd);
    let s1 = mock.snapshot();
    assert_eq!(s1.uploads.len(), 1);
    assert_eq!(s1.uploads[0].2.len(), 8 * page_bytes);

    mock.set_completed_point(1);
    submit_list_live(&module, queue, cmd);
    assert_eq!(mock.snapshot().uploads.len(), 1);

    mock.set_completed_point(2);
    let mut edited = vec![0x55u8; page_bytes];
    edited[77] = 0xBC;
    pages.write_page(5, &edited);
    submit_list_live(&module, queue, cmd);
    let s3 = mock.snapshot();
    assert_eq!(s3.uploads.len(), 2);
    assert_eq!(s3.uploads[1].1, 5 * BUFFER_SYNC_PAGE_SIZE);
    assert_eq!(s3.uploads[1].2, edited);

    for obj in [cmd, alloc, queue, pso, res_heap, dev] {
        module.release_com(obj.iface_id, obj.handle);
    }
}
