// SPDX-License-Identifier: MIT

use std::sync::{Arc, Mutex, MutexGuard};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{GraphicsBackendConsumer, PipelineResolverFactoryConsumer};
use uvr_guest_mem::GuestBuffer;
use uvr_runtime_core::{ComDispatcher, CreatedComObject};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
    D3D12VertexBufferView,
};
use crate::error::HRESULT_S_OK;
use crate::guids::IID_ID3D12DEVICE;
use crate::pso_abi::D3D12GraphicsPipelineStateDescRaw;
use crate::state::UmaStagingSlotState;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::pso_tests::{bytecode_ref, make_dummy_dxbc};
use crate::tests::render_present_tests::{committed_resource, ok_slot, tex2d_desc};
use crate::tests::uma_device_tests::StaticPipelineResolverFactory;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};
use crate::uma_staging_pool::{
    create_uma_staging_buffer, has_idle_slot_with_capacity, install_uma_staging_buffer,
    release_reserved_uma_staging, select_uma_staging_alloc_size,
};

struct PoolHarness {
    module: D3D12XModule,
    mock: Arc<Mutex<MockGpuState>>,
    rtv_handle: u64,
    gfx_pso: CreatedComObject,
    queue: CreatedComObject,
    alloc: CreatedComObject,
    cmd: CreatedComObject,
    owned: Vec<CreatedComObject>,
}

fn lock_mock(mock: &Arc<Mutex<MockGpuState>>) -> MutexGuard<'_, MockGpuState> {
    match mock.lock() {
        Ok(guard) => guard,
        Err(err) => panic!("mock state poisoned: {err}"),
    }
}

fn make_guest_buffer(bytes: &[u8]) -> GuestBuffer {
    let buf = match GuestBuffer::new_zeroed(bytes.len()) {
        Ok(b) => b,
        Err(err) => panic!("guest buffer alloc failed: {err}"),
    };
    assert!(buf.write_at(0, bytes));
    buf
}

fn setup_pool_harness() -> PoolHarness {
    clear_com_vtables();
    let mock = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock),
    }));
    module.attach_pipeline_resolver_factory(Arc::new(StaticPipelineResolverFactory));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let rt = committed_resource(
        &module,
        dev,
        D3D12_HEAP_TYPE_DEFAULT,
        &tex2d_desc(64, 64, 28, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
    );
    let rtv_desc = D3D12DescriptorHeapDesc {
        heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 2,
        flags: 0,
        node_mask: 1,
    };
    let mut out = 0u64;
    let rtv_heap = create_com_obj(
        &module,
        dev,
        14,
        &[ptr_u64(&raw const rtv_desc), 0, ptr_u64(&raw mut out)],
    );
    let rtv_handle = module
        .invoke_com(rtv_heap.iface_id, rtv_heap.handle, 9, &[])
        .return_value;
    let rt_proxy = make_proxy(ComInterfaceId::D3D12Resource, rt.handle);
    ok_slot(
        &module,
        dev,
        20,
        &[ptr_u64(&raw const rt_proxy), 0, rtv_handle],
    );

    let vs = make_dummy_dxbc(&[(b"SHEX", b"pool_vs")]);
    let gfx_desc = D3D12GraphicsPipelineStateDescRaw {
        vs: bytecode_ref(&vs),
        primitive_topology_type: 3,
        ..D3D12GraphicsPipelineStateDescRaw::default()
    };
    let gfx_pso = create_com_obj(
        &module,
        dev,
        10,
        &[ptr_u64(&raw const gfx_desc), 0, ptr_u64(&raw mut out)],
    );
    let q_desc = D3D12CommandQueueDesc::default();
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out)],
    );
    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out)]);
    let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, gfx_pso.handle);
    let cmd = create_com_obj(
        &module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_p),
            ptr_u64(&raw const gfx_p),
            0,
            ptr_u64(&raw mut out),
        ],
    );
    let owned = vec![cmd, alloc, queue, gfx_pso, rtv_heap, rt, dev];
    PoolHarness {
        module,
        mock,
        rtv_handle,
        gfx_pso,
        queue,
        alloc,
        cmd,
        owned,
    }
}

fn record_raw_vb_draw(h: &PoolHarness, vb: &GuestBuffer, stride: u32, vertices: u32, reset: bool) {
    if reset {
        let alloc_p = make_proxy(ComInterfaceId::D3D12CommandAllocator, h.alloc.handle);
        let gfx_p = make_proxy(ComInterfaceId::D3D12PipelineState, h.gfx_pso.handle);
        ok_slot(
            &h.module,
            h.cmd,
            10,
            &[ptr_u64(&raw const alloc_p), ptr_u64(&raw const gfx_p)],
        );
    }
    ok_slot(
        &h.module,
        h.cmd,
        50,
        &[1, ptr_u64(&raw const h.rtv_handle), 1, 0],
    );
    ok_slot(&h.module, h.cmd, 20, &[4]);
    let vbv = D3D12VertexBufferView {
        buffer_location: vb.addr(),
        size_in_bytes: u32::try_from(vb.len()).unwrap_or(0),
        stride_in_bytes: stride,
    };
    ok_slot(&h.module, h.cmd, 48, &[0, 1, ptr_u64(&raw const vbv)]);
    ok_slot(&h.module, h.cmd, 12, &[u64::from(vertices), 1, 0, 0]);
    ok_slot(&h.module, h.cmd, 9, &[]);
}

fn execute_cmd_result(h: &PoolHarness) -> u64 {
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, h.cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    h.module
        .invoke_com(
            h.queue.iface_id,
            h.queue.handle,
            10,
            &[1, ptr_u64(lists.as_ptr())],
        )
        .return_value
}

fn release_all(h: PoolHarness) {
    for obj in h.owned {
        h.module.release_com(obj.iface_id, obj.handle);
    }
}

#[test]
fn in_flight_submits_rotate_slots_and_reuse_completed_slot_without_realloc() {
    let h = setup_pool_harness();
    let vb = make_guest_buffer(&[0x11u8; 64]);
    record_raw_vb_draw(&h, &vb, 16, 4, false);

    assert_eq!(execute_cmd_result(&h), HRESULT_S_OK);
    assert_eq!(execute_cmd_result(&h), HRESULT_S_OK);

    let (slot0_buf, slot1_buf) = {
        let guard = lock_mock(&h.mock);
        assert_eq!(guard.created_buffers, 2);
        assert_eq!(guard.destroyed_buffers, 0);
        assert_eq!(guard.wait_ticket_calls, 0);
        assert_eq!(guard.uploads.len(), 2);
        assert_ne!(guard.uploads[0].0, guard.uploads[1].0);
        (guard.uploads[0].0, guard.uploads[1].0)
    };

    lock_mock(&h.mock).completed_point = 1;
    assert_eq!(execute_cmd_result(&h), HRESULT_S_OK);
    {
        let guard = lock_mock(&h.mock);
        assert_eq!(guard.created_buffers, 2);
        assert_eq!(guard.destroyed_buffers, 0);
        assert_eq!(guard.wait_ticket_calls, 0);
        assert_eq!(guard.uploads.len(), 3);
        assert_eq!(guard.uploads[2].0, slot0_buf);
        assert_ne!(guard.uploads[2].0, slot1_buf);
    }

    let mock = Arc::clone(&h.mock);
    release_all(h);
    let guard = lock_mock(&mock);
    assert_eq!(guard.created_buffers, 2);
    assert_eq!(guard.destroyed_buffers, 2);
    assert!(guard.destroyed_buffer_handles.contains(&slot0_buf));
    assert!(guard.destroyed_buffer_handles.contains(&slot1_buf));
}

#[test]
fn growing_completed_slot_destroys_only_completed_buffer_never_in_flight() {
    let h = setup_pool_harness();
    let small_vb = make_guest_buffer(&[0x22u8; 64]);
    record_raw_vb_draw(&h, &small_vb, 16, 4, false);

    assert_eq!(execute_cmd_result(&h), HRESULT_S_OK);
    assert_eq!(execute_cmd_result(&h), HRESULT_S_OK);
    let (completed_slot_buf, in_flight_slot_buf) = {
        let guard = lock_mock(&h.mock);
        assert_eq!(guard.uploads.len(), 2);
        (guard.uploads[0].0, guard.uploads[1].0)
    };

    lock_mock(&h.mock).completed_point = 1;
    let big_vb = make_guest_buffer(&[0x77u8; 2048]);
    record_raw_vb_draw(&h, &big_vb, 32, 64, true);
    assert_eq!(execute_cmd_result(&h), HRESULT_S_OK);

    let grown_buf = {
        let guard = lock_mock(&h.mock);
        assert_eq!(guard.created_buffers, 3);
        assert_eq!(guard.destroyed_buffers, 1);
        assert_eq!(guard.destroyed_buffer_handles, vec![completed_slot_buf]);
        assert!(!guard.destroyed_buffer_handles.contains(&in_flight_slot_buf));
        assert_eq!(guard.uploads.len(), 3);
        assert_ne!(guard.uploads[2].0, completed_slot_buf);
        assert_ne!(guard.uploads[2].0, in_flight_slot_buf);
        guard.uploads[2].0
    };

    let mock = Arc::clone(&h.mock);
    release_all(h);
    let guard = lock_mock(&mock);
    assert_eq!(guard.created_buffers, 3);
    assert_eq!(guard.destroyed_buffers, 3);
    assert!(guard.destroyed_buffer_handles.contains(&in_flight_slot_buf));
    assert!(guard.destroyed_buffer_handles.contains(&grown_buf));
}

#[test]
fn failed_submit_leaves_staging_slot_idle_for_immediate_reuse() {
    let h = setup_pool_harness();
    let vb = make_guest_buffer(&[0x33u8; 64]);
    record_raw_vb_draw(&h, &vb, 16, 4, false);

    lock_mock(&h.mock).fail_next_submit = true;
    assert_ne!(execute_cmd_result(&h), HRESULT_S_OK);

    let first_buf = {
        let guard = lock_mock(&h.mock);
        assert_eq!(guard.created_buffers, 1);
        assert_eq!(guard.uploads.len(), 1);
        guard.uploads[0].0
    };

    assert_eq!(execute_cmd_result(&h), HRESULT_S_OK);
    {
        let guard = lock_mock(&h.mock);
        assert_eq!(guard.created_buffers, 1);
        assert_eq!(guard.destroyed_buffers, 0);
        assert_eq!(guard.uploads.len(), 2);
        assert_eq!(guard.uploads[1].0, first_buf);
    }

    let mock = Arc::clone(&h.mock);
    release_all(h);
    assert_eq!(lock_mock(&mock).destroyed_buffers, 1);
}

#[test]
fn overlapping_reservations_never_alias_or_destroy_reserved_slot() {
    let h = setup_pool_harness();
    let Some(dev_obj) = h.owned.last().copied() else {
        panic!("missing device object");
    };
    let dev_handle = dev_obj.handle;
    let gpu_dev = {
        let Ok(tables) = h.module.inner.lock_tables() else {
            panic!("tables poisoned");
        };
        let Some(dev) = tables.gpu_device_for(dev_handle) else {
            panic!("missing gpu device");
        };
        dev
    };

    let Ok(first_buf) = create_uma_staging_buffer(gpu_dev.as_ref(), 64) else {
        panic!("first staging buffer alloc failed");
    };
    let Ok(second_buf) = create_uma_staging_buffer(gpu_dev.as_ref(), 2048) else {
        panic!("second staging buffer alloc failed");
    };
    {
        let Ok(mut tables) = h.module.inner.lock_tables() else {
            panic!("tables poisoned");
        };
        let first_install = install_uma_staging_buffer(
            &mut tables,
            dev_handle,
            gpu_dev.as_ref(),
            64,
            Some((first_buf, 64)),
        );
        assert_eq!(first_install.ok(), Some((Some(first_buf), None)));

        let slots = tables
            .devices
            .get(&dev_handle)
            .map_or(&[][..], |dev| dev.uma_staging_slots.as_slice());
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].state, UmaStagingSlotState::Reserved);
        assert_eq!(
            has_idle_slot_with_capacity(gpu_dev.as_ref(), slots, 64).ok(),
            Some(false)
        );
        assert_eq!(
            select_uma_staging_alloc_size(gpu_dev.as_ref(), slots, 64).ok(),
            Some(Some(64))
        );
        let overlap_without_alloc =
            install_uma_staging_buffer(&mut tables, dev_handle, gpu_dev.as_ref(), 64, None);
        assert_eq!(overlap_without_alloc.ok(), Some((None, None)));

        let second_install = install_uma_staging_buffer(
            &mut tables,
            dev_handle,
            gpu_dev.as_ref(),
            2048,
            Some((second_buf, 2048)),
        );
        assert_eq!(second_install.ok(), Some((Some(second_buf), None)));

        let slots = tables
            .devices
            .get(&dev_handle)
            .map_or(&[][..], |dev| dev.uma_staging_slots.as_slice());
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0].buffer, first_buf);
        assert_eq!(slots[0].state, UmaStagingSlotState::Reserved);
        assert_eq!(slots[1].buffer, second_buf);
        assert_eq!(slots[1].state, UmaStagingSlotState::Reserved);

        release_reserved_uma_staging(&mut tables, dev_handle, first_buf);
        let third_install =
            install_uma_staging_buffer(&mut tables, dev_handle, gpu_dev.as_ref(), 64, None);
        assert_eq!(third_install.ok(), Some((Some(first_buf), None)));
        release_reserved_uma_staging(&mut tables, dev_handle, first_buf);
        release_reserved_uma_staging(&mut tables, dev_handle, second_buf);
    }

    let mock = Arc::clone(&h.mock);
    release_all(h);
    let guard = lock_mock(&mock);
    assert_eq!(guard.created_buffers, 2);
    assert_eq!(guard.destroyed_buffers, 2);
    assert!(guard.destroyed_buffer_handles.contains(&first_buf));
    assert!(guard.destroyed_buffer_handles.contains(&second_buf));
}

#[test]
fn failed_upload_releases_reserved_staging_slot_for_immediate_reuse() {
    let h = setup_pool_harness();
    let vb = make_guest_buffer(&[0x44u8; 64]);
    record_raw_vb_draw(&h, &vb, 16, 4, false);

    lock_mock(&h.mock).fail_next_upload_count = 1;
    assert_ne!(execute_cmd_result(&h), HRESULT_S_OK);
    {
        let guard = lock_mock(&h.mock);
        assert_eq!(guard.created_buffers, 1);
        assert_eq!(guard.destroyed_buffers, 0);
        assert_eq!(guard.uploads.len(), 0);
    }

    assert_eq!(execute_cmd_result(&h), HRESULT_S_OK);
    {
        let guard = lock_mock(&h.mock);
        assert_eq!(guard.created_buffers, 1);
        assert_eq!(guard.destroyed_buffers, 0);
        assert_eq!(guard.uploads.len(), 1);
    }

    let mock = Arc::clone(&h.mock);
    release_all(h);
    assert_eq!(lock_mock(&mock).destroyed_buffers, 1);
}
