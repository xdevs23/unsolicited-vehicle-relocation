// SPDX-License-Identifier: MIT

use std::sync::{Arc, Barrier, Mutex};
use std::thread;

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::{BarrierStage, GraphicsBackendConsumer};
use uvr_runtime_core::{ApiModule, ComDispatcher, CreatedComObject, SymbolKey};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12CommandQueueDesc, D3D12HeapDesc,
    D3D12HeapProperties, D3D12Range, D3D12ResourceAllocationInfo, D3D12ResourceDesc,
    D3D12ResourceDesc1, DxgiSampleDesc,
};
use crate::cmdlist_com::map_resource_state_to_stage;
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::guids::IID_ID3D12DEVICE;
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};
use crate::tests::{create_com_obj, make_proxy, ptr_u64};

fn invoke_hr(module: &D3D12XModule, obj: CreatedComObject, slot: u16, args: &[u64]) -> u64 {
    module
        .invoke_com(obj.iface_id, obj.handle, slot, args)
        .return_value
}

fn setup_mock_device() -> (D3D12XModule, Arc<Mutex<MockGpuState>>, CreatedComObject) {
    clear_com_vtables();
    let mock_state = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock_state),
    }));
    let dev = open_test_device(&module);
    (module, mock_state, dev)
}

fn open_test_device(module: &D3D12XModule) -> CreatedComObject {
    let params = [1u32, 0, 0, 0];
    let iid_dev = IID_ID3D12DEVICE;
    let mut out_slot = 0u64;
    let res = module.invoke(
        &SymbolKey::Name(String::from("D3D12XboxCreateDevice")),
        &[
            0,
            ptr_u64(params.as_ptr()),
            ptr_u64(&raw const iid_dev),
            ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(res.return_value, HRESULT_S_OK);
    let Some(dev) = res.created_object else {
        panic!("expected device");
    };
    dev
}

fn buffer_desc(width: u64) -> D3D12ResourceDesc {
    D3D12ResourceDesc {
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
    }
}

fn create_committed_buf(
    module: &D3D12XModule,
    dev: CreatedComObject,
    heap_type: u32,
    width: u64,
) -> CreatedComObject {
    let props = D3D12HeapProperties {
        heap_type,
        ..D3D12HeapProperties::default()
    };
    let rdesc = buffer_desc(width);
    let mut out_slot = 0u64;
    create_com_obj(
        module,
        dev,
        27,
        &[
            ptr_u64(&raw const props),
            0,
            ptr_u64(&raw const rdesc),
            0,
            0,
            0,
            ptr_u64(&raw mut out_slot),
        ],
    )
}

fn create_queue_alloc_cmd(
    module: &D3D12XModule,
    dev: CreatedComObject,
) -> (CreatedComObject, CreatedComObject, CreatedComObject) {
    let mut out_slot = 0u64;
    let q_desc = D3D12CommandQueueDesc::default();
    let q = create_com_obj(
        module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let alloc = create_com_obj(module, dev, 9, &[0, 0, ptr_u64(&raw mut out_slot)]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let cmd = create_com_obj(
        module,
        dev,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_proxy),
            0,
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    (q, alloc, cmd)
}

#[test]
fn placed_resources_alias_validate_bounds_and_release_after_device() {
    let (module, mock_state, dev) = setup_mock_device();
    let other_dev = open_test_device(&module);
    let heap_desc = D3D12HeapDesc {
        size_in_bytes: 131_072,
        properties: D3D12HeapProperties {
            heap_type: D3D12_HEAP_TYPE_UPLOAD,
            ..D3D12HeapProperties::default()
        },
        alignment: 65_536,
        ..D3D12HeapDesc::default()
    };
    let mut out_slot = 0u64;
    let heap = create_com_obj(
        &module,
        dev,
        28,
        &[ptr_u64(&raw const heap_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let heap_proxy = make_proxy(ComInterfaceId::D3D12Heap, heap.handle);
    let rdesc = buffer_desc(65_536);
    let placed_args = [
        ptr_u64(&raw const heap_proxy),
        0,
        ptr_u64(&raw const rdesc),
        0,
        0,
        0,
        ptr_u64(&raw mut out_slot),
    ];
    let placed_a = create_com_obj(&module, dev, 29, &placed_args);
    let placed_b = create_com_obj(&module, dev, 29, &placed_args);
    assert_eq!(
        module
            .invoke_com(placed_a.iface_id, placed_a.handle, 11, &[])
            .return_value,
        module
            .invoke_com(placed_b.iface_id, placed_b.handle, 11, &[])
            .return_value
    );

    let oob_args = [
        ptr_u64(&raw const heap_proxy),
        100_000,
        ptr_u64(&raw const rdesc),
        0,
        0,
        0,
        ptr_u64(&raw mut out_slot),
    ];
    assert_eq!(invoke_hr(&module, dev, 29, &oob_args), HRESULT_E_INVALIDARG);
    assert_eq!(
        invoke_hr(&module, other_dev, 29, &placed_args),
        HRESULT_E_INVALIDARG
    );

    let (q, alloc, cmd) = create_queue_alloc_cmd(&module, dev);
    let src_proxy = make_proxy(ComInterfaceId::D3D12Resource, placed_a.handle);
    let dst_proxy = make_proxy(ComInterfaceId::D3D12Resource, placed_b.handle);
    let copy = [
        ptr_u64(&raw const dst_proxy),
        0,
        ptr_u64(&raw const src_proxy),
        0,
        64,
    ];
    let cmd_p = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_p)];
    assert_eq!(invoke_hr(&module, cmd, 15, &copy), HRESULT_S_OK);
    assert_eq!(invoke_hr(&module, cmd, 9, &[]), HRESULT_S_OK);
    assert_eq!(
        invoke_hr(&module, q, 10, &[1, ptr_u64(lists.as_ptr())]),
        HRESULT_S_OK
    );
    for obj in [cmd, alloc, q, dev, other_dev, placed_a, placed_b, heap] {
        module.release_com(obj.iface_id, obj.handle);
    }
    let Ok(guard) = mock_state.lock() else {
        panic!("mock state poisoned");
    };
    assert_eq!((guard.created_buffers, guard.destroyed_buffers), (1, 1));
}

#[test]
fn map_validation_and_persistent_flush_work() {
    let (module, mock_state, dev) = setup_mock_device();
    let def_res = create_committed_buf(&module, dev, D3D12_HEAP_TYPE_DEFAULT, 256);
    let mut mapped = 0u64;
    let map_args = [0, 0, ptr_u64(&raw mut mapped)];
    assert_eq!(
        invoke_hr(&module, def_res, 8, &map_args),
        HRESULT_E_INVALIDARG
    );

    let src = create_committed_buf(&module, dev, D3D12_HEAP_TYPE_UPLOAD, 256);
    assert_eq!(invoke_hr(&module, src, 9, &[0, 0]), HRESULT_E_INVALIDARG);
    assert_eq!(invoke_hr(&module, src, 8, &map_args), HRESULT_S_OK);
    let bad_range = D3D12Range { begin: 0, end: 512 };
    assert_eq!(
        invoke_hr(&module, src, 9, &[0, ptr_u64(&raw const bad_range)]),
        HRESULT_E_INVALIDARG
    );
    // SAFETY: `mapped` was returned by `Map` for a 256-byte live upload buffer.
    unsafe {
        let p = std::ptr::with_exposed_provenance_mut::<u32>(usize::try_from(mapped).unwrap_or(0));
        std::ptr::write(p, 0x1122_3344u32);
    }

    let (q, alloc, cmd) = create_queue_alloc_cmd(&module, dev);
    let src_proxy = make_proxy(ComInterfaceId::D3D12Resource, src.handle);
    let dst_proxy = make_proxy(ComInterfaceId::D3D12Resource, def_res.handle);
    let copy_args = [
        ptr_u64(&raw const dst_proxy),
        0,
        ptr_u64(&raw const src_proxy),
        0,
        64,
    ];
    assert_eq!(
        module
            .invoke_com(cmd.iface_id, cmd.handle, 15, &copy_args)
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(cmd.iface_id, cmd.handle, 9, &[])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(cmd.iface_id, cmd.handle, 15, &copy_args)
            .return_value,
        HRESULT_E_INVALIDARG
    );

    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    assert_eq!(
        module
            .invoke_com(q.iface_id, q.handle, 10, &[1, ptr_u64(lists.as_ptr())])
            .return_value,
        HRESULT_S_OK
    );
    let guard = match mock_state.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    assert_eq!(guard.uploads.len(), 1);
    drop(guard);

    module.release_com(cmd.iface_id, cmd.handle);
    module.release_com(alloc.iface_id, alloc.handle);
    module.release_com(q.iface_id, q.handle);
    module.release_com(src.iface_id, src.handle);
    module.release_com(def_res.iface_id, def_res.handle);
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn alloc_info2_and_barrier_stage_mapping_work() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = open_test_device(&module);

    let descs1 = [
        D3D12ResourceDesc1::from_desc(buffer_desc(4096)),
        D3D12ResourceDesc1::from_desc(buffer_desc(8192)),
    ];
    let mut alloc_ret = D3D12ResourceAllocationInfo::default();
    let mut info1 = [[0u64; 3]; 2];
    let ret_ptr = ptr_u64(&raw mut alloc_ret);
    assert_eq!(
        module
            .invoke_com(
                dev.iface_id,
                dev.handle,
                68,
                &[
                    ret_ptr,
                    0,
                    2,
                    ptr_u64(descs1.as_ptr()),
                    ptr_u64(info1.as_mut_ptr()),
                ],
            )
            .return_value,
        ret_ptr
    );
    assert_eq!(alloc_ret.size_in_bytes, 131_072);
    assert_eq!(info1[1][0], 65_536);

    assert_eq!(
        map_resource_state_to_stage(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
        BarrierStage::All
    );
    assert_eq!(
        map_resource_state_to_stage(D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        BarrierStage::All
    );
    assert_eq!(
        map_resource_state_to_stage(D3D12_RESOURCE_STATE_COPY_DEST),
        BarrierStage::Copy
    );
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn fence_null_event_waits_for_signal_and_pre_registered_event_spawns_waiter() {
    let (module, mock_state, dev) = setup_mock_device();
    let mut out_slot = 0u64;
    let fence = create_com_obj(&module, dev, 36, &[0, 3, 0, ptr_u64(&raw mut out_slot)]);
    assert_eq!(
        module
            .invoke_com(fence.iface_id, fence.handle, 11, &[])
            .return_value,
        3
    );

    let mod_bg = module.clone();
    let barrier = Arc::new(Barrier::new(2));
    let barrier_bg = Arc::clone(&barrier);
    let sig_thread = thread::spawn(move || {
        let is_leader = barrier_bg.wait().is_leader();
        assert_eq!(
            mod_bg
                .invoke_com(fence.iface_id, fence.handle, 10, &[4])
                .return_value,
            HRESULT_S_OK
        );
        is_leader
    });
    let main_leader = barrier.wait().is_leader();
    assert_eq!(
        module
            .invoke_com(fence.iface_id, fence.handle, 9, &[4, 0])
            .return_value,
        HRESULT_S_OK
    );
    let Ok(bg_leader) = sig_thread.join() else {
        panic!("signal thread panicked");
    };
    assert_ne!(main_leader, bg_leader);
    assert_eq!(
        module
            .invoke_com(fence.iface_id, fence.handle, 8, &[])
            .return_value,
        4
    );

    let (q, alloc, cmd) = create_queue_alloc_cmd(&module, dev);
    assert_eq!(
        module
            .invoke_com(cmd.iface_id, cmd.handle, 9, &[])
            .return_value,
        HRESULT_S_OK
    );
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let lists = [ptr_u64(&raw const cmd_proxy)];
    assert_eq!(
        module
            .invoke_com(q.iface_id, q.handle, 10, &[1, ptr_u64(lists.as_ptr())])
            .return_value,
        HRESULT_S_OK
    );

    assert_eq!(
        module
            .invoke_com(fence.iface_id, fence.handle, 9, &[8, 0x100])
            .return_value,
        HRESULT_S_OK
    );
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, fence.handle);
    assert_eq!(
        module
            .invoke_com(
                q.iface_id,
                q.handle,
                14,
                &[ptr_u64(&raw const fence_proxy), 8],
            )
            .return_value,
        HRESULT_S_OK
    );

    let wait_cv = match mock_state.lock() {
        Ok(g) => Arc::clone(&g.wait_cv),
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    let guard = match mock_state.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    let guard = match wait_cv.wait_while(guard, |st| st.completed_point < 1) {
        Ok(g) => g,
        Err(err) => panic!("wait_while poisoned: {err}"),
    };
    assert!(guard.completed_point >= 1);
    drop(guard);

    module.release_com(cmd.iface_id, cmd.handle);
    module.release_com(alloc.iface_id, alloc.handle);
    module.release_com(q.iface_id, q.handle);
    module.release_com(fence.iface_id, fence.handle);
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn small_resource_alignment_only_applies_to_eligible_small_textures() {
    use crate::abi::{
        D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT, D3D12ResourceDesc, DxgiSampleDesc,
    };
    use crate::resource_alloc::compute_resource_allocation_info;
    let mut small = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
        width: 128,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 98,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        ..D3D12ResourceDesc::default()
    };
    assert_eq!(
        compute_resource_allocation_info(&small).map(|a| a.alignment),
        Some(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT)
    );
    small.width = 512;
    small.height = 512;
    assert_eq!(
        compute_resource_allocation_info(&small).map(|a| a.alignment),
        Some(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)
    );
    small.width = 128;
    small.height = 128;
    small.layout = 0x105;
    assert_eq!(
        compute_resource_allocation_info(&small).map(|a| a.alignment),
        Some(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)
    );
}
