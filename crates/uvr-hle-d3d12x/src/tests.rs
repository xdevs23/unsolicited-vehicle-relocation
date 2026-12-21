// SPDX-License-Identifier: MIT

#[path = "tests_allocation_info.rs"]
mod allocation_info_tests;
#[path = "tests_descriptors.rs"]
mod descriptor_binding_tests;
#[path = "tests_descriptor_heap.rs"]
mod descriptor_heap_tests;
#[path = "tests_fence_worker.rs"]
mod fence_worker_tests;
#[path = "tests_frame_pacing.rs"]
mod frame_pacing_tests;
#[path = "tests_lifecycle.rs"]
mod lifecycle_tests;
#[path = "tests_mock_gfx.rs"]
pub(crate) mod mock_gfx;
#[path = "tests_pso_cmdlist.rs"]
mod pso_cmdlist_tests;
#[path = "tests_pso_digest.rs"]
mod pso_digest_tests;
#[path = "tests_pso_submit.rs"]
mod pso_submit_tests;
#[path = "tests_pso_telemetry.rs"]
mod pso_telemetry_tests;
#[path = "tests_pso.rs"]
pub(crate) mod pso_tests;
#[path = "tests_render_present.rs"]
pub(crate) mod render_present_tests;
#[path = "tests_rootsig.rs"]
mod rootsig_tests;
#[path = "tests_uma_device.rs"]
pub(crate) mod uma_device_tests;
#[forbid(unsafe_code)]
#[path = "tests_viewports.rs"]
mod viewport_tests;

use std::sync::{Arc, Mutex};

use uvr_bridge_abi::{ComInterfaceId, ComProxyHeader, clear_com_vtables};
use uvr_gfx_core::GraphicsBackendConsumer;
use uvr_runtime_core::{ApiModule, ComDispatcher, CreatedComObject, SymbolKey};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12CommandQueueDesc, D3D12DescriptorHeapDesc,
    D3D12HeapProperties, D3D12Luid, D3D12ResourceBarrierRaw, D3D12ResourceDesc, DxgiSampleDesc,
};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_S_OK};
use crate::guids::{
    Guid, IID_ID3D12DEVICE, IID_ID3D12DEVICE9, IID_ID3D12DEVICE10, IID_ID3D12DEVICE11,
    IID_ID3D12DEVICE12,
};
use crate::tests::mock_gfx::{MockGpuState, MockGraphicsBackend};

pub(crate) fn create_com_obj(
    module: &D3D12XModule,
    parent: CreatedComObject,
    slot: u16,
    args: &[u64],
) -> CreatedComObject {
    let outcome = module.invoke_com(parent.iface_id, parent.handle, slot, args);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    let Some(obj) = outcome.created_object else {
        panic!("expected COM object from slot {slot}");
    };
    obj
}

pub(crate) fn ptr_u64<T>(p: *const T) -> u64 {
    u64::try_from(p.addr()).unwrap_or(0)
}

pub(crate) fn make_proxy(iface: ComInterfaceId, handle: u64) -> ComProxyHeader {
    ComProxyHeader {
        vtbl: 0x1000,
        refs: 1,
        iface_id: iface.as_u32(),
        handle,
    }
}

fn verify_device_sret_and_descriptor_heap(module: &D3D12XModule, dev: CreatedComObject) {
    let mut out_slot = 0u64;
    let mut luid = D3D12Luid::default();
    let luid_ptr = ptr_u64(&raw mut luid);
    assert_eq!(
        module
            .invoke_com(dev.iface_id, dev.handle, 43, &[luid_ptr])
            .return_value,
        luid_ptr
    );
    assert_eq!(luid.low_part, 0x4433_2211);

    let mut custom_props = D3D12HeapProperties::default();
    let props_ptr = ptr_u64(&raw mut custom_props);
    assert_eq!(
        module
            .invoke_com(
                dev.iface_id,
                dev.handle,
                26,
                &[props_ptr, 1, u64::from(D3D12_HEAP_TYPE_UPLOAD)],
            )
            .return_value,
        props_ptr
    );
    assert_eq!(custom_props.heap_type, 4);

    let dh_desc = D3D12DescriptorHeapDesc {
        heap_type: 0,
        num_descriptors: 64,
        flags: 1,
        node_mask: 1,
    };
    let dh_obj = create_com_obj(
        module,
        dev,
        14,
        &[ptr_u64(&raw const dh_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let mut got_desc = D3D12DescriptorHeapDesc::default();
    let got_desc_ptr = ptr_u64(&raw mut got_desc);
    assert_eq!(
        module
            .invoke_com(dh_obj.iface_id, dh_obj.handle, 8, &[got_desc_ptr])
            .return_value,
        got_desc_ptr
    );
    assert_eq!(got_desc, dh_desc);
    let cpu_start = module
        .invoke_com(dh_obj.iface_id, dh_obj.handle, 9, &[])
        .return_value;
    let gpu_start = module
        .invoke_com(dh_obj.iface_id, dh_obj.handle, 10, &[])
        .return_value;
    assert_ne!(cpu_start, 0);
    assert_ne!(gpu_start, 0);
    module.release_com(dh_obj.iface_id, dh_obj.handle);
}

fn record_copy_and_barrier(
    module: &D3D12XModule,
    cmd_obj: CreatedComObject,
    src_obj: CreatedComObject,
    dst_obj: CreatedComObject,
) {
    let src_proxy = make_proxy(ComInterfaceId::D3D12Resource, src_obj.handle);
    let dst_proxy = make_proxy(ComInterfaceId::D3D12Resource, dst_obj.handle);
    assert_eq!(
        module
            .invoke_com(
                cmd_obj.iface_id,
                cmd_obj.handle,
                15,
                &[
                    ptr_u64(&raw const dst_proxy),
                    0,
                    ptr_u64(&raw const src_proxy),
                    0,
                    64,
                ],
            )
            .return_value,
        HRESULT_S_OK
    );
    let barrier = D3D12ResourceBarrierRaw {
        barrier_type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        flags: 0,
        payload: [ptr_u64(&raw const dst_proxy), 0x400u64 << 32, 0x80],
    };
    assert_eq!(
        module
            .invoke_com(
                cmd_obj.iface_id,
                cmd_obj.handle,
                26,
                &[1, ptr_u64(&raw const barrier)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(
                cmd_obj.iface_id,
                cmd_obj.handle,
                51,
                &[0, 1, u64::from(0.5f32.to_bits()), 0, 0, 0],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(
                cmd_obj.iface_id,
                cmd_obj.handle,
                66,
                &[u64::from(0.1f32.to_bits()), u64::from(0.9f32.to_bits())],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(cmd_obj.iface_id, cmd_obj.handle, 9, &[])
            .return_value,
        HRESULT_S_OK
    );
}

fn record_and_execute_copy_fence(
    module: &D3D12XModule,
    dev: CreatedComObject,
    src_obj: CreatedComObject,
    dst_obj: CreatedComObject,
) {
    let mut out_slot = 0u64;
    let q_desc = D3D12CommandQueueDesc {
        queue_type: 0,
        ..D3D12CommandQueueDesc::default()
    };
    let q_obj = create_com_obj(
        module,
        dev,
        8,
        &[ptr_u64(&raw const q_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    let alloc_obj = create_com_obj(module, dev, 9, &[0, 0, ptr_u64(&raw mut out_slot)]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc_obj.handle);
    let cmd_obj = create_com_obj(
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
    record_copy_and_barrier(module, cmd_obj, src_obj, dst_obj);

    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd_obj.handle);
    let cmd_list_arr = [ptr_u64(&raw const cmd_proxy)];
    assert_eq!(
        module
            .invoke_com(
                q_obj.iface_id,
                q_obj.handle,
                10,
                &[1, ptr_u64(cmd_list_arr.as_ptr())],
            )
            .return_value,
        HRESULT_S_OK
    );

    let fence_obj = create_com_obj(module, dev, 36, &[0, 0, 0, ptr_u64(&raw mut out_slot)]);
    let fence_proxy = make_proxy(ComInterfaceId::D3D12Fence, fence_obj.handle);
    assert_eq!(
        module
            .invoke_com(
                q_obj.iface_id,
                q_obj.handle,
                14,
                &[ptr_u64(&raw const fence_proxy), 7],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(fence_obj.iface_id, fence_obj.handle, 9, &[7, 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(fence_obj.iface_id, fence_obj.handle, 8, &[])
            .return_value,
        7
    );

    module.release_com(fence_obj.iface_id, fence_obj.handle);
    module.release_com(cmd_obj.iface_id, cmd_obj.handle);
    module.release_com(alloc_obj.iface_id, alloc_obj.handle);
    module.release_com(q_obj.iface_id, q_obj.handle);
}

#[test]
fn d3d12_device_resource_cmdlist_queue_and_fence_drive_graphics_backend() {
    clear_com_vtables();
    let mock_state = Arc::new(Mutex::new(MockGpuState::new()));
    let module = D3D12XModule::new();
    module.attach_graphics_backend(Arc::new(MockGraphicsBackend {
        state: Arc::clone(&mock_state),
    }));

    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let mut out_slot = 0u64;
    verify_device_sret_and_descriptor_heap(&module, dev);

    let heap_props = D3D12HeapProperties {
        heap_type: D3D12_HEAP_TYPE_UPLOAD,
        ..D3D12HeapProperties::default()
    };
    let res_desc = buffer_desc(256);
    let res_args = [
        ptr_u64(&raw const heap_props),
        0,
        ptr_u64(&raw const res_desc),
        0,
        0,
        0,
        ptr_u64(&raw mut out_slot),
    ];
    let src_obj = create_com_obj(&module, dev, 27, &res_args);
    let dst_obj = create_com_obj(&module, dev, 27, &res_args);

    let mut mapped_ptr = 0u64;
    assert_eq!(
        module
            .invoke_com(
                src_obj.iface_id,
                src_obj.handle,
                8,
                &[0, 0, ptr_u64(&raw mut mapped_ptr)],
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_ne!(mapped_ptr, 0);
    // SAFETY: `mapped_ptr` was returned by `ID3D12Resource::Map` for a 256-byte live resource.
    unsafe {
        let p =
            std::ptr::with_exposed_provenance_mut::<u32>(usize::try_from(mapped_ptr).unwrap_or(0));
        std::ptr::write(p, 0xCAFE_BABEu32);
    }
    assert_eq!(
        module
            .invoke_com(src_obj.iface_id, src_obj.handle, 9, &[0, 0])
            .return_value,
        HRESULT_S_OK
    );

    record_and_execute_copy_fence(&module, dev, src_obj, dst_obj);

    module.release_com(src_obj.iface_id, src_obj.handle);
    module.release_com(dst_obj.iface_id, dst_obj.handle);
    module.release_com(dev.iface_id, dev.handle);

    let guard = match mock_state.lock() {
        Ok(g) => g,
        Err(err) => panic!("mock state poisoned: {err}"),
    };
    assert_eq!(guard.created_buffers, 2);
    assert_eq!(guard.destroyed_buffers, 2);
    assert_eq!(guard.uploads.len(), 1);
    assert_eq!(guard.submitted_ops.len(), 2);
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

pub(crate) fn create_device_with_iid(module: &D3D12XModule, iid: Guid) -> CreatedComObject {
    let dev_params = [1u32, 0, 0, 0];
    let mut out_slot = 0u64;
    let create = module.invoke(
        &SymbolKey::Name(String::from("D3D12XboxCreateDevice")),
        &[
            0,
            ptr_u64(dev_params.as_ptr()),
            ptr_u64(&raw const iid),
            ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(create.return_value, HRESULT_S_OK);
    let Some(dev) = create.created_object else {
        panic!("D3D12XboxCreateDevice returned no device");
    };
    dev
}

#[test]
fn d3d12_console_create_device_and_query_interface_accept_device9_through_device12() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE11);
    assert_eq!(dev.iface_id, ComInterfaceId::D3D12Device.as_u32());

    for iid in [
        IID_ID3D12DEVICE9,
        IID_ID3D12DEVICE10,
        IID_ID3D12DEVICE11,
        IID_ID3D12DEVICE12,
    ] {
        let mut qi_out = 0u64;
        let qi = module.invoke_com(
            dev.iface_id,
            dev.handle,
            0,
            &[ptr_u64(&raw const iid), ptr_u64(&raw mut qi_out)],
        );
        assert_eq!(qi.return_value, HRESULT_S_OK);
        let Some(obj) = qi.created_object else {
            panic!("QueryInterface returned no object for {iid}");
        };
        assert_eq!(obj.handle, dev.handle);
    }

    let unknown = Guid::new(0xAAAA_BBBB, 0xCCCC, 0xDDDD, [0xEE; 8]);
    let mut qi_bad_out = 0xDEADu64;
    let qi_bad = module.invoke_com(
        dev.iface_id,
        dev.handle,
        0,
        &[ptr_u64(&raw const unknown), ptr_u64(&raw mut qi_bad_out)],
    );
    assert_eq!(qi_bad.return_value, HRESULT_E_NOINTERFACE);
    assert_eq!(qi_bad_out, 0);

    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn d3d12_device_console_extension_slots_create_objects_and_place_resources() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let mut out_slot = 0u64;
    let out_ptr = ptr_u64(&raw mut out_slot);

    let q_desc = D3D12CommandQueueDesc::default();
    let q_x = create_com_obj(&module, dev, 48, &[ptr_u64(&raw const q_desc), 0, out_ptr]);
    assert_eq!(q_x.iface_id, ComInterfaceId::D3D12CommandQueue.as_u32());

    let alloc = create_com_obj(&module, dev, 9, &[0, 0, out_ptr]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let cmd_desc = [0u32; 4];
    let cmd_x = create_com_obj(
        &module,
        dev,
        73,
        &[
            ptr_u64(cmd_desc.as_ptr()),
            ptr_u64(&raw const alloc_proxy),
            0,
            0,
            out_ptr,
        ],
    );
    assert_eq!(
        cmd_x.iface_id,
        ComInterfaceId::D3D12GraphicsCommandList.as_u32()
    );

    let r78 = module.invoke_com(dev.iface_id, dev.handle, 78, &[0, 16_667, 0, 0]);
    assert_eq!(r78.return_value, HRESULT_S_OK);
    let r79 = module.invoke_com(dev.iface_id, dev.handle, 79, &[0, 0, 0, 0]);
    assert_eq!(r79.return_value, HRESULT_S_OK);

    let res_desc = buffer_desc(65_536);
    let desc_ptr = ptr_u64(&raw const res_desc);
    let bad_va = module.invoke_com(
        dev.iface_id,
        dev.handle,
        133,
        &[0, desc_ptr, 0, 0, 0, out_ptr],
    );
    assert_eq!(bad_va.return_value, HRESULT_E_INVALIDARG);

    let placed_va = 0x0000_0200_0000_0000u64;
    let placed = create_com_obj(&module, dev, 133, &[placed_va, desc_ptr, 0, 0, 0, out_ptr]);
    assert_eq!(placed.iface_id, ComInterfaceId::D3D12Resource.as_u32());
    let gpu_va = module.invoke_com(placed.iface_id, placed.handle, 11, &[]);
    assert_eq!(gpu_va.return_value, placed_va);

    module.release_com(placed.iface_id, placed.handle);
    module.release_com(cmd_x.iface_id, cmd_x.handle);
    module.release_com(alloc.iface_id, alloc.handle);
    module.release_com(q_x.iface_id, q_x.handle);
    module.release_com(dev.iface_id, dev.handle);
}
