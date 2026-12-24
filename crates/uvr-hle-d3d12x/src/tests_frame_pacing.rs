// SPDX-License-Identifier: MIT

use std::mem::align_of;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_runtime_core::{
    ComCallbackRequest, ComDispatcher, ComInvokeContext, ComInvokeOutcome, HostFreeRequest,
};

use crate::D3D12XModule;
use crate::abi::{
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12CommandQueueDesc, D3D12HeapProperties, D3D12PlacedSubresourceFootprint, D3D12ResourceDesc,
    DxgiSampleDesc, XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS, effective_mip_levels,
};
use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_OUTOFMEMORY, HRESULT_S_OK};
use crate::guids::IID_ID3D12DEVICE;
use crate::queue_present::prepare_present_on_tables;
use crate::resource_alloc::compute_resource_allocation_info;
use crate::tests::direct::DirectTables;
use crate::tests::{create_com_obj, create_device_with_iid, make_proxy, ptr_u64};

#[test]
fn fence_slot_12_returns_live_atomic_pointer_updated_by_signal() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let mut out_slot = 0u64;
    let fence = create_com_obj(&module, dev, 36, &[7, 0, 0, ptr_u64(&raw mut out_slot)]);
    assert_eq!(fence.iface_id, ComInterfaceId::D3D12Fence.as_u32());

    let ptr_addr = module
        .invoke_com(fence.iface_id, fence.handle, 12, &[])
        .return_value;
    assert_ne!(ptr_addr, 0);
    let Ok(raw_addr) = usize::try_from(ptr_addr) else {
        panic!("fence completed_value_ptr out of usize range");
    };
    assert!(raw_addr.is_multiple_of(align_of::<AtomicU64>()));

    let cell_ptr = std::ptr::with_exposed_provenance::<AtomicU64>(raw_addr);
    // SAFETY: `ID3D12Fence::slot_12` returned the address of the fence's live heap-allocated `AtomicU64` cell.
    assert_eq!(unsafe { (*cell_ptr).load(Ordering::Acquire) }, 7);

    assert_eq!(
        module
            .invoke_com(fence.iface_id, fence.handle, 10, &[42])
            .return_value,
        HRESULT_S_OK
    );
    // SAFETY: The fence remains alive until `release_com` below, so the boxed `AtomicU64` cell stays valid at the same address.
    assert_eq!(unsafe { (*cell_ptr).load(Ordering::Acquire) }, 42);

    let ptr_again = module
        .invoke_com(fence.iface_id, fence.handle, 12, &[])
        .return_value;
    assert_eq!(ptr_again, ptr_addr);

    assert_eq!(
        module
            .invoke_com(ComInterfaceId::D3D12Fence.as_u32(), 0xDEAD_BEEF, 12, &[])
            .return_value,
        0
    );

    module.release_com(fence.iface_id, fence.handle);
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn device_slot_80_and_81_wait_frame_event_and_get_frame_statistics() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let mut token1 = 0u64;
    let out1 = module.invoke_com(
        dev.iface_id,
        dev.handle,
        80,
        &[0, 0, 0, 0, ptr_u64(&raw mut token1)],
    );
    assert_eq!(out1.return_value, HRESULT_S_OK);
    assert_ne!(token1, 0);

    let mut token2 = 0u64;
    let out2 = module.invoke_com(
        dev.iface_id,
        dev.handle,
        80,
        &[0, 0, 0, 0, ptr_u64(&raw mut token2)],
    );
    assert_eq!(out2.return_value, HRESULT_S_OK);
    assert!(token2 > token1);

    let out_null = module.invoke_com(dev.iface_id, dev.handle, 80, &[0, 0, 0, 0, 0]);
    assert_eq!(out_null.return_value, HRESULT_S_OK);

    let mut token4 = 0u64;
    let out4 = module.invoke_com(
        dev.iface_id,
        dev.handle,
        80,
        &[0, 0, 0, 0, ptr_u64(&raw mut token4)],
    );
    assert_eq!(out4.return_value, HRESULT_S_OK);
    assert!(token4 > token2);

    let mut stats_count = 99u32;
    let stats_out = module.invoke_com(
        dev.iface_id,
        dev.handle,
        81,
        &[0, 0, ptr_u64(&raw mut stats_count), 0],
    );
    assert_eq!(stats_out.return_value, HRESULT_S_OK);
    assert_eq!(stats_count, 0);

    let stats_null = module.invoke_com(dev.iface_id, dev.handle, 81, &[0, 0, 0, 0]);
    assert_eq!(stats_null.return_value, HRESULT_S_OK);

    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn command_queue_present_x_increments_count_and_slot_35_executes_command_lists() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let queue_desc = D3D12CommandQueueDesc {
        queue_type: 0,
        priority: 0,
        flags: 0,
        node_mask: 1,
    };
    let mut out_slot = 0u64;
    let queue = create_com_obj(
        &module,
        dev,
        8,
        &[
            ptr_u64(&raw const queue_desc),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );

    let p1 = module.invoke_com(queue.iface_id, queue.handle, 32, &[1, 0, 0]);
    assert_eq!(p1.return_value, HRESULT_S_OK);
    let p2 = module.invoke_com(queue.iface_id, queue.handle, 32, &[1, 0, 0]);
    assert_eq!(p2.return_value, HRESULT_S_OK);

    let alloc = create_com_obj(&module, dev, 9, &[0, 0, ptr_u64(&raw mut out_slot)]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let cmd = create_com_obj(
        &module,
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
    let cmd_proxy = make_proxy(ComInterfaceId::D3D12GraphicsCommandList, cmd.handle);
    let cmd_list_arr = [ptr_u64(&raw const cmd_proxy)];

    let unclosed = module.invoke_com(
        queue.iface_id,
        queue.handle,
        35,
        &[1, ptr_u64(cmd_list_arr.as_ptr())],
    );
    assert_eq!(unclosed.return_value, HRESULT_E_INVALIDARG);

    assert_eq!(
        module
            .invoke_com(cmd.iface_id, cmd.handle, 9, &[])
            .return_value,
        HRESULT_S_OK
    );
    let executed = module.invoke_com(
        queue.iface_id,
        queue.handle,
        35,
        &[1, ptr_u64(cmd_list_arr.as_ptr())],
    );
    assert_eq!(executed.return_value, HRESULT_S_OK);

    {
        let mut dt = DirectTables::new();
        let dt_dev = dt.create_device(None, None);
        let mut dt_out = 0u64;
        let dt_queue = dt.create_com_obj(
            dt_dev,
            8,
            &[ptr_u64(&raw const queue_desc), 0, ptr_u64(&raw mut dt_out)],
        );
        assert!(prepare_present_on_tables(&mut dt.tables, dt_queue.handle, None, 0).is_ok());
        assert!(prepare_present_on_tables(&mut dt.tables, dt_queue.handle, None, 0).is_ok());
        let Some(dev_state) = dt.tables.devices.get(&dt_dev.handle) else {
            panic!("expected device in table");
        };
        assert_eq!(dev_state.present_count, 2);
    }

    module.release_com(cmd.iface_id, cmd.handle);
    module.release_com(alloc.iface_id, alloc.handle);
    module.release_com(queue.iface_id, queue.handle);
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn mip_levels_zero_computes_full_mip_chain_for_allocation_and_footprints() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let tex2d_auto = D3D12ResourceDesc {
        dimension: 3,
        width: 256,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 0,
        format: 28,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        ..D3D12ResourceDesc::default()
    };
    assert_eq!(effective_mip_levels(&tex2d_auto), 9);

    let tex2d_explicit = D3D12ResourceDesc {
        mip_levels: 9,
        ..tex2d_auto
    };
    assert_eq!(
        compute_resource_allocation_info(&tex2d_auto),
        compute_resource_allocation_info(&tex2d_explicit)
    );

    let tex3d_auto = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        width: 4,
        height: 4,
        depth_or_array_size: 16,
        mip_levels: 0,
        format: 28,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        ..D3D12ResourceDesc::default()
    };
    assert_eq!(effective_mip_levels(&tex3d_auto), 5);

    let buf_zero = D3D12ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        width: 1024,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 0,
        ..D3D12ResourceDesc::default()
    };
    assert_eq!(effective_mip_levels(&buf_zero), 1);

    let mut layouts = [D3D12PlacedSubresourceFootprint::default(); 9];
    let mut total_bytes = 0u64;
    let fp_out = module.invoke_com(
        dev.iface_id,
        dev.handle,
        38,
        &[
            ptr_u64(&raw const tex2d_auto),
            0,
            9,
            0,
            ptr_u64(layouts.as_mut_ptr()),
            0,
            0,
            ptr_u64(&raw mut total_bytes),
        ],
    );
    assert_eq!(fp_out.return_value, HRESULT_S_OK);
    assert_eq!(layouts[0].footprint.width, 256);
    assert_eq!(layouts[0].footprint.height, 128);
    assert_eq!(layouts[1].footprint.width, 128);
    assert_eq!(layouts[1].footprint.height, 64);
    assert_eq!(layouts[8].footprint.width, 1);
    assert_eq!(layouts[8].footprint.height, 1);
    assert!(total_bytes > layouts[8].offset);

    let overflow_desc = D3D12ResourceDesc {
        dimension: 3,
        width: u64::MAX,
        height: 4,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        ..D3D12ResourceDesc::default()
    };
    assert_eq!(compute_resource_allocation_info(&overflow_desc), None);

    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn create_command_list_rejects_invalid_allocator_and_pso_proxies() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);
    let mut out_slot = 0u64;
    let out_ptr = ptr_u64(&raw mut out_slot);

    let alloc = create_com_obj(&module, dev, 9, &[0, 0, out_ptr]);
    let alloc_proxy = make_proxy(ComInterfaceId::D3D12CommandAllocator, alloc.handle);
    let wrong_proxy = make_proxy(ComInterfaceId::D3D12Fence, 999);
    let cmd_desc = [0u32; 4];

    let bad_alloc_x = module.invoke_com(
        dev.iface_id,
        dev.handle,
        73,
        &[
            ptr_u64(cmd_desc.as_ptr()),
            ptr_u64(&raw const wrong_proxy),
            0,
            0,
            out_ptr,
        ],
    );
    assert_eq!(bad_alloc_x.return_value, HRESULT_E_INVALIDARG);
    assert!(bad_alloc_x.created_object.is_none());

    let bad_pso_x = module.invoke_com(
        dev.iface_id,
        dev.handle,
        73,
        &[
            ptr_u64(cmd_desc.as_ptr()),
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const wrong_proxy),
            0,
            out_ptr,
        ],
    );
    assert_eq!(bad_pso_x.return_value, HRESULT_E_INVALIDARG);
    assert!(bad_pso_x.created_object.is_none());

    let bad_pso_std = module.invoke_com(
        dev.iface_id,
        dev.handle,
        12,
        &[
            0,
            0,
            ptr_u64(&raw const alloc_proxy),
            ptr_u64(&raw const wrong_proxy),
            0,
            out_ptr,
        ],
    );
    assert_eq!(bad_pso_std.return_value, HRESULT_E_INVALIDARG);
    assert!(bad_pso_std.created_object.is_none());

    module.release_com(alloc.iface_id, alloc.handle);
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn create_committed_resource_host_allocator_handles_oom_and_release_free() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let heap_props = D3D12HeapProperties {
        heap_type: D3D12_HEAP_TYPE_DEFAULT,
        creation_node_mask: 1,
        visible_node_mask: 1,
        ..D3D12HeapProperties::default()
    };
    let res_desc = D3D12ResourceDesc {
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
    let mut out_slot = 0u64;
    let args = [
        ptr_u64(&raw const heap_props),
        0,
        ptr_u64(&raw const res_desc),
        0,
        0,
        0,
        ptr_u64(&raw mut out_slot),
    ];

    let req = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        27,
        &args,
        ComInvokeContext {
            has_host_allocator: true,
            ..ComInvokeContext::default()
        },
    );
    assert_eq!(
        req,
        ComInvokeOutcome::Callback(ComCallbackRequest::AllocateGuestMemory {
            size: 4096,
            attributes: XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS,
        })
    );

    let oom = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        27,
        &args,
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(0),
            ..ComInvokeContext::default()
        },
    );
    let ComInvokeOutcome::Completed(oom_outcome) = oom else {
        panic!("expected E_OUTOFMEMORY completion on null resource allocation");
    };
    assert_eq!(oom_outcome.return_value, HRESULT_E_OUTOFMEMORY);
    assert!(oom_outcome.created_object.is_none());

    let res_ptr = 0x0000_2200_0000u64;
    let created = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        27,
        &args,
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(res_ptr),
            ..ComInvokeContext::default()
        },
    );
    let ComInvokeOutcome::Completed(done) = created else {
        panic!("expected completed committed resource");
    };
    assert_eq!(done.return_value, HRESULT_S_OK);
    let Some(res) = done.created_object else {
        panic!("expected committed resource object");
    };
    assert_eq!(
        module
            .invoke_com(res.iface_id, res.handle, 11, &[])
            .return_value,
        res_ptr
    );
    assert_eq!(
        module.release_com_with_free(res.iface_id, res.handle),
        Some(HostFreeRequest {
            ptr: res_ptr,
            attributes: XALLOC_D3D_GRAPHICS_RESOURCE_ATTRS,
        })
    );
    module.release_com(dev.iface_id, dev.handle);
}
