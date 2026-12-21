// SPDX-License-Identifier: MIT

use uvr_bridge_abi::{ComInterfaceId, clear_com_vtables};
use uvr_gfx_core::PipelineKind;
use uvr_runtime_core::{
    ComCallbackRequest, ComDispatcher, ComInvokeContext, ComInvokeOutcome, CreatedComObject,
    HostFreeRequest,
};

use super::pso_tests::{expect_u64, make_dummy_dxbc, push_stream_shader};
use crate::D3D12XModule;
use crate::abi::{
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, D3D12CommandSignatureDesc, D3D12DescriptorHeapDesc,
    D3D12IndirectArgumentDescRaw, D3D12QueryHeapDesc, XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS,
    descriptor_increment_size,
};
use crate::error::{
    HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE, HRESULT_E_OUTOFMEMORY,
    HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::guids::{
    Guid, IID_ID3D12_COMMAND_SIGNATURE, IID_ID3D12_QUERY_HEAP, IID_ID3D12DEVICE,
    IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IID_IUNKNOWN,
};
use crate::pso_abi::D3D12PipelineStateStreamDescRaw;
use crate::tests::{create_com_obj, create_device_with_iid, ptr_u64};

#[test]
fn create_descriptor_heap_requests_host_allocator_and_tracks_release() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let desc = D3D12DescriptorHeapDesc {
        heap_type: 0,
        num_descriptors: 64,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let mut out_slot = 0u64;
    let args = [ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out_slot)];

    let first = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        14,
        &args,
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: None,
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let expected_size = u64::from(desc.num_descriptors) * u64::from(descriptor_increment_size(0));
    assert_eq!(
        first,
        ComInvokeOutcome::Callback(ComCallbackRequest::AllocateGuestMemory {
            size: expected_size,
            attributes: XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS,
        })
    );

    let backed_ptr = 0x0000_2000_0000u64;
    let second = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        14,
        &args,
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(backed_ptr),
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(outcome) = second else {
        panic!("expected completed outcome after host allocator callback");
    };
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    let Some(heap) = outcome.created_object else {
        panic!("expected created descriptor heap");
    };
    assert_eq!(heap.iface_id, ComInterfaceId::D3D12DescriptorHeap.as_u32());

    let cpu_handle = module
        .invoke_com(heap.iface_id, heap.handle, 9, &[])
        .return_value;
    let gpu_handle = module
        .invoke_com(heap.iface_id, heap.handle, 10, &[])
        .return_value;
    assert_eq!(cpu_handle, backed_ptr);
    assert_eq!(gpu_handle, backed_ptr);

    let oom = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        14,
        &args,
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(0),
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(oom_outcome) = oom else {
        panic!("expected E_OUTOFMEMORY completion when host allocator returns null");
    };
    assert_eq!(oom_outcome.return_value, HRESULT_E_OUTOFMEMORY);
    assert!(oom_outcome.created_object.is_none());

    let internal_heap = create_com_obj(&module, dev, 14, &args);
    assert_eq!(
        module.release_com_with_free(internal_heap.iface_id, internal_heap.handle),
        None
    );
    assert_eq!(
        module.release_com_with_free(heap.iface_id, heap.handle),
        Some(HostFreeRequest {
            ptr: backed_ptr,
            attributes: XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS,
        })
    );
    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn create_non_shader_visible_descriptor_heap_has_zero_gpu_handle_and_frees() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let non_sv_desc = D3D12DescriptorHeapDesc {
        heap_type: 2,
        num_descriptors: 16,
        flags: 0,
        node_mask: 1,
    };
    let mut out_slot = 0u64;
    let non_sv_args = [
        ptr_u64(&raw const non_sv_desc),
        0,
        ptr_u64(&raw mut out_slot),
    ];
    let non_sv_ptr = 0x0000_2100_0000u64;
    let non_sv_out = module.invoke_com_with_context(
        dev.iface_id,
        dev.handle,
        14,
        &non_sv_args,
        ComInvokeContext {
            has_host_allocator: true,
            host_alloc_result: Some(non_sv_ptr),
            com_alloc_result: None,
            guest_callback_result: None,
        },
    );
    let ComInvokeOutcome::Completed(non_sv_done) = non_sv_out else {
        panic!("expected completed outcome for non-shader-visible descriptor heap");
    };
    assert_eq!(non_sv_done.return_value, HRESULT_S_OK);
    let Some(non_sv_heap) = non_sv_done.created_object else {
        panic!("expected non-shader-visible descriptor heap");
    };
    assert_eq!(
        module
            .invoke_com(non_sv_heap.iface_id, non_sv_heap.handle, 9, &[])
            .return_value,
        non_sv_ptr
    );
    assert_eq!(
        module
            .invoke_com(non_sv_heap.iface_id, non_sv_heap.handle, 10, &[])
            .return_value,
        0
    );
    assert_eq!(
        module.release_com_with_free(non_sv_heap.iface_id, non_sv_heap.handle),
        Some(HostFreeRequest {
            ptr: non_sv_ptr,
            attributes: XALLOC_D3D_DESCRIPTOR_HEAP_ATTRS,
        })
    );
    module.release_com(dev.iface_id, dev.handle);
}

fn verify_device_child_object_slots(
    module: &D3D12XModule,
    obj: CreatedComObject,
    parent_device_handle: u64,
    supported_iids: &[Guid],
    rejected_iid: Guid,
    name: &str,
) {
    for &iid in supported_iids {
        let mut qi_out = 0u64;
        let qi = module.invoke_com(
            obj.iface_id,
            obj.handle,
            0,
            &[ptr_u64(&raw const iid), ptr_u64(&raw mut qi_out)],
        );
        assert_eq!(qi.return_value, HRESULT_S_OK);
        let Some(qi_obj) = qi.created_object else {
            panic!("expected QueryInterface object for {iid}");
        };
        assert_eq!(qi_obj.iface_id, obj.iface_id);
        assert_eq!(qi_obj.handle, obj.handle);
    }

    let mut bad_qi_out = 1u64;
    let bad_qi = module.invoke_com(
        obj.iface_id,
        obj.handle,
        0,
        &[
            ptr_u64(&raw const rejected_iid),
            ptr_u64(&raw mut bad_qi_out),
        ],
    );
    assert_eq!(bad_qi.return_value, HRESULT_E_NOINTERFACE);
    assert_eq!(bad_qi_out, 0);

    let dev_iid = IID_ID3D12DEVICE;
    let mut dev_out = 0u64;
    let device_call = module.invoke_com(
        obj.iface_id,
        obj.handle,
        7,
        &[ptr_u64(&raw const dev_iid), ptr_u64(&raw mut dev_out)],
    );
    assert_eq!(device_call.return_value, HRESULT_S_OK);
    let Some(parent_dev) = device_call.created_object else {
        panic!("expected device from GetDevice");
    };
    assert_eq!(parent_dev.iface_id, ComInterfaceId::D3D12Device.as_u32());
    assert_eq!(parent_dev.handle, parent_device_handle);

    let name_utf16: Vec<u16> = name.encode_utf16().chain([0]).collect();
    let set_name = module.invoke_com(obj.iface_id, obj.handle, 6, &[ptr_u64(name_utf16.as_ptr())]);
    assert_eq!(set_name.return_value, HRESULT_S_OK);
}

#[test]
fn create_query_heap_supports_object_slots_and_release() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    assert!(module.handles_interface(ComInterfaceId::D3D12QueryHeap.as_u32()));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let zero_desc = D3D12QueryHeapDesc {
        heap_type: 1,
        count: 0,
        node_mask: 1,
    };
    let mut out_slot = 0u64;
    let zero_out = module.invoke_com(
        dev.iface_id,
        dev.handle,
        39,
        &[ptr_u64(&raw const zero_desc), 0, ptr_u64(&raw mut out_slot)],
    );
    assert_eq!(zero_out.return_value, HRESULT_E_INVALIDARG);
    assert!(zero_out.created_object.is_none());

    let valid_desc = D3D12QueryHeapDesc {
        heap_type: 1,
        count: 64,
        node_mask: 1,
    };
    let null_ptr_out = module.invoke_com(
        dev.iface_id,
        dev.handle,
        39,
        &[ptr_u64(&raw const valid_desc), 0, 0],
    );
    assert_eq!(null_ptr_out.return_value, HRESULT_E_POINTER);

    let heap = create_com_obj(
        &module,
        dev,
        39,
        &[
            ptr_u64(&raw const valid_desc),
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(heap.iface_id, ComInterfaceId::D3D12QueryHeap.as_u32());
    assert_eq!(heap.out_arg_index, 2);

    verify_device_child_object_slots(
        &module,
        heap,
        dev.handle,
        &[
            IID_IUNKNOWN,
            IID_ID3D12OBJECT,
            IID_ID3D12DEVICE_CHILD,
            IID_ID3D12PAGEABLE,
            IID_ID3D12_QUERY_HEAP,
        ],
        IID_ID3D12_COMMAND_SIGNATURE,
        "TimestampQueries",
    );
    {
        let Ok(tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(state) = tables.query_heaps.get(&heap.handle) else {
            panic!("expected query heap in table");
        };
        assert_eq!(state.desc, valid_desc);
        assert_eq!(state.meta.name, "TimestampQueries");
    }

    module.release_com(heap.iface_id, heap.handle);
    {
        let Ok(tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        assert!(!tables.query_heaps.contains_key(&heap.handle));
    }
    let after_release = module.invoke_com(heap.iface_id, heap.handle, 6, &[0]);
    assert_eq!(after_release.return_value, HRESULT_E_FAIL);

    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn create_command_signature_supports_object_slots_and_release() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    assert!(module.handles_interface(ComInterfaceId::D3D12CommandSignature.as_u32()));
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let zero_desc = D3D12CommandSignatureDesc {
        byte_stride: 0,
        num_argument_descs: 1,
        argument_descs_ptr: 0,
        node_mask: 1,
    };
    let mut out_slot = 0u64;
    let zero_out = module.invoke_com(
        dev.iface_id,
        dev.handle,
        41,
        &[
            ptr_u64(&raw const zero_desc),
            0,
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(zero_out.return_value, HRESULT_E_INVALIDARG);
    assert!(zero_out.created_object.is_none());

    let arg_descs = [
        D3D12IndirectArgumentDescRaw {
            arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            data: [0, 0, 1],
        },
        D3D12IndirectArgumentDescRaw {
            arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            data: [0; 3],
        },
    ];
    let valid_desc = D3D12CommandSignatureDesc {
        byte_stride: 20,
        num_argument_descs: 2,
        argument_descs_ptr: ptr_u64(arg_descs.as_ptr()),
        node_mask: 1,
    };
    let null_ptr_out = module.invoke_com(
        dev.iface_id,
        dev.handle,
        41,
        &[ptr_u64(&raw const valid_desc), 0, 0, 0],
    );
    assert_eq!(null_ptr_out.return_value, HRESULT_E_POINTER);

    let sig = create_com_obj(
        &module,
        dev,
        41,
        &[
            ptr_u64(&raw const valid_desc),
            0,
            0,
            ptr_u64(&raw mut out_slot),
        ],
    );
    assert_eq!(sig.iface_id, ComInterfaceId::D3D12CommandSignature.as_u32());
    assert_eq!(sig.out_arg_index, 3);

    verify_device_child_object_slots(
        &module,
        sig,
        dev.handle,
        &[
            IID_IUNKNOWN,
            IID_ID3D12OBJECT,
            IID_ID3D12DEVICE_CHILD,
            IID_ID3D12PAGEABLE,
            IID_ID3D12_COMMAND_SIGNATURE,
        ],
        IID_ID3D12_QUERY_HEAP,
        "DrawIndirectSig",
    );
    {
        let Ok(tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(state) = tables.command_signatures.get(&sig.handle) else {
            panic!("expected command signature in table");
        };
        assert_eq!(state.byte_stride, 20);
        assert_eq!(state.num_argument_descs, 2);
        assert_eq!(state.meta.name, "DrawIndirectSig");
    }

    module.release_com(sig.iface_id, sig.handle);
    {
        let Ok(tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        assert!(!tables.command_signatures.contains_key(&sig.handle));
    }
    let after_release = module.invoke_com(sig.iface_id, sig.handle, 6, &[0]);
    assert_eq!(after_release.return_value, HRESULT_E_FAIL);

    module.release_com(dev.iface_id, dev.handle);
}

#[test]
fn device_slot_61_create_sampler_and_slot_86_stream_pso_succeed() {
    clear_com_vtables();
    let module = D3D12XModule::new();
    let dev = create_device_with_iid(&module, IID_ID3D12DEVICE);

    let sampler = module.invoke_com(dev.iface_id, dev.handle, 61, &[0, 0x1000]);
    assert_eq!(sampler.return_value, HRESULT_S_OK);
    assert!(sampler.created_object.is_none());

    let cs_bytes = make_dummy_dxbc(&[(b"SHEX", b"cs_slot86")]);
    let mut stream = Vec::new();
    push_stream_shader(&mut stream, 6, &cs_bytes);
    let desc = D3D12PipelineStateStreamDescRaw {
        size_in_bytes: expect_u64(stream.len()),
        stream_ptr: ptr_u64(stream.as_ptr()),
    };
    let mut out_slot = 0u64;
    let pso = create_com_obj(
        &module,
        dev,
        86,
        &[ptr_u64(&raw const desc), 0, ptr_u64(&raw mut out_slot)],
    );
    assert_eq!(pso.iface_id, ComInterfaceId::D3D12PipelineState.as_u32());
    assert_eq!(pso.out_arg_index, 2);
    {
        let Ok(tables) = module.inner.lock_tables() else {
            panic!("tables lock poisoned");
        };
        let Some(state) = tables.pipeline_states.get(&pso.handle) else {
            panic!("expected stream PSO from slot 86 in table");
        };
        assert_eq!(state.descriptor.kind, PipelineKind::Compute);
    }

    module.release_com(pso.iface_id, pso.handle);
    module.release_com(dev.iface_id, dev.handle);
}
