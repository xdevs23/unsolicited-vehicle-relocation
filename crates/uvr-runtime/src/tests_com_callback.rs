// SPDX-License-Identifier: MIT

use std::ffi::c_void;
use std::ptr;

use uvr_bridge_abi::{
    BridgeOp, BridgeStatus, COM_INVOKE_FLAG_GUEST_CALL_DONE, COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR,
    COM_INVOKE_FLAG_HOST_ALLOC_DONE, COM_OUT_FLAG_CALLBACK_CONTINUE,
    COM_OUT_FLAG_CALLBACK_GUEST_CALL, COM_OUT_FLAG_CALLBACK_HOST_ALLOC,
    COM_OUT_FLAG_ENSURE_ASYNC_WORKER, CONSOLE_SHIM_MANIFEST, ComInterfaceId, ComInvokeArgs,
    ComReleaseArgs, MAX_CALLBACK_ARGS, MAX_INVOKE_ARGS, XASYNC_WORKER_WAIT_SLOT,
};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComDispatcher, CreatedComObject, HostFreeRequest,
};

use crate::bridge_packet::{apply_com_callback_request, apply_com_release_outcome};
use crate::dispatch::release_com_with_dispatchers;
use crate::tests::{addr_u64, invoke_by_dll_index, lock_runtime_tests};
use crate::uvr_runtime_dispatch;

fn dispatch_com(packet: &mut ComInvokeArgs) -> i32 {
    // SAFETY: `packet` is a valid aligned `ComInvokeArgs` for this synchronous call.
    unsafe {
        uvr_runtime_dispatch(
            BridgeOp::ComInvoke.as_u32(),
            (&raw mut *packet).cast::<c_void>(),
        )
    }
}

#[test]
fn runtime_dispatch_round_trips_com_host_alloc_callback_for_descriptor_heap() {
    let guard = lock_runtime_tests();
    let iid_device: [u8; 16] = [
        0x71, 0xFB, 0x98, 0x18, 0xD6, 0xC1, 0xAE, 0x4C, 0x87, 0xCA, 0xC8, 0xCF, 0x5B, 0x8C, 0x2D,
        0x05,
    ];
    let dev_params = [1u32, 0, 0, 0];
    let mut dev_out: u64 = 0;
    let (st, dev_pkt) = invoke_by_dll_index(
        0,
        "D3D12XboxCreateDevice",
        &[
            0,
            addr_u64(dev_params.as_ptr().cast::<u8>()),
            addr_u64(iid_device.as_ptr()),
            addr_u64((&raw mut dev_out).cast::<u8>()),
        ],
    );
    assert_eq!(st, BridgeStatus::Success.code());
    assert_eq!(dev_pkt.return_value, 0);
    assert_ne!(dev_pkt.out_com_handle, 0);

    let desc_words: [u32; 4] = [0, 32, 1, 1];
    let mut heap_out: u64 = 0;
    let mut create_pkt = make_com_invoke_args(
        ComInterfaceId::D3D12Device,
        14,
        dev_pkt.out_com_handle,
        &[
            addr_u64(desc_words.as_ptr().cast::<u8>()),
            0,
            addr_u64((&raw mut heap_out).cast::<u8>()),
        ],
    );
    create_pkt.flags = COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR;
    assert_eq!(dispatch_com(&mut create_pkt), BridgeStatus::Success.code());
    assert_eq!(create_pkt.out_com_flags, COM_OUT_FLAG_CALLBACK_HOST_ALLOC);
    assert_eq!(create_pkt.return_value, 0);
    assert_eq!(create_pkt.out_com_handle, 0);
    assert_eq!(create_pkt.out_com_iface_id, 0);
    assert_eq!(create_pkt.callback_size, 32 * 32);
    assert_eq!(create_pkt.callback_attributes, 0x0080_0004);

    let backed_ptr = 0x0000_2000_0000u64;
    create_pkt.return_value = 0;
    create_pkt.out_com_flags = 0;
    create_pkt.out_com_handle = 0;
    create_pkt.flags = COM_INVOKE_FLAG_HAS_HOST_ALLOCATOR | COM_INVOKE_FLAG_HOST_ALLOC_DONE;
    create_pkt.callback_size = 0;
    create_pkt.callback_attributes = 0;
    create_pkt.callback_result = backed_ptr;
    assert_eq!(dispatch_com(&mut create_pkt), BridgeStatus::Success.code());
    assert_eq!(create_pkt.return_value, 0);
    assert_eq!(create_pkt.out_com_flags, 0);
    assert_eq!(
        create_pkt.out_com_iface_id,
        ComInterfaceId::D3D12DescriptorHeap.as_u32()
    );
    let heap_handle = create_pkt.out_com_handle;
    assert_ne!(heap_handle, 0);

    for slot in [9u16, 10u16] {
        let mut get_pkt =
            make_com_invoke_args(ComInterfaceId::D3D12DescriptorHeap, slot, heap_handle, &[]);
        assert_eq!(dispatch_com(&mut get_pkt), BridgeStatus::Success.code());
        assert_eq!(get_pkt.return_value, backed_ptr);
    }

    // SAFETY: `Shutdown` clears runtime state after this test.
    let shut_st = unsafe { uvr_runtime_dispatch(BridgeOp::Shutdown.as_u32(), ptr::null_mut()) };
    assert_eq!(shut_st, BridgeStatus::Success.code());
    drop(guard);
}

#[test]
fn com_release_with_free_populates_release_packet() {
    struct FreeingDispatcher {
        expected_iface: u32,
        expected_handle: u64,
        free_request: HostFreeRequest,
    }

    impl ComDispatcher for FreeingDispatcher {
        fn handles_interface(&self, iface_id: u32) -> bool {
            iface_id == self.expected_iface
        }

        fn invoke_com(
            &self,
            iface_id: u32,
            handle: u64,
            slot: u16,
            args: &[u64],
        ) -> ComCallOutcome {
            ComCallOutcome {
                status: ApiStatus::NotImplemented,
                return_value: u64::from(iface_id)
                    ^ handle
                    ^ u64::from(slot)
                    ^ u64::try_from(args.len()).unwrap_or(0),
                created_object: None,
            }
        }

        fn release_com(&self, iface_id: u32, handle: u64) {
            assert_eq!(iface_id, self.expected_iface);
            assert_eq!(handle, self.expected_handle);
        }

        fn release_com_with_free(&self, iface_id: u32, handle: u64) -> Option<HostFreeRequest> {
            if iface_id == self.expected_iface && handle == self.expected_handle {
                Some(self.free_request)
            } else {
                None
            }
        }
    }

    let iface_id = ComInterfaceId::D3D12DescriptorHeap.as_u32();
    let expected_free = HostFreeRequest {
        ptr: 0x0000_2000_0000,
        attributes: 0x0080_0004,
    };
    let dispatchers: Vec<Box<dyn ComDispatcher>> = vec![Box::new(FreeingDispatcher {
        expected_iface: iface_id,
        expected_handle: 77,
        free_request: expected_free,
    })];

    let mut packet = ComReleaseArgs {
        iface_id,
        status: 0,
        handle: 77,
        free_ptr: 0,
        free_attributes: 0,
    };
    let outcome = release_com_with_dispatchers(&dispatchers, packet.iface_id, packet.handle);
    let status = apply_com_release_outcome(&mut packet, outcome);
    assert_eq!(status, BridgeStatus::Success);
    assert_eq!(packet.status, BridgeStatus::Success.code());
    assert_eq!(packet.free_ptr, expected_free.ptr);
    assert_eq!(packet.free_attributes, expected_free.attributes);

    let other_outcome = release_com_with_dispatchers(&dispatchers, iface_id, 99);
    let other_status = apply_com_release_outcome(&mut packet, other_outcome);
    assert_eq!(other_status, BridgeStatus::Success);
    assert_eq!(packet.free_ptr, 0);
    assert_eq!(packet.free_attributes, 0);
}

fn make_com_invoke_args(
    iface_id: ComInterfaceId,
    slot: u16,
    handle: u64,
    params: &[u64],
) -> ComInvokeArgs {
    let mut args = [0u64; MAX_INVOKE_ARGS];
    for (dst, &src) in args.iter_mut().zip(params.iter()) {
        *dst = src;
    }
    let arg_count = match u16::try_from(params.len()) {
        Ok(n) => n,
        Err(err) => panic!("arg_count overflow: {err}"),
    };
    ComInvokeArgs {
        iface_id: iface_id.as_u32(),
        slot,
        arg_count,
        handle,
        args,
        return_value: 0,
        out_com_iface_id: 0,
        out_com_arg_index: 0,
        out_com_flags: 0,
        out_com_handle: 0,
        status: 0,
        flags: 0,
        callback_size: 0,
        callback_attributes: 0,
        callback_result: 0,
        callback_fn: 0,
        callback_args: [0; MAX_CALLBACK_ARGS],
    }
}

fn query_xgr_api(xgr_dll_index: u16, api_id: &[u8; 16], expected: ComInterfaceId) -> u64 {
    let mut out_ppv: u64 = 0;
    let (st, pkt) = invoke_by_dll_index(
        xgr_dll_index,
        "QueryApiImpl",
        &[
            addr_u64(api_id.as_ptr()),
            addr_u64(api_id.as_ptr()),
            addr_u64((&raw mut out_ppv).cast::<u8>()),
        ],
    );
    assert_eq!(st, BridgeStatus::Success.code());
    assert_eq!(pkt.out_com_iface_id, expected.as_u32());
    assert_ne!(pkt.out_com_handle, 0);
    pkt.out_com_handle
}

#[test]
fn runtime_dispatch_encodes_invoke_guest_callback_for_xtask_queue_dispatch() {
    #[repr(C)]
    struct TestAsyncBlock {
        queue: u64,
        context: u64,
        callback: u64,
        internal: [u64; 4],
    }

    let guard = lock_runtime_tests();
    let Some(xgr_index) = CONSOLE_SHIM_MANIFEST
        .iter()
        .position(|spec| spec.dll_name.eq_ignore_ascii_case("xgameruntime.dll"))
    else {
        panic!("xgameruntime.dll missing from manifest");
    };
    let xgr_dll_index = match u16::try_from(xgr_index) {
        Ok(idx) => idx,
        Err(err) => panic!("manifest index overflow: {err}"),
    };

    let api_xasync: [u8; 16] = [
        0xcb, 0x7d, 0x3b, 0x07, 0xcf, 0x1f, 0x30, 0x40, 0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34,
        0x28,
    ];
    let api_xuser: [u8; 16] = [
        0x77, 0xd1, 0xac, 0x01, 0xf9, 0x91, 0x63, 0x47, 0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32,
        0xe0,
    ];

    let xasync_handle = query_xgr_api(
        xgr_dll_index,
        &api_xasync,
        ComInterfaceId::XAsyncTaskQueueApi,
    );
    let xuser_handle = query_xgr_api(xgr_dll_index, &api_xuser, ComInterfaceId::XUserApi);

    let mut queue_handle: u64 = 0;
    let mut create_q = make_com_invoke_args(
        ComInterfaceId::XAsyncTaskQueueApi,
        12,
        xasync_handle,
        &[0, 0, addr_u64((&raw mut queue_handle).cast::<u8>())],
    );
    assert_eq!(dispatch_com(&mut create_q), BridgeStatus::Success.code());
    assert_eq!(create_q.return_value, 0);
    assert_eq!(create_q.out_com_flags, 0);
    assert_ne!(queue_handle, 0);

    let cb_fn = 0x0000_7FFF_1234_5678u64;
    let mut async_block = TestAsyncBlock {
        queue: queue_handle,
        context: 0x1111,
        callback: cb_fn,
        internal: [0; 4],
    };
    let async_ptr = addr_u64((&raw mut async_block).cast::<u8>());
    let mut add_async =
        make_com_invoke_args(ComInterfaceId::XUserApi, 7, xuser_handle, &[1, async_ptr]);
    assert_eq!(dispatch_com(&mut add_async), BridgeStatus::Success.code());
    assert_eq!(add_async.return_value, 0);
    assert_eq!(add_async.out_com_flags, 0);

    let mut disp_pkt = make_com_invoke_args(
        ComInterfaceId::XAsyncTaskQueueApi,
        16,
        xasync_handle,
        &[queue_handle, 1, 0],
    );
    assert_eq!(dispatch_com(&mut disp_pkt), BridgeStatus::Success.code());
    assert_eq!(disp_pkt.out_com_flags, COM_OUT_FLAG_CALLBACK_GUEST_CALL);
    assert_eq!(disp_pkt.return_value, 1);
    assert_eq!(disp_pkt.callback_fn, cb_fn);
    assert_eq!(disp_pkt.callback_args, [async_ptr, 0, 0, 0, 0, 0]);

    let mut out_user: u64 = 0;
    let mut add_res = make_com_invoke_args(
        ComInterfaceId::XUserApi,
        8,
        xuser_handle,
        &[async_ptr, addr_u64((&raw mut out_user).cast::<u8>())],
    );
    assert_eq!(dispatch_com(&mut add_res), BridgeStatus::Success.code());
    assert_eq!(add_res.return_value, 0);
    assert_eq!(out_user, 0x1001);

    // SAFETY: `Shutdown` clears runtime state after this test.
    let shut_st = unsafe { uvr_runtime_dispatch(BridgeOp::Shutdown.as_u32(), ptr::null_mut()) };
    assert_eq!(shut_st, BridgeStatus::Success.code());
    drop(guard);
}

#[test]
fn runtime_dispatch_encodes_ensure_async_worker_and_worker_wait_slot() {
    #[repr(C)]
    struct TestAsyncBlock {
        queue: u64,
        context: u64,
        callback: u64,
        internal: [u64; 4],
    }

    let guard = lock_runtime_tests();
    let Some(xgr_index) = CONSOLE_SHIM_MANIFEST
        .iter()
        .position(|spec| spec.dll_name.eq_ignore_ascii_case("xgameruntime.dll"))
    else {
        panic!("xgameruntime.dll missing from manifest");
    };
    let xgr_dll_index = match u16::try_from(xgr_index) {
        Ok(idx) => idx,
        Err(err) => panic!("manifest index overflow: {err}"),
    };

    let api_xasync: [u8; 16] = [
        0xcb, 0x7d, 0x3b, 0x07, 0xcf, 0x1f, 0x30, 0x40, 0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34,
        0x28,
    ];
    let api_xuser: [u8; 16] = [
        0x77, 0xd1, 0xac, 0x01, 0xf9, 0x91, 0x63, 0x47, 0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32,
        0xe0,
    ];

    let xasync_handle = query_xgr_api(
        xgr_dll_index,
        &api_xasync,
        ComInterfaceId::XAsyncTaskQueueApi,
    );
    let xuser_handle = query_xgr_api(xgr_dll_index, &api_xuser, ComInterfaceId::XUserApi);

    let mut tp_queue: u64 = 0;
    let mut create_q = make_com_invoke_args(
        ComInterfaceId::XAsyncTaskQueueApi,
        12,
        xasync_handle,
        &[1, 1, addr_u64((&raw mut tp_queue).cast::<u8>())],
    );
    assert_eq!(dispatch_com(&mut create_q), BridgeStatus::Success.code());
    assert_eq!(create_q.return_value, 0);
    assert_eq!(create_q.out_com_flags, COM_OUT_FLAG_ENSURE_ASYNC_WORKER);
    assert_ne!(tp_queue, 0);

    let cb_fn = 0x0000_7FFF_ABCD_0001u64;
    let mut async_block = TestAsyncBlock {
        queue: tp_queue,
        context: 0x2222,
        callback: cb_fn,
        internal: [0; 4],
    };
    let async_ptr = addr_u64((&raw mut async_block).cast::<u8>());
    let mut add_async =
        make_com_invoke_args(ComInterfaceId::XUserApi, 7, xuser_handle, &[1, async_ptr]);
    assert_eq!(dispatch_com(&mut add_async), BridgeStatus::Success.code());
    assert_eq!(add_async.return_value, 0);
    assert_eq!(add_async.out_com_flags, COM_OUT_FLAG_ENSURE_ASYNC_WORKER);

    let mut worker_pkt = make_com_invoke_args(
        ComInterfaceId::XAsyncTaskQueueApi,
        XASYNC_WORKER_WAIT_SLOT,
        1,
        &[],
    );
    assert_eq!(dispatch_com(&mut worker_pkt), BridgeStatus::Success.code());
    assert_eq!(
        worker_pkt.out_com_flags,
        COM_OUT_FLAG_CALLBACK_GUEST_CALL | COM_OUT_FLAG_CALLBACK_CONTINUE
    );
    assert_eq!(worker_pkt.return_value, 0);
    assert_eq!(worker_pkt.callback_fn, cb_fn);
    assert_eq!(worker_pkt.callback_args, [async_ptr, 0, 0, 0, 0, 0]);

    // SAFETY: `Shutdown` clears runtime state after this test.
    let shut_st = unsafe { uvr_runtime_dispatch(BridgeOp::Shutdown.as_u32(), ptr::null_mut()) };
    assert_eq!(shut_st, BridgeStatus::Success.code());
    drop(guard);
}

#[test]
fn apply_com_callback_request_encodes_six_args_and_com_arg_metadata() {
    let mut pkt = make_com_invoke_args(ComInterfaceId::GameInput, 9, 0x100, &[]);
    let status = apply_com_callback_request(
        &mut pkt,
        ComCallbackRequest::InvokeGuestCallback {
            fn_ptr: 0x0000_7FFF_BEEF_0001,
            args: [11, 22, 0, 44, 1, 0],
            com_arg: Some(CreatedComObject {
                iface_id: ComInterfaceId::GameInputDevice.as_u32(),
                handle: 0x4749_2100_0000_0001,
                out_arg_index: 2,
                flags: 0,
            }),
            return_value: 0,
        },
    );
    assert_eq!(status, BridgeStatus::Success);
    assert_eq!(pkt.return_value, 0);
    assert_eq!(pkt.callback_fn, 0x0000_7FFF_BEEF_0001);
    assert_eq!(pkt.callback_args, [11, 22, 0, 44, 1, 0]);
    assert_eq!(
        pkt.out_com_iface_id,
        ComInterfaceId::GameInputDevice.as_u32()
    );
    assert_eq!(pkt.out_com_handle, 0x4749_2100_0000_0001);
    assert_eq!(pkt.out_com_arg_index, 2);
    assert_eq!(pkt.out_com_flags, COM_OUT_FLAG_CALLBACK_GUEST_CALL);

    let mut cont_pkt = make_com_invoke_args(ComInterfaceId::XAsyncTaskQueueApi, 6, 1, &[]);
    let cont_status = apply_com_callback_request(
        &mut cont_pkt,
        ComCallbackRequest::InvokeGuestCallbackContinuation {
            fn_ptr: 0x0000_7FFF_CAFE_0001,
            args: [0x1000, 0x2000, 0, 0, 0, 0],
            continuation_token: 42,
            ensure_async_worker: true,
        },
    );
    assert_eq!(cont_status, BridgeStatus::Success);
    assert_eq!(cont_pkt.callback_fn, 0x0000_7FFF_CAFE_0001);
    assert_eq!(cont_pkt.callback_attributes, 42);
    assert_eq!(
        cont_pkt.out_com_flags,
        COM_OUT_FLAG_CALLBACK_GUEST_CALL
            | COM_OUT_FLAG_CALLBACK_CONTINUE
            | COM_OUT_FLAG_ENSURE_ASYNC_WORKER
    );

    let mut bad_both = make_com_invoke_args(ComInterfaceId::XAsyncTaskQueueApi, 6, 1, &[]);
    bad_both.flags = COM_INVOKE_FLAG_HOST_ALLOC_DONE | COM_INVOKE_FLAG_GUEST_CALL_DONE;
    assert_eq!(
        dispatch_com(&mut bad_both),
        BridgeStatus::InvalidParameter.code()
    );
}
