// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::thread;

use uvr_bridge_abi::{ComInterfaceId, XASYNC_WORKER_WAIT_SLOT};
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComCallbackRequest, ComDispatcher, ComInvokeContext, ComInvokeOutcome,
    GuestCallbackResult, SymbolKey,
};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_S_OK};
use crate::xasync_queue::API_XASYNC_TASK_QUEUE;
use crate::xgameruntime::XGameRuntimeModule;
use crate::xuser::API_XUSER;

#[repr(C)]
struct TestAsyncBlock {
    queue: u64,
    context: u64,
    callback: u64,
    internal: [u64; 4],
}

fn ptr_u64<T>(ptr: *const T) -> u64 {
    match u64::try_from(ptr.addr()) {
        Ok(val) => val,
        Err(err) => panic!("pointer address does not fit in u64: {err}"),
    }
}

fn query_api(module: &XGameRuntimeModule, api_id: &[u8; 16], expected: ComInterfaceId) -> u64 {
    let mut out_ppv: u64 = 0;
    let outcome = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[
            ptr_u64(api_id.as_ptr()),
            ptr_u64(api_id.as_ptr()),
            ptr_u64(&raw mut out_ppv),
        ],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    let Some(created) = outcome.created_object else {
        panic!("QueryApiImpl returned no COM object for {expected:?}");
    };
    assert_eq!(created.iface_id, expected.as_u32());
    created.handle
}

fn get_port(module: &XGameRuntimeModule, handle: u64, queue: u64, port_idx: u64) -> u64 {
    let iface_id = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
    let mut port: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                iface_id,
                handle,
                14,
                &[queue, port_idx, ptr_u64(&raw mut port)]
            )
            .return_value,
        HRESULT_S_OK
    );
    port
}

#[test]
fn xtask_queue_composite_allows_null_ports_and_rejects_invalid_nonzero_ports() {
    let module = XGameRuntimeModule::new();
    let iface_id = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
    let handle = query_api(
        &module,
        &API_XASYNC_TASK_QUEUE,
        ComInterfaceId::XAsyncTaskQueueApi,
    );

    let mut queue: u64 = 0;
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 12, &[0, 0, ptr_u64(&raw mut queue)])
            .return_value,
        HRESULT_S_OK
    );
    let work_port = get_port(&module, handle, queue, 0);
    let comp_port = get_port(&module, handle, queue, 1);

    let mut comp_only_work: u64 = 0;
    let args_w = [work_port, 0, ptr_u64(&raw mut comp_only_work)];
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 13, &args_w)
            .return_value,
        HRESULT_S_OK
    );
    let submit_w = [comp_only_work, 0, 0x1111, 0x2222_3333];
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 18, &submit_w)
            .return_value,
        HRESULT_S_OK
    );
    let submit_missing_c = [comp_only_work, 1, 0x1111, 0x2222_3333];
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 18, &submit_missing_c)
            .return_value,
        HRESULT_E_INVALIDARG
    );

    let mut comp_only_c: u64 = 0;
    let args_c = [0, comp_port, ptr_u64(&raw mut comp_only_c)];
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 13, &args_c)
            .return_value,
        HRESULT_S_OK
    );
    let submit_c = [comp_only_c, 1, 0x2222, 0x4444_5555];
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 18, &submit_c)
            .return_value,
        HRESULT_S_OK
    );

    let mut both_null: u64 = 0;
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 13, &[0, 0, ptr_u64(&raw mut both_null)])
            .return_value,
        HRESULT_S_OK
    );
    assert_ne!(both_null, 0);

    let mut invalid_comp: u64 = 0;
    let bad_args = [0, 0xDEAD, ptr_u64(&raw mut invalid_comp)];
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 13, &bad_args)
            .return_value,
        HRESULT_E_INVALIDARG
    );
}

#[test]
fn xtask_queue_threadpool_and_serialized_queues_dispatch_via_worker_slot() {
    let module = XGameRuntimeModule::new();
    let xasync_iface = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
    let xuser_iface = ComInterfaceId::XUserApi.as_u32();
    let xasync_handle = query_api(
        &module,
        &API_XASYNC_TASK_QUEUE,
        ComInterfaceId::XAsyncTaskQueueApi,
    );
    let xuser_handle = query_api(&module, &API_XUSER, ComInterfaceId::XUserApi);
    let ctx = ComInvokeContext::default();

    let mut tp_queue: u64 = 0;
    let tp_args = [1, 1, ptr_u64(&raw mut tp_queue)];
    assert_eq!(
        module.invoke_com_with_context(xasync_iface, xasync_handle, 12, &tp_args, ctx),
        ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker {
            return_value: HRESULT_S_OK,
        })
    );
    assert_ne!(tp_queue, 0);

    let mut async_block = TestAsyncBlock {
        queue: tp_queue,
        context: 0xABCD,
        callback: 0x0000_7FF1_2345_6789,
        internal: [0; 4],
    };
    let async_ptr = ptr_u64(&raw mut async_block);
    assert_eq!(
        module.invoke_com_with_context(xuser_iface, xuser_handle, 7, &[1, async_ptr], ctx),
        ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker {
            return_value: HRESULT_S_OK,
        })
    );
    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        fn_ptr,
        args,
        continuation_token,
        ensure_async_worker,
    }) = module.invoke_com_with_context(xasync_iface, 1, XASYNC_WORKER_WAIT_SLOT, &[], ctx)
    else {
        panic!("expected continuation for ThreadPool callback");
    };
    assert_eq!(
        (fn_ptr, args[0], ensure_async_worker),
        (0x0000_7FF1_2345_6789, async_ptr, false)
    );
    finish_worker_continuation(&module, xasync_iface, continuation_token);
}

fn finish_worker_continuation(module: &XGameRuntimeModule, xasync_iface: u32, token: u64) {
    let done_ctx = ComInvokeContext {
        guest_callback_result: Some(GuestCallbackResult {
            continuation_token: token,
            return_value: 0,
        }),
        ..ComInvokeContext::default()
    };
    assert!(matches!(
        module.invoke_com_with_context(xasync_iface, 1, XASYNC_WORKER_WAIT_SLOT, &[], done_ctx),
        ComInvokeOutcome::Completed(c) if c.return_value == 0
    ));
}

#[test]
fn xtask_queue_serialized_port_blocks_same_port_while_other_ports_run_in_parallel() {
    let module = XGameRuntimeModule::new();
    let xasync_iface = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
    let xasync_handle = query_api(
        &module,
        &API_XASYNC_TASK_QUEUE,
        ComInterfaceId::XAsyncTaskQueueApi,
    );
    let ctx = ComInvokeContext::default();

    let mut tp_queue: u64 = 0;
    let mut ser_queue: u64 = 0;
    for args in [
        [1, 1, ptr_u64(&raw mut tp_queue)],
        [2, 2, ptr_u64(&raw mut ser_queue)],
    ] {
        assert_eq!(
            module.invoke_com_with_context(xasync_iface, xasync_handle, 12, &args, ctx),
            ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker {
                return_value: HRESULT_S_OK,
            })
        );
    }
    for sub in [
        [ser_queue, 0, 0x3333, 0x0000_7FF1_8888_0001],
        [ser_queue, 0, 0x4444, 0x0000_7FF1_8888_0002],
        [tp_queue, 0, 0x5555, 0x0000_7FF1_8888_0003],
    ] {
        assert_eq!(
            module.invoke_com_with_context(xasync_iface, xasync_handle, 18, &sub, ctx),
            ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker {
                return_value: HRESULT_S_OK,
            })
        );
    }
    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        fn_ptr,
        args,
        continuation_token,
        ensure_async_worker,
    }) = module.invoke_com_with_context(xasync_iface, 1, XASYNC_WORKER_WAIT_SLOT, &[], ctx)
    else {
        panic!("expected continuation for serialized threadpool callback");
    };
    assert_eq!(
        (fn_ptr, args[0], ensure_async_worker),
        (0x0000_7FF1_8888_0001, 0x3333, true)
    );
    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        fn_ptr: tp_fn,
        args: tp_args,
        continuation_token: tp_tok,
        ensure_async_worker: tp_more,
    }) = module.invoke_com_with_context(xasync_iface, 1, XASYNC_WORKER_WAIT_SLOT, &[], ctx)
    else {
        panic!("expected continuation for ThreadPool callback");
    };
    assert_eq!(
        (tp_fn, tp_args[0], tp_more),
        (0x0000_7FF1_8888_0003, 0x5555, false)
    );
    finish_worker_continuation(&module, xasync_iface, tp_tok);
    finish_worker_continuation(&module, xasync_iface, continuation_token);

    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        fn_ptr: fn2,
        args: args2,
        continuation_token: tok2,
        ensure_async_worker: more2,
    }) = module.invoke_com_with_context(xasync_iface, 1, XASYNC_WORKER_WAIT_SLOT, &[], ctx)
    else {
        panic!("expected second serialized callback after first finished");
    };
    assert_eq!(
        (fn2, args2[0], more2),
        (0x0000_7FF1_8888_0002, 0x4444, false)
    );
    finish_worker_continuation(&module, xasync_iface, tok2);
}

#[test]
fn xtask_queue_immediate_dispatch_and_worker_shutdown() {
    let module = Arc::new(XGameRuntimeModule::new());
    let xasync_iface = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
    let xuser_iface = ComInterfaceId::XUserApi.as_u32();
    let xasync_handle = query_api(
        &module,
        &API_XASYNC_TASK_QUEUE,
        ComInterfaceId::XAsyncTaskQueueApi,
    );
    let xuser_handle = query_api(&module, &API_XUSER, ComInterfaceId::XUserApi);
    let ctx = ComInvokeContext::default();

    let mut imm_queue: u64 = 0;
    let imm_args = [3, 3, ptr_u64(&raw mut imm_queue)];
    assert_eq!(
        module
            .invoke_com(xasync_iface, xasync_handle, 12, &imm_args)
            .return_value,
        HRESULT_S_OK
    );
    let sub_args = [imm_queue, 0, 0x5555, 0x0000_7FF1_9999_0001];
    assert_eq!(
        module.invoke_com_with_context(xasync_iface, xasync_handle, 18, &sub_args, ctx),
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            0x0000_7FF1_9999_0001,
            0x5555,
            0,
            HRESULT_S_OK,
        ))
    );

    let mut imm_async = TestAsyncBlock {
        queue: imm_queue,
        context: 0x7777,
        callback: 0x0000_7FF1_9999_0002,
        internal: [0; 4],
    };
    let imm_async_ptr = ptr_u64(&raw mut imm_async);
    assert_eq!(
        module.invoke_com_with_context(xuser_iface, xuser_handle, 7, &[1, imm_async_ptr], ctx),
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            0x0000_7FF1_9999_0002,
            imm_async_ptr,
            0,
            HRESULT_S_OK,
        ))
    );

    let worker_mod = Arc::clone(&module);
    let worker = thread::spawn(move || {
        worker_mod.invoke_com_with_context(xasync_iface, 1, XASYNC_WORKER_WAIT_SLOT, &[], ctx)
    });
    module.shutdown();
    match worker.join() {
        Ok(ComInvokeOutcome::Completed(out)) => assert_eq!(out.return_value, 1),
        Ok(ComInvokeOutcome::Callback(req)) => {
            panic!("unexpected callback after shutdown: {req:?}")
        }
        Err(err) => panic!("worker thread panicked: {err:?}"),
    }
}

#[test]
fn xtask_queue_terminate_wait_tracks_threadpool_in_flight_and_marks_pending_canceled() {
    let module = Arc::new(XGameRuntimeModule::new());
    let xasync_iface = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
    let xasync_handle = query_api(
        &module,
        &API_XASYNC_TASK_QUEUE,
        ComInterfaceId::XAsyncTaskQueueApi,
    );
    let ctx = ComInvokeContext::default();

    let mut tp_queue: u64 = 0;
    assert!(matches!(
        module.invoke_com_with_context(
            xasync_iface,
            xasync_handle,
            12,
            &[1, 1, ptr_u64(&raw mut tp_queue)],
            ctx,
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker {
            return_value: HRESULT_S_OK,
        })
    ));
    let work_port = get_port(&module, xasync_handle, tp_queue, 0);
    let mut composite: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                xasync_iface,
                xasync_handle,
                13,
                &[work_port, 0, ptr_u64(&raw mut composite)],
            )
            .return_value,
        HRESULT_S_OK
    );
    for sub in [
        [composite, 0, 0x1001, 0x0000_7FF1_7777_0001],
        [composite, 0, 0x1002, 0x0000_7FF1_7777_0002],
    ] {
        assert!(matches!(
            module.invoke_com_with_context(xasync_iface, xasync_handle, 18, &sub, ctx),
            ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker {
                return_value: HRESULT_S_OK,
            })
        ));
    }
    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        continuation_token: in_flight_tok,
        ..
    }) = module.invoke_com_with_context(xasync_iface, 1, XASYNC_WORKER_WAIT_SLOT, &[], ctx)
    else {
        panic!("expected first ThreadPool callback");
    };

    let term_mod = Arc::clone(&module);
    let terminator = thread::spawn(move || {
        term_mod.invoke_com_with_context(
            xasync_iface,
            xasync_handle,
            22,
            &[composite, 1, 0, 0],
            ctx,
        )
    });
    finish_worker_continuation(&module, xasync_iface, in_flight_tok);
    match terminator.join() {
        Ok(ComInvokeOutcome::Completed(out)) => assert_eq!(out.return_value, HRESULT_S_OK),
        Ok(ComInvokeOutcome::Callback(req)) => panic!("unexpected terminate callback: {req:?}"),
        Err(err) => panic!("terminate thread panicked: {err:?}"),
    }

    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        fn_ptr,
        args,
        continuation_token: canceled_tok,
        ..
    }) = module.invoke_com_with_context(xasync_iface, 1, XASYNC_WORKER_WAIT_SLOT, &[], ctx)
    else {
        panic!("expected pending item to deliver canceled=1");
    };
    assert_eq!(
        (fn_ptr, args[0], args[1]),
        (0x0000_7FF1_7777_0002, 0x1002, 1)
    );
    finish_worker_continuation(&module, xasync_iface, canceled_tok);
}
