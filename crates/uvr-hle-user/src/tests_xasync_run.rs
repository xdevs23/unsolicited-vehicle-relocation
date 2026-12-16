// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::thread;

use uvr_bridge_abi::{ComInterfaceId, XASYNC_WORKER_WAIT_SLOT};
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComCallbackRequest, ComDispatcher, ComInvokeContext, ComInvokeOutcome,
    GuestCallbackResult, SymbolKey,
};

use crate::error::{HRESULT_E_ABORT, HRESULT_E_INVALIDARG, HRESULT_E_PENDING, HRESULT_S_OK};
use crate::xasync_queue::API_XASYNC_TASK_QUEUE;
use crate::xgameruntime::XGameRuntimeModule;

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

fn query_xasync(module: &XGameRuntimeModule) -> (u32, u64) {
    let iface_id = ComInterfaceId::XAsyncTaskQueueApi.as_u32();
    let mut out_ppv: u64 = 0;
    let outcome = module.invoke(
        &SymbolKey::Name(String::from("QueryApiImpl")),
        &[
            ptr_u64(API_XASYNC_TASK_QUEUE.as_ptr()),
            ptr_u64(API_XASYNC_TASK_QUEUE.as_ptr()),
            ptr_u64(&raw mut out_ppv),
        ],
    );
    assert_eq!(outcome.status, ApiStatus::Ok);
    assert_eq!(outcome.return_value, HRESULT_S_OK);
    let Some(created) = outcome.created_object else {
        panic!("QueryApiImpl returned no COM object for XAsyncTaskQueueApi");
    };
    (iface_id, created.handle)
}

fn create_queue(
    module: &XGameRuntimeModule,
    iface_id: u32,
    handle: u64,
    work_mode: u64,
    completion_mode: u64,
) -> u64 {
    let mut queue: u64 = 0;
    let out = module.invoke_com_with_context(
        iface_id,
        handle,
        12,
        &[work_mode, completion_mode, ptr_u64(&raw mut queue)],
        ComInvokeContext::default(),
    );
    match out {
        ComInvokeOutcome::Completed(c) => assert_eq!(c.return_value, HRESULT_S_OK),
        ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker { return_value }) => {
            assert_eq!(return_value, HRESULT_S_OK);
        }
        other @ ComInvokeOutcome::Callback(_) => {
            panic!("unexpected create_queue outcome: {other:?}")
        }
    }
    assert_ne!(queue, 0);
    queue
}

#[test]
fn xasync_cancel_pending_sets_abort_removes_work_and_blocks_late_complete() {
    let module = XGameRuntimeModule::new();
    let (iface_id, handle) = query_xasync(&module);
    let queue = create_queue(&module, iface_id, handle, 0, 0);
    let mut pending_block = TestAsyncBlock {
        queue,
        context: 0x43,
        callback: 0x7777_0002,
        internal: [0; 4],
    };
    let pending_ptr = ptr_u64(&raw mut pending_block);
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 6, &[pending_ptr, 0x7777_0001])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 5, &[pending_ptr])
            .return_value,
        0
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 3, &[pending_ptr, 0])
            .return_value,
        HRESULT_E_ABORT
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 16, &[queue, 0, 0])
            .return_value,
        0
    );
    assert_eq!(
        module.invoke_com_with_context(
            iface_id,
            handle,
            16,
            &[queue, 1, 0],
            ComInvokeContext::default(),
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            0x7777_0002,
            pending_ptr,
            0,
            1,
        ))
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 10, &[pending_ptr, HRESULT_S_OK, 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 3, &[pending_ptr, 0])
            .return_value,
        HRESULT_E_ABORT
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 16, &[queue, 1, 0])
            .return_value,
        0
    );
}

#[test]
fn xasync_cancel_unstarted_block_is_noop() {
    let module = XGameRuntimeModule::new();
    let (iface_id, handle) = query_xasync(&module);
    let queue = create_queue(&module, iface_id, handle, 0, 0);
    let mut unstarted_block = TestAsyncBlock {
        queue,
        context: 0x55,
        callback: 0x7777_0009,
        internal: [0; 4],
    };
    let unstarted_ptr = ptr_u64(&raw mut unstarted_block);
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 5, &[unstarted_ptr])
            .return_value,
        0
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 3, &[unstarted_ptr, 0])
            .return_value,
        HRESULT_E_PENDING
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 16, &[queue, 1, 0])
            .return_value,
        0
    );
}

#[test]
fn xasync_run_immediate_propagates_work_hresult_to_completion() {
    let module = XGameRuntimeModule::new();
    let (iface_id, handle) = query_xasync(&module);
    let imm_queue = create_queue(&module, iface_id, handle, 3, 3);
    let mut imm_block = TestAsyncBlock {
        queue: imm_queue,
        context: 0x10,
        callback: 0x7000_0002,
        internal: [0; 4],
    };
    let imm_ptr = ptr_u64(&raw mut imm_block);
    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        fn_ptr,
        args,
        continuation_token,
        ..
    }) = module.invoke_com_with_context(
        iface_id,
        handle,
        6,
        &[imm_ptr, 0x7000_0001],
        ComInvokeContext::default(),
    )
    else {
        panic!("expected continuation from Immediate XAsyncRun");
    };
    assert_eq!((fn_ptr, args[0]), (0x7000_0001, imm_ptr));
    let work_hr = 0x8007_0005u64;
    let cont_ctx = ComInvokeContext {
        guest_callback_result: Some(GuestCallbackResult {
            continuation_token,
            return_value: 0xABCD_0000_0000_0000 | work_hr,
        }),
        ..ComInvokeContext::default()
    };
    assert_eq!(
        module.invoke_com_with_context(iface_id, handle, 6, &[imm_ptr, 0x7000_0001], cont_ctx),
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            0x7000_0002,
            imm_ptr,
            0,
            HRESULT_S_OK,
        ))
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 3, &[imm_ptr, 0])
            .return_value,
        work_hr
    );
}

#[test]
fn xasync_run_threadpool_clears_stale_status_and_wakes_waiter() {
    let module = Arc::new(XGameRuntimeModule::new());
    let (iface_id, handle) = query_xasync(&module);
    let tp_queue = create_queue(&module, iface_id, handle, 1, 0);
    let mut tp_block = TestAsyncBlock {
        queue: tp_queue,
        context: 0x20,
        callback: 0x7000_0004,
        internal: [0; 4],
    };
    let tp_ptr = ptr_u64(&raw mut tp_block);
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 10, &[tp_ptr, 0x8000_4005, 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com_with_context(
            iface_id,
            handle,
            6,
            &[tp_ptr, 0x7000_0003],
            ComInvokeContext::default(),
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker {
            return_value: HRESULT_S_OK,
        })
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 3, &[tp_ptr, 0])
            .return_value,
        HRESULT_E_PENDING
    );

    let waiter_mod = Arc::clone(&module);
    let waiter = thread::spawn(move || {
        waiter_mod
            .invoke_com(iface_id, handle, 3, &[tp_ptr, 1])
            .return_value
    });
    let ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallbackContinuation {
        fn_ptr: worker_fn,
        args: worker_args,
        continuation_token: worker_tok,
        ..
    }) = module.invoke_com_with_context(
        iface_id,
        1,
        XASYNC_WORKER_WAIT_SLOT,
        &[],
        ComInvokeContext::default(),
    )
    else {
        panic!("expected worker continuation for ThreadPool XAsyncRun");
    };
    assert_eq!((worker_fn, worker_args[0]), (0x7000_0003, tp_ptr));
    let worker_done = ComInvokeContext {
        guest_callback_result: Some(GuestCallbackResult {
            continuation_token: worker_tok,
            return_value: HRESULT_S_OK,
        }),
        ..ComInvokeContext::default()
    };
    assert!(matches!(
        module.invoke_com_with_context(iface_id, 1, XASYNC_WORKER_WAIT_SLOT, &[], worker_done),
        ComInvokeOutcome::Completed(c) if c.return_value == 0
    ));
    assert_eq!(waiter.join().ok(), Some(HRESULT_S_OK));
}

#[test]
fn xtask_queue_monitor_register_unregister_and_process_queue_default() {
    let module = XGameRuntimeModule::new();
    let (iface_id, handle) = query_xasync(&module);
    let queue = create_queue(&module, iface_id, handle, 0, 0);

    let mut token: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                iface_id,
                handle,
                23,
                &[queue, 0xABCD, 0x8000_0001, ptr_u64(&raw mut token)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_ne!(token, 0);
    assert_eq!(
        module.invoke_com_with_context(
            iface_id,
            handle,
            18,
            &[queue, 0, 0x1111, 0x8000_0002],
            ComInvokeContext::default(),
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::InvokeGuestCallback {
            fn_ptr: 0x8000_0001,
            args: [0xABCD, queue, 0, 0, 0, 0],
            com_arg: None,
            return_value: HRESULT_S_OK,
        })
    );

    assert_eq!(
        module
            .invoke_com(iface_id, handle, 24, &[queue, token])
            .return_value,
        0
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 18, &[queue, 0, 0x2222, 0x8000_0003])
            .return_value,
        HRESULT_S_OK
    );

    assert_eq!(
        module
            .invoke_com(iface_id, handle, 23, &[queue, 0xABCD, 0x8000_0001, 0])
            .return_value,
        HRESULT_E_INVALIDARG
    );
    let mut proc_token: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                iface_id,
                handle,
                23,
                &[0, 0x1234, 0x8000_0099, ptr_u64(&raw mut proc_token)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_ne!(proc_token, 0);
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 24, &[0, proc_token])
            .return_value,
        0
    );
}

#[test]
fn xasync_cancel_on_terminated_queue_uses_direct_completion_fallback() {
    let module = XGameRuntimeModule::new();
    let (iface_id, handle) = query_xasync(&module);
    let queue = create_queue(&module, iface_id, handle, 0, 0);
    let mut term_block = TestAsyncBlock {
        queue,
        context: 0,
        callback: 0x8000_0004,
        internal: [0; 4],
    };
    let term_ptr = ptr_u64(&raw mut term_block);
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 6, &[term_ptr, 0x8000_0005])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 22, &[queue, 0, 0, 0])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com_with_context(
            iface_id,
            handle,
            5,
            &[term_ptr],
            ComInvokeContext::default(),
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            0x8000_0004,
            term_ptr,
            0,
            0,
        ))
    );
}
