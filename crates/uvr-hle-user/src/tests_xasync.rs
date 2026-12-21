// SPDX-License-Identifier: MIT

use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use uvr_actor::{Intake, spawn_reactor};
use uvr_bridge_abi::ComInterfaceId;
use uvr_runtime_core::{
    ApiModule, ApiStatus, ComCallbackRequest, ComDispatcher, ComInvokeContext, ComInvokeOutcome,
    SymbolKey,
};

use crate::error::{HRESULT_E_PENDING, HRESULT_S_OK};
use crate::reactor_wake::EventFdWaker;
use crate::xasync_queue::{API_XASYNC_TASK_QUEUE, DispatchMode, TaskQueuePort};
use crate::xasync_reactor::XAsyncReactor;
use crate::xasync_reactor_cmd::{
    DispatchTimeout, XAsyncBlockCommand, XAsyncCommand, XTaskQueueCommand,
};
use crate::xasync_types::DEFAULT_PROCESS_TASK_QUEUE;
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
    assert!(module.handles_interface(iface_id));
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
    assert_eq!(created.iface_id, iface_id);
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
fn xtask_queue_create_duplicate_dispatch_and_timeout() {
    let module = XGameRuntimeModule::new();
    let (iface_id, handle) = query_xasync(&module);

    let mut proc_queue: u64 = 0;
    assert_eq!(
        module.invoke_com_with_context(
            iface_id,
            handle,
            25,
            &[ptr_u64(&raw mut proc_queue)],
            ComInvokeContext::default(),
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker { return_value: 1 })
    );
    assert_eq!(proc_queue, DEFAULT_PROCESS_TASK_QUEUE);
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 17, &[proc_queue])
            .return_value,
        0
    );

    let queue = create_queue(&module, iface_id, handle, 0, 0);
    assert_ne!(queue, DEFAULT_PROCESS_TASK_QUEUE);

    let mut dup_queue: u64 = 0;
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 15, &[queue, ptr_u64(&raw mut dup_queue)])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(dup_queue, queue);
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 17, &[dup_queue])
            .return_value,
        0
    );

    assert_eq!(
        module
            .invoke_com(iface_id, handle, 18, &[queue, 0, 0xCAFE, 0x1234_5678])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com_with_context(
            iface_id,
            handle,
            16,
            &[queue, 0, 0],
            ComInvokeContext::default(),
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            0x1234_5678,
            0xCAFE,
            0,
            1,
        ))
    );

    match module.invoke_com_with_context(
        iface_id,
        handle,
        16,
        &[queue, 0, 5],
        ComInvokeContext::default(),
    ) {
        ComInvokeOutcome::Completed(out) => assert_eq!(out.return_value, 0),
        ComInvokeOutcome::Callback(req) => panic!("unexpected callback on empty queue: {req:?}"),
    }
}

#[test]
fn xtask_queue_composite_routes_ports_and_terminate_wakes_waiter() {
    let module = Arc::new(XGameRuntimeModule::new());
    let (iface_id, handle) = query_xasync(&module);
    let queue_a = create_queue(&module, iface_id, handle, 0, 0);
    let queue_b = create_queue(&module, iface_id, handle, 0, 0);

    let mut work_port: u64 = 0;
    let mut comp_port: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                iface_id,
                handle,
                14,
                &[queue_a, 0, ptr_u64(&raw mut work_port)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(
                iface_id,
                handle,
                14,
                &[queue_b, 1, ptr_u64(&raw mut comp_port)]
            )
            .return_value,
        HRESULT_S_OK
    );

    let mut composite: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                iface_id,
                handle,
                13,
                &[work_port, comp_port, ptr_u64(&raw mut composite)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 18, &[composite, 1, 0xBEEF, 0xABCD_0001])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com_with_context(
            iface_id,
            handle,
            16,
            &[queue_b, 1, 0],
            ComInvokeContext::default(),
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            0xABCD_0001,
            0xBEEF,
            0,
            1,
        ))
    );

    let waiter_mod = Arc::clone(&module);
    let waiter = thread::spawn(move || {
        waiter_mod.invoke_com_with_context(
            iface_id,
            handle,
            16,
            &[queue_b, 0, u64::from(u32::MAX)],
            ComInvokeContext::default(),
        )
    });
    assert_eq!(
        module.invoke_com_with_context(
            iface_id,
            handle,
            22,
            &[queue_b, 0, 0x9999, 0x8888_7777],
            ComInvokeContext::default(),
        ),
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            0x8888_7777,
            0x9999,
            0,
            HRESULT_S_OK,
        ))
    );
    match waiter.join() {
        Ok(ComInvokeOutcome::Completed(out)) => assert_eq!(out.return_value, 0),
        Ok(ComInvokeOutcome::Callback(req)) => {
            panic!("unexpected callback after terminate: {req:?}")
        }
        Err(err) => panic!("waiter thread panicked: {err:?}"),
    }
}

#[test]
fn xasync_status_complete_result_cancel_and_thread_helpers() {
    let module = XGameRuntimeModule::new();
    let (iface_id, handle) = query_xasync(&module);
    let queue = create_queue(&module, iface_id, handle, 0, 0);

    let mut async_block = TestAsyncBlock {
        queue,
        context: 0x42,
        callback: 0x7777_0001,
        internal: [0; 4],
    };
    let async_ptr = ptr_u64(&raw mut async_block);

    assert_eq!(
        module
            .invoke_com(iface_id, handle, 3, &[async_ptr, 0])
            .return_value,
        HRESULT_E_PENDING
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 10, &[async_ptr, HRESULT_S_OK, 24])
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 3, &[async_ptr, 0])
            .return_value,
        HRESULT_S_OK
    );

    let mut res_size: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                iface_id,
                handle,
                4,
                &[async_ptr, ptr_u64(&raw mut res_size)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(res_size, 24);

    let mut used: u64 = 0;
    assert_eq!(
        module
            .invoke_com(
                iface_id,
                handle,
                11,
                &[async_ptr, 0, 0, 0, ptr_u64(&raw mut used)]
            )
            .return_value,
        HRESULT_S_OK
    );
    assert_eq!(used, 24);

    assert_eq!(
        module
            .invoke_com(iface_id, handle, 5, &[async_ptr])
            .return_value,
        0
    );
    assert_eq!(
        module
            .invoke_com(iface_id, handle, 3, &[async_ptr, 0])
            .return_value,
        HRESULT_S_OK
    );

    assert_eq!(module.invoke_com(iface_id, handle, 27, &[]).return_value, 0);
    assert_eq!(
        module.invoke_com(iface_id, handle, 28, &[1]).return_value,
        HRESULT_S_OK
    );
    assert_eq!(
        module.invoke_com(iface_id, handle, 29, &[]).return_value,
        HRESULT_S_OK
    );
}

#[test]
fn xasync_finite_timeout_overflow_does_not_become_infinite_wait() {
    let waker = match EventFdWaker::new() {
        Ok(waker) => waker,
        Err(err) => panic!("EventFdWaker::new failed: {err}"),
    };
    let reactor = match spawn_reactor(
        "uvr-xasync-test-ovf",
        Intake::unbounded(),
        XAsyncReactor::new(waker),
    ) {
        Ok(handle) => handle,
        Err(err) => panic!("spawn_reactor failed: {err}"),
    };
    let queue_id = match reactor.ask(|reply| {
        XAsyncCommand::Queue(XTaskQueueCommand::Create {
            work_mode: DispatchMode::Manual,
            completion_mode: DispatchMode::Manual,
            reply,
        })
    }) {
        Ok(Ok((id, _))) => id,
        other => panic!("unexpected QueueCreate result: {other:?}"),
    };
    let outcome = match reactor.ask(|reply| {
        XAsyncCommand::Queue(XTaskQueueCommand::Dispatch {
            queue: queue_id,
            port: TaskQueuePort::Work,
            timeout: DispatchTimeout::Finite(Duration::MAX),
            reply,
        })
    }) {
        Ok(outcome) => outcome,
        Err(err) => panic!("QueueDispatch ask failed: {err}"),
    };
    match outcome {
        ComInvokeOutcome::Completed(call) => assert_eq!(call.return_value, 0),
        ComInvokeOutcome::Callback(req) => panic!("unexpected callback on overflow: {req:?}"),
    }
    assert!(reactor.stop_and_wait().is_ok());
}

#[test]
fn xasync_reactor_stops_cleanly_on_poll_error_without_busy_spin() {
    let (read_stream, write_stream) = match UnixStream::pair() {
        Ok(pair) => pair,
        Err(err) => panic!("UnixStream::pair failed: {err}"),
    };
    assert!(read_stream.set_nonblocking(true).is_ok());
    let waker = EventFdWaker::from_fd(OwnedFd::from(read_stream));
    let reactor = match spawn_reactor(
        "uvr-xasync-test-err",
        Intake::unbounded(),
        XAsyncReactor::new(waker),
    ) {
        Ok(handle) => handle,
        Err(err) => panic!("spawn_reactor failed: {err}"),
    };
    let waiter_reactor = reactor.clone();
    let waiter = thread::spawn(move || {
        waiter_reactor.ask(|reply| {
            XAsyncCommand::Async(XAsyncBlockCommand::AsyncGetStatus {
                async_ptr: 0xDEAD_0000,
                wait: true,
                reply,
            })
        })
    });
    drop(write_stream);
    assert!(reactor.wait_stopped().is_ok());
    match waiter.join() {
        Ok(Ok(hr)) => assert_eq!(hr, HRESULT_E_PENDING),
        Ok(Err(uvr_actor::AskError::ActorStopped)) => {}
        other => panic!("unexpected waiter outcome after poll error stop: {other:?}"),
    }
}
