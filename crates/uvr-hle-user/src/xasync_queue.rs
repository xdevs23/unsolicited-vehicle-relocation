// SPDX-License-Identifier: MIT

use uvr_actor::{ConsistentCell, Intake, ReactorHandle, ReplySender, spawn_reactor};
use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_bytes, write_aligned, write_slice};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComInvokeOutcome, CreatedComObject,
};

use crate::error::{
    HRESULT_E_FAIL, HRESULT_E_INSUFFICIENT_BUFFER, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE,
    HRESULT_E_NOTIMPL, HRESULT_E_PENDING, HRESULT_E_POINTER, HRESULT_S_OK,
};
use crate::reactor_wake::EventFdWaker;
use crate::xasync_reactor::XAsyncReactor;
use crate::xasync_reactor_cmd::{XAsyncBlockCommand, XAsyncCommand};
pub(crate) use crate::xasync_types::{CompletedAsync, DispatchMode, TaskQueuePort};
use crate::xgameruntime::{IID_IUNKNOWN_BYTES, com_outcome};

pub(crate) const API_XASYNC_TASK_QUEUE: [u8; 16] = [
    0xcb, 0x7d, 0x3b, 0x07, 0xcf, 0x1f, 0x30, 0x40, 0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28,
];

#[derive(Clone, Copy)]
pub(crate) struct AsyncBlockHeader {
    pub(crate) queue: u64,
    pub(crate) callback: u64,
}

fn spawn_xasync_reactor() -> Option<ReactorHandle<XAsyncCommand>> {
    let waker = match EventFdWaker::new() {
        Ok(waker) => waker,
        Err(err) => {
            eprintln!("uvr-hle-user: failed to create xasync waker eventfd: {err}");
            return None;
        }
    };
    match spawn_reactor("uvr-xasync", Intake::unbounded(), XAsyncReactor::new(waker)) {
        Ok(handle) => Some(handle),
        Err(err) => {
            eprintln!("uvr-hle-user: failed to spawn xasync reactor: {err}");
            None
        }
    }
}

pub(crate) struct XAsyncTaskQueueState {
    reactor: ConsistentCell<Option<ReactorHandle<XAsyncCommand>>>,
}

impl Drop for XAsyncTaskQueueState {
    fn drop(&mut self) {
        if let Some(reactor) = self.reactor.read().as_ref()
            && let Err(err) = reactor.stop_and_wait()
        {
            eprintln!("uvr-hle-user: xasync reactor stop failed: {err}");
        }
    }
}

impl XAsyncTaskQueueState {
    pub(crate) fn new() -> Self {
        Self {
            reactor: ConsistentCell::new(spawn_xasync_reactor()),
        }
    }

    fn ensure_reactor(&self) -> Result<ReactorHandle<XAsyncCommand>, ComCallOutcome> {
        if let Some(handle) = self.reactor.read().as_ref() {
            return Ok(handle.clone());
        }
        self.reactor.modify(|current| {
            if let Some(handle) = current {
                return (Some(handle.clone()), Ok(handle.clone()));
            }
            match spawn_xasync_reactor() {
                Some(handle) => (Some(handle.clone()), Ok(handle)),
                None => (None, Err(fault_outcome())),
            }
        })
    }

    pub(crate) fn ask<R, F>(&self, build: F) -> Result<R, ComCallOutcome>
    where
        F: FnOnce(ReplySender<R>) -> XAsyncCommand,
        R: Send + 'static,
    {
        let reactor = self.ensure_reactor()?;
        reactor.ask(build).map_err(|err| {
            eprintln!("uvr-hle-user: xasync reactor ask failed: {err}");
            fault_outcome()
        })
    }

    pub(crate) fn tell(&self, command: XAsyncCommand) {
        match self.ensure_reactor() {
            Ok(reactor) => {
                if let Err(err) = reactor.tell(command) {
                    eprintln!("uvr-hle-user: xasync reactor tell failed: {err}");
                }
            }
            Err(_) => {
                eprintln!("uvr-hle-user: xasync reactor unavailable for tell command");
            }
        }
    }

    pub(crate) fn signal_shutdown(&self) {
        if let Some(reactor) = self.reactor.read().as_ref()
            && let Err(err) =
                reactor.ask(|reply| XAsyncCommand::Async(XAsyncBlockCommand::Shutdown { reply }))
        {
            eprintln!("uvr-hle-user: xasync shutdown signal failed: {err}");
        }
    }

    pub(crate) fn enqueue_async_completion(
        &self,
        async_ptr: u64,
        hr: u64,
        result_u64: u64,
        result_bytes: Vec<u8>,
    ) -> Result<Option<ComCallbackRequest>, u64> {
        let result_size = result_bytes.len();
        self.enqueue_async_completion_with_size(
            async_ptr,
            hr,
            result_size,
            result_u64,
            result_bytes,
        )
    }

    pub(crate) fn peek_completed_async(
        &self,
        async_ptr: u64,
    ) -> Result<Option<CompletedAsync>, u64> {
        self.ask(|reply| {
            XAsyncCommand::Async(XAsyncBlockCommand::PeekCompletedAsync { async_ptr, reply })
        })
        .map_err(|fault| fault.return_value)
    }

    pub(crate) fn take_completed_async(
        &self,
        async_ptr: u64,
    ) -> Result<Option<CompletedAsync>, u64> {
        self.ask(|reply| {
            XAsyncCommand::Async(XAsyncBlockCommand::TakeCompletedAsync { async_ptr, reply })
        })
        .map_err(|fault| fault.return_value)
    }

    pub(crate) fn invoke_com(&self, handle: u64, slot: u16, args: &[u64]) -> ComInvokeOutcome {
        match slot {
            0 => ComInvokeOutcome::Completed(query_xasync_interface(handle, args)),
            3 => ComInvokeOutcome::Completed(self.async_get_status(args)),
            4 => ComInvokeOutcome::Completed(self.async_get_result_size(args)),
            5 => self.async_cancel(args),
            6 => self.async_run(args),
            10 => self.async_complete(args),
            11 => ComInvokeOutcome::Completed(self.async_get_result(args)),
            12 => self.queue_create(args),
            13 => ComInvokeOutcome::Completed(self.queue_create_composite(args)),
            14 => ComInvokeOutcome::Completed(self.queue_get_port(args)),
            15 => ComInvokeOutcome::Completed(self.queue_duplicate_handle(args)),
            16 => self.queue_dispatch(args),
            17 => ComInvokeOutcome::Completed(self.queue_close_handle(args)),
            18 => self.queue_submit_callback(args),
            19 => self.queue_submit_delayed(args),
            22 => self.queue_terminate(args),
            23 => ComInvokeOutcome::Completed(self.queue_register_monitor(args)),
            24 => ComInvokeOutcome::Completed(self.queue_unregister_monitor(args)),
            25 => self.queue_get_current_process(args),
            26 => ComInvokeOutcome::Completed(self.queue_set_current_process(args)),
            27 => ComInvokeOutcome::Completed(com_outcome(0, None)),
            28 | 29 => ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None)),
            _ => ComInvokeOutcome::Completed(com_outcome(HRESULT_E_NOTIMPL, None)),
        }
    }

    pub(crate) fn enqueue_async_completion_with_size(
        &self,
        async_ptr: u64,
        hr: u64,
        result_size: usize,
        result_u64: u64,
        result_bytes: Vec<u8>,
    ) -> Result<Option<ComCallbackRequest>, u64> {
        let header = read_async_block_header(async_ptr)?;
        let completed = CompletedAsync {
            hr,
            result_size,
            result_u64,
            result_bytes,
        };
        self.ask(|reply| {
            XAsyncCommand::Async(XAsyncBlockCommand::EnqueueAsyncCompletion {
                async_ptr,
                header,
                completed,
                reply,
            })
        })
        .map_err(|fault| fault.return_value)
    }

    pub(crate) fn complete_async_if_pending(
        &self,
        async_ptr: u64,
        hr: u64,
        final_return_value: u64,
    ) -> ComInvokeOutcome {
        let header = read_async_block_header(async_ptr).ok();
        match self.ask(|reply| {
            XAsyncCommand::Async(XAsyncBlockCommand::CompleteAsyncIfPending {
                async_ptr,
                header,
                hr,
                final_return_value,
                reply,
            })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => ComInvokeOutcome::Completed(fault),
        }
    }

    fn async_get_status(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&async_ptr) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if async_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let wait = args.get(1).is_some_and(|&raw| (raw & 0xFF) != 0);
        match self.ask(|reply| {
            XAsyncCommand::Async(XAsyncBlockCommand::AsyncGetStatus {
                async_ptr,
                wait,
                reply,
            })
        }) {
            Ok(hr) => com_outcome(hr, None),
            Err(fault) => fault,
        }
    }

    fn async_get_result_size(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&async_ptr), Some(&out_size_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if async_ptr == 0 || out_size_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let result_size = match self.ask(|reply| {
            XAsyncCommand::Async(XAsyncBlockCommand::AsyncGetResultSize { async_ptr, reply })
        }) {
            Ok(Some(size)) => size,
            Ok(None) => return com_outcome(HRESULT_E_PENDING, None),
            Err(fault) => return fault,
        };
        let Ok(size_u64) = u64::try_from(result_size) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        // SAFETY: Guest `XAsyncGetResultSize` passes a writable `size_t *` out pointer; `write_aligned` validates non-null, alignment, and non-overflowing bounds.
        if unsafe { write_aligned::<u64>(out_size_ptr, size_u64) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    fn async_cancel(&self, args: &[u64]) -> ComInvokeOutcome {
        let Some(&async_ptr) = args.first() else {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        };
        if async_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        }
        let header = read_async_block_header(async_ptr).ok();
        match self.ask(|reply| {
            XAsyncCommand::Async(XAsyncBlockCommand::AsyncCancel {
                async_ptr,
                header,
                reply,
            })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => ComInvokeOutcome::Completed(fault),
        }
    }

    fn async_run(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&async_ptr), Some(&work_fn)) = (args.first(), args.get(1)) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if async_ptr == 0 || work_fn == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let Ok(header) = read_async_block_header(async_ptr) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        match self.ask(|reply| {
            XAsyncCommand::Async(XAsyncBlockCommand::AsyncRun {
                async_ptr,
                work_fn,
                header,
                reply,
            })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => ComInvokeOutcome::Completed(fault),
        }
    }

    fn async_complete(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&async_ptr), Some(hr_u32), Some(&required_size)) =
            (args.first(), arg_u32_at(args, 1), args.get(2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let Ok(size) = usize::try_from(required_size) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        completion_to_outcome(self.enqueue_async_completion_with_size(
            async_ptr,
            u64::from(hr_u32),
            size,
            0,
            Vec::new(),
        ))
    }

    fn async_get_result(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&async_ptr), Some(&buf_size), Some(&buf_ptr), Some(&out_used_ptr)) =
            (args.first(), args.get(2), args.get(3), args.get(4))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if async_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let entry = match self.ask(|reply| {
            XAsyncCommand::Async(XAsyncBlockCommand::PeekCompletedAsync { async_ptr, reply })
        }) {
            Ok(Some(entry)) => entry,
            Ok(None) => return com_outcome(HRESULT_E_PENDING, None),
            Err(fault) => return fault,
        };
        if entry.hr != HRESULT_S_OK {
            return com_outcome(entry.hr, None);
        }
        let used = if entry.result_bytes.is_empty() {
            entry.result_size
        } else {
            entry.result_bytes.len()
        };
        let Ok(used_u64) = u64::try_from(used) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if !entry.result_bytes.is_empty() {
            if buf_size < used_u64 {
                return com_outcome(HRESULT_E_INSUFFICIENT_BUFFER, None);
            }
            if buf_ptr == 0 {
                return com_outcome(HRESULT_E_POINTER, None);
            }
            // SAFETY: Guest `XAsyncGetResult` passes a writable buffer of at least `buf_size >= used_u64` bytes; `write_slice` verifies non-null and non-overflowing bounds.
            if unsafe { write_slice(buf_ptr, &entry.result_bytes) }.is_err() {
                return com_outcome(HRESULT_E_POINTER, None);
            }
        }
        if out_used_ptr != 0 {
            // SAFETY: Guest `XAsyncGetResult` passes an optional writable `size_t *` out pointer; `write_aligned` validates non-null, alignment, and non-overflowing bounds.
            if unsafe { write_aligned::<u64>(out_used_ptr, used_u64) }.is_err() {
                return com_outcome(HRESULT_E_POINTER, None);
            }
        }
        com_outcome(entry.hr, None)
    }
}

fn read_async_block_header(async_ptr: u64) -> Result<AsyncBlockHeader, u64> {
    if async_ptr == 0 {
        return Err(HRESULT_E_INVALIDARG);
    }
    // SAFETY: Guest `XAsyncBlock *` header is 24 bytes (`queue`, `context`, `callback`) readable across the FFI boundary; `read_bytes::<24>` checks non-null and non-overflowing bounds.
    let raw = unsafe { read_bytes::<24>(async_ptr) }.map_err(|_| HRESULT_E_POINTER)?;
    let queue = u64::from_le_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]);
    let callback = u64::from_le_bytes([
        raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
    ]);
    Ok(AsyncBlockHeader { queue, callback })
}

fn query_xasync_interface(handle: u64, args: &[u64]) -> ComCallOutcome {
    let (Some(&riid_ptr), Some(&ppv_ptr)) = (args.first(), args.get(1)) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if ppv_ptr == 0 {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    // SAFETY: Caller passes a valid `REFIID` pointer for `QueryInterface`.
    let Ok(riid) = (unsafe { read_bytes::<16>(riid_ptr) }) else {
        return com_outcome(HRESULT_E_INVALIDARG, None);
    };
    if riid == API_XASYNC_TASK_QUEUE || riid == IID_IUNKNOWN_BYTES {
        return com_outcome(
            HRESULT_S_OK,
            Some(CreatedComObject {
                iface_id: ComInterfaceId::XAsyncTaskQueueApi.as_u32(),
                handle,
                out_arg_index: 1,
                flags: 0,
            }),
        );
    }
    // SAFETY: Caller passes a writable `void **` out slot; clear to NULL on `E_NOINTERFACE`.
    if unsafe { write_aligned::<u64>(ppv_ptr, 0) }.is_err() {
        return com_outcome(HRESULT_E_POINTER, None);
    }
    com_outcome(HRESULT_E_NOINTERFACE, None)
}

pub(crate) fn completion_to_outcome(
    res: Result<Option<ComCallbackRequest>, u64>,
) -> ComInvokeOutcome {
    match res {
        Ok(Some(req)) => ComInvokeOutcome::Callback(req),
        Ok(None) => ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None)),
        Err(hr) => ComInvokeOutcome::Completed(com_outcome(hr, None)),
    }
}

pub(crate) const fn fault_outcome() -> ComCallOutcome {
    ComCallOutcome {
        status: ApiStatus::Fault,
        return_value: HRESULT_E_FAIL,
        created_object: None,
    }
}
