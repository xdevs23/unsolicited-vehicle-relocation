// SPDX-License-Identifier: MIT

use std::sync::{Condvar, Mutex};

use uvr_bridge_abi::ComInterfaceId;
use uvr_guest_mem::{arg_u32_at, read_bytes, write_aligned, write_slice};
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComInvokeOutcome, CreatedComObject,
};

use crate::error::{
    HRESULT_E_ABORT, HRESULT_E_INSUFFICIENT_BUFFER, HRESULT_E_INVALIDARG, HRESULT_E_NOINTERFACE,
    HRESULT_E_NOTIMPL, HRESULT_E_PENDING, HRESULT_E_POINTER, HRESULT_S_OK,
};
pub(crate) use crate::xasync_types::{
    AsyncContinuation, CompletedAsync, DEFAULT_PROCESS_TASK_QUEUE, DispatchMode,
    MonitorRegistration, QueueTables, QueuedCallback, TaskQueueEntry, TaskQueuePort,
};
use crate::xgameruntime::{IID_IUNKNOWN_BYTES, com_outcome};

pub(crate) const API_XASYNC_TASK_QUEUE: [u8; 16] = [
    0xcb, 0x7d, 0x3b, 0x07, 0xcf, 0x1f, 0x30, 0x40, 0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28,
];

struct AsyncBlockHeader {
    queue: u64,
    callback: u64,
}

pub(crate) struct XAsyncTaskQueueState {
    pub(crate) tables: Mutex<QueueTables>,
    pub(crate) condvar: Condvar,
}

impl Drop for XAsyncTaskQueueState {
    fn drop(&mut self) {
        self.signal_shutdown();
    }
}

impl XAsyncTaskQueueState {
    pub(crate) fn new() -> Self {
        Self {
            tables: Mutex::new(QueueTables::new()),
            condvar: Condvar::new(),
        }
    }

    pub(crate) fn signal_shutdown(&self) {
        if let Ok(mut tables) = self.tables.lock() {
            tables.shutdown = true;
            self.condvar.notify_all();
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
        let tables = self.tables.lock().map_err(|_| HRESULT_E_INVALIDARG)?;
        Ok(tables.completed_async.get(&async_ptr).cloned())
    }

    pub(crate) fn take_completed_async(
        &self,
        async_ptr: u64,
    ) -> Result<Option<CompletedAsync>, u64> {
        let mut tables = self.tables.lock().map_err(|_| HRESULT_E_INVALIDARG)?;
        Ok(tables.completed_async.remove(&async_ptr))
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
        let mut tables = self.tables.lock().map_err(|_| HRESULT_E_INVALIDARG)?;
        tables.clear_in_flight_async(async_ptr);
        if tables.completed_async.contains_key(&async_ptr) {
            return Ok(None);
        }
        let outcome = record_and_enqueue_completion(
            &mut tables,
            async_ptr,
            Some(header),
            completed,
            HRESULT_S_OK,
        );
        self.condvar.notify_all();
        drop(tables);
        match outcome {
            ComInvokeOutcome::Callback(req) => Ok(Some(req)),
            ComInvokeOutcome::Completed(_) => Ok(None),
        }
    }

    pub(crate) fn complete_async_if_pending(
        &self,
        async_ptr: u64,
        hr: u64,
        final_return_value: u64,
    ) -> ComInvokeOutcome {
        let header = read_async_block_header(async_ptr).ok();
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        tables.clear_in_flight_async(async_ptr);
        if tables.completed_async.contains_key(&async_ptr) {
            return ComInvokeOutcome::Completed(com_outcome(final_return_value, None));
        }
        let outcome = record_and_enqueue_completion(
            &mut tables,
            async_ptr,
            header,
            CompletedAsync {
                hr,
                result_size: 0,
                result_u64: 0,
                result_bytes: Vec::new(),
            },
            final_return_value,
        );
        self.condvar.notify_all();
        outcome
    }

    fn async_get_status(&self, args: &[u64]) -> ComCallOutcome {
        let Some(&async_ptr) = args.first() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if async_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let wait = args.get(1).is_some_and(|&raw| (raw & 0xFF) != 0);
        let Ok(mut guard) = self.tables.lock() else {
            return fault_outcome();
        };
        loop {
            if let Some(entry) = guard.completed_async.get(&async_ptr) {
                return com_outcome(entry.hr, None);
            }
            if !wait || guard.shutdown {
                return com_outcome(HRESULT_E_PENDING, None);
            }
            let Ok(next_guard) = self.condvar.wait(guard) else {
                return fault_outcome();
            };
            guard = next_guard;
        }
    }

    fn async_get_result_size(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&async_ptr), Some(&out_size_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if async_ptr == 0 || out_size_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let Ok(tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let Some(entry) = tables.completed_async.get(&async_ptr) else {
            return com_outcome(HRESULT_E_PENDING, None);
        };
        let Ok(size_u64) = u64::try_from(entry.result_size) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        drop(tables);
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
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        if !tables.in_flight_async.remove(&async_ptr)
            || tables.completed_async.contains_key(&async_ptr)
        {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        }
        tables.remove_queued_async_work(async_ptr);
        let outcome = record_and_enqueue_completion(
            &mut tables,
            async_ptr,
            header,
            CompletedAsync {
                hr: HRESULT_E_ABORT,
                result_size: 0,
                result_u64: 0,
                result_bytes: Vec::new(),
            },
            0,
        );
        self.condvar.notify_all();
        outcome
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
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        tables.begin_async(async_ptr);
        let queued = QueuedCallback {
            fn_ptr: work_fn,
            arg0: async_ptr,
            arg1: 0,
            ready_at: None,
            async_work_block: Some(async_ptr),
            target: None,
            serialized: false,
        };
        let res = tables.enqueue_callback(header.queue, TaskQueuePort::Work, queued, HRESULT_S_OK);
        if res.is_err() {
            tables.clear_in_flight_async(async_ptr);
        } else if let Ok((_, true)) = &res {
            self.condvar.notify_all();
        }
        drop(tables);
        match res {
            Ok((outcome, _)) => outcome,
            Err(hr) => ComInvokeOutcome::Completed(com_outcome(hr, None)),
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
        let Ok(tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let Some(entry) = tables.completed_async.get(&async_ptr).cloned() else {
            return com_outcome(HRESULT_E_PENDING, None);
        };
        drop(tables);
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

fn record_and_enqueue_completion(
    tables: &mut QueueTables,
    async_ptr: u64,
    header: Option<AsyncBlockHeader>,
    completed: CompletedAsync,
    final_return_value: u64,
) -> ComInvokeOutcome {
    if let Some(previous) = tables.completed_async.insert(async_ptr, completed) {
        drop(previous);
    }
    let Some(header) = header else {
        return ComInvokeOutcome::Completed(com_outcome(final_return_value, None));
    };
    if header.callback == 0 {
        return ComInvokeOutcome::Completed(com_outcome(final_return_value, None));
    }
    let queued = QueuedCallback {
        fn_ptr: header.callback,
        arg0: async_ptr,
        arg1: 0,
        ready_at: None,
        async_work_block: None,
        target: None,
        serialized: false,
    };
    match tables.enqueue_callback(
        header.queue,
        TaskQueuePort::Completion,
        queued,
        final_return_value,
    ) {
        Ok((outcome, _)) => outcome,
        Err(_) => ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            header.callback,
            async_ptr,
            0,
            final_return_value,
        )),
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
        return_value: HRESULT_E_INVALIDARG,
        created_object: None,
    }
}
