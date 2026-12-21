// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_actor::ReplySender;
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComInvokeOutcome, GuestCallbackResult,
};

use crate::error::{
    HRESULT_E_ABORT, HRESULT_E_FAIL, HRESULT_E_INVALIDARG, HRESULT_E_PENDING, HRESULT_S_OK,
};
use crate::xasync_queue::AsyncBlockHeader;
use crate::xasync_reactor::{StatusWaiter, TerminateWaiter, XAsyncReactor, terminate_outcome};
use crate::xasync_reactor_cmd::ContinueOutcome;
use crate::xasync_types::{
    AsyncContinuation, CompletedAsync, DEFAULT_PROCESS_TASK_QUEUE, DispatchMode,
    MonitorRegistration, QueueTables, QueuedCallback, TaskQueueEntry, TaskQueuePort,
};
use crate::xgameruntime::com_outcome;

impl XAsyncReactor {
    pub(crate) fn handle_enqueue_completion(
        &mut self,
        async_ptr: u64,
        header: AsyncBlockHeader,
        completed: CompletedAsync,
    ) -> Option<ComCallbackRequest> {
        self.tables.clear_in_flight_async(async_ptr);
        if self.tables.completed_async.contains_key(&async_ptr) {
            return None;
        }
        let outcome = record_and_enqueue_completion(
            &mut self.tables,
            async_ptr,
            Some(header),
            completed,
            HRESULT_S_OK,
        );
        match outcome {
            ComInvokeOutcome::Callback(req) => Some(req),
            ComInvokeOutcome::Completed(_) => None,
        }
    }

    pub(crate) fn handle_complete_if_pending(
        &mut self,
        async_ptr: u64,
        header: Option<AsyncBlockHeader>,
        hr: u64,
        final_return_value: u64,
    ) -> ComInvokeOutcome {
        self.tables.clear_in_flight_async(async_ptr);
        if self.tables.completed_async.contains_key(&async_ptr) {
            return ComInvokeOutcome::Completed(com_outcome(final_return_value, None));
        }
        record_and_enqueue_completion(
            &mut self.tables,
            async_ptr,
            header,
            CompletedAsync {
                hr,
                result_size: 0,
                result_u64: 0,
                result_bytes: Vec::new(),
            },
            final_return_value,
        )
    }

    pub(crate) fn handle_get_status(
        &mut self,
        async_ptr: u64,
        wait: bool,
        reply: ReplySender<u64>,
    ) {
        if let Some(entry) = self.tables.completed_async.get(&async_ptr) {
            reply.send(entry.hr);
        } else if !wait || self.tables.shutdown {
            reply.send(HRESULT_E_PENDING);
        } else {
            self.status_waiters.push(StatusWaiter { async_ptr, reply });
        }
    }

    pub(crate) fn handle_async_cancel(
        &mut self,
        async_ptr: u64,
        header: Option<AsyncBlockHeader>,
    ) -> ComInvokeOutcome {
        if !self.tables.in_flight_async.remove(&async_ptr)
            || self.tables.completed_async.contains_key(&async_ptr)
        {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        }
        self.tables.remove_queued_async_work(async_ptr);
        record_and_enqueue_completion(
            &mut self.tables,
            async_ptr,
            header,
            CompletedAsync {
                hr: HRESULT_E_ABORT,
                result_size: 0,
                result_u64: 0,
                result_bytes: Vec::new(),
            },
            0,
        )
    }

    pub(crate) fn handle_async_run(
        &mut self,
        async_ptr: u64,
        work_fn: u64,
        header: AsyncBlockHeader,
    ) -> ComInvokeOutcome {
        self.tables.begin_async(async_ptr);
        let queued = QueuedCallback {
            fn_ptr: work_fn,
            arg0: async_ptr,
            arg1: 0,
            ready_at: None,
            async_work_block: Some(async_ptr),
            target: None,
            serialized: false,
        };
        let res =
            self.tables
                .enqueue_callback(header.queue, TaskQueuePort::Work, queued, HRESULT_S_OK);
        if res.is_err() {
            self.tables.clear_in_flight_async(async_ptr);
        }
        match res {
            Ok(outcome) => outcome,
            Err(hr) => ComInvokeOutcome::Completed(com_outcome(hr, None)),
        }
    }

    pub(crate) fn handle_queue_create(
        &mut self,
        work_mode: DispatchMode,
        completion_mode: DispatchMode,
    ) -> Result<(u64, bool), u64> {
        let handle = self.tables.alloc_handle().map_err(|err| {
            eprintln!("uvr-hle-user: queue handle allocation failed: {err}");
            HRESULT_E_FAIL
        })?;
        if self
            .tables
            .queues
            .insert(handle, TaskQueueEntry::new(work_mode, completion_mode))
            .is_some()
        {
            return Err(HRESULT_E_FAIL);
        }
        let need_worker = (work_mode.uses_threadpool() || completion_mode.uses_threadpool())
            && self.tables.idle_workers == 0;
        Ok((handle, need_worker))
    }

    pub(crate) fn handle_queue_get_port(
        &mut self,
        queue: u64,
        port: TaskQueuePort,
    ) -> Result<u64, u64> {
        let resolved = self
            .tables
            .resolve_target(queue, port)
            .ok_or(HRESULT_E_INVALIDARG)?;
        let target = resolved.target;
        if let Some((&handle, _)) = self
            .tables
            .ports
            .iter()
            .find(|(_, pt)| pt.queue_handle == target.queue_handle && pt.port == target.port)
        {
            return Ok(handle);
        }
        let handle = self.tables.alloc_handle().map_err(|err| {
            eprintln!("uvr-hle-user: port handle allocation failed: {err}");
            HRESULT_E_FAIL
        })?;
        if self.tables.ports.insert(handle, target).is_some() {
            return Err(HRESULT_E_FAIL);
        }
        Ok(handle)
    }

    pub(crate) fn handle_queue_create_composite(
        &mut self,
        work_port: u64,
        completion_port: u64,
    ) -> Result<u64, u64> {
        let work_target = if work_port == 0 {
            None
        } else {
            Some(
                *self
                    .tables
                    .ports
                    .get(&work_port)
                    .ok_or(HRESULT_E_INVALIDARG)?,
            )
        };
        let completion_target = if completion_port == 0 {
            None
        } else {
            Some(
                *self
                    .tables
                    .ports
                    .get(&completion_port)
                    .ok_or(HRESULT_E_INVALIDARG)?,
            )
        };
        let handle = self.tables.alloc_handle().map_err(|err| {
            eprintln!("uvr-hle-user: composite queue handle allocation failed: {err}");
            HRESULT_E_FAIL
        })?;
        let entry = TaskQueueEntry::new_composite(work_target, completion_target);
        if self.tables.queues.insert(handle, entry).is_some() {
            return Err(HRESULT_E_FAIL);
        }
        Ok(handle)
    }

    pub(crate) fn handle_queue_duplicate(&mut self, queue: u64) -> Result<(), u64> {
        let entry = self
            .tables
            .queues
            .get_mut(&queue)
            .ok_or(HRESULT_E_INVALIDARG)?;
        entry.ref_count = entry.ref_count.saturating_add(1);
        Ok(())
    }

    pub(crate) fn handle_queue_close(&mut self, queue: u64) {
        let should_remove = if let Some(entry) = self.tables.queues.get_mut(&queue) {
            entry.ref_count = entry.ref_count.saturating_sub(1);
            entry.ref_count == 0 && queue != DEFAULT_PROCESS_TASK_QUEUE
        } else {
            false
        };
        if should_remove {
            self.tables.queues.retain(|&id, _| id != queue);
            self.tables.ports.retain(|_, pt| pt.queue_handle != queue);
        }
    }

    pub(crate) fn handle_queue_submit(
        &mut self,
        queue: u64,
        port: TaskQueuePort,
        ctx: u64,
        cb: u64,
        ready_at: Option<Instant>,
    ) -> ComInvokeOutcome {
        let queued = QueuedCallback {
            fn_ptr: cb,
            arg0: ctx,
            arg1: 0,
            ready_at,
            async_work_block: None,
            target: None,
            serialized: false,
        };
        match self
            .tables
            .enqueue_callback(queue, port, queued, HRESULT_S_OK)
        {
            Ok(outcome) => outcome,
            Err(hr) => ComInvokeOutcome::Completed(com_outcome(hr, None)),
        }
    }

    pub(crate) fn handle_continue_callback(
        &mut self,
        cb_res: GuestCallbackResult,
        worker_slot: bool,
    ) -> ContinueOutcome {
        let Some(cont) = self.tables.continuations.remove(&cb_res.continuation_token) else {
            return ContinueOutcome::Outcome(ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            }));
        };
        match cont {
            AsyncContinuation::MonitorChain { remaining, after } => {
                let outcome = self
                    .tables
                    .finish_monitors_or_action(remaining, after)
                    .unwrap_or_else(|hr| {
                        let ret = if worker_slot { 0 } else { hr };
                        ComInvokeOutcome::Completed(com_outcome(ret, None))
                    });
                ContinueOutcome::Outcome(outcome)
            }
            AsyncContinuation::CallbackDone {
                async_work_block,
                port_target,
                serialized,
                final_return_value,
            } => {
                if let Some(pt) = port_target {
                    self.tables.decrement_in_flight(pt);
                    if serialized {
                        self.tables
                            .serialized_in_flight
                            .retain(|&entry| entry != pt);
                    }
                }
                if let Some(async_ptr) = async_work_block {
                    let hr = cb_res.return_value & 0xFFFF_FFFF;
                    if hr != HRESULT_E_PENDING {
                        return ContinueOutcome::CompletePending {
                            async_ptr,
                            hr,
                            final_return_value,
                        };
                    }
                }
                ContinueOutcome::Outcome(ComInvokeOutcome::Completed(com_outcome(
                    final_return_value,
                    None,
                )))
            }
        }
    }

    pub(crate) fn handle_queue_terminate(
        &mut self,
        queue: u64,
        wait: bool,
        ctx: u64,
        cb: u64,
        reply: ReplySender<ComInvokeOutcome>,
    ) {
        let target_handle = if queue != 0 {
            queue
        } else {
            self.tables.current_process_queue
        };
        if !self.tables.queues.contains_key(&target_handle) {
            reply.send(ComInvokeOutcome::Completed(com_outcome(
                HRESULT_E_INVALIDARG,
                None,
            )));
            return;
        }
        let mut targets = Vec::new();
        for port in [TaskQueuePort::Work, TaskQueuePort::Completion] {
            if let Some(resolved) = self.tables.resolve_target(target_handle, port)
                && !targets.contains(&resolved.target)
            {
                targets.push(resolved.target);
            }
        }
        if let Some(entry) = self.tables.queues.get_mut(&target_handle) {
            entry.terminated = true;
        }
        for &pt in &targets {
            if let Some(base) = self.tables.queues.get_mut(&pt.queue_handle) {
                base.terminate_port(pt.port);
            }
            for item in &mut self.tables.threadpool_queue {
                if item.target == Some(pt) {
                    item.arg1 = 1;
                    item.ready_at = None;
                }
            }
        }
        if wait
            && !self.tables.shutdown
            && targets
                .iter()
                .any(|&pt| self.tables.in_flight_count(pt) > 0)
        {
            self.terminate_waiters.push(TerminateWaiter {
                targets,
                ctx,
                cb,
                reply,
            });
        } else {
            reply.send(terminate_outcome(cb, ctx));
        }
    }

    pub(crate) fn handle_register_monitor(
        &mut self,
        queue: u64,
        context: u64,
        callback: u64,
    ) -> Result<(u64, u64), u64> {
        let target_queue = if queue != 0 {
            queue
        } else {
            self.tables.current_process_queue
        };
        if !self.tables.queues.contains_key(&target_queue) {
            return Err(HRESULT_E_INVALIDARG);
        }
        let token = self.tables.alloc_handle().map_err(|err| {
            eprintln!("uvr-hle-user: monitor token allocation failed: {err}");
            HRESULT_E_FAIL
        })?;
        let entry = self
            .tables
            .queues
            .get_mut(&target_queue)
            .ok_or(HRESULT_E_INVALIDARG)?;
        entry.monitors.push(MonitorRegistration {
            token,
            context,
            callback,
        });
        Ok((target_queue, token))
    }
}

fn record_and_enqueue_completion(
    tables: &mut QueueTables,
    async_ptr: u64,
    header: Option<AsyncBlockHeader>,
    completed: CompletedAsync,
    final_return_value: u64,
) -> ComInvokeOutcome {
    if tables
        .completed_async
        .insert(async_ptr, completed)
        .is_some()
    {
        eprintln!("uvr-hle-user: overwriting completed async block 0x{async_ptr:016x}");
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
        Ok(outcome) => outcome,
        Err(hr) => {
            eprintln!(
                "uvr-hle-user: enqueue completion callback failed (hr=0x{hr:08x}); invoking directly"
            );
            ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
                header.callback,
                async_ptr,
                0,
                final_return_value,
            ))
        }
    }
}
