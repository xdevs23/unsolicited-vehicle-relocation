// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use uvr_runtime_core::{ComCallbackRequest, ComInvokeOutcome};

use crate::error::{HRESULT_E_ABORT, HRESULT_E_INVALIDARG};
use crate::xasync_types::{
    AsyncContinuation, DispatchMode, MonitorCall, PostMonitorAction, QueueTables, QueuedCallback,
    ResolvedPort, TaskQueuePort,
};
use crate::xgameruntime::com_outcome;

impl QueueTables {
    fn collect_monitors(
        &self,
        raw_queue: u64,
        port: TaskQueuePort,
        resolved: ResolvedPort,
    ) -> VecDeque<MonitorCall> {
        let submitted_queue = if raw_queue != 0 {
            raw_queue
        } else {
            self.current_process_queue
        };
        let mut calls = VecDeque::new();
        if let Some(entry) = self.queues.get(&submitted_queue) {
            for monitor in &entry.monitors {
                calls.push_back(MonitorCall {
                    fn_ptr: monitor.callback,
                    context: monitor.context,
                    queue: submitted_queue,
                    port: port.as_u32(),
                });
            }
        }
        if resolved.target.queue_handle != submitted_queue
            && let Some(entry) = self.queues.get(&resolved.target.queue_handle)
        {
            for monitor in &entry.monitors {
                calls.push_back(MonitorCall {
                    fn_ptr: monitor.callback,
                    context: monitor.context,
                    queue: resolved.target.queue_handle,
                    port: resolved.target.port.as_u32(),
                });
            }
        }
        calls
    }

    pub(crate) fn finish_monitors_or_action(
        &mut self,
        mut monitors: VecDeque<MonitorCall>,
        after: PostMonitorAction,
    ) -> Result<ComInvokeOutcome, u64> {
        if let Some(first) = monitors.pop_front() {
            let args = [first.context, first.queue, u64::from(first.port), 0, 0, 0];
            if monitors.is_empty() {
                match after {
                    PostMonitorAction::ReturnValue(ret) => {
                        return Ok(ComInvokeOutcome::Callback(
                            ComCallbackRequest::InvokeGuestCallback {
                                fn_ptr: first.fn_ptr,
                                args,
                                com_arg: None,
                                return_value: ret,
                            },
                        ));
                    }
                    PostMonitorAction::EnsureAsyncWorker(ret) => {
                        return Ok(ComInvokeOutcome::Callback(
                            ComCallbackRequest::InvokeGuestCallbackAndEnsureWorker {
                                fn_ptr: first.fn_ptr,
                                args,
                                return_value: ret,
                            },
                        ));
                    }
                    PostMonitorAction::InvokeCallback { .. }
                    | PostMonitorAction::InvokeAsyncWork { .. } => {}
                }
            }
            let token = self.insert_continuation(AsyncContinuation::MonitorChain {
                remaining: monitors,
                after,
            })?;
            return Ok(ComInvokeOutcome::Callback(
                ComCallbackRequest::InvokeGuestCallbackContinuation {
                    fn_ptr: first.fn_ptr,
                    args,
                    continuation_token: token,
                    ensure_async_worker: false,
                },
            ));
        }
        match after {
            PostMonitorAction::ReturnValue(ret) => {
                Ok(ComInvokeOutcome::Completed(com_outcome(ret, None)))
            }
            PostMonitorAction::EnsureAsyncWorker(ret) => Ok(ComInvokeOutcome::Callback(
                ComCallbackRequest::EnsureAsyncWorker { return_value: ret },
            )),
            PostMonitorAction::InvokeCallback {
                fn_ptr,
                arg0,
                arg1,
                return_value,
            } => Ok(ComInvokeOutcome::Callback(
                ComCallbackRequest::invoke_guest_callback2(fn_ptr, arg0, arg1, return_value),
            )),
            PostMonitorAction::InvokeAsyncWork {
                fn_ptr,
                async_ptr,
                final_return_value,
            } => {
                let token = self.insert_continuation(AsyncContinuation::CallbackDone {
                    async_work_block: Some(async_ptr),
                    port_target: None,
                    serialized: false,
                    final_return_value,
                })?;
                Ok(ComInvokeOutcome::Callback(
                    ComCallbackRequest::InvokeGuestCallbackContinuation {
                        fn_ptr,
                        args: [async_ptr, 0, 0, 0, 0, 0],
                        continuation_token: token,
                        ensure_async_worker: false,
                    },
                ))
            }
        }
    }

    pub(crate) fn enqueue_callback(
        &mut self,
        raw_queue: u64,
        port: TaskQueuePort,
        mut callback: QueuedCallback,
        final_return_value: u64,
    ) -> Result<(ComInvokeOutcome, bool), u64> {
        let submitted_queue = if raw_queue != 0 {
            raw_queue
        } else {
            self.current_process_queue
        };
        if self
            .queues
            .get(&submitted_queue)
            .is_some_and(|entry| entry.terminated)
        {
            return Err(HRESULT_E_ABORT);
        }
        let Some(resolved) = self.resolve_target(raw_queue, port) else {
            return Err(HRESULT_E_INVALIDARG);
        };
        let Some(entry) = self.queues.get_mut(&resolved.target.queue_handle) else {
            return Err(HRESULT_E_INVALIDARG);
        };
        if entry.is_port_terminated(resolved.target.port) {
            return Err(HRESULT_E_ABORT);
        }
        let (after, notify) = match resolved.mode {
            DispatchMode::Immediate if callback.ready_at.is_none() => {
                let action = if let Some(async_ptr) = callback.async_work_block {
                    PostMonitorAction::InvokeAsyncWork {
                        fn_ptr: callback.fn_ptr,
                        async_ptr,
                        final_return_value,
                    }
                } else {
                    PostMonitorAction::InvokeCallback {
                        fn_ptr: callback.fn_ptr,
                        arg0: callback.arg0,
                        arg1: callback.arg1,
                        return_value: final_return_value,
                    }
                };
                (action, false)
            }
            DispatchMode::ThreadPool
            | DispatchMode::SerializedThreadPool
            | DispatchMode::Immediate => {
                callback.target = Some(resolved.target);
                callback.serialized = resolved.mode == DispatchMode::SerializedThreadPool;
                self.threadpool_queue.push_back(callback);
                let action = if self.needs_async_worker() {
                    PostMonitorAction::EnsureAsyncWorker(final_return_value)
                } else {
                    PostMonitorAction::ReturnValue(final_return_value)
                };
                (action, true)
            }
            DispatchMode::Manual => {
                entry
                    .queue_for_mut(resolved.target.port)
                    .push_back(callback);
                (PostMonitorAction::ReturnValue(final_return_value), true)
            }
        };
        let monitors = self.collect_monitors(raw_queue, port, resolved);
        let outcome = self.finish_monitors_or_action(monitors, after)?;
        Ok((outcome, notify))
    }
}
