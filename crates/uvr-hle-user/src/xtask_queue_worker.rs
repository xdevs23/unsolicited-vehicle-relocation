// SPDX-License-Identifier: MIT

use std::time::Instant;

use uvr_guest_mem::write_aligned;
use uvr_runtime_core::{
    ApiStatus, ComCallOutcome, ComCallbackRequest, ComInvokeOutcome, GuestCallbackResult,
};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_PENDING, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::xasync_queue::{
    AsyncContinuation, MonitorRegistration, TaskQueuePort, XAsyncTaskQueueState, fault_outcome,
};
use crate::xgameruntime::com_outcome;

impl XAsyncTaskQueueState {
    pub(crate) fn continue_guest_callback(
        &self,
        cb_res: GuestCallbackResult,
        worker_slot: bool,
    ) -> ComInvokeOutcome {
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(if worker_slot {
                com_outcome(1, None)
            } else {
                fault_outcome()
            });
        };
        let Some(cont) = tables.continuations.remove(&cb_res.continuation_token) else {
            return ComInvokeOutcome::Completed(ComCallOutcome {
                status: ApiStatus::InvalidArgument,
                return_value: 0,
                created_object: None,
            });
        };
        match cont {
            AsyncContinuation::MonitorChain { remaining, after } => tables
                .finish_monitors_or_action(remaining, after)
                .unwrap_or_else(|hr| {
                    let ret = if worker_slot { 0 } else { hr };
                    ComInvokeOutcome::Completed(com_outcome(ret, None))
                }),
            AsyncContinuation::CallbackDone {
                async_work_block,
                port_target,
                serialized,
                final_return_value,
            } => {
                let mut notify = false;
                if let Some(pt) = port_target {
                    if tables.decrement_in_flight(pt) {
                        notify = true;
                    }
                    if serialized && tables.serialized_in_flight.remove(&pt) {
                        notify = true;
                    }
                }
                if notify {
                    self.condvar.notify_all();
                }
                drop(tables);
                if let Some(async_ptr) = async_work_block {
                    let hr = cb_res.return_value & 0xFFFF_FFFF;
                    if hr != HRESULT_E_PENDING {
                        return self.complete_async_if_pending(async_ptr, hr, final_return_value);
                    }
                }
                ComInvokeOutcome::Completed(com_outcome(final_return_value, None))
            }
        }
    }

    pub(crate) fn wait_next_threadpool_callback(&self) -> ComInvokeOutcome {
        let Ok(mut guard) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(com_outcome(1, None));
        };
        loop {
            if guard.shutdown {
                return ComInvokeOutcome::Completed(com_outcome(1, None));
            }
            let now = Instant::now();
            if let Some(idx) = guard.threadpool_queue.iter().position(|cb| {
                cb.ready_at.is_none_or(|ready| ready <= now)
                    && (!cb.serialized
                        || cb
                            .target
                            .is_none_or(|pt| !guard.serialized_in_flight.contains(&pt)))
            }) {
                let Ok(token) = guard.alloc_continuation_token() else {
                    return ComInvokeOutcome::Completed(com_outcome(1, None));
                };
                let Some(cb) = guard.threadpool_queue.remove(idx) else {
                    continue;
                };
                if let Some(pt) = cb.target {
                    guard.increment_in_flight(pt);
                    if cb.serialized {
                        guard.serialized_in_flight.extend([pt]);
                    }
                }
                guard.insert_continuation_with_token(
                    token,
                    AsyncContinuation::CallbackDone {
                        async_work_block: cb.async_work_block,
                        port_target: cb.target,
                        serialized: cb.serialized,
                        final_return_value: 0,
                    },
                );
                let ensure_async_worker = guard.needs_async_worker();
                if !ensure_async_worker && guard.has_runnable_threadpool_work() {
                    self.condvar.notify_one();
                }
                drop(guard);
                return ComInvokeOutcome::Callback(
                    ComCallbackRequest::InvokeGuestCallbackContinuation {
                        fn_ptr: cb.fn_ptr,
                        args: [cb.arg0, cb.arg1, 0, 0, 0, 0],
                        continuation_token: token,
                        ensure_async_worker,
                    },
                );
            }
            let next_ready = guard
                .threadpool_queue
                .iter()
                .filter(|cb| {
                    !cb.serialized
                        || cb
                            .target
                            .is_none_or(|pt| !guard.serialized_in_flight.contains(&pt))
                })
                .filter_map(|cb| cb.ready_at)
                .min();
            if let Some(ready) = next_ready {
                let wait_dur = ready.saturating_duration_since(now);
                if wait_dur.is_zero() {
                    continue;
                }
                guard.idle_workers = guard.idle_workers.saturating_add(1);
                let Ok(pair) = self.condvar.wait_timeout(guard, wait_dur) else {
                    return ComInvokeOutcome::Completed(com_outcome(1, None));
                };
                guard = pair.0;
                guard.idle_workers = guard.idle_workers.saturating_sub(1);
            } else {
                guard.idle_workers = guard.idle_workers.saturating_add(1);
                let Ok(next_guard) = self.condvar.wait(guard) else {
                    return ComInvokeOutcome::Completed(com_outcome(1, None));
                };
                guard = next_guard;
                guard.idle_workers = guard.idle_workers.saturating_sub(1);
            }
        }
    }

    pub(crate) fn queue_terminate(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&queue), Some(&wait_raw), Some(&ctx), Some(&cb)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let wait = (wait_raw & 0xFF) != 0;
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        let target_handle = if queue != 0 {
            queue
        } else {
            tables.current_process_queue
        };
        if !tables.queues.contains_key(&target_handle) {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let mut targets = Vec::new();
        for port in [TaskQueuePort::Work, TaskQueuePort::Completion] {
            if let Some(resolved) = tables.resolve_target(target_handle, port)
                && !targets.contains(&resolved.target)
            {
                targets.push(resolved.target);
            }
        }
        if let Some(entry) = tables.queues.get_mut(&target_handle) {
            entry.terminated = true;
        }
        for &pt in &targets {
            if let Some(base) = tables.queues.get_mut(&pt.queue_handle) {
                base.terminate_port(pt.port);
            }
            for item in &mut tables.threadpool_queue {
                if item.target == Some(pt) {
                    item.arg1 = 1;
                    item.ready_at = None;
                }
            }
        }
        self.condvar.notify_all();
        while wait && !tables.shutdown && targets.iter().any(|&pt| tables.in_flight_count(pt) > 0) {
            let Ok(next_tables) = self.condvar.wait(tables) else {
                return ComInvokeOutcome::Completed(fault_outcome());
            };
            tables = next_tables;
        }
        drop(tables);
        if cb != 0 {
            return ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
                cb,
                ctx,
                0,
                HRESULT_S_OK,
            ));
        }
        ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None))
    }

    pub(crate) fn queue_register_monitor(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&queue), Some(&context), Some(&callback), Some(&out_token_ptr)) =
            (args.first(), args.get(1), args.get(2), args.get(3))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if callback == 0 || out_token_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let target_queue = if queue != 0 {
            queue
        } else {
            tables.current_process_queue
        };
        if !tables.queues.contains_key(&target_queue) {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let Ok(token) = tables.alloc_handle() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Some(entry) = tables.queues.get_mut(&target_queue) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        entry.monitors.push(MonitorRegistration {
            token,
            context,
            callback,
        });
        drop(tables);
        // SAFETY: Guest `XTaskQueueRegisterMonitor` passes a writable `XTaskQueueRegistrationToken *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and non-overflowing bounds.
        if unsafe { write_aligned::<u64>(out_token_ptr, token) }.is_err() {
            if let Ok(mut tables) = self.tables.lock()
                && let Some(entry) = tables.queues.get_mut(&target_queue)
            {
                entry.monitors.retain(|m| m.token != token);
            }
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn queue_unregister_monitor(&self, args: &[u64]) -> ComCallOutcome {
        if let (Some(&queue), Some(&token)) = (args.first(), args.get(1))
            && token != 0
            && let Ok(mut tables) = self.tables.lock()
        {
            let target_queue = if queue != 0 {
                queue
            } else {
                tables.current_process_queue
            };
            if let Some(entry) = tables.queues.get_mut(&target_queue) {
                entry.monitors.retain(|m| m.token != token);
            }
        }
        com_outcome(0, None)
    }
}
