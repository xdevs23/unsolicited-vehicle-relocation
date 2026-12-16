// SPDX-License-Identifier: MIT

use std::time::{Duration, Instant};

use uvr_guest_mem::{arg_u32_at, write_aligned};
use uvr_runtime_core::{ComCallOutcome, ComCallbackRequest, ComInvokeOutcome};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::xasync_queue::{
    AsyncContinuation, DEFAULT_PROCESS_TASK_QUEUE, DispatchMode, QueueTables, QueuedCallback,
    TaskQueueEntry, TaskQueuePort, XAsyncTaskQueueState, fault_outcome,
};
use crate::xasync_types::PortTarget;
use crate::xgameruntime::com_outcome;

impl XAsyncTaskQueueState {
    pub(crate) fn queue_create(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(work_raw), Some(completion_raw), Some(&out_queue_ptr)) =
            (arg_u32_at(args, 0), arg_u32_at(args, 1), args.get(2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let (Some(work_mode), Some(completion_mode)) = (
            DispatchMode::from_u32(work_raw),
            DispatchMode::from_u32(completion_raw),
        ) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if out_queue_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        let Ok(handle) = tables.alloc_handle() else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if tables
            .queues
            .insert(handle, TaskQueueEntry::new(work_mode, completion_mode))
            .is_some()
        {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let need_worker = (work_mode.uses_threadpool() || completion_mode.uses_threadpool())
            && tables.idle_workers == 0;
        drop(tables);
        // SAFETY: Guest `XTaskQueueCreate` passes a writable `XTaskQueueHandle *` out pointer; `write_aligned` validates non-null, alignment, and non-overflowing bounds.
        if unsafe { write_aligned::<u64>(out_queue_ptr, handle) }.is_err() {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_POINTER, None));
        }
        if need_worker {
            return ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker {
                return_value: HRESULT_S_OK,
            });
        }
        ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None))
    }

    pub(crate) fn queue_get_port(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&queue), Some(port_raw), Some(&out_port_ptr)) =
            (args.first(), arg_u32_at(args, 1), args.get(2))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let Some(port) = TaskQueuePort::from_u32(port_raw) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_port_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let Some(resolved) = tables.resolve_target(queue, port) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let target = resolved.target;
        let existing = tables
            .ports
            .iter()
            .find(|(_, pt)| pt.queue_handle == target.queue_handle && pt.port == target.port)
            .map(|(&handle, _)| handle);
        let port_handle = if let Some(handle) = existing {
            handle
        } else {
            let Ok(handle) = tables.alloc_handle() else {
                return com_outcome(HRESULT_E_INVALIDARG, None);
            };
            if tables.ports.insert(handle, target).is_some() {
                return com_outcome(HRESULT_E_INVALIDARG, None);
            }
            handle
        };
        drop(tables);
        // SAFETY: Guest `XTaskQueueGetPort` passes a writable `XTaskQueuePortHandle *` out pointer; `write_aligned` validates non-null, alignment, and non-overflowing bounds.
        if unsafe { write_aligned::<u64>(out_port_ptr, port_handle) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn queue_create_composite(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&work_port), Some(&completion_port), Some(&out_queue_ptr)) =
            (args.first(), args.get(1), args.get(2))
        else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if out_queue_ptr == 0 {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let work_target = if work_port == 0 {
            None
        } else {
            let Some(&target) = tables.ports.get(&work_port) else {
                return com_outcome(HRESULT_E_INVALIDARG, None);
            };
            Some(target)
        };
        let completion_target = if completion_port == 0 {
            None
        } else {
            let Some(&target) = tables.ports.get(&completion_port) else {
                return com_outcome(HRESULT_E_INVALIDARG, None);
            };
            Some(target)
        };
        let Ok(handle) = tables.alloc_handle() else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        let entry = TaskQueueEntry::new_composite(work_target, completion_target);
        if tables.queues.insert(handle, entry).is_some() {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        drop(tables);
        // SAFETY: Guest `XTaskQueueCreateComposite` passes a writable `XTaskQueueHandle *` out pointer; `write_aligned` validates non-null, alignment, and non-overflowing bounds.
        if unsafe { write_aligned::<u64>(out_queue_ptr, handle) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn queue_duplicate_handle(&self, args: &[u64]) -> ComCallOutcome {
        let (Some(&queue), Some(&out_dup_ptr)) = (args.first(), args.get(1)) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        if queue == 0 || out_dup_ptr == 0 {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        }
        let Ok(mut tables) = self.tables.lock() else {
            return fault_outcome();
        };
        let Some(entry) = tables.queues.get_mut(&queue) else {
            return com_outcome(HRESULT_E_INVALIDARG, None);
        };
        entry.ref_count = entry.ref_count.saturating_add(1);
        drop(tables);
        // SAFETY: Guest `XTaskQueueDuplicateHandle` passes a writable `XTaskQueueHandle *` out pointer; `write_aligned` validates non-null, alignment, and non-overflowing bounds.
        if unsafe { write_aligned::<u64>(out_dup_ptr, queue) }.is_err() {
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn queue_dispatch(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&queue), Some(port_raw), Some(timeout_ms)) =
            (args.first(), arg_u32_at(args, 1), arg_u32_at(args, 2))
        else {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        };
        let Some(port) = TaskQueuePort::from_u32(port_raw) else {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        };
        let deadline = if timeout_ms == 0 || timeout_ms == u32::MAX {
            None
        } else {
            Instant::now().checked_add(Duration::from_millis(u64::from(timeout_ms)))
        };
        let Ok(mut guard) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        let mut deadline_expired = false;
        loop {
            let Some(resolved) = guard.resolve_target(queue, port) else {
                return ComInvokeOutcome::Completed(com_outcome(0, None));
            };
            let target = resolved.target;
            let shutdown = guard.shutdown;
            let Some(entry) = guard.queues.get_mut(&target.queue_handle) else {
                return ComInvokeOutcome::Completed(com_outcome(0, None));
            };
            let terminated = entry.is_port_terminated(target.port);
            let now = Instant::now();
            if let Some(outcome) = pop_ready_manual_callback(&mut guard, target, now) {
                drop(guard);
                return outcome;
            }
            if terminated || shutdown || timeout_ms == 0 || deadline_expired {
                return ComInvokeOutcome::Completed(com_outcome(0, None));
            }
            let Some(entry) = guard.queues.get_mut(&target.queue_handle) else {
                return ComInvokeOutcome::Completed(com_outcome(0, None));
            };
            let next_ready = entry
                .queue_for_mut(target.port)
                .iter()
                .filter_map(|cb| cb.ready_at)
                .min();
            let (wait_dur, wait_reaches_deadline) = match (deadline, next_ready) {
                (Some(dl), Some(ready)) if ready < dl => {
                    (ready.saturating_duration_since(now), false)
                }
                (Some(dl), _) => (dl.saturating_duration_since(now), true),
                (None, Some(ready)) => (ready.saturating_duration_since(now), false),
                (None, None) => {
                    let Ok(next_guard) = self.condvar.wait(guard) else {
                        return ComInvokeOutcome::Completed(fault_outcome());
                    };
                    guard = next_guard;
                    continue;
                }
            };
            if wait_dur.is_zero() {
                if wait_reaches_deadline {
                    return ComInvokeOutcome::Completed(com_outcome(0, None));
                }
                continue;
            }
            let Ok((next_guard, wait_result)) = self.condvar.wait_timeout(guard, wait_dur) else {
                return ComInvokeOutcome::Completed(fault_outcome());
            };
            guard = next_guard;
            deadline_expired = wait_result.timed_out() && wait_reaches_deadline;
        }
    }

    pub(crate) fn queue_close_handle(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&queue) = args.first()
            && queue != 0
            && let Ok(mut tables) = self.tables.lock()
        {
            let should_remove = if let Some(entry) = tables.queues.get_mut(&queue) {
                entry.ref_count = entry.ref_count.saturating_sub(1);
                entry.ref_count == 0 && queue != DEFAULT_PROCESS_TASK_QUEUE
            } else {
                false
            };
            if should_remove {
                tables.queues.retain(|&id, _| id != queue);
                tables.ports.retain(|_, pt| pt.queue_handle != queue);
            }
        }
        com_outcome(0, None)
    }

    pub(crate) fn queue_submit_delayed(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&queue), Some(port_raw), Some(delay_ms), Some(&ctx), Some(&cb)) = (
            args.first(),
            arg_u32_at(args, 1),
            arg_u32_at(args, 2),
            args.get(3),
            args.get(4),
        ) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        let ready_at = if delay_ms > 0 {
            Instant::now().checked_add(Duration::from_millis(u64::from(delay_ms)))
        } else {
            None
        };
        self.submit_callback_inner(queue, port_raw, ctx, cb, ready_at)
    }

    pub(crate) fn queue_submit_callback(&self, args: &[u64]) -> ComInvokeOutcome {
        let (Some(&queue), Some(port_raw), Some(&ctx), Some(&cb)) =
            (args.first(), arg_u32_at(args, 1), args.get(2), args.get(3))
        else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        self.submit_callback_inner(queue, port_raw, ctx, cb, None)
    }

    fn submit_callback_inner(
        &self,
        queue: u64,
        port_raw: u32,
        ctx: u64,
        cb: u64,
        ready_at: Option<Instant>,
    ) -> ComInvokeOutcome {
        let Some(port) = TaskQueuePort::from_u32(port_raw) else {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        };
        if cb == 0 {
            return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
        }
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        let queued = QueuedCallback {
            fn_ptr: cb,
            arg0: ctx,
            arg1: 0,
            ready_at,
            async_work_block: None,
            target: None,
            serialized: false,
        };
        let res = tables.enqueue_callback(queue, port, queued, HRESULT_S_OK);
        if let Ok((_, true)) = &res {
            self.condvar.notify_all();
        }
        drop(tables);
        match res {
            Ok((outcome, _)) => outcome,
            Err(hr) => ComInvokeOutcome::Completed(com_outcome(hr, None)),
        }
    }

    pub(crate) fn queue_get_current_process(&self, args: &[u64]) -> ComInvokeOutcome {
        let Some(&out_queue_ptr) = args.first() else {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        };
        if out_queue_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        }
        let Ok(mut tables) = self.tables.lock() else {
            return ComInvokeOutcome::Completed(fault_outcome());
        };
        let current = tables.current_process_queue;
        if let Some(entry) = tables.queues.get_mut(&current) {
            entry.ref_count = entry.ref_count.saturating_add(1);
        }
        let need_worker = tables.idle_workers == 0;
        drop(tables);
        // SAFETY: Guest `XTaskQueueGetCurrentProcessTaskQueue` passes a writable `XTaskQueueHandle *` out pointer; `write_aligned` validates non-null, alignment, and non-overflowing bounds.
        if unsafe { write_aligned::<u64>(out_queue_ptr, current) }.is_err() {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        }
        if need_worker {
            return ComInvokeOutcome::Callback(ComCallbackRequest::EnsureAsyncWorker {
                return_value: 1,
            });
        }
        ComInvokeOutcome::Completed(com_outcome(1, None))
    }

    pub(crate) fn queue_set_current_process(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&queue) = args.first()
            && queue != 0
            && let Ok(mut tables) = self.tables.lock()
            && tables.queues.contains_key(&queue)
        {
            tables.current_process_queue = queue;
        }
        com_outcome(0, None)
    }
}

fn pop_ready_manual_callback(
    guard: &mut QueueTables,
    target: PortTarget,
    now: Instant,
) -> Option<ComInvokeOutcome> {
    let entry = guard.queues.get_mut(&target.queue_handle)?;
    let deque = entry.queue_for_mut(target.port);
    let idx = deque
        .iter()
        .position(|cb| cb.ready_at.is_none_or(|ready| ready <= now))?;
    let needs_cont = deque
        .get(idx)
        .is_some_and(|cb| cb.async_work_block.is_some());
    let token = if needs_cont {
        let Ok(tok) = guard.alloc_continuation_token() else {
            return Some(ComInvokeOutcome::Completed(com_outcome(0, None)));
        };
        Some(tok)
    } else {
        None
    };
    let cb = guard
        .queues
        .get_mut(&target.queue_handle)?
        .queue_for_mut(target.port)
        .remove(idx)?;
    if let (Some(async_ptr), Some(tok)) = (cb.async_work_block, token) {
        guard.insert_continuation_with_token(
            tok,
            AsyncContinuation::CallbackDone {
                async_work_block: Some(async_ptr),
                port_target: None,
                serialized: false,
                final_return_value: 1,
            },
        );
        return Some(ComInvokeOutcome::Callback(
            ComCallbackRequest::InvokeGuestCallbackContinuation {
                fn_ptr: cb.fn_ptr,
                args: [cb.arg0, cb.arg1, 0, 0, 0, 0],
                continuation_token: tok,
                ensure_async_worker: false,
            },
        ));
    }
    Some(ComInvokeOutcome::Callback(
        ComCallbackRequest::invoke_guest_callback2(cb.fn_ptr, cb.arg0, cb.arg1, 1),
    ))
}
