// SPDX-License-Identifier: MIT

use std::time::{Duration, Instant};

use uvr_guest_mem::{arg_u32_at, write_aligned};
use uvr_runtime_core::{ComCallOutcome, ComCallbackRequest, ComInvokeOutcome};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::xasync_queue::{DispatchMode, TaskQueuePort, XAsyncTaskQueueState};
use crate::xasync_reactor_cmd::{DispatchTimeout, XAsyncCommand, XTaskQueueCommand};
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
        let (handle, need_worker) = match self.ask(|reply| {
            XAsyncCommand::Queue(XTaskQueueCommand::Create {
                work_mode,
                completion_mode,
                reply,
            })
        }) {
            Ok(Ok(pair)) => pair,
            Ok(Err(hr)) => return ComInvokeOutcome::Completed(com_outcome(hr, None)),
            Err(fault) => return ComInvokeOutcome::Completed(fault),
        };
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
        let port_handle = match self
            .ask(|reply| XAsyncCommand::Queue(XTaskQueueCommand::GetPort { queue, port, reply }))
        {
            Ok(Ok(handle)) => handle,
            Ok(Err(hr)) => return com_outcome(hr, None),
            Err(fault) => return fault,
        };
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
        let handle = match self.ask(|reply| {
            XAsyncCommand::Queue(XTaskQueueCommand::CreateComposite {
                work_port,
                completion_port,
                reply,
            })
        }) {
            Ok(Ok(handle)) => handle,
            Ok(Err(hr)) => return com_outcome(hr, None),
            Err(fault) => return fault,
        };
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
        match self
            .ask(|reply| XAsyncCommand::Queue(XTaskQueueCommand::DuplicateHandle { queue, reply }))
        {
            Ok(Ok(())) => {}
            Ok(Err(hr)) => return com_outcome(hr, None),
            Err(fault) => return fault,
        }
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
        match self.ask(|reply| {
            XAsyncCommand::Queue(XTaskQueueCommand::Dispatch {
                queue,
                port,
                timeout: DispatchTimeout::from_ms(timeout_ms),
                reply,
            })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => ComInvokeOutcome::Completed(fault),
        }
    }

    pub(crate) fn queue_close_handle(&self, args: &[u64]) -> ComCallOutcome {
        if let Some(&queue) = args.first()
            && queue != 0
            && let Err(fault) = self
                .ask(|reply| XAsyncCommand::Queue(XTaskQueueCommand::CloseHandle { queue, reply }))
        {
            return fault;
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
            let Some(deadline) =
                Instant::now().checked_add(Duration::from_millis(u64::from(delay_ms)))
            else {
                eprintln!("uvr-hle-user: delayed callback timeout ({delay_ms}ms) overflowed clock");
                return ComInvokeOutcome::Completed(com_outcome(HRESULT_E_INVALIDARG, None));
            };
            Some(deadline)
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
        match self.ask(|reply| {
            XAsyncCommand::Queue(XTaskQueueCommand::SubmitCallback {
                queue,
                port,
                ctx,
                cb,
                ready_at,
                reply,
            })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => ComInvokeOutcome::Completed(fault),
        }
    }

    pub(crate) fn queue_get_current_process(&self, args: &[u64]) -> ComInvokeOutcome {
        let Some(&out_queue_ptr) = args.first() else {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        };
        if out_queue_ptr == 0 {
            return ComInvokeOutcome::Completed(com_outcome(0, None));
        }
        let (current, need_worker) = match self
            .ask(|reply| XAsyncCommand::Queue(XTaskQueueCommand::GetCurrentProcess { reply }))
        {
            Ok(pair) => pair,
            Err(fault) => return ComInvokeOutcome::Completed(fault),
        };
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
            && let Err(fault) = self.ask(|reply| {
                XAsyncCommand::Queue(XTaskQueueCommand::SetCurrentProcess { queue, reply })
            })
        {
            return fault;
        }
        com_outcome(0, None)
    }
}
