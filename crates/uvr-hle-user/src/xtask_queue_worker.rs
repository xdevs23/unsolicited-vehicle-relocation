// SPDX-License-Identifier: MIT

use uvr_guest_mem::write_aligned;
use uvr_runtime_core::{ComCallOutcome, ComInvokeOutcome, GuestCallbackResult};

use crate::error::{HRESULT_E_INVALIDARG, HRESULT_E_POINTER, HRESULT_S_OK};
use crate::xasync_queue::XAsyncTaskQueueState;
use crate::xasync_reactor_cmd::{ContinueOutcome, XAsyncCommand, XTaskWorkerCommand};
use crate::xgameruntime::com_outcome;

impl XAsyncTaskQueueState {
    pub(crate) fn continue_guest_callback(
        &self,
        cb_res: GuestCallbackResult,
        worker_slot: bool,
    ) -> ComInvokeOutcome {
        let cont_result = self.ask(|reply| {
            XAsyncCommand::Worker(XTaskWorkerCommand::ContinueGuestCallback {
                cb_res,
                worker_slot,
                reply,
            })
        });
        match cont_result {
            Ok(ContinueOutcome::Outcome(outcome)) => outcome,
            Ok(ContinueOutcome::CompletePending {
                async_ptr,
                hr,
                final_return_value,
            }) => self.complete_async_if_pending(async_ptr, hr, final_return_value),
            Err(fault) => ComInvokeOutcome::Completed(if worker_slot {
                com_outcome(1, None)
            } else {
                fault
            }),
        }
    }

    pub(crate) fn wait_next_threadpool_callback(&self) -> ComInvokeOutcome {
        match self.ask(|reply| {
            XAsyncCommand::Worker(XTaskWorkerCommand::WaitNextThreadpoolCallback { reply })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => {
                eprintln!(
                    "uvr-hle-user: xasync worker wait exited on reactor fault (status={:?}, hr=0x{:08x})",
                    fault.status, fault.return_value
                );
                ComInvokeOutcome::Completed(com_outcome(1, None))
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
        match self.ask(|reply| {
            XAsyncCommand::Worker(XTaskWorkerCommand::QueueTerminate {
                queue,
                wait,
                ctx,
                cb,
                reply,
            })
        }) {
            Ok(outcome) => outcome,
            Err(fault) => ComInvokeOutcome::Completed(fault),
        }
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
        let (target_queue, token) = match self.ask(|reply| {
            XAsyncCommand::Worker(XTaskWorkerCommand::QueueRegisterMonitor {
                queue,
                context,
                callback,
                reply,
            })
        }) {
            Ok(Ok(pair)) => pair,
            Ok(Err(hr)) => return com_outcome(hr, None),
            Err(fault) => return fault,
        };
        // SAFETY: Guest `XTaskQueueRegisterMonitor` passes a writable `XTaskQueueRegistrationToken *` (`u64`) out pointer; `write_aligned` validates non-null, alignment, and non-overflowing bounds.
        if unsafe { write_aligned::<u64>(out_token_ptr, token) }.is_err() {
            self.tell(XAsyncCommand::Worker(
                XTaskWorkerCommand::QueueRollbackMonitor {
                    target_queue,
                    token,
                },
            ));
            return com_outcome(HRESULT_E_POINTER, None);
        }
        com_outcome(HRESULT_S_OK, None)
    }

    pub(crate) fn queue_unregister_monitor(&self, args: &[u64]) -> ComCallOutcome {
        if let (Some(&queue), Some(&token)) = (args.first(), args.get(1))
            && token != 0
            && let Err(fault) = self.ask(|reply| {
                XAsyncCommand::Worker(XTaskWorkerCommand::QueueUnregisterMonitor {
                    queue,
                    token,
                    reply,
                })
            })
        {
            return fault;
        }
        com_outcome(0, None)
    }
}
