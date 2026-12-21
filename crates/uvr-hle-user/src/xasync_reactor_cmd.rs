// SPDX-License-Identifier: MIT

use std::time::{Duration, Instant};

use uvr_actor::ReplySender;
use uvr_runtime_core::{ComCallbackRequest, ComInvokeOutcome, GuestCallbackResult};

use crate::xasync_queue::AsyncBlockHeader;
use crate::xasync_reactor::{DispatchWaiter, XAsyncReactor};
use crate::xasync_types::{CompletedAsync, DispatchMode, TaskQueuePort};
use crate::xgameruntime::com_outcome;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DispatchTimeout {
    Immediate,
    Infinite,
    Finite(Duration),
}

impl DispatchTimeout {
    pub(crate) const fn from_ms(timeout_ms: u32) -> Self {
        match timeout_ms {
            0 => Self::Immediate,
            u32::MAX => Self::Infinite,
            ms => Self::Finite(Duration::from_millis(ms as u64)),
        }
    }
}

pub(crate) enum ContinueOutcome {
    Outcome(ComInvokeOutcome),
    CompletePending {
        async_ptr: u64,
        hr: u64,
        final_return_value: u64,
    },
}

pub(crate) enum XAsyncBlockCommand {
    Shutdown {
        reply: ReplySender<()>,
    },
    PeekCompletedAsync {
        async_ptr: u64,
        reply: ReplySender<Option<CompletedAsync>>,
    },
    TakeCompletedAsync {
        async_ptr: u64,
        reply: ReplySender<Option<CompletedAsync>>,
    },
    EnqueueAsyncCompletion {
        async_ptr: u64,
        header: AsyncBlockHeader,
        completed: CompletedAsync,
        reply: ReplySender<Option<ComCallbackRequest>>,
    },
    CompleteAsyncIfPending {
        async_ptr: u64,
        header: Option<AsyncBlockHeader>,
        hr: u64,
        final_return_value: u64,
        reply: ReplySender<ComInvokeOutcome>,
    },
    AsyncGetStatus {
        async_ptr: u64,
        wait: bool,
        reply: ReplySender<u64>,
    },
    AsyncGetResultSize {
        async_ptr: u64,
        reply: ReplySender<Option<usize>>,
    },
    AsyncCancel {
        async_ptr: u64,
        header: Option<AsyncBlockHeader>,
        reply: ReplySender<ComInvokeOutcome>,
    },
    AsyncRun {
        async_ptr: u64,
        work_fn: u64,
        header: AsyncBlockHeader,
        reply: ReplySender<ComInvokeOutcome>,
    },
}

pub(crate) enum XTaskQueueCommand {
    Create {
        work_mode: DispatchMode,
        completion_mode: DispatchMode,
        reply: ReplySender<Result<(u64, bool), u64>>,
    },
    GetPort {
        queue: u64,
        port: TaskQueuePort,
        reply: ReplySender<Result<u64, u64>>,
    },
    CreateComposite {
        work_port: u64,
        completion_port: u64,
        reply: ReplySender<Result<u64, u64>>,
    },
    DuplicateHandle {
        queue: u64,
        reply: ReplySender<Result<(), u64>>,
    },
    Dispatch {
        queue: u64,
        port: TaskQueuePort,
        timeout: DispatchTimeout,
        reply: ReplySender<ComInvokeOutcome>,
    },
    CloseHandle {
        queue: u64,
        reply: ReplySender<()>,
    },
    SubmitCallback {
        queue: u64,
        port: TaskQueuePort,
        ctx: u64,
        cb: u64,
        ready_at: Option<Instant>,
        reply: ReplySender<ComInvokeOutcome>,
    },
    GetCurrentProcess {
        reply: ReplySender<(u64, bool)>,
    },
    SetCurrentProcess {
        queue: u64,
        reply: ReplySender<()>,
    },
}

pub(crate) enum XTaskWorkerCommand {
    ContinueGuestCallback {
        cb_res: GuestCallbackResult,
        worker_slot: bool,
        reply: ReplySender<ContinueOutcome>,
    },
    WaitNextThreadpoolCallback {
        reply: ReplySender<ComInvokeOutcome>,
    },
    QueueTerminate {
        queue: u64,
        wait: bool,
        ctx: u64,
        cb: u64,
        reply: ReplySender<ComInvokeOutcome>,
    },
    QueueRegisterMonitor {
        queue: u64,
        context: u64,
        callback: u64,
        reply: ReplySender<Result<(u64, u64), u64>>,
    },
    QueueRollbackMonitor {
        target_queue: u64,
        token: u64,
    },
    QueueUnregisterMonitor {
        queue: u64,
        token: u64,
        reply: ReplySender<()>,
    },
}

pub(crate) enum XAsyncCommand {
    Async(XAsyncBlockCommand),
    Queue(XTaskQueueCommand),
    Worker(XTaskWorkerCommand),
}

impl XAsyncReactor {
    pub(crate) fn dispatch_command(&mut self, command: XAsyncCommand) {
        match command {
            XAsyncCommand::Async(cmd) => self.dispatch_async_command(cmd),
            XAsyncCommand::Queue(cmd) => self.dispatch_queue_command(cmd),
            XAsyncCommand::Worker(cmd) => self.dispatch_worker_command(cmd),
        }
    }

    fn dispatch_async_command(&mut self, command: XAsyncBlockCommand) {
        match command {
            XAsyncBlockCommand::Shutdown { reply } => {
                self.tables.shutdown = true;
                self.settle_waiters();
                reply.send(());
            }
            XAsyncBlockCommand::PeekCompletedAsync { async_ptr, reply } => {
                reply.send(self.tables.completed_async.get(&async_ptr).cloned());
            }
            XAsyncBlockCommand::TakeCompletedAsync { async_ptr, reply } => {
                reply.send(self.tables.completed_async.remove(&async_ptr));
            }
            XAsyncBlockCommand::EnqueueAsyncCompletion {
                async_ptr,
                header,
                completed,
                reply,
            } => reply.send(self.handle_enqueue_completion(async_ptr, header, completed)),
            XAsyncBlockCommand::CompleteAsyncIfPending {
                async_ptr,
                header,
                hr,
                final_return_value,
                reply,
            } => reply.send(self.handle_complete_if_pending(
                async_ptr,
                header,
                hr,
                final_return_value,
            )),
            XAsyncBlockCommand::AsyncGetStatus {
                async_ptr,
                wait,
                reply,
            } => self.handle_get_status(async_ptr, wait, reply),
            XAsyncBlockCommand::AsyncGetResultSize { async_ptr, reply } => {
                reply.send(
                    self.tables
                        .completed_async
                        .get(&async_ptr)
                        .map(|entry| entry.result_size),
                );
            }
            XAsyncBlockCommand::AsyncCancel {
                async_ptr,
                header,
                reply,
            } => reply.send(self.handle_async_cancel(async_ptr, header)),
            XAsyncBlockCommand::AsyncRun {
                async_ptr,
                work_fn,
                header,
                reply,
            } => reply.send(self.handle_async_run(async_ptr, work_fn, header)),
        }
    }

    fn enqueue_dispatch_waiter(
        &mut self,
        queue: u64,
        port: TaskQueuePort,
        timeout: DispatchTimeout,
        reply: ReplySender<ComInvokeOutcome>,
    ) {
        let (immediate_only, deadline) = match timeout {
            DispatchTimeout::Immediate => (true, None),
            DispatchTimeout::Infinite => (false, None),
            DispatchTimeout::Finite(dur) => {
                let Some(deadline) = Instant::now().checked_add(dur) else {
                    eprintln!(
                        "uvr-hle-user: xasync finite dispatch timeout ({dur:?}) overflowed clock"
                    );
                    reply.send(ComInvokeOutcome::Completed(com_outcome(0, None)));
                    return;
                };
                (false, Some(deadline))
            }
        };
        self.dispatch_waiters.push(DispatchWaiter {
            queue,
            port,
            immediate_only,
            deadline,
            reply,
        });
    }

    fn dispatch_queue_command(&mut self, command: XTaskQueueCommand) {
        match command {
            XTaskQueueCommand::Create {
                work_mode,
                completion_mode,
                reply,
            } => reply.send(self.handle_queue_create(work_mode, completion_mode)),
            XTaskQueueCommand::GetPort { queue, port, reply } => {
                reply.send(self.handle_queue_get_port(queue, port));
            }
            XTaskQueueCommand::CreateComposite {
                work_port,
                completion_port,
                reply,
            } => reply.send(self.handle_queue_create_composite(work_port, completion_port)),
            XTaskQueueCommand::DuplicateHandle { queue, reply } => {
                reply.send(self.handle_queue_duplicate(queue));
            }
            XTaskQueueCommand::Dispatch {
                queue,
                port,
                timeout,
                reply,
            } => self.enqueue_dispatch_waiter(queue, port, timeout, reply),
            XTaskQueueCommand::CloseHandle { queue, reply } => {
                self.handle_queue_close(queue);
                reply.send(());
            }
            XTaskQueueCommand::SubmitCallback {
                queue,
                port,
                ctx,
                cb,
                ready_at,
                reply,
            } => reply.send(self.handle_queue_submit(queue, port, ctx, cb, ready_at)),
            XTaskQueueCommand::GetCurrentProcess { reply } => {
                let current = self.tables.current_process_queue;
                if let Some(entry) = self.tables.queues.get_mut(&current) {
                    entry.ref_count = entry.ref_count.saturating_add(1);
                }
                reply.send((current, self.tables.idle_workers == 0));
            }
            XTaskQueueCommand::SetCurrentProcess { queue, reply } => {
                if self.tables.queues.contains_key(&queue) {
                    self.tables.current_process_queue = queue;
                }
                reply.send(());
            }
        }
    }

    fn dispatch_worker_command(&mut self, command: XTaskWorkerCommand) {
        match command {
            XTaskWorkerCommand::ContinueGuestCallback {
                cb_res,
                worker_slot,
                reply,
            } => reply.send(self.handle_continue_callback(cb_res, worker_slot)),
            XTaskWorkerCommand::WaitNextThreadpoolCallback { reply } => {
                self.threadpool_waiters.push_back(reply);
                self.sync_idle_workers();
            }
            XTaskWorkerCommand::QueueTerminate {
                queue,
                wait,
                ctx,
                cb,
                reply,
            } => self.handle_queue_terminate(queue, wait, ctx, cb, reply),
            XTaskWorkerCommand::QueueRegisterMonitor {
                queue,
                context,
                callback,
                reply,
            } => reply.send(self.handle_register_monitor(queue, context, callback)),
            XTaskWorkerCommand::QueueRollbackMonitor {
                target_queue,
                token,
            } => {
                if let Some(entry) = self.tables.queues.get_mut(&target_queue) {
                    entry.monitors.retain(|m| m.token != token);
                }
            }
            XTaskWorkerCommand::QueueUnregisterMonitor {
                queue,
                token,
                reply,
            } => {
                let target_queue = if queue != 0 {
                    queue
                } else {
                    self.tables.current_process_queue
                };
                if let Some(entry) = self.tables.queues.get_mut(&target_queue) {
                    entry.monitors.retain(|m| m.token != token);
                }
                reply.send(());
            }
        }
    }
}
