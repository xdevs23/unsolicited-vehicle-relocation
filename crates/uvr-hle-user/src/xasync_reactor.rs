// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::io;
use std::time::Instant;

use uvr_actor::{Flow, ReactorBackend, ReplySender};
use uvr_runtime_core::{ComCallbackRequest, ComInvokeOutcome};

use crate::error::{HRESULT_E_PENDING, HRESULT_S_OK};
use crate::reactor_wake::EventFdWaker;
use crate::xasync_reactor_cmd::XAsyncCommand;
use crate::xasync_types::{AsyncContinuation, PortTarget, QueueTables, TaskQueuePort};
use crate::xgameruntime::com_outcome;

pub(crate) struct StatusWaiter {
    pub(crate) async_ptr: u64,
    pub(crate) reply: ReplySender<u64>,
}

pub(crate) struct DispatchWaiter {
    pub(crate) queue: u64,
    pub(crate) port: TaskQueuePort,
    pub(crate) immediate_only: bool,
    pub(crate) deadline: Option<Instant>,
    pub(crate) reply: ReplySender<ComInvokeOutcome>,
}

pub(crate) struct TerminateWaiter {
    pub(crate) targets: Vec<PortTarget>,
    pub(crate) ctx: u64,
    pub(crate) cb: u64,
    pub(crate) reply: ReplySender<ComInvokeOutcome>,
}

pub(crate) struct XAsyncReactor {
    waker: EventFdWaker,
    pub(crate) tables: QueueTables,
    pub(crate) status_waiters: Vec<StatusWaiter>,
    pub(crate) dispatch_waiters: Vec<DispatchWaiter>,
    pub(crate) threadpool_waiters: VecDeque<ReplySender<ComInvokeOutcome>>,
    pub(crate) terminate_waiters: Vec<TerminateWaiter>,
}

impl XAsyncReactor {
    pub(crate) fn new(waker: EventFdWaker) -> Self {
        Self {
            waker,
            tables: QueueTables::new(),
            status_waiters: Vec::new(),
            dispatch_waiters: Vec::new(),
            threadpool_waiters: VecDeque::new(),
            terminate_waiters: Vec::new(),
        }
    }

    pub(crate) fn sync_idle_workers(&mut self) {
        self.tables.idle_workers = self.threadpool_waiters.len();
    }

    fn settle_status_waiters(&mut self) {
        let mut remaining = Vec::new();
        for waiter in self.status_waiters.drain(..) {
            if let Some(entry) = self.tables.completed_async.get(&waiter.async_ptr) {
                waiter.reply.send(entry.hr);
            } else if self.tables.shutdown {
                waiter.reply.send(HRESULT_E_PENDING);
            } else {
                remaining.push(waiter);
            }
        }
        self.status_waiters = remaining;
    }

    fn settle_dispatch_waiters(&mut self, now: Instant) {
        let mut remaining = Vec::new();
        for waiter in self.dispatch_waiters.drain(..) {
            let Some(resolved) = self.tables.resolve_target(waiter.queue, waiter.port) else {
                waiter
                    .reply
                    .send(ComInvokeOutcome::Completed(com_outcome(0, None)));
                continue;
            };
            let target = resolved.target;
            let Some(entry) = self.tables.queues.get(&target.queue_handle) else {
                waiter
                    .reply
                    .send(ComInvokeOutcome::Completed(com_outcome(0, None)));
                continue;
            };
            let terminated = entry.is_port_terminated(target.port);
            if let Some(outcome) = pop_ready_manual_callback(&mut self.tables, target, now) {
                waiter.reply.send(outcome);
                continue;
            }
            if terminated
                || self.tables.shutdown
                || waiter.immediate_only
                || waiter.deadline.is_some_and(|dl| now >= dl)
            {
                waiter
                    .reply
                    .send(ComInvokeOutcome::Completed(com_outcome(0, None)));
                continue;
            }
            remaining.push(waiter);
        }
        self.dispatch_waiters = remaining;
    }

    fn settle_threadpool_waiters(&mut self, now: Instant) {
        if self.tables.shutdown {
            while let Some(reply) = self.threadpool_waiters.pop_front() {
                reply.send(ComInvokeOutcome::Completed(com_outcome(1, None)));
            }
            self.sync_idle_workers();
            return;
        }
        while !self.threadpool_waiters.is_empty() {
            let Some(idx) = self.tables.threadpool_queue.iter().position(|cb| {
                cb.ready_at.is_none_or(|ready| ready <= now)
                    && (!cb.serialized
                        || cb
                            .target
                            .is_none_or(|pt| !self.tables.serialized_in_flight.contains(&pt)))
            }) else {
                break;
            };
            let token = match self.tables.alloc_continuation_token() {
                Ok(token) => token,
                Err(hr) => {
                    eprintln!(
                        "uvr-hle-user: xasync continuation token space exhausted (hr=0x{hr:08x})"
                    );
                    break;
                }
            };
            let Some(reply) = self.threadpool_waiters.pop_front() else {
                break;
            };
            let Some(cb) = self.tables.threadpool_queue.remove(idx) else {
                self.threadpool_waiters.push_front(reply);
                self.sync_idle_workers();
                break;
            };
            self.sync_idle_workers();
            if let Some(pt) = cb.target {
                self.tables.increment_in_flight(pt);
                if cb.serialized {
                    self.tables.serialized_in_flight.extend([pt]);
                }
            }
            self.tables.insert_continuation_with_token(
                token,
                AsyncContinuation::CallbackDone {
                    async_work_block: cb.async_work_block,
                    port_target: cb.target,
                    serialized: cb.serialized,
                    final_return_value: 0,
                },
            );
            let ensure_async_worker = self.tables.needs_async_worker();
            reply.send(ComInvokeOutcome::Callback(
                ComCallbackRequest::InvokeGuestCallbackContinuation {
                    fn_ptr: cb.fn_ptr,
                    args: [cb.arg0, cb.arg1, 0, 0, 0, 0],
                    continuation_token: token,
                    ensure_async_worker,
                },
            ));
        }
        self.sync_idle_workers();
    }

    fn settle_terminate_waiters(&mut self) {
        let mut remaining = Vec::new();
        for waiter in self.terminate_waiters.drain(..) {
            let done = self.tables.shutdown
                || waiter
                    .targets
                    .iter()
                    .all(|&pt| self.tables.in_flight_count(pt) == 0);
            if done {
                waiter.reply.send(terminate_outcome(waiter.cb, waiter.ctx));
            } else {
                remaining.push(waiter);
            }
        }
        self.terminate_waiters = remaining;
    }

    pub(crate) fn settle_waiters(&mut self) {
        let now = Instant::now();
        self.settle_status_waiters();
        self.settle_dispatch_waiters(now);
        self.settle_threadpool_waiters(now);
        self.settle_terminate_waiters();
    }

    fn next_wakeup_deadline(&self) -> Option<Instant> {
        let mut earliest: Option<Instant> = None;
        let mut consider = |instant: Instant| {
            earliest = Some(match earliest {
                Some(prev) => prev.min(instant),
                None => instant,
            });
        };

        for waiter in &self.dispatch_waiters {
            if let Some(dl) = waiter.deadline {
                consider(dl);
            }
            if let Some(resolved) = self.tables.resolve_target(waiter.queue, waiter.port)
                && let Some(entry) = self.tables.queues.get(&resolved.target.queue_handle)
                && let Some(ready) = entry
                    .queue_for(resolved.target.port)
                    .iter()
                    .filter_map(|cb| cb.ready_at)
                    .min()
            {
                consider(ready);
            }
        }

        if !self.threadpool_waiters.is_empty()
            && let Some(ready) = self
                .tables
                .threadpool_queue
                .iter()
                .filter(|cb| {
                    !cb.serialized
                        || cb
                            .target
                            .is_none_or(|pt| !self.tables.serialized_in_flight.contains(&pt))
                })
                .filter_map(|cb| cb.ready_at)
                .min()
        {
            consider(ready);
        }

        earliest
    }
}

impl ReactorBackend for XAsyncReactor {
    type Command = XAsyncCommand;
    type Event = ();
    type Error = io::Error;
    type Waker = EventFdWaker;

    fn waker(&self) -> Self::Waker {
        self.waker.clone()
    }

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        self.dispatch_command(command);
        self.settle_waiters();
        Flow::Continue
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        if !self.waker.wait_until(self.next_wakeup_deadline())? {
            events.push(());
        }
        Ok(())
    }

    fn handle_event(&mut self, _event: Self::Event) -> Flow {
        self.settle_waiters();
        Flow::Continue
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        eprintln!("uvr-hle-user: xasync reactor poll error: {error}");
        self.tables.shutdown = true;
        self.settle_waiters();
        Flow::Stop
    }

    fn on_shutdown(&mut self) -> Flow {
        self.tables.shutdown = true;
        self.settle_waiters();
        Flow::Stop
    }

    fn on_stop(&mut self) {
        self.tables.shutdown = true;
        self.settle_waiters();
    }
}

pub(crate) fn terminate_outcome(cb: u64, ctx: u64) -> ComInvokeOutcome {
    if cb != 0 {
        ComInvokeOutcome::Callback(ComCallbackRequest::invoke_guest_callback2(
            cb,
            ctx,
            0,
            HRESULT_S_OK,
        ))
    } else {
        ComInvokeOutcome::Completed(com_outcome(HRESULT_S_OK, None))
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
