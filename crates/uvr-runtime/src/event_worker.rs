// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering};

use uvr_actor::{Actor, ActorHandle, Flow, Intake, ReplySender, spawn};
use uvr_runtime_core::CarrierVmError;

static EVENT_WORKER_REQUESTED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static IN_WINE_BRIDGE_CALL: AtomicBool = const { AtomicBool::new(false) };
}

pub(crate) fn request_event_worker() {
    EVENT_WORKER_REQUESTED.store(true, Ordering::Release);
}

pub(crate) fn clear_event_worker_request() {
    EVENT_WORKER_REQUESTED.store(false, Ordering::Release);
}

#[must_use]
pub(crate) fn take_event_worker_request() -> bool {
    EVENT_WORKER_REQUESTED.load(Ordering::Acquire)
        && EVENT_WORKER_REQUESTED.swap(false, Ordering::AcqRel)
}

pub(crate) struct WineThreadGuard {
    previous: bool,
}

impl WineThreadGuard {
    #[must_use]
    pub(crate) fn enter() -> Self {
        let previous = IN_WINE_BRIDGE_CALL.with(|flag| flag.swap(true, Ordering::Relaxed));
        Self { previous }
    }
}

impl Drop for WineThreadGuard {
    fn drop(&mut self) {
        IN_WINE_BRIDGE_CALL.with(|flag| flag.store(self.previous, Ordering::Relaxed));
    }
}

#[must_use]
pub(crate) fn is_on_wine_thread() -> bool {
    IN_WINE_BRIDGE_CALL.with(|flag| flag.load(Ordering::Relaxed))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EventSignalCmd {
    SetEvent(NonZeroU64),
    CloseHandle(NonZeroU64),
}

enum EventQueueMsg {
    Enqueue {
        cmd: EventSignalCmd,
    },
    TryEnqueueIfActiveOrPending {
        cmd: EventSignalCmd,
        reply: ReplySender<Result<bool, CarrierVmError>>,
    },
    WaitNext {
        reply: ReplySender<Option<EventSignalCmd>>,
    },
    Shutdown {
        reply: ReplySender<()>,
    },
}

#[derive(Default)]
struct EventQueueActor {
    pending: VecDeque<EventSignalCmd>,
    waiters: VecDeque<ReplySender<Option<EventSignalCmd>>>,
    shutdown: bool,
    worker_seen: bool,
}

impl EventQueueActor {
    fn deliver_or_queue(&mut self, cmd: EventSignalCmd) {
        if let Some(waiter) = self.waiters.pop_front() {
            waiter.send(Some(cmd));
            return;
        }
        self.pending.push_back(cmd);
        if !self.worker_seen {
            request_event_worker();
        }
    }
}

impl Actor for EventQueueActor {
    type Message = EventQueueMsg;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            EventQueueMsg::Enqueue { cmd } => {
                if !self.shutdown {
                    self.deliver_or_queue(cmd);
                }
            }
            EventQueueMsg::TryEnqueueIfActiveOrPending { cmd, reply } => {
                if self.shutdown
                    || (!self.worker_seen && self.pending.is_empty() && self.waiters.is_empty())
                {
                    reply.send(Ok(false));
                } else {
                    self.deliver_or_queue(cmd);
                    reply.send(Ok(true));
                }
            }
            EventQueueMsg::WaitNext { reply } => {
                self.worker_seen = true;
                clear_event_worker_request();
                if let Some(cmd) = self.pending.pop_front() {
                    reply.send(Some(cmd));
                } else if self.shutdown {
                    reply.send(None);
                } else {
                    self.waiters.push_back(reply);
                }
            }
            EventQueueMsg::Shutdown { reply } => {
                self.shutdown = true;
                self.pending
                    .retain(|cmd| matches!(cmd, EventSignalCmd::CloseHandle(_)));
                while let Some(waiter) = self.waiters.pop_front() {
                    waiter.send(self.pending.pop_front());
                }
                reply.send(());
            }
        }
        Flow::Continue
    }

    fn on_stop(&mut self) {
        self.shutdown = true;
        while let Some(waiter) = self.waiters.pop_front() {
            waiter.send(None);
        }
    }
}

pub(crate) struct EventSignalQueue {
    actor: Option<ActorHandle<EventQueueMsg>>,
    shutdown: AtomicBool,
}

impl EventSignalQueue {
    #[must_use]
    pub(crate) fn new() -> Self {
        request_event_worker();
        let actor = match spawn(
            "uvr-event-queue",
            Intake::unbounded(),
            EventQueueActor::default(),
        ) {
            Ok(handle) => Some(handle),
            Err(err) => {
                eprintln!("uvr-runtime: failed spawning event signal queue actor: {err}");
                None
            }
        };
        Self {
            actor,
            shutdown: AtomicBool::new(false),
        }
    }

    pub(crate) fn enqueue(&self, cmd: EventSignalCmd) -> Result<(), CarrierVmError> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err(CarrierVmError::Unsupported);
        }
        let Some(actor) = &self.actor else {
            return Err(CarrierVmError::Unsupported);
        };
        match actor.tell(EventQueueMsg::Enqueue { cmd }) {
            Ok(()) => Ok(()),
            Err(err) => {
                eprintln!("uvr-runtime: event signal queue enqueue failed: {err}");
                Err(CarrierVmError::Unsupported)
            }
        }
    }

    pub(crate) fn try_enqueue_if_active_or_pending(
        &self,
        cmd: EventSignalCmd,
    ) -> Result<bool, CarrierVmError> {
        if self.shutdown.load(Ordering::Acquire) {
            return Ok(false);
        }
        let Some(actor) = &self.actor else {
            return Err(CarrierVmError::Unsupported);
        };
        match actor.ask(|reply| EventQueueMsg::TryEnqueueIfActiveOrPending { cmd, reply }) {
            Ok(result) => result,
            Err(err) => {
                eprintln!("uvr-runtime: event signal queue enqueue failed: {err}");
                Err(CarrierVmError::Unsupported)
            }
        }
    }

    #[must_use]
    pub(crate) fn wait_next(&self) -> Option<EventSignalCmd> {
        let actor = self.actor.as_ref()?;
        match actor.ask(|reply| EventQueueMsg::WaitNext { reply }) {
            Ok(cmd) => cmd,
            Err(err) => {
                eprintln!("uvr-runtime: event signal queue wait failed: {err}");
                None
            }
        }
    }

    pub(crate) fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        clear_event_worker_request();
        if let Some(actor) = &self.actor
            && let Err(err) = actor.ask(|reply| EventQueueMsg::Shutdown { reply })
        {
            eprintln!("uvr-runtime: event signal queue shutdown failed: {err}");
        }
    }
}

impl Drop for EventSignalQueue {
    fn drop(&mut self) {
        if let Some(actor) = &self.actor
            && let Err(err) = actor.stop_and_wait()
        {
            eprintln!("uvr-runtime: failed stopping event signal queue actor: {err}");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::thread;

    use uvr_runtime_core::CarrierVmError;

    use super::{EventSignalCmd, EventSignalQueue};

    fn nz(value: u64) -> NonZeroU64 {
        match NonZeroU64::new(value) {
            Some(v) => v,
            None => panic!("test handle must be non-zero"),
        }
    }

    #[test]
    fn shutdown_drains_all_leftover_close_handles_and_rejects_new_enqueues() {
        let queue = EventSignalQueue::new();
        assert_eq!(queue.enqueue(EventSignalCmd::SetEvent(nz(1))), Ok(()));
        assert_eq!(queue.enqueue(EventSignalCmd::CloseHandle(nz(2))), Ok(()));
        assert_eq!(queue.enqueue(EventSignalCmd::SetEvent(nz(3))), Ok(()));
        assert_eq!(queue.enqueue(EventSignalCmd::CloseHandle(nz(4))), Ok(()));
        assert_eq!(queue.enqueue(EventSignalCmd::CloseHandle(nz(5))), Ok(()));

        queue.shutdown();

        assert_eq!(
            queue.enqueue(EventSignalCmd::SetEvent(nz(6))),
            Err(CarrierVmError::Unsupported)
        );
        assert_eq!(
            queue.enqueue(EventSignalCmd::CloseHandle(nz(7))),
            Err(CarrierVmError::Unsupported)
        );

        assert_eq!(queue.wait_next(), Some(EventSignalCmd::CloseHandle(nz(2))));
        assert_eq!(queue.wait_next(), Some(EventSignalCmd::CloseHandle(nz(4))));
        assert_eq!(queue.wait_next(), Some(EventSignalCmd::CloseHandle(nz(5))));
        assert_eq!(queue.wait_next(), None);
        assert_eq!(queue.wait_next(), None);
    }

    #[test]
    fn shutdown_wakes_parked_waiter_with_none_when_empty() {
        let queue = Arc::new(EventSignalQueue::new());
        let waiter_queue = Arc::clone(&queue);
        let handle = thread::spawn(move || waiter_queue.wait_next());
        queue.shutdown();
        match handle.join() {
            Ok(result) => assert_eq!(result, None),
            Err(payload) => panic!("waiter thread panicked: {payload:?}"),
        }
    }
}
