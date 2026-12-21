// SPDX-License-Identifier: MIT

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::sync::{lock_unpoisoned, wait_unpoisoned};
use crate::{
    AskError, Flow, Intake, ReactorBackend, ReactorWaker, ReplySender, SendError, SpawnError,
    WaitError, WeakReactorHandle, spawn_reactor, spawn_reactor_with_weak,
};

use super::{Signal, TestBarrier, TestError, join_thread, non_zero};

#[derive(Debug)]
struct MockReactorError {
    fatal: bool,
}

impl fmt::Display for MockReactorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "mock reactor error (fatal={})", self.fatal)
    }
}

impl Error for MockReactorError {}

struct WakeState {
    woken: bool,
    injected_events: VecDeque<u64>,
    pending_error: Option<MockReactorError>,
}

struct MockWaker {
    state: Arc<Mutex<WakeState>>,
    cv: Arc<Condvar>,
}

impl Clone for MockWaker {
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
            cv: Arc::clone(&self.cv),
        }
    }
}

impl MockWaker {
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(WakeState {
                woken: false,
                injected_events: VecDeque::new(),
                pending_error: None,
            })),
            cv: Arc::new(Condvar::new()),
        }
    }

    fn push_event(&self, event: u64) {
        let mut guard = lock_unpoisoned(&self.state);
        guard.injected_events.push_back(event);
        guard.woken = true;
        drop(guard);
        self.cv.notify_one();
    }

    fn inject_error(&self, fatal: bool) {
        let mut guard = lock_unpoisoned(&self.state);
        guard.pending_error = Some(MockReactorError { fatal });
        guard.woken = true;
        drop(guard);
        self.cv.notify_one();
    }
}

impl ReactorWaker for MockWaker {
    fn wake(&self) {
        let mut guard = lock_unpoisoned(&self.state);
        guard.woken = true;
        drop(guard);
        self.cv.notify_one();
    }
}

#[derive(Debug, PartialEq, Eq)]
struct SelfCallOutcome {
    ask: Result<u64, AskError>,
    wait: Result<(), WaitError>,
    stop_wait: Result<(), WaitError>,
}

enum ReactorCmd {
    Submit {
        value: u64,
        accepted: Arc<TestBarrier>,
        reply: ReplySender<u64>,
    },
    CheckSelfCalls(ReplySender<SelfCallOutcome>),
    CheckSelfBlockingTell(ReplySender<Result<(), SendError<u64>>>),
    Noop,
    StopNow,
}

struct MockBackend {
    waker: MockWaker,
    pending: VecDeque<(u64, ReplySender<u64>)>,
    recoverable_errors: Arc<AtomicUsize>,
    stopped: Arc<Signal>,
    dropped: Arc<AtomicBool>,
    drain_on_shutdown: bool,
    self_weak: Option<WeakReactorHandle<ReactorCmd>>,
}

impl ReactorBackend for MockBackend {
    type Command = ReactorCmd;
    type Event = u64;
    type Error = MockReactorError;
    type Waker = MockWaker;

    fn waker(&self) -> Self::Waker {
        self.waker.clone()
    }

    fn handle_command(&mut self, command: Self::Command) -> Flow {
        match command {
            ReactorCmd::Submit {
                value,
                accepted,
                reply,
            } => {
                self.pending.push_back((value, reply));
                accepted.wait();
                Flow::Continue
            }
            ReactorCmd::CheckSelfCalls(reply) => {
                if let Some(strong) = self.self_weak.as_ref().and_then(WeakReactorHandle::upgrade) {
                    reply.send(SelfCallOutcome {
                        ask: strong.ask(|inner_reply| ReactorCmd::Submit {
                            value: 1,
                            accepted: Arc::new(TestBarrier::new(1)),
                            reply: inner_reply,
                        }),
                        wait: strong.wait_stopped(),
                        stop_wait: strong.stop_and_wait(),
                    });
                }
                Flow::Continue
            }
            ReactorCmd::CheckSelfBlockingTell(reply) => {
                if let Some(strong) = self.self_weak.as_ref().and_then(WeakReactorHandle::upgrade) {
                    assert!(strong.tell(ReactorCmd::Noop).is_ok());
                    let second = strong.tell(ReactorCmd::Noop).map_err(|err| match err {
                        SendError::ActorStopped(_) => SendError::ActorStopped(1),
                        SendError::Full(_) => SendError::Full(1),
                        SendError::SelfCall(_) => SendError::SelfCall(1),
                    });
                    reply.send(second);
                }
                Flow::Continue
            }
            ReactorCmd::Noop => Flow::Continue,
            ReactorCmd::StopNow => Flow::Stop,
        }
    }

    fn wait_events(&mut self, events: &mut Vec<Self::Event>) -> Result<(), Self::Error> {
        let mut guard = lock_unpoisoned(&self.waker.state);
        while !guard.woken && guard.injected_events.is_empty() && guard.pending_error.is_none() {
            guard = wait_unpoisoned(&self.waker.cv, guard);
        }
        guard.woken = false;
        if let Some(err) = guard.pending_error.take() {
            return Err(err);
        }
        while let Some(ev) = guard.injected_events.pop_front() {
            events.push(ev);
        }
        Ok(())
    }

    fn handle_event(&mut self, event: Self::Event) -> Flow {
        if let Some((submitted, reply)) = self.pending.pop_front() {
            reply.send(submitted + event);
        }
        Flow::Continue
    }

    fn handle_error(&mut self, error: Self::Error) -> Flow {
        if error.fatal {
            Flow::Stop
        } else {
            let prev = self.recoverable_errors.fetch_add(1, Ordering::Relaxed);
            assert!(prev < 100);
            Flow::Continue
        }
    }

    fn has_pending_work(&self) -> bool {
        !self.pending.is_empty()
    }

    fn on_shutdown(&mut self) -> Flow {
        if self.drain_on_shutdown && !self.pending.is_empty() {
            Flow::Continue
        } else {
            Flow::Stop
        }
    }

    fn on_stop(&mut self) {
        self.stopped.notify();
    }
}

impl Drop for MockBackend {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

#[test]
fn reactor_processes_commands_events_and_recoverable_errors() -> Result<(), TestError> {
    let waker = MockWaker::new();
    let recoverable = Arc::new(AtomicUsize::new(0));
    let stopped = Arc::new(Signal::new());
    let dropped = Arc::new(AtomicBool::new(false));

    let handle = spawn_reactor(
        "mock-reactor",
        Intake::unbounded(),
        MockBackend {
            waker: waker.clone(),
            pending: VecDeque::new(),
            recoverable_errors: Arc::clone(&recoverable),
            stopped: Arc::clone(&stopped),
            dropped: Arc::clone(&dropped),
            drain_on_shutdown: false,
            self_weak: None,
        },
    )?;

    waker.inject_error(false);

    let accepted = Arc::new(TestBarrier::new(2));
    let accepted_for_cmd = Arc::clone(&accepted);
    let reactor_ref = handle.clone();
    let caller = thread::spawn(move || {
        reactor_ref.ask(|reply| ReactorCmd::Submit {
            value: 40,
            accepted: accepted_for_cmd,
            reply,
        })
    });

    accepted.wait();
    waker.push_event(2);

    assert_eq!(join_thread(caller, "reactor caller")?, Ok(42));
    assert_eq!(recoverable.load(Ordering::Relaxed), 1);

    handle.stop_and_wait()?;
    assert!(dropped.load(Ordering::Acquire));
    stopped.wait();
    assert!(handle.is_closed());
    assert_eq!(
        handle.ask(|reply| ReactorCmd::Submit {
            value: 1,
            accepted: Arc::new(TestBarrier::new(1)),
            reply,
        }),
        Err(AskError::ActorStopped)
    );
    Ok(())
}

#[test]
fn reactor_drains_pending_work_on_graceful_shutdown_and_stops_on_fatal_error()
-> Result<(), TestError> {
    let waker = MockWaker::new();
    let stopped = Arc::new(Signal::new());
    let dropped = Arc::new(AtomicBool::new(false));

    let handle =
        spawn_reactor_with_weak("graceful-reactor", Intake::unbounded(), |_| MockBackend {
            waker: waker.clone(),
            pending: VecDeque::new(),
            recoverable_errors: Arc::new(AtomicUsize::new(0)),
            stopped: Arc::clone(&stopped),
            dropped: Arc::clone(&dropped),
            drain_on_shutdown: true,
            self_weak: None,
        })?;

    let weak = handle.downgrade();
    let accepted = Arc::new(TestBarrier::new(2));
    let accepted_for_cmd = Arc::clone(&accepted);
    let caller = thread::spawn(move || {
        let result = handle.ask(|reply| ReactorCmd::Submit {
            value: 100,
            accepted: accepted_for_cmd,
            reply,
        });
        drop(handle);
        result
    });

    accepted.wait();
    waker.push_event(23);

    assert_eq!(join_thread(caller, "graceful caller")?, Ok(123));
    assert!(weak.upgrade().is_none());
    stopped.wait();

    let fatal_waker = MockWaker::new();
    let fatal_stopped = Arc::new(Signal::new());
    let fatal_dropped = Arc::new(AtomicBool::new(false));
    let fatal_handle = spawn_reactor(
        "fatal-reactor",
        Intake::unbounded(),
        MockBackend {
            waker: fatal_waker.clone(),
            pending: VecDeque::new(),
            recoverable_errors: Arc::new(AtomicUsize::new(0)),
            stopped: Arc::clone(&fatal_stopped),
            dropped: Arc::clone(&fatal_dropped),
            drain_on_shutdown: false,
            self_weak: None,
        },
    )?;

    fatal_waker.inject_error(true);
    fatal_handle.wait_stopped()?;
    assert!(fatal_dropped.load(Ordering::Acquire));
    fatal_stopped.wait();

    let cmd_stop_waker = MockWaker::new();
    let cmd_stop_handle = spawn_reactor(
        "cmd-stop-reactor",
        Intake::unbounded(),
        MockBackend {
            waker: cmd_stop_waker,
            pending: VecDeque::new(),
            recoverable_errors: Arc::new(AtomicUsize::new(0)),
            stopped: Arc::new(Signal::new()),
            dropped: Arc::new(AtomicBool::new(false)),
            drain_on_shutdown: false,
            self_weak: None,
        },
    )?;
    assert!(cmd_stop_handle.tell(ReactorCmd::StopNow).is_ok());
    cmd_stop_handle.wait_stopped()?;
    Ok(())
}

#[test]
fn reactor_self_blocking_calls_return_self_call_error_and_rejects_nul_name() -> Result<(), TestError>
{
    let invalid = spawn_reactor(
        "bad\0reactor",
        Intake::unbounded(),
        MockBackend {
            waker: MockWaker::new(),
            pending: VecDeque::new(),
            recoverable_errors: Arc::new(AtomicUsize::new(0)),
            stopped: Arc::new(Signal::new()),
            dropped: Arc::new(AtomicBool::new(false)),
            drain_on_shutdown: false,
            self_weak: None,
        },
    );
    assert!(matches!(invalid, Err(SpawnError::InvalidName)));

    let handle = spawn_reactor_with_weak("self-reactor", Intake::blocking(non_zero(1)), |weak| {
        MockBackend {
            waker: MockWaker::new(),
            pending: VecDeque::new(),
            recoverable_errors: Arc::new(AtomicUsize::new(0)),
            stopped: Arc::new(Signal::new()),
            dropped: Arc::new(AtomicBool::new(false)),
            drain_on_shutdown: false,
            self_weak: Some(weak),
        }
    })?;

    assert_eq!(
        handle.ask(ReactorCmd::CheckSelfCalls),
        Ok(SelfCallOutcome {
            ask: Err(AskError::SelfCall),
            wait: Err(WaitError::SelfCall),
            stop_wait: Err(WaitError::SelfCall),
        })
    );
    assert_eq!(
        handle.ask(ReactorCmd::CheckSelfBlockingTell),
        Ok(Err(SendError::SelfCall(1)))
    );
    handle.stop_and_wait()?;
    Ok(())
}
