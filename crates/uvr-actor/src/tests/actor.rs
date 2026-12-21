// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use crate::{
    Actor, AskError, Flow, Intake, ReplySender, SendError, SpawnError, WaitError, WeakActorHandle,
    reply_channel, spawn, spawn_with_weak,
};

use super::{Signal, TestBarrier, TestError, join_thread, non_zero};

#[derive(Debug, PartialEq, Eq)]
struct SelfCallOutcome {
    ask: Result<u64, AskError>,
    wait: Result<(), WaitError>,
    stop_wait: Result<(), WaitError>,
}

enum CounterMsg {
    Add(u64),
    Get(ReplySender<u64>),
    HoldAndStop(Arc<Signal>, Arc<Signal>, ReplySender<u64>),
    PanicNow(ReplySender<u64>),
    SelfPing(u64, ReplySender<u64>),
    CheckSelfCalls(ReplySender<SelfCallOutcome>),
    CheckSelfBlockingTell(ReplySender<Result<(), SendError<u64>>>),
}

struct CounterActor {
    total: u64,
    stopped: Arc<Signal>,
    dropped: Arc<AtomicBool>,
    self_weak: Option<WeakActorHandle<CounterMsg>>,
}

impl Actor for CounterActor {
    type Message = CounterMsg;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            CounterMsg::Add(delta) => {
                self.total += delta;
                Flow::Continue
            }
            CounterMsg::Get(reply) => {
                reply.send(self.total);
                Flow::Continue
            }
            CounterMsg::HoldAndStop(entered, release, reply) => {
                entered.notify();
                release.wait();
                reply.send(self.total);
                Flow::Stop
            }
            CounterMsg::PanicNow(reply) => {
                drop(reply);
                panic!("simulated actor panic");
            }
            CounterMsg::SelfPing(delta, reply) => {
                if let Some(weak) = &self.self_weak {
                    assert!(weak.tell(CounterMsg::Add(delta)).is_ok());
                    assert!(weak.tell(CounterMsg::Get(reply)).is_ok());
                }
                Flow::Continue
            }
            CounterMsg::CheckSelfCalls(reply) => {
                if let Some(strong) = self.self_weak.as_ref().and_then(WeakActorHandle::upgrade) {
                    reply.send(SelfCallOutcome {
                        ask: strong.ask(CounterMsg::Get),
                        wait: strong.wait_stopped(),
                        stop_wait: strong.stop_and_wait(),
                    });
                }
                Flow::Continue
            }
            CounterMsg::CheckSelfBlockingTell(reply) => {
                if let Some(strong) = self.self_weak.as_ref().and_then(WeakActorHandle::upgrade) {
                    let first = strong.tell(CounterMsg::Add(1));
                    assert!(first.is_ok());
                    let second = strong.tell(CounterMsg::Add(2)).map_err(|err| match err {
                        SendError::ActorStopped(_) => SendError::ActorStopped(2),
                        SendError::Full(_) => SendError::Full(2),
                        SendError::SelfCall(_) => SendError::SelfCall(2),
                    });
                    reply.send(second);
                }
                Flow::Continue
            }
        }
    }

    fn on_stop(&mut self) {
        self.stopped.notify();
    }
}

impl Drop for CounterActor {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

#[test]
fn concurrent_tell_and_ask_stress() -> Result<(), TestError> {
    let stopped = Arc::new(Signal::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let handle = spawn(
        "counter-stress",
        Intake::unbounded(),
        CounterActor {
            total: 0,
            stopped: Arc::clone(&stopped),
            dropped: Arc::clone(&dropped),
            self_weak: None,
        },
    )?;

    let workers = 8_u64;
    let adds_per_worker = 500_u64;
    let asks_per_worker = 64_u64;

    thread::scope(|scope| {
        for _ in 0..workers {
            let actor = handle.clone();
            let spawned = scope.spawn(move || {
                for step in 0..adds_per_worker {
                    assert!(actor.tell(CounterMsg::Add(1)).is_ok());
                    if step < asks_per_worker {
                        let value = actor.ask(CounterMsg::Get);
                        assert!(value.is_ok());
                    }
                }
            });
            drop(spawned);
        }
    });

    assert_eq!(handle.ask(CounterMsg::Get), Ok(workers * adds_per_worker));
    handle.stop_and_wait()?;
    assert!(dropped.load(Ordering::Acquire));
    stopped.wait();
    assert!(handle.is_closed());
    assert_eq!(handle.ask(CounterMsg::Get), Err(AskError::ActorStopped));
    Ok(())
}

#[test]
fn in_flight_asks_fail_cleanly_when_actor_stops() -> Result<(), TestError> {
    let stopped = Arc::new(Signal::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(Signal::new());
    let release = Arc::new(Signal::new());
    let handle = spawn(
        "stop-drain",
        Intake::unbounded(),
        CounterActor {
            total: 42,
            stopped: Arc::clone(&stopped),
            dropped: Arc::clone(&dropped),
            self_weak: None,
        },
    )?;

    let entered_for_actor = Arc::clone(&entered);
    let release_for_actor = Arc::clone(&release);
    let actor_for_first = handle.clone();
    let first_thread = thread::spawn(move || {
        actor_for_first
            .ask(|reply| CounterMsg::HoldAndStop(entered_for_actor, release_for_actor, reply))
    });

    entered.wait();

    let queued_count = 16_usize;
    let mut queued_receivers = Vec::with_capacity(queued_count);
    for _ in 0..queued_count {
        let (tx, rx) = reply_channel();
        assert!(handle.tell(CounterMsg::Get(tx)).is_ok());
        queued_receivers.push(rx);
    }

    let barrier = Arc::new(TestBarrier::new(queued_count + 1));
    let mut waiters = Vec::with_capacity(queued_count);
    for rx in queued_receivers {
        let barrier_ref = Arc::clone(&barrier);
        waiters.push(thread::spawn(move || {
            barrier_ref.wait();
            rx.recv()
        }));
    }

    barrier.wait();
    release.notify();

    assert_eq!(join_thread(first_thread, "first ask")?, Ok(42));
    for waiter in waiters {
        assert_eq!(
            join_thread(waiter, "queued ask waiter")?,
            Err(AskError::ActorStopped)
        );
    }

    handle.wait_stopped()?;
    assert!(dropped.load(Ordering::Acquire));
    stopped.wait();
    Ok(())
}

#[test]
fn weak_self_handle_does_not_prevent_drop_shutdown() -> Result<(), TestError> {
    let first_stopped = Arc::new(Signal::new());
    let first_dropped = Arc::new(AtomicBool::new(false));
    let first_stopped_ref = Arc::clone(&first_stopped);
    let first_dropped_ref = Arc::clone(&first_dropped);

    let handle = spawn_with_weak("weak-self", Intake::unbounded(), move |weak| CounterActor {
        total: 10,
        stopped: first_stopped_ref,
        dropped: first_dropped_ref,
        self_weak: Some(weak),
    })?;

    assert_eq!(handle.ask(|reply| CounterMsg::SelfPing(5, reply)), Ok(15));

    let weak = handle.downgrade();
    assert!(weak.upgrade().is_some());

    drop(handle);
    assert!(weak.upgrade().is_none());
    assert!(matches!(
        weak.tell(CounterMsg::Add(1)),
        Err(SendError::ActorStopped(_))
    ));

    first_stopped.wait();

    let second_stopped = Arc::new(Signal::new());
    let second_dropped = Arc::new(AtomicBool::new(false));
    let second_stopped_ref = Arc::clone(&second_stopped);
    let second_dropped_ref = Arc::clone(&second_dropped);
    let guarded = spawn_with_weak("weak-wait", Intake::unbounded(), move |weak| CounterActor {
        total: 0,
        stopped: second_stopped_ref,
        dropped: second_dropped_ref,
        self_weak: Some(weak),
    })?;
    let weak_second = guarded.downgrade();
    guarded.stop_and_wait()?;
    assert!(second_dropped.load(Ordering::Acquire));
    second_stopped.wait();
    drop(guarded);
    assert!(weak_second.upgrade().is_none());
    Ok(())
}

#[test]
fn actor_panic_fails_in_flight_and_subsequent_asks() -> Result<(), TestError> {
    let dropped = Arc::new(AtomicBool::new(false));
    let handle = spawn(
        "panic-actor",
        Intake::unbounded(),
        CounterActor {
            total: 0,
            stopped: Arc::new(Signal::new()),
            dropped: Arc::clone(&dropped),
            self_weak: None,
        },
    )?;

    assert_eq!(
        handle.ask(CounterMsg::PanicNow),
        Err(AskError::ActorStopped)
    );
    handle.wait_stopped()?;
    assert!(dropped.load(Ordering::Acquire));
    assert!(handle.is_closed());
    assert_eq!(handle.ask(CounterMsg::Get), Err(AskError::ActorStopped));
    Ok(())
}

#[test]
fn actor_self_blocking_calls_return_self_call_error_and_rejects_nul_name() -> Result<(), TestError>
{
    let invalid = spawn(
        "bad\0actor",
        Intake::unbounded(),
        CounterActor {
            total: 0,
            stopped: Arc::new(Signal::new()),
            dropped: Arc::new(AtomicBool::new(false)),
            self_weak: None,
        },
    );
    assert!(matches!(invalid, Err(SpawnError::InvalidName)));

    let handle = spawn_with_weak("self-check", Intake::blocking(non_zero(1)), |weak| {
        CounterActor {
            total: 0,
            stopped: Arc::new(Signal::new()),
            dropped: Arc::new(AtomicBool::new(false)),
            self_weak: Some(weak),
        }
    })?;

    assert_eq!(
        handle.ask(CounterMsg::CheckSelfCalls),
        Ok(SelfCallOutcome {
            ask: Err(AskError::SelfCall),
            wait: Err(WaitError::SelfCall),
            stop_wait: Err(WaitError::SelfCall),
        })
    );
    assert_eq!(
        handle.ask(CounterMsg::CheckSelfBlockingTell),
        Ok(Err(SendError::SelfCall(2)))
    );
    assert_eq!(handle.ask(CounterMsg::Get), Ok(1));
    handle.stop_and_wait()?;
    Ok(())
}
