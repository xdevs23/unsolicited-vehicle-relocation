// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::thread;

use crate::{
    Actor, AskError, Coalesce, DeliveryMode, Flow, Intake, MergeQueue, ReplySender, SendError,
    spawn, spawn_coalescing,
};

use super::{TestBarrier, TestError, join_thread, non_zero};

#[test]
fn merge_queue_moves_overwritten_keys_to_tail_preserving_causal_order() {
    let mut causal: MergeQueue<&'static str, u32> = MergeQueue::new();
    assert_eq!(causal.push("k1", DeliveryMode::Overwrites(1)), None);
    assert_eq!(causal.push("reset", DeliveryMode::Appends), None);
    assert_eq!(causal.push("k2", DeliveryMode::Overwrites(1)), Some("k1"));
    assert_eq!(causal.len(), 2);
    assert_eq!(causal.pop(), Some("reset"));
    assert_eq!(causal.pop(), Some("k2"));
    assert_eq!(causal.pop(), None);

    let mut queue: MergeQueue<&'static str, u32> = MergeQueue::new();
    assert!(queue.is_empty());

    assert_eq!(queue.push("a1", DeliveryMode::Overwrites(1)), None);
    assert_eq!(queue.push("m1", DeliveryMode::Appends), None);
    assert_eq!(queue.push("b1", DeliveryMode::Overwrites(2)), None);
    assert_eq!(queue.push("a2", DeliveryMode::Overwrites(1)), Some("a1"));
    assert_eq!(queue.push("a3", DeliveryMode::Overwrites(1)), Some("a2"));
    assert_eq!(queue.push("m2", DeliveryMode::Appends), None);

    assert_eq!(queue.len(), 4);
    assert!(queue.can_accept_within(&DeliveryMode::Overwrites(1), non_zero(4)));
    assert!(!queue.can_accept_within(&DeliveryMode::Overwrites(3), non_zero(4)));
    assert!(!queue.can_accept_within(&DeliveryMode::Appends, non_zero(4)));

    assert_eq!(queue.pop(), Some("m1"));
    assert_eq!(queue.pop(), Some("b1"));
    assert_eq!(queue.pop(), Some("a3"));
    assert_eq!(queue.pop(), Some("m2"));
    assert_eq!(queue.pop(), None);

    let mut compact: MergeQueue<u32, u32> = MergeQueue::new();
    assert_eq!(compact.push(0, DeliveryMode::Overwrites(1)), None);
    assert_eq!(compact.push(1, DeliveryMode::Overwrites(2)), None);
    for round in 2..100_u32 {
        assert!(compact.push(round, DeliveryMode::Overwrites(1)).is_some());
        assert!(
            compact
                .push(round + 1000, DeliveryMode::Overwrites(2))
                .is_some()
        );
    }
    assert_eq!(compact.len(), 2);
    assert_eq!(compact.pop(), Some(99));
    assert_eq!(compact.pop(), Some(1099));
    assert!(compact.is_empty());
}

#[test]
fn coalescing_actor_merges_overwrites_and_preserves_causal_order() -> Result<(), TestError> {
    enum GateMsg {
        Block(Arc<TestBarrier>, Arc<TestBarrier>),
        Keyed(&'static str, u64),
        Ordered(u64),
        FinalKeyed(&'static str, u64, Arc<TestBarrier>),
        Read(ReplySender<Vec<(Option<&'static str>, u64)>>),
    }

    impl Coalesce for GateMsg {
        type Key = &'static str;

        fn delivery_mode(&self) -> DeliveryMode<Self::Key> {
            match self {
                Self::Keyed(key, _) | Self::FinalKeyed(key, _, _) => DeliveryMode::Overwrites(*key),
                Self::Block(_, _) | Self::Ordered(_) | Self::Read(_) => DeliveryMode::Appends,
            }
        }
    }

    struct GateActor {
        events: Vec<(Option<&'static str>, u64)>,
    }

    impl Actor for GateActor {
        type Message = GateMsg;

        fn handle(&mut self, message: Self::Message) -> Flow {
            match message {
                GateMsg::Block(entered_b, release_b) => {
                    entered_b.wait();
                    release_b.wait();
                    Flow::Continue
                }
                GateMsg::Keyed(key, value) => {
                    self.events.push((Some(key), value));
                    Flow::Continue
                }
                GateMsg::Ordered(value) => {
                    self.events.push((None, value));
                    Flow::Continue
                }
                GateMsg::FinalKeyed(key, value, done_b) => {
                    self.events.push((Some(key), value));
                    done_b.wait();
                    Flow::Continue
                }
                GateMsg::Read(reply) => {
                    reply.send(self.events.clone());
                    Flow::Continue
                }
            }
        }
    }

    let entered = Arc::new(TestBarrier::new(2));
    let release = Arc::new(TestBarrier::new(2));
    let drained = Arc::new(TestBarrier::new(2));
    let gated = spawn_coalescing(
        "coalesce-gated",
        Intake::rejecting(non_zero(3)),
        GateActor { events: Vec::new() },
    )?;

    assert!(
        gated
            .tell(GateMsg::Block(Arc::clone(&entered), Arc::clone(&release)))
            .is_ok()
    );
    entered.wait();

    assert!(gated.tell(GateMsg::Keyed("hud", 1)).is_ok());
    assert!(gated.tell(GateMsg::Ordered(10)).is_ok());
    assert!(gated.tell(GateMsg::Keyed("input", 100)).is_ok());

    assert!(matches!(
        gated.tell(GateMsg::Ordered(20)),
        Err(SendError::Full(_))
    ));
    assert_eq!(gated.ask(GateMsg::Read), Err(AskError::MailboxFull));

    for value in 2..=50 {
        assert!(gated.tell(GateMsg::Keyed("hud", value)).is_ok());
    }
    assert!(
        gated
            .tell(GateMsg::FinalKeyed("input", 200, Arc::clone(&drained)))
            .is_ok()
    );

    release.wait();
    drained.wait();

    let observed = gated.ask(GateMsg::Read);
    assert_eq!(
        observed,
        Ok(vec![(None, 10), (Some("hud"), 50), (Some("input"), 200)])
    );

    gated.stop_and_wait()?;
    Ok(())
}

#[test]
fn blocking_intake_backpressure_unblocks_on_drain_and_on_stop() -> Result<(), TestError> {
    enum StepMsg {
        Hold(Arc<TestBarrier>, Arc<TestBarrier>),
        Work(u64),
        Read(ReplySender<Vec<u64>>),
    }

    struct StepActor {
        seen: Vec<u64>,
    }

    impl Actor for StepActor {
        type Message = StepMsg;

        fn handle(&mut self, message: Self::Message) -> Flow {
            match message {
                StepMsg::Hold(entered, release) => {
                    entered.wait();
                    release.wait();
                    Flow::Continue
                }
                StepMsg::Work(value) => {
                    self.seen.push(value);
                    Flow::Continue
                }
                StepMsg::Read(reply) => {
                    reply.send(self.seen.clone());
                    Flow::Continue
                }
            }
        }
    }

    let handle = spawn(
        "bp-drain",
        Intake::blocking(non_zero(2)),
        StepActor { seen: Vec::new() },
    )?;

    let entered = Arc::new(TestBarrier::new(2));
    let release = Arc::new(TestBarrier::new(2));
    assert!(
        handle
            .tell(StepMsg::Hold(Arc::clone(&entered), Arc::clone(&release)))
            .is_ok()
    );
    entered.wait();

    assert!(handle.tell(StepMsg::Work(1)).is_ok());
    assert!(handle.tell(StepMsg::Work(2)).is_ok());
    assert!(matches!(
        handle.try_tell(StepMsg::Work(3)),
        Err(SendError::Full(_))
    ));

    let producer_handle = handle.clone();
    let producer = thread::spawn(move || producer_handle.tell(StepMsg::Work(3)));

    release.wait();

    assert!(join_thread(producer, "backpressure producer")?.is_ok());
    assert_eq!(handle.ask(StepMsg::Read), Ok(vec![1, 2, 3]));
    handle.stop_and_wait()?;

    let stop_handle = spawn(
        "bp-stop",
        Intake::blocking(non_zero(1)),
        StepActor { seen: Vec::new() },
    )?;

    let stop_entered = Arc::new(TestBarrier::new(2));
    let stop_release = Arc::new(TestBarrier::new(2));
    assert!(
        stop_handle
            .tell(StepMsg::Hold(
                Arc::clone(&stop_entered),
                Arc::clone(&stop_release)
            ))
            .is_ok()
    );
    stop_entered.wait();

    assert!(stop_handle.tell(StepMsg::Work(10)).is_ok());

    let blocked_sender_ready = Arc::new(TestBarrier::new(2));
    let blocked_sender_handle = stop_handle.clone();
    let ready_ref = Arc::clone(&blocked_sender_ready);
    let blocked_sender = thread::spawn(move || {
        ready_ref.wait();
        blocked_sender_handle.tell(StepMsg::Work(11))
    });

    blocked_sender_ready.wait();

    stop_handle.stop();
    stop_release.wait();

    assert!(matches!(
        join_thread(blocked_sender, "blocked sender")?,
        Err(SendError::ActorStopped(_))
    ));
    stop_handle.wait_stopped()?;
    Ok(())
}
