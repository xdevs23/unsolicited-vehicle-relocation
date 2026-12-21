// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use uvr_actor::{Actor, ActorHandle, Flow, Intake, OnceInit, ReplySender, spawn};

enum GateMsg {
    Acquire { reply: ReplySender<()> },
    Release,
}

#[derive(Default)]
struct GateActor {
    held: bool,
    waiters: VecDeque<ReplySender<()>>,
}

impl Actor for GateActor {
    type Message = GateMsg;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            GateMsg::Acquire { reply } => {
                if self.held {
                    self.waiters.push_back(reply);
                } else {
                    self.held = true;
                    reply.send(());
                }
            }
            GateMsg::Release => {
                if let Some(next) = self.waiters.pop_front() {
                    next.send(());
                } else {
                    self.held = false;
                }
            }
        }
        Flow::Continue
    }
}

pub(crate) struct TestGate {
    name: &'static str,
    actor: OnceInit<ActorHandle<GateMsg>>,
}

impl TestGate {
    #[must_use]
    pub(crate) const fn new(name: &'static str) -> Self {
        Self {
            name,
            actor: OnceInit::new(),
        }
    }

    #[must_use]
    pub(crate) fn acquire(&self) -> TestLease {
        let handle = self
            .actor
            .get_or_init(
                || match spawn(self.name, Intake::unbounded(), GateActor::default()) {
                    Ok(handle) => handle,
                    Err(err) => panic!("failed spawning test gate actor {}: {err}", self.name),
                },
            )
            .clone();
        if let Err(err) = handle.ask(|reply| GateMsg::Acquire { reply }) {
            panic!("failed acquiring test gate {}: {err}", self.name);
        }
        TestLease { handle }
    }
}

pub(crate) struct TestLease {
    handle: ActorHandle<GateMsg>,
}

impl Drop for TestLease {
    fn drop(&mut self) {
        if let Err(err) = self.handle.tell(GateMsg::Release) {
            eprintln!("uvr-runtime: failed releasing test gate: {err}");
        }
    }
}
