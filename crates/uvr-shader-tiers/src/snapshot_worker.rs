// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use uvr_actor::{
    Actor, ActorHandle, AskError, Coalesce, DeliveryMode, Flow, Intake, ReplySender, SpawnError,
    WeakActorHandle, spawn_coalescing_with_weak, spawn_with_weak,
};

use crate::cache_types::send_error_to_ask_error;
pub use crate::snapshot_io::{
    CacheSnapshotContext, PersistedCacheState, SnapshotScope, SnapshotWorkerError,
};
use crate::worker::lower_current_thread_priority;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ScheduledSnapshotKey(SnapshotScope);

enum CoordMessage {
    Scheduled(SnapshotScope),
    CheckoutForSync(ReplySender<Result<Box<CacheSnapshotContext>, AskError>>),
    ReturnContext(Box<CacheSnapshotContext>),
    LeaseLost,
    Shutdown(ReplySender<()>),
}

impl Coalesce for CoordMessage {
    type Key = ScheduledSnapshotKey;

    fn delivery_mode(&self) -> DeliveryMode<Self::Key> {
        match self {
            Self::Scheduled(scope) => DeliveryMode::Overwrites(ScheduledSnapshotKey(*scope)),
            Self::CheckoutForSync(_)
            | Self::ReturnContext(_)
            | Self::LeaseLost
            | Self::Shutdown(_) => DeliveryMode::Appends,
        }
    }
}

struct BgSnapshotMsg {
    context: Box<CacheSnapshotContext>,
    scope: SnapshotScope,
    weak_coord: WeakActorHandle<CoordMessage>,
}

struct LeaseGuard {
    weak_coord: WeakActorHandle<CoordMessage>,
    disarmed: bool,
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        if let Err(err) = self.weak_coord.tell(CoordMessage::LeaseLost) {
            eprintln!("uvr-shader-tiers: failed reporting lost snapshot lease: {err}");
        }
    }
}

struct SnapshotBgActor;

impl Actor for SnapshotBgActor {
    type Message = BgSnapshotMsg;

    fn handle(&mut self, mut message: Self::Message) -> Flow {
        let mut guard = LeaseGuard {
            weak_coord: message.weak_coord.clone(),
            disarmed: false,
        };
        let result = match message.scope {
            SnapshotScope::StagesOnly => message.context.write_stages_only(),
            SnapshotScope::Full => message.context.write_snapshot(false),
        };
        if let Err(err) = result {
            eprintln!("uvr-shader-tiers: background pipeline cache snapshot failed: {err}");
        }
        guard.disarmed = true;
        drop(guard);
        if let Err(err) = message
            .weak_coord
            .tell(CoordMessage::ReturnContext(message.context))
        {
            eprintln!("uvr-shader-tiers: failed returning snapshot context: {err}");
        }
        Flow::Continue
    }
}

struct SnapshotCoordinatorActor {
    bg_worker: ActorHandle<BgSnapshotMsg>,
    weak_self: WeakActorHandle<CoordMessage>,
    context: Option<Box<CacheSnapshotContext>>,
    scheduled_scope: Option<SnapshotScope>,
    sync_waiters: VecDeque<ReplySender<Result<Box<CacheSnapshotContext>, AskError>>>,
    shutting_down: bool,
    shutdown_waiters: Vec<ReplySender<()>>,
}

impl SnapshotCoordinatorActor {
    fn stop_with_failure(&mut self) -> Flow {
        for reply in self.sync_waiters.drain(..) {
            reply.send(Err(AskError::ActorStopped));
        }
        for reply in self.shutdown_waiters.drain(..) {
            reply.send(());
        }
        Flow::Stop
    }

    fn advance(&mut self) -> Flow {
        if let Some(reply) = self.sync_waiters.pop_front() {
            if let Some(context) = self.context.take() {
                reply.send(Ok(context));
                return Flow::Continue;
            }
            self.sync_waiters.push_front(reply);
            return Flow::Continue;
        }

        if let Some(scope) = self.scheduled_scope {
            if let Some(context) = self.context.take() {
                self.scheduled_scope = None;
                if let Err(err) = self.bg_worker.tell(BgSnapshotMsg {
                    context,
                    scope,
                    weak_coord: self.weak_self.clone(),
                }) {
                    eprintln!("uvr-shader-tiers: failed dispatching background snapshot: {err}");
                    self.context = Some(err.into_inner().context);
                    return self.stop_with_failure();
                }
            }
            return Flow::Continue;
        }

        if self.shutting_down && self.context.is_some() {
            for reply in self.shutdown_waiters.drain(..) {
                reply.send(());
            }
            return Flow::Stop;
        }

        Flow::Continue
    }
}

impl Actor for SnapshotCoordinatorActor {
    type Message = CoordMessage;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            CoordMessage::Scheduled(scope) => {
                if !self.shutting_down {
                    self.scheduled_scope = Some(match self.scheduled_scope {
                        Some(prev) => prev.merge(scope),
                        None => scope,
                    });
                }
                self.advance()
            }
            CoordMessage::CheckoutForSync(reply) => {
                self.scheduled_scope = None;
                if self.shutting_down {
                    reply.send(Err(AskError::ActorStopped));
                    return self.advance();
                }
                self.sync_waiters.push_back(reply);
                self.advance()
            }
            CoordMessage::ReturnContext(context) => {
                self.context = Some(context);
                self.advance()
            }
            CoordMessage::LeaseLost => self.stop_with_failure(),
            CoordMessage::Shutdown(reply) => {
                self.shutting_down = true;
                self.shutdown_waiters.push(reply);
                self.advance()
            }
        }
    }
}

pub struct CacheSnapshotWorker {
    coord: ActorHandle<CoordMessage>,
    bg_worker: ActorHandle<BgSnapshotMsg>,
}

impl CacheSnapshotWorker {
    pub fn spawn(context: CacheSnapshotContext) -> Result<Self, SpawnError> {
        let bg_worker = spawn_with_weak("uvr-cache-snap", Intake::unbounded(), move |_| {
            lower_current_thread_priority("snapshot worker");
            SnapshotBgActor
        })?;
        let bg_for_coord = bg_worker.clone();
        let coord = match spawn_coalescing_with_weak(
            "uvr-cache-coord",
            Intake::unbounded(),
            move |weak_self| SnapshotCoordinatorActor {
                bg_worker: bg_for_coord,
                weak_self,
                context: Some(Box::new(context)),
                scheduled_scope: None,
                sync_waiters: VecDeque::new(),
                shutting_down: false,
                shutdown_waiters: Vec::new(),
            },
        ) {
            Ok(coord) => coord,
            Err(err) => {
                if let Err(wait_err) = bg_worker.stop_and_wait() {
                    eprintln!(
                        "uvr-shader-tiers: failed stopping snapshot worker after spawn error: {wait_err}"
                    );
                }
                return Err(err);
            }
        };
        Ok(Self { coord, bg_worker })
    }

    pub fn schedule(&self) -> Result<(), AskError> {
        self.coord
            .tell(CoordMessage::Scheduled(SnapshotScope::Full))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn schedule_stages_only(&self) -> Result<(), AskError> {
        self.coord
            .tell(CoordMessage::Scheduled(SnapshotScope::StagesOnly))
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn write_snapshot_sync(&self, flush_hit_counts: bool) -> Result<u64, SnapshotWorkerError> {
        let mut context = self
            .coord
            .ask(CoordMessage::CheckoutForSync)
            .map_err(SnapshotWorkerError::Actor)?
            .map_err(SnapshotWorkerError::Actor)?;
        let mut guard = LeaseGuard {
            weak_coord: self.coord.downgrade(),
            disarmed: false,
        };
        let result = context.write_snapshot(flush_hit_counts);
        guard.disarmed = true;
        drop(guard);
        if let Err(err) = self.coord.tell(CoordMessage::ReturnContext(context)) {
            eprintln!(
                "uvr-shader-tiers: failed returning snapshot context after sync write: {err}"
            );
        }
        result.map_err(SnapshotWorkerError::Persist)
    }

    pub fn shutdown_and_join(&self) {
        if !self.coord.is_closed() {
            if let Err(err) = self.coord.ask(CoordMessage::Shutdown) {
                eprintln!(
                    "uvr-shader-tiers: snapshot coordinator stopped before shutdown ack: {err}"
                );
            }
            if let Err(err) = self.coord.wait_stopped() {
                eprintln!(
                    "uvr-shader-tiers: failed waiting for snapshot coordinator shutdown: {err}"
                );
            }
        }
        if let Err(err) = self.bg_worker.stop_and_wait() {
            eprintln!("uvr-shader-tiers: failed waiting for snapshot worker shutdown: {err}");
        }
    }
}

impl Drop for CacheSnapshotWorker {
    fn drop(&mut self) {
        self.shutdown_and_join();
    }
}
