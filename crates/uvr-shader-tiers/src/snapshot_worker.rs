// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use uvr_actor::{
    Actor, ActorHandle, AskError, Coalesce, ConsistentReader, DeliveryMode, Flow, Intake, Latest,
    ReplySender, SpawnError, WeakActorHandle, spawn_coalescing_with_weak, spawn_with_weak,
};
use uvr_gfx_core::{ContentDigest, GfxError, GraphicsDevice};

use crate::cache_types::send_error_to_ask_error;
use crate::disk_cache::{WinnerRecord, digest_non_empty, digest_winners, persist_disk_cache};
use crate::worker::lower_current_thread_priority;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotWorkerError {
    Actor(AskError),
    Persist(GfxError),
}

impl fmt::Display for SnapshotWorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Actor(err) => write!(f, "snapshot worker actor error: {err}"),
            Self::Persist(err) => write!(f, "snapshot persistence failed: {err}"),
        }
    }
}

impl Error for SnapshotWorkerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Actor(err) => Some(err),
            Self::Persist(err) => Some(err),
        }
    }
}

pub struct PersistedCacheState {
    last_vkcache_digest: Option<[u8; 32]>,
    last_winners_digest: Option<[u8; 32]>,
}

impl PersistedCacheState {
    #[must_use]
    pub const fn new(
        last_vkcache_digest: Option<[u8; 32]>,
        last_winners_digest: Option<[u8; 32]>,
    ) -> Self {
        Self {
            last_vkcache_digest,
            last_winners_digest,
        }
    }
}

pub struct CacheSnapshotContext {
    device: Arc<dyn GraphicsDevice>,
    cache_dir: PathBuf,
    persist_state: PersistedCacheState,
    winners: ConsistentReader<BTreeMap<ContentDigest, WinnerRecord>>,
    saved_bytes: Latest<u64>,
}

impl CacheSnapshotContext {
    #[must_use]
    pub fn new(
        device: Arc<dyn GraphicsDevice>,
        cache_dir: PathBuf,
        persist_state: PersistedCacheState,
        winners: ConsistentReader<BTreeMap<ContentDigest, WinnerRecord>>,
        saved_bytes: Latest<u64>,
    ) -> Self {
        Self {
            device,
            cache_dir,
            persist_state,
            winners,
            saved_bytes,
        }
    }

    pub fn write_snapshot(&mut self) -> Result<u64, GfxError> {
        let winners = self.winners.read();
        let vkcache_bytes = self.device.export_pipeline_cache()?;
        let vkcache_digest = digest_non_empty(&vkcache_bytes);
        let winners_digest = digest_winners(&winners);
        if vkcache_digest == self.persist_state.last_vkcache_digest
            && winners_digest == self.persist_state.last_winners_digest
        {
            return Ok(0);
        }
        let saved_bytes = persist_disk_cache(
            &self.cache_dir,
            &self.device.capabilities().pipeline_cache_id,
            &vkcache_bytes,
            &winners,
        )?;
        if vkcache_digest.is_some() {
            self.persist_state.last_vkcache_digest = vkcache_digest;
        }
        if winners_digest.is_some() {
            self.persist_state.last_winners_digest = winners_digest;
        }
        if self.saved_bytes.publish(saved_bytes) == 0 {
            eprintln!("uvr-shader-tiers: snapshot saved-bytes version wrapped to zero");
        }
        Ok(saved_bytes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ScheduledSnapshotKey;

enum CoordMessage {
    Scheduled,
    CheckoutForSync(ReplySender<Result<Box<CacheSnapshotContext>, AskError>>),
    ReturnContext(Box<CacheSnapshotContext>),
    LeaseLost,
    Shutdown(ReplySender<()>),
}

impl Coalesce for CoordMessage {
    type Key = ScheduledSnapshotKey;

    fn delivery_mode(&self) -> DeliveryMode<Self::Key> {
        match self {
            Self::Scheduled => DeliveryMode::Overwrites(ScheduledSnapshotKey),
            Self::CheckoutForSync(_)
            | Self::ReturnContext(_)
            | Self::LeaseLost
            | Self::Shutdown(_) => DeliveryMode::Appends,
        }
    }
}

struct BgSnapshotMsg {
    context: Box<CacheSnapshotContext>,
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
        if let Err(err) = message.context.write_snapshot() {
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
    scheduled_pending: bool,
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

        if self.scheduled_pending {
            if let Some(context) = self.context.take() {
                self.scheduled_pending = false;
                if let Err(err) = self.bg_worker.tell(BgSnapshotMsg {
                    context,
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
            CoordMessage::Scheduled => {
                if !self.shutting_down {
                    self.scheduled_pending = true;
                }
                self.advance()
            }
            CoordMessage::CheckoutForSync(reply) => {
                self.scheduled_pending = false;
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
                scheduled_pending: false,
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
            .tell(CoordMessage::Scheduled)
            .map_err(|err| send_error_to_ask_error(&err))
    }

    pub fn write_snapshot_sync(&self) -> Result<u64, SnapshotWorkerError> {
        let mut context = self
            .coord
            .ask(CoordMessage::CheckoutForSync)
            .map_err(SnapshotWorkerError::Actor)?
            .map_err(SnapshotWorkerError::Actor)?;
        let mut guard = LeaseGuard {
            weak_coord: self.coord.downgrade(),
            disarmed: false,
        };
        let result = context.write_snapshot();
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
