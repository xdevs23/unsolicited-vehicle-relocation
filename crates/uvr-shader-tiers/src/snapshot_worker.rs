// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::Arc;

use uvr_actor::{
    Actor, ActorHandle, AskError, Coalesce, ConsistentReader, DeliveryMode, Flow, Intake, Latest,
    ReplySender, SpawnError, WeakActorHandle, spawn_coalescing_with_weak, spawn_with_weak,
};
use uvr_gfx_core::{ContentDigest, GfxError, GraphicsDevice};

use crate::cache_actor::{CacheStore, map_actor_ask_error};
use crate::cache_types::send_error_to_ask_error;
use crate::disk_cache::{
    WinnerRecord, cache_paths_for, cache_serialization_err, digest_non_empty, digest_winners,
    persist_disk_cache,
};
use crate::observed_cache::{
    digest_observed_manifest, digest_observed_manifest_with_hits, persist_observed_manifest,
};
use crate::stage_cache::{
    collect_protected_stage_hashes, enforce_storage_budget, merge_with_existing_stage_artifact,
    persist_stage_artifact, sync_stage_cache_dir,
};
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
    vkcache: Option<[u8; 32]>,
    winners: Option<[u8; 32]>,
    observed_structural: Option<[u8; 32]>,
    observed_full: Option<[u8; 32]>,
}

impl PersistedCacheState {
    #[must_use]
    pub const fn new(
        vkcache: Option<[u8; 32]>,
        winners: Option<[u8; 32]>,
        observed_structural: Option<[u8; 32]>,
        observed_full: Option<[u8; 32]>,
    ) -> Self {
        Self {
            vkcache,
            winners,
            observed_structural,
            observed_full,
        }
    }
}

pub struct CacheSnapshotContext {
    pub device: Arc<dyn GraphicsDevice>,
    pub cache_dir: PathBuf,
    pub target_fingerprint: ContentDigest,
    pub persist_state: PersistedCacheState,
    pub winners: ConsistentReader<BTreeMap<ContentDigest, WinnerRecord>>,
    pub cache: Arc<CacheStore>,
    pub saved_bytes: Latest<u64>,
}

impl CacheSnapshotContext {
    pub fn write_snapshot(&mut self, flush_hit_counts: bool) -> Result<u64, GfxError> {
        let winners = self.winners.read();
        let observed = self
            .cache
            .snapshot_observed_pipelines()
            .map_err(|err| map_actor_ask_error("cache", err))?;
        let pending_stages = self
            .cache
            .take_pending_stage_artifacts()
            .map_err(|err| map_actor_ask_error("cache", err))?;
        let vkcache_bytes = match self.device.export_pipeline_cache() {
            Ok(bytes) => bytes,
            Err(err) => {
                self.cache.restore_pending_stage_artifacts(pending_stages);
                return Err(err);
            }
        };
        let vkcache_digest = digest_non_empty(&vkcache_bytes);
        let winners_digest = digest_winners(&winners);
        let observed_structural = digest_observed_manifest(&observed);
        let observed_full = digest_observed_manifest_with_hits(&observed);
        let vk_changed = vkcache_digest != self.persist_state.vkcache;
        let winners_changed = winners_digest != self.persist_state.winners;
        let observed_changed = if flush_hit_counts {
            observed_full != self.persist_state.observed_full
        } else {
            observed_structural != self.persist_state.observed_structural
        };
        if !vk_changed && !winners_changed && !observed_changed && pending_stages.is_empty() {
            return Ok(0);
        }
        let identity = self.device.capabilities().pipeline_cache_id;
        let result = (|| -> Result<u64, GfxError> {
            let mut saved_bytes = 0u64;
            if !pending_stages.is_empty() {
                for artifact in pending_stages.values() {
                    let merged =
                        merge_with_existing_stage_artifact(&self.cache_dir, &identity, artifact);
                    let art_bytes =
                        persist_stage_artifact(&self.cache_dir, &identity, &merged, false)?;
                    saved_bytes = saved_bytes.saturating_add(art_bytes);
                }
                sync_stage_cache_dir(&self.cache_dir, &identity)?;
                let protected = collect_protected_stage_hashes(&observed, self.target_fingerprint);
                if let Err(err) = enforce_storage_budget(&self.cache_dir, &identity, &protected) {
                    eprintln!(
                        "uvr-shader-tiers: failed enforcing stage cache storage budget: {err}"
                    );
                }
            }
            if observed_changed {
                if observed.is_empty() {
                    let paths = cache_paths_for(&self.cache_dir, &identity);
                    if let Err(err) = fs::remove_file(&paths.observed)
                        && err.kind() != ErrorKind::NotFound
                    {
                        eprintln!(
                            "uvr-shader-tiers: failed removing emptied observed manifest {}: {err}",
                            paths.observed.display()
                        );
                        return Err(cache_serialization_err());
                    }
                } else {
                    let obs_bytes =
                        persist_observed_manifest(&self.cache_dir, &identity, &observed)?;
                    saved_bytes = saved_bytes.saturating_add(obs_bytes);
                }
            }
            if vk_changed || winners_changed {
                let vk_bytes = persist_disk_cache(
                    &self.cache_dir,
                    &identity,
                    self.target_fingerprint,
                    &vkcache_bytes,
                    &winners,
                )?;
                saved_bytes = saved_bytes.saturating_add(vk_bytes);
            }
            Ok(saved_bytes)
        })();
        let saved_bytes = match result {
            Ok(bytes) => bytes,
            Err(err) => {
                self.cache.restore_pending_stage_artifacts(pending_stages);
                return Err(err);
            }
        };
        if vkcache_digest.is_some() {
            self.persist_state.vkcache = vkcache_digest;
        }
        if winners_digest.is_some() {
            self.persist_state.winners = winners_digest;
        }
        if observed_changed {
            self.persist_state.observed_structural = observed_structural;
            self.persist_state.observed_full = observed_full;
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
        if let Err(err) = message.context.write_snapshot(false) {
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
