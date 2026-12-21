// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use uvr_actor::{
    Actor, ActorHandle, AskError, ConsistentCell, ConsistentReader, Flow, Intake, LatestReader,
    PublishedMapReader, ReplySender, SpawnError, spawn,
};
use uvr_gfx_core::{
    ContentDigest, GfxError, PipelineCacheStats, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle, ResolvedPipeline, SubmissionTicket,
};

use crate::cache::{
    CacheInsertOutcome, CacheLookupOutcome, FrameBoundaryOutcome, LibraryKind, PipelineCacheKind,
    PipelineMetadata, PublishedPipeline, ReadyPipelineInsert, ResolverCache, TeardownHandles,
    WorkerDrainOutcome, resolved_from_slot,
};
pub(crate) use crate::cache_types::map_actor_ask_error;
use crate::compile::{CompiledStageEntry, LiftedStageEntry};
use crate::disk_cache::WinnerRecord;
use crate::worker::WorkerDrain;

enum StageCacheMsg {
    GetLiftedStage(ContentDigest, ReplySender<Option<LiftedStageEntry>>),
    InsertLiftedStage(
        ContentDigest,
        Box<LiftedStageEntry>,
        ReplySender<LiftedStageEntry>,
    ),
    GetCompiledStage(ContentDigest, ReplySender<Option<CompiledStageEntry>>),
    InsertCompiledStage(
        ContentDigest,
        Box<CompiledStageEntry>,
        ReplySender<CompiledStageEntry>,
    ),
    GetLayout(ContentDigest, ReplySender<Option<PipelineLayoutHandle>>),
    InsertLayout(
        ContentDigest,
        PipelineLayoutHandle,
        ReplySender<Option<PipelineLayoutHandle>>,
    ),
    GetLibrary(
        LibraryKind,
        ContentDigest,
        ReplySender<Option<PipelineLibraryHandle>>,
    ),
    InsertLibrary(
        LibraryKind,
        ContentDigest,
        PipelineLibraryHandle,
        ReplySender<Result<PipelineLibraryHandle, PipelineLibraryHandle>>,
    ),
}

enum PipelineCacheMsg {
    LookupPipeline(
        PipelineCacheKind,
        ContentDigest,
        ReplySender<Option<CacheLookupOutcome>>,
    ),
    InsertPipelineReady(
        PipelineCacheKind,
        ContentDigest,
        Box<ReadyPipelineInsert>,
        ReplySender<CacheInsertOutcome>,
    ),
    RecordPipelineFailure(PipelineCacheKind, ContentDigest, GfxError, ReplySender<()>),
    MarkTier2EnqueueFailed(ContentDigest, ReplySender<()>),
    RetiringTickets(ReplySender<HashSet<SubmissionTicket>>),
    FinishFrameBoundary {
        completed_tickets: HashSet<SubmissionTicket>,
        drain: WorkerDrain,
        latest_gpu_ticket: Option<SubmissionTicket>,
        reply: ReplySender<FrameBoundaryOutcome>,
    },
    ApplyWorkerDrain(
        WorkerDrain,
        Option<SubmissionTicket>,
        ReplySender<WorkerDrainOutcome>,
    ),
    TakeRetiringPipelinesThrough(u64, ReplySender<Vec<PipelineHandle>>),
}

enum CacheMessage {
    Stage(StageCacheMsg),
    Pipeline(Box<PipelineCacheMsg>),
    ShutdownAndTakeHandles(ReplySender<TeardownHandles>),
}

struct CacheActor {
    cache: ResolverCache,
    stats: ConsistentCell<PipelineCacheStats>,
    winners: ConsistentCell<BTreeMap<ContentDigest, WinnerRecord>>,
}

impl CacheActor {
    fn publish_stats(&self) {
        let current = self.cache.stats;
        self.stats.modify(|_| (current, ()));
    }

    fn publish_winners(&self) {
        let current = self.cache.promoted_winners.clone();
        self.winners.modify(|_| (current, ()));
    }

    fn handle_stage(&mut self, message: StageCacheMsg) {
        match message {
            StageCacheMsg::GetLiftedStage(key, reply) => {
                reply.send(self.cache.lifted_stages.get(&key).cloned());
            }
            StageCacheMsg::InsertLiftedStage(key, entry, reply) => {
                if let Some(existing) = self.cache.lifted_stages.get(&key) {
                    reply.send(existing.clone());
                } else {
                    let inserted = *entry;
                    self.cache.lifted_stages.extend([(key, inserted.clone())]);
                    reply.send(inserted);
                }
            }
            StageCacheMsg::GetCompiledStage(key, reply) => {
                reply.send(self.cache.compiled_stages.get(&key).cloned());
            }
            StageCacheMsg::InsertCompiledStage(key, entry, reply) => {
                if let Some(existing) = self.cache.compiled_stages.get(&key) {
                    reply.send(existing.clone());
                } else {
                    let inserted = *entry;
                    self.cache.compiled_stages.extend([(key, inserted.clone())]);
                    reply.send(inserted);
                }
            }
            StageCacheMsg::GetLayout(key, reply) => {
                reply.send(self.cache.layouts.get(&key).copied());
            }
            StageCacheMsg::InsertLayout(key, handle, reply) => {
                if let Some(&existing) = self.cache.layouts.get(&key) {
                    reply.send(Some(existing));
                } else {
                    self.cache.layouts.extend([(key, handle)]);
                    reply.send(None);
                }
            }
            StageCacheMsg::GetLibrary(kind, key, reply) => {
                reply.send(self.cache.lookup_library(kind, key));
            }
            StageCacheMsg::InsertLibrary(kind, key, handle, reply) => {
                let result = self.cache.insert_library(kind, key, handle);
                if result.is_ok() {
                    self.publish_stats();
                }
                reply.send(result);
            }
        }
    }

    fn handle_pipeline(&mut self, message: PipelineCacheMsg) {
        match message {
            PipelineCacheMsg::LookupPipeline(kind, key, reply) => {
                let outcome = self.cache.lookup_pipeline(kind, key);
                if outcome.is_some() {
                    self.publish_stats();
                }
                reply.send(outcome);
            }
            PipelineCacheMsg::InsertPipelineReady(kind, key, insert, reply) => {
                let outcome = self.cache.insert_pipeline_ready(kind, key, *insert);
                self.publish_stats();
                reply.send(outcome);
            }
            PipelineCacheMsg::RecordPipelineFailure(kind, key, err, reply) => {
                self.cache.record_pipeline_failure(kind, key, err);
                reply.send(());
            }
            PipelineCacheMsg::MarkTier2EnqueueFailed(key, reply) => {
                self.cache.mark_tier2_enqueue_failed(key);
                self.publish_stats();
                reply.send(());
            }
            PipelineCacheMsg::RetiringTickets(reply) => {
                let tickets = self
                    .cache
                    .retiring_pipelines
                    .iter()
                    .filter_map(|entry| entry.retire_after)
                    .collect();
                reply.send(tickets);
            }
            PipelineCacheMsg::FinishFrameBoundary {
                completed_tickets,
                drain,
                latest_gpu_ticket,
                reply,
            } => {
                let ready_retired = self.cache.drain_completed_retirements(&completed_tickets);
                let (completed_swaps, discarded) =
                    self.cache.apply_worker_drain(drain, latest_gpu_ticket);
                if completed_swaps > 0 {
                    self.publish_winners();
                }
                self.publish_stats();
                reply.send(FrameBoundaryOutcome {
                    ready_retired,
                    completed_swaps,
                    discarded,
                    queued_tier2_jobs: self.cache.stats.tier2_pending,
                });
            }
            PipelineCacheMsg::ApplyWorkerDrain(drain, retire_after, reply) => {
                let (completed_swaps, discarded) =
                    self.cache.apply_worker_drain(drain, retire_after);
                if completed_swaps > 0 {
                    self.publish_winners();
                }
                self.publish_stats();
                reply.send(WorkerDrainOutcome {
                    discarded,
                    retiring_watermark: self.cache.next_retirement_seq,
                });
            }
            PipelineCacheMsg::TakeRetiringPipelinesThrough(max_seq, reply) => {
                let handles = self.cache.take_retiring_pipelines_through(max_seq);
                reply.send(handles);
            }
        }
    }
}

impl Actor for CacheActor {
    type Message = CacheMessage;

    fn handle(&mut self, message: Self::Message) -> Flow {
        match message {
            CacheMessage::Stage(msg) => self.handle_stage(msg),
            CacheMessage::Pipeline(msg) => self.handle_pipeline(*msg),
            CacheMessage::ShutdownAndTakeHandles(reply) => {
                reply.send(self.cache.take_teardown_handles());
                return Flow::Stop;
            }
        }
        Flow::Continue
    }
}

pub struct CacheStore {
    handle: ActorHandle<CacheMessage>,
    published_pipelines: PublishedMapReader<(PipelineCacheKind, ContentDigest), PublishedPipeline>,
    pipeline_meta: PublishedMapReader<PipelineHandle, PipelineMetadata>,
    stats: ConsistentReader<PipelineCacheStats>,
    winners: ConsistentReader<BTreeMap<ContentDigest, WinnerRecord>>,
    fast_cache_hits: AtomicU64,
    disk_cache_saved_bytes: LatestReader<u64>,
}

impl CacheStore {
    pub fn spawn(
        cache: ResolverCache,
        disk_cache_saved_bytes: LatestReader<u64>,
    ) -> Result<Self, SpawnError> {
        let published_pipelines = cache.published_pipelines.reader();
        let pipeline_meta = cache.pipeline_meta.reader();
        let stats_cell = ConsistentCell::new(cache.stats);
        let winners_cell = ConsistentCell::new(cache.promoted_winners.clone());
        let stats = stats_cell.reader();
        let winners = winners_cell.reader();
        let actor = CacheActor {
            cache,
            stats: stats_cell,
            winners: winners_cell,
        };
        let handle = spawn("uvr-shader-cache", Intake::unbounded(), actor)?;
        Ok(Self {
            handle,
            published_pipelines,
            pipeline_meta,
            stats,
            winners,
            fast_cache_hits: AtomicU64::new(0),
            disk_cache_saved_bytes,
        })
    }

    #[must_use]
    pub fn lookup_published_pipeline(
        &self,
        kind: PipelineCacheKind,
        key: ContentDigest,
    ) -> Option<Result<ResolvedPipeline, GfxError>> {
        let entry = self.published_pipelines.get(&(kind, key))?;
        match entry.as_ref() {
            PublishedPipeline::Ready { handle, tier } => {
                if self.fast_cache_hits.fetch_add(1, Ordering::Release) == u64::MAX {
                    eprintln!("uvr-shader-tiers: fast cache hit counter wrapped");
                }
                Some(Ok(resolved_from_slot(*handle, *tier, true, false)))
            }
            PublishedPipeline::Failed(err) => Some(Err(err.clone())),
        }
    }

    #[must_use]
    pub fn pipeline_meta(&self, handle: PipelineHandle) -> Option<Arc<PipelineMetadata>> {
        self.pipeline_meta.get(&handle)
    }

    #[must_use]
    pub fn stats(&self) -> PipelineCacheStats {
        let mut stats = *self.stats.read();
        stats.cache_hits = stats
            .cache_hits
            .saturating_add(self.fast_cache_hits.load(Ordering::Acquire));
        stats.disk_cache_saved_bytes = *self.disk_cache_saved_bytes.load();
        stats
    }

    #[must_use]
    pub fn winners_reader(&self) -> ConsistentReader<BTreeMap<ContentDigest, WinnerRecord>> {
        self.winners.clone()
    }

    fn ask_stage<R, F>(&self, build: F) -> Result<R, AskError>
    where
        F: FnOnce(ReplySender<R>) -> StageCacheMsg,
        R: Send + 'static,
    {
        self.handle.ask(|reply| CacheMessage::Stage(build(reply)))
    }

    fn ask_pipeline<R, F>(&self, build: F) -> Result<R, AskError>
    where
        F: FnOnce(ReplySender<R>) -> PipelineCacheMsg,
        R: Send + 'static,
    {
        self.handle
            .ask(|reply| CacheMessage::Pipeline(Box::new(build(reply))))
    }

    pub fn get_lifted_stage(
        &self,
        key: ContentDigest,
    ) -> Result<Option<LiftedStageEntry>, AskError> {
        self.ask_stage(|reply| StageCacheMsg::GetLiftedStage(key, reply))
    }

    pub fn insert_lifted_stage(
        &self,
        key: ContentDigest,
        entry: LiftedStageEntry,
    ) -> Result<LiftedStageEntry, AskError> {
        self.ask_stage(|reply| StageCacheMsg::InsertLiftedStage(key, Box::new(entry), reply))
    }

    pub fn get_compiled_stage(
        &self,
        key: ContentDigest,
    ) -> Result<Option<CompiledStageEntry>, AskError> {
        self.ask_stage(|reply| StageCacheMsg::GetCompiledStage(key, reply))
    }

    pub fn insert_compiled_stage(
        &self,
        key: ContentDigest,
        entry: CompiledStageEntry,
    ) -> Result<CompiledStageEntry, AskError> {
        self.ask_stage(|reply| StageCacheMsg::InsertCompiledStage(key, Box::new(entry), reply))
    }

    pub fn get_layout(&self, key: ContentDigest) -> Result<Option<PipelineLayoutHandle>, AskError> {
        self.ask_stage(|reply| StageCacheMsg::GetLayout(key, reply))
    }

    pub fn insert_layout(
        &self,
        key: ContentDigest,
        handle: PipelineLayoutHandle,
    ) -> Result<Option<PipelineLayoutHandle>, AskError> {
        self.ask_stage(|reply| StageCacheMsg::InsertLayout(key, handle, reply))
    }

    pub fn get_library(
        &self,
        kind: LibraryKind,
        key: ContentDigest,
    ) -> Result<Option<PipelineLibraryHandle>, AskError> {
        self.ask_stage(|reply| StageCacheMsg::GetLibrary(kind, key, reply))
    }

    pub fn insert_library(
        &self,
        kind: LibraryKind,
        key: ContentDigest,
        handle: PipelineLibraryHandle,
    ) -> Result<Result<PipelineLibraryHandle, PipelineLibraryHandle>, AskError> {
        self.ask_stage(|reply| StageCacheMsg::InsertLibrary(kind, key, handle, reply))
    }

    pub fn lookup_pipeline(
        &self,
        kind: PipelineCacheKind,
        key: ContentDigest,
    ) -> Result<Option<CacheLookupOutcome>, AskError> {
        self.ask_pipeline(|reply| PipelineCacheMsg::LookupPipeline(kind, key, reply))
    }

    pub fn insert_pipeline_ready(
        &self,
        kind: PipelineCacheKind,
        key: ContentDigest,
        insert: ReadyPipelineInsert,
    ) -> Result<CacheInsertOutcome, AskError> {
        self.ask_pipeline(|reply| {
            PipelineCacheMsg::InsertPipelineReady(kind, key, Box::new(insert), reply)
        })
    }

    pub fn record_pipeline_failure(
        &self,
        kind: PipelineCacheKind,
        key: ContentDigest,
        err: GfxError,
    ) -> Result<(), AskError> {
        self.ask_pipeline(|reply| PipelineCacheMsg::RecordPipelineFailure(kind, key, err, reply))
    }

    pub fn mark_tier2_enqueue_failed(&self, key: ContentDigest) -> Result<(), AskError> {
        self.ask_pipeline(|reply| PipelineCacheMsg::MarkTier2EnqueueFailed(key, reply))
    }

    pub fn retiring_tickets(&self) -> Result<HashSet<SubmissionTicket>, AskError> {
        self.ask_pipeline(PipelineCacheMsg::RetiringTickets)
    }

    pub fn finish_frame_boundary(
        &self,
        completed_tickets: HashSet<SubmissionTicket>,
        drain: WorkerDrain,
        latest_gpu_ticket: Option<SubmissionTicket>,
    ) -> Result<FrameBoundaryOutcome, AskError> {
        self.ask_pipeline(|reply| PipelineCacheMsg::FinishFrameBoundary {
            completed_tickets,
            drain,
            latest_gpu_ticket,
            reply,
        })
    }

    pub fn apply_worker_drain(
        &self,
        drain: WorkerDrain,
        retire_after: Option<SubmissionTicket>,
    ) -> Result<WorkerDrainOutcome, AskError> {
        self.ask_pipeline(|reply| PipelineCacheMsg::ApplyWorkerDrain(drain, retire_after, reply))
    }

    pub fn take_retiring_pipelines_through(
        &self,
        max_seq: u64,
    ) -> Result<Vec<PipelineHandle>, AskError> {
        self.ask_pipeline(|reply| PipelineCacheMsg::TakeRetiringPipelinesThrough(max_seq, reply))
    }

    pub fn shutdown_and_take_handles(&self) -> Result<TeardownHandles, AskError> {
        let result = self.handle.ask(CacheMessage::ShutdownAndTakeHandles);
        if let Err(err) = self.handle.wait_stopped() {
            eprintln!("uvr-shader-tiers: failed waiting for cache actor shutdown: {err}");
        }
        result
    }
}
