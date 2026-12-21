// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use uvr_actor::{
    ActorHandle, AskError, ConsistentCell, ConsistentReader, Intake, LatestReader, PublishedMap,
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
use crate::cache_actor_state::{CacheActor, CacheMessage, PipelineCacheMsg, StageCacheMsg};
pub(crate) use crate::cache_types::map_actor_ask_error;
use crate::cache_types::{AsyncGraphicsPendingGuard, ObservedPipelineInput};
use crate::compile::{CompiledStageEntry, LiftedStageEntry};
use crate::disk_cache::WinnerRecord;
use crate::gpl_link::GplFastLinkProbe;
use crate::observed_cache::ObservedPipelineMap;
use crate::stage_cache::StageArtifact;
use crate::worker::WorkerDrain;

pub struct PublishedLookup {
    pub result: Result<ResolvedPipeline, GfxError>,
    pub needs_observation: bool,
}

pub struct CacheStore {
    handle: ActorHandle<CacheMessage>,
    published_pipelines: PublishedMapReader<(PipelineCacheKind, ContentDigest), PublishedPipeline>,
    pending_async_graphics: PublishedMap<ContentDigest, u64>,
    pipeline_meta: PublishedMapReader<PipelineHandle, PipelineMetadata>,
    stats: ConsistentReader<PipelineCacheStats>,
    winners: ConsistentReader<BTreeMap<ContentDigest, WinnerRecord>>,
    has_pending_stages: Arc<AtomicBool>,
    has_retiring_pipelines: Arc<AtomicBool>,
    fast_cache_hits: AtomicU64,
    fast_prewarm_hits: AtomicU64,
    prewarm_completed: AtomicU64,
    async_graphics_completed: AtomicU64,
    async_graphics_failed: AtomicU64,
    async_graphics_cancelled: AtomicU64,
    async_graphics_deferred_draws: AtomicU64,
    async_graphics_total_latency_us: AtomicU64,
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
        let has_pending_stages = Arc::new(AtomicBool::new(false));
        let has_retiring_pipelines = Arc::new(AtomicBool::new(false));
        let actor = CacheActor {
            cache,
            stats: stats_cell,
            winners: winners_cell,
            pending_stages: BTreeMap::new(),
            has_pending_stages: Arc::clone(&has_pending_stages),
            has_retiring_pipelines: Arc::clone(&has_retiring_pipelines),
        };
        let handle = spawn("uvr-shader-cache", Intake::unbounded(), actor)?;
        Ok(Self {
            handle,
            published_pipelines,
            pending_async_graphics: PublishedMap::new(),
            pipeline_meta,
            stats,
            winners,
            has_pending_stages,
            has_retiring_pipelines,
            fast_cache_hits: AtomicU64::new(0),
            fast_prewarm_hits: AtomicU64::new(0),
            prewarm_completed: AtomicU64::new(0),
            async_graphics_completed: AtomicU64::new(0),
            async_graphics_failed: AtomicU64::new(0),
            async_graphics_cancelled: AtomicU64::new(0),
            async_graphics_deferred_draws: AtomicU64::new(0),
            async_graphics_total_latency_us: AtomicU64::new(0),
            disk_cache_saved_bytes,
        })
    }

    #[must_use]
    pub fn is_async_graphics_pending(&self, key: ContentDigest) -> bool {
        self.pending_async_graphics.get(&key).is_some()
    }

    #[must_use]
    pub fn acquire_async_graphics_pending(&self, key: ContentDigest) -> AsyncGraphicsPendingGuard {
        AsyncGraphicsPendingGuard::acquire(&self.pending_async_graphics, key)
    }

    #[must_use]
    pub fn has_published_pipeline(&self, kind: PipelineCacheKind, key: ContentDigest) -> bool {
        self.published_pipelines.get(&(kind, key)).is_some()
    }

    pub fn has_pipeline(
        &self,
        kind: PipelineCacheKind,
        key: ContentDigest,
    ) -> Result<bool, AskError> {
        if let Some(entry) = self.published_pipelines.get(&(kind, key)) {
            return Ok(matches!(entry.as_ref(), PublishedPipeline::Ready { .. }));
        }
        self.ask_pipeline(|reply| PipelineCacheMsg::HasPipeline(kind, key, reply))
    }

    #[must_use]
    pub fn lookup_published_pipeline(
        &self,
        kind: PipelineCacheKind,
        key: ContentDigest,
    ) -> Option<PublishedLookup> {
        let entry = self.published_pipelines.get(&(kind, key))?;
        match entry.as_ref() {
            PublishedPipeline::Ready {
                handle,
                tier,
                driver_cache_hit,
                prewarmed_unclaimed,
                async_unclaimed,
                needs_observation,
                fast_hits,
            } => {
                let first_async_claim = async_unclaimed.swap(false, Ordering::AcqRel);
                if !first_async_claim
                    && self.fast_cache_hits.fetch_add(1, Ordering::Release) == u64::MAX
                {
                    eprintln!("uvr-shader-tiers: fast cache hit counter wrapped");
                }
                if fast_hits.fetch_add(1, Ordering::Release) == u64::MAX {
                    eprintln!("uvr-shader-tiers: fast pipeline hit counter wrapped");
                }
                if prewarmed_unclaimed.swap(false, Ordering::AcqRel)
                    && self.fast_prewarm_hits.fetch_add(1, Ordering::Release) == u64::MAX
                {
                    eprintln!("uvr-shader-tiers: fast prewarm hit counter wrapped");
                }
                let needs_obs = needs_observation.swap(false, Ordering::AcqRel);
                Some(PublishedLookup {
                    result: Ok(resolved_from_slot(
                        *handle,
                        *tier,
                        !first_async_claim,
                        first_async_claim && *driver_cache_hit,
                    )),
                    needs_observation: needs_obs,
                })
            }
            PublishedPipeline::Failed(err) => Some(PublishedLookup {
                result: Err(err.clone()),
                needs_observation: false,
            }),
        }
    }

    pub fn record_prewarm_completed(&self) {
        if self.prewarm_completed.fetch_add(1, Ordering::Release) == u64::MAX {
            eprintln!("uvr-shader-tiers: prewarm completed counter wrapped");
        }
    }

    pub fn record_async_graphics_completed(&self, latency_us: u64) {
        if self
            .async_graphics_completed
            .fetch_add(1, Ordering::Release)
            == u64::MAX
        {
            eprintln!("uvr-shader-tiers: async graphics completed counter wrapped");
        }
        let prev = self
            .async_graphics_total_latency_us
            .fetch_add(latency_us, Ordering::Release);
        if prev > u64::MAX.saturating_sub(latency_us) {
            self.async_graphics_total_latency_us
                .store(u64::MAX, Ordering::Release);
        }
    }

    pub fn record_async_graphics_failed(&self) {
        if self.async_graphics_failed.fetch_add(1, Ordering::Release) == u64::MAX {
            eprintln!("uvr-shader-tiers: async graphics failed counter wrapped");
        }
    }

    pub fn record_async_graphics_cancelled(&self) {
        if self
            .async_graphics_cancelled
            .fetch_add(1, Ordering::Release)
            == u64::MAX
        {
            eprintln!("uvr-shader-tiers: async graphics cancelled counter wrapped");
        }
    }

    pub fn record_async_graphics_deferred_draw(&self) {
        if self
            .async_graphics_deferred_draws
            .fetch_add(1, Ordering::Release)
            == u64::MAX
        {
            eprintln!("uvr-shader-tiers: async graphics deferred draws counter wrapped");
        }
    }

    pub fn record_observed_pipeline(
        &self,
        kind: PipelineCacheKind,
        key: ContentDigest,
        observed: ObservedPipelineInput,
    ) {
        let msg = CacheMessage::Pipeline(Box::new(PipelineCacheMsg::RecordObserved(
            kind,
            key,
            Box::new(observed),
        )));
        if let Err(err) = self.handle.tell(msg) {
            eprintln!("uvr-shader-tiers: failed recording observed pipeline {key}: {err}");
        }
    }

    pub fn prune_observed_pipeline(&self, kind: PipelineCacheKind, key: ContentDigest) {
        let msg =
            CacheMessage::Pipeline(Box::new(PipelineCacheMsg::PruneObservedPipeline(kind, key)));
        if let Err(err) = self.handle.tell(msg) {
            eprintln!("uvr-shader-tiers: failed pruning observed pipeline {key}: {err}");
        }
    }

    pub fn snapshot_observed_pipelines(&self) -> Result<ObservedPipelineMap, AskError> {
        self.ask_pipeline(PipelineCacheMsg::SnapshotObserved)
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
        stats.prewarm_completed = stats
            .prewarm_completed
            .saturating_add(self.prewarm_completed.load(Ordering::Acquire));
        stats.prewarm_hits = stats
            .prewarm_hits
            .saturating_add(self.fast_prewarm_hits.load(Ordering::Acquire));
        stats.async_graphics_completed = stats
            .async_graphics_completed
            .saturating_add(self.async_graphics_completed.load(Ordering::Acquire));
        stats.async_graphics_failed = stats
            .async_graphics_failed
            .saturating_add(self.async_graphics_failed.load(Ordering::Acquire));
        stats.async_graphics_cancelled = stats
            .async_graphics_cancelled
            .saturating_add(self.async_graphics_cancelled.load(Ordering::Acquire));
        stats.async_graphics_deferred_draws = stats
            .async_graphics_deferred_draws
            .saturating_add(self.async_graphics_deferred_draws.load(Ordering::Acquire));
        stats.async_graphics_total_latency_us = stats
            .async_graphics_total_latency_us
            .saturating_add(self.async_graphics_total_latency_us.load(Ordering::Acquire));
        stats.disk_cache_saved_bytes = *self.disk_cache_saved_bytes.load();
        stats
    }

    #[must_use]
    pub fn has_pending_stage_artifacts(&self) -> bool {
        self.has_pending_stages.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn has_retiring_pipelines(&self) -> bool {
        self.has_retiring_pipelines.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn winners_reader(&self) -> ConsistentReader<BTreeMap<ContentDigest, WinnerRecord>> {
        self.winners.clone()
    }

    pub fn record_stage_artifact(&self, artifact: StageArtifact) {
        self.has_pending_stages.store(true, Ordering::Release);
        let msg = CacheMessage::Stage(StageCacheMsg::RecordPendingStage(Arc::new(artifact)));
        if let Err(err) = self.handle.tell(msg) {
            eprintln!("uvr-shader-tiers: failed recording pending stage artifact: {err}");
        }
    }

    pub fn take_pending_stage_artifacts(
        &self,
    ) -> Result<BTreeMap<ContentDigest, Arc<StageArtifact>>, AskError> {
        self.ask_stage(StageCacheMsg::TakePendingStages)
    }

    pub fn restore_pending_stage_artifacts(
        &self,
        stages: BTreeMap<ContentDigest, Arc<StageArtifact>>,
    ) {
        if stages.is_empty() {
            return;
        }
        self.has_pending_stages.store(true, Ordering::Release);
        let msg = CacheMessage::Stage(StageCacheMsg::RestorePendingStages(stages));
        if let Err(err) = self.handle.tell(msg) {
            eprintln!("uvr-shader-tiers: failed restoring pending stage artifacts: {err}");
        }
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

    pub fn insert_compiled_stages_batch(
        &self,
        entries: Vec<(ContentDigest, CompiledStageEntry)>,
        wanted: Option<ContentDigest>,
    ) -> Result<Option<CompiledStageEntry>, AskError> {
        self.ask_stage(|reply| StageCacheMsg::InsertCompiledStagesBatch(entries, wanted, reply))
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

    pub(crate) fn can_fast_link_gpl(
        &self,
        probe: GplFastLinkProbe,
    ) -> Result<Result<bool, GfxError>, AskError> {
        self.ask_stage(|reply| StageCacheMsg::CanFastLinkGpl(Box::new(probe), reply))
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
