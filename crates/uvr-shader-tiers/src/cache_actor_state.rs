// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};
use std::mem;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use uvr_actor::{Actor, ConsistentCell, Flow, ReplySender};
use uvr_gfx_core::{
    ContentDigest, GfxError, GraphicsDevice, PipelineCacheStats, PipelineHandle,
    PipelineLayoutHandle, PipelineLibraryHandle, PipelineTimestampSample, SubmissionTicket,
};
use uvr_shader_core::ResourceBinding;

use crate::cache::{
    CacheInsertOutcome, CacheLookupOutcome, FrameBoundaryOutcome, LibraryKind, PipelineCacheKind,
    ReadyPipelineInsert, ResolverCache, TeardownHandles, WorkerDrainOutcome,
};
use crate::cache_types::ObservedPipelineInput;
use crate::compile::{CompiledStageEntry, LiftedStageEntry};
use crate::cost_model::Tier2Key;
use crate::disk_cache::WinnerRecord;
use crate::gpl_link::{GplFastLinkProbe, can_fast_link_cached_gpl_in_cache};
use crate::observed_cache::ObservedPipelineMap;
use crate::stage_cache::{PersistedCompiledVariant, StageArtifact, insert_pending_stage_artifact};
use crate::worker::WorkerDrain;

pub(crate) struct SeededStageArtifact {
    pub(crate) pre_bindings: Vec<(ContentDigest, Arc<[ResourceBinding]>)>,
    pub(crate) compiled_variants: Vec<(ContentDigest, Arc<CompiledStageEntry>)>,
}

impl SeededStageArtifact {
    pub(crate) fn from_parts(
        pre_remap_bindings: Vec<(ContentDigest, Vec<ResourceBinding>)>,
        compiled_variants: Vec<PersistedCompiledVariant>,
    ) -> Self {
        Self {
            pre_bindings: pre_remap_bindings
                .into_iter()
                .map(|(key, bindings)| (key, Arc::from(bindings)))
                .collect(),
            compiled_variants: compiled_variants
                .into_iter()
                .map(|variant| (variant.emitted_key, Arc::new(variant.entry)))
                .collect(),
        }
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.pre_bindings.is_empty() && self.compiled_variants.is_empty()
    }
}

pub(crate) struct SeededStageArtifactReply {
    pub(crate) pre_bindings: Option<Arc<[ResourceBinding]>>,
    pub(crate) compiled: Option<Arc<CompiledStageEntry>>,
}

pub(crate) enum StageCacheMsg {
    GetLiftedStage(ContentDigest, ReplySender<Option<Arc<LiftedStageEntry>>>),
    InsertLiftedStage(
        ContentDigest,
        Arc<LiftedStageEntry>,
        ReplySender<Arc<LiftedStageEntry>>,
    ),
    GetStagePreBindings(ContentDigest, ReplySender<Option<Arc<[ResourceBinding]>>>),
    InsertStagePreBindings(
        ContentDigest,
        Arc<[ResourceBinding]>,
        ReplySender<Arc<[ResourceBinding]>>,
    ),
    GetCompiledStage(ContentDigest, ReplySender<Option<Arc<CompiledStageEntry>>>),
    InsertCompiledStage(
        ContentDigest,
        Arc<CompiledStageEntry>,
        ReplySender<Arc<CompiledStageEntry>>,
    ),
    InsertStageArtifactBatch {
        batch: SeededStageArtifact,
        wanted_stage_key: Option<ContentDigest>,
        wanted_emitted_key: Option<ContentDigest>,
        reply: ReplySender<SeededStageArtifactReply>,
    },
    RecordPendingStage(Arc<StageArtifact>),
    TakePendingStages(ReplySender<BTreeMap<ContentDigest, Arc<StageArtifact>>>),
    RestorePendingStages(BTreeMap<ContentDigest, Arc<StageArtifact>>),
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
    CanFastLinkGpl(Box<GplFastLinkProbe>, ReplySender<Result<bool, GfxError>>),
}

pub(crate) enum PipelineCacheMsg {
    HasPipeline(PipelineCacheKind, ContentDigest, ReplySender<bool>),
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
    RecordObserved(PipelineCacheKind, ContentDigest, Box<ObservedPipelineInput>),
    PruneObservedPipeline(PipelineCacheKind, ContentDigest),
    SnapshotObserved(ReplySender<ObservedPipelineMap>),
    RecordPipelineFailure(PipelineCacheKind, ContentDigest, GfxError, ReplySender<()>),
    MarkTier2EnqueueFailed(Tier2Key, ReplySender<()>),
    RetiringTickets(ReplySender<HashSet<SubmissionTicket>>),
    FinishFrameBoundary {
        frame_index: u64,
        completed_tickets: HashSet<SubmissionTicket>,
        drain: WorkerDrain,
        device_timings: Vec<PipelineTimestampSample>,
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

pub(crate) enum CacheMessage {
    Stage(StageCacheMsg),
    Pipeline(Box<PipelineCacheMsg>),
    ShutdownAndTakeHandles(ReplySender<TeardownHandles>),
}

pub(crate) struct CacheActor {
    pub(crate) device: Arc<dyn GraphicsDevice>,
    pub(crate) timestamps_enabled: bool,
    pub(crate) cache: ResolverCache,
    pub(crate) stats: ConsistentCell<PipelineCacheStats>,
    pub(crate) winners: ConsistentCell<BTreeMap<ContentDigest, WinnerRecord>>,
    pub(crate) pending_stages: BTreeMap<ContentDigest, Arc<StageArtifact>>,
    pub(crate) has_pending_stages: Arc<AtomicBool>,
    pub(crate) has_retiring_pipelines: Arc<AtomicBool>,
    pub(crate) has_active_evaluations: Arc<AtomicBool>,
    pub(crate) needs_timing_samples: Arc<AtomicBool>,
}

impl CacheActor {
    fn sync_timestamp_collection(&mut self) {
        let desired =
            self.cache.cost_model.supports_timestamps() && self.cache.needs_timing_samples();
        if self.timestamps_enabled != desired {
            match self.device.set_pipeline_timestamps_enabled(desired) {
                Ok(()) => self.timestamps_enabled = desired,
                Err(err) => {
                    eprintln!(
                        "uvr-shader-tiers: failed toggling pipeline timestamps ({desired}): {err}"
                    );
                }
            }
        }
    }

    fn disable_timestamps(&mut self) {
        if self.timestamps_enabled {
            match self.device.set_pipeline_timestamps_enabled(false) {
                Ok(()) => self.timestamps_enabled = false,
                Err(err) => {
                    eprintln!(
                        "uvr-shader-tiers: failed disabling pipeline timestamps on teardown: {err}"
                    );
                }
            }
        }
    }

    fn publish_activity_flags(&mut self) {
        self.has_retiring_pipelines
            .store(!self.cache.retiring_pipelines.is_empty(), Ordering::Release);
        self.has_active_evaluations
            .store(self.cache.has_active_tier2_evaluations(), Ordering::Release);
        self.needs_timing_samples
            .store(self.cache.needs_timing_samples(), Ordering::Release);
        self.sync_timestamp_collection();
    }
    fn publish_stats(&self) {
        let current = self.cache.stats;
        self.stats.modify(|_| (current, ()));
    }

    fn publish_winners(&self) {
        let current = self.cache.promoted_winners.clone();
        self.winners.modify(|_| (current, ()));
    }

    fn insert_arc_entry<T: ?Sized>(
        map: &mut BTreeMap<ContentDigest, Arc<T>>,
        key: ContentDigest,
        value: Arc<T>,
    ) -> Arc<T> {
        if let Some(existing) = map.get(&key) {
            Arc::clone(existing)
        } else {
            map.extend([(key, Arc::clone(&value))]);
            value
        }
    }

    fn seed_stage_artifact_batch(
        &mut self,
        batch: SeededStageArtifact,
        wanted_stage_key: Option<ContentDigest>,
        wanted_emitted_key: Option<ContentDigest>,
    ) -> SeededStageArtifactReply {
        for (key, bindings) in batch.pre_bindings {
            if !self.cache.stage_pre_bindings.contains_key(&key) {
                self.cache.stage_pre_bindings.extend([(key, bindings)]);
            }
        }
        for (key, entry) in batch.compiled_variants {
            if !self.cache.compiled_stages.contains_key(&key) {
                self.cache.compiled_stages.extend([(key, entry)]);
            }
        }
        SeededStageArtifactReply {
            pre_bindings: wanted_stage_key
                .and_then(|key| self.cache.stage_pre_bindings.get(&key).map(Arc::clone)),
            compiled: wanted_emitted_key
                .and_then(|key| self.cache.compiled_stages.get(&key).map(Arc::clone)),
        }
    }

    fn handle_stage(&mut self, message: StageCacheMsg) {
        match message {
            StageCacheMsg::GetLiftedStage(key, reply) => {
                reply.send(self.cache.lifted_stages.get(&key).map(Arc::clone));
            }
            StageCacheMsg::InsertLiftedStage(key, entry, reply) => {
                reply.send(Self::insert_arc_entry(
                    &mut self.cache.lifted_stages,
                    key,
                    entry,
                ));
            }
            StageCacheMsg::GetStagePreBindings(key, reply) => {
                reply.send(self.cache.stage_pre_bindings.get(&key).map(Arc::clone));
            }
            StageCacheMsg::InsertStagePreBindings(key, bindings, reply) => {
                reply.send(Self::insert_arc_entry(
                    &mut self.cache.stage_pre_bindings,
                    key,
                    bindings,
                ));
            }
            StageCacheMsg::GetCompiledStage(key, reply) => {
                reply.send(self.cache.compiled_stages.get(&key).map(Arc::clone));
            }
            StageCacheMsg::InsertCompiledStage(key, entry, reply) => {
                reply.send(Self::insert_arc_entry(
                    &mut self.cache.compiled_stages,
                    key,
                    entry,
                ));
            }
            StageCacheMsg::InsertStageArtifactBatch {
                batch,
                wanted_stage_key,
                wanted_emitted_key,
                reply,
            } => {
                reply.send(self.seed_stage_artifact_batch(
                    batch,
                    wanted_stage_key,
                    wanted_emitted_key,
                ));
            }
            StageCacheMsg::RecordPendingStage(artifact) => {
                insert_pending_stage_artifact(&mut self.pending_stages, artifact);
                self.has_pending_stages.store(true, Ordering::Release);
            }
            StageCacheMsg::TakePendingStages(reply) => {
                let taken = mem::take(&mut self.pending_stages);
                self.has_pending_stages.store(false, Ordering::Release);
                reply.send(taken);
            }
            StageCacheMsg::RestorePendingStages(stages) => {
                for (_, artifact) in stages {
                    insert_pending_stage_artifact(&mut self.pending_stages, artifact);
                }
                if !self.pending_stages.is_empty() {
                    self.has_pending_stages.store(true, Ordering::Release);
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
            StageCacheMsg::CanFastLinkGpl(probe, reply) => {
                reply.send(can_fast_link_cached_gpl_in_cache(&self.cache, &probe));
            }
        }
    }

    fn handle_pipeline(&mut self, message: PipelineCacheMsg) {
        match message {
            PipelineCacheMsg::HasPipeline(kind, key, reply) => {
                reply.send(self.cache.has_ready_pipeline(kind, key));
            }
            PipelineCacheMsg::LookupPipeline(kind, key, reply) => {
                let outcome = self.cache.lookup_pipeline(kind, key);
                if outcome.is_some() {
                    self.publish_activity_flags();
                    self.publish_stats();
                }
                reply.send(outcome);
            }
            PipelineCacheMsg::InsertPipelineReady(kind, key, insert, reply) => {
                let outcome = self.cache.insert_pipeline_ready(kind, key, *insert);
                self.publish_activity_flags();
                self.publish_stats();
                reply.send(outcome);
            }
            PipelineCacheMsg::RecordObserved(kind, key, obs) => {
                self.cache.record_observed_pipeline(kind, key, &obs);
            }
            PipelineCacheMsg::PruneObservedPipeline(kind, key) => {
                if self.cache.prune_observed_pipeline(kind, key) {
                    eprintln!("uvr-shader-tiers: pruned dead observed pipeline {key}");
                }
            }
            PipelineCacheMsg::SnapshotObserved(reply) => {
                reply.send(self.cache.snapshot_observed_pipelines());
            }
            PipelineCacheMsg::RecordPipelineFailure(kind, key, err, reply) => {
                self.cache.record_pipeline_failure(kind, key, err);
                reply.send(());
            }
            PipelineCacheMsg::MarkTier2EnqueueFailed(key, reply) => {
                self.cache.mark_tier2_enqueue_failed(key);
                self.publish_activity_flags();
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
                frame_index,
                completed_tickets,
                drain,
                device_timings,
                latest_gpu_ticket,
                reply,
            } => {
                self.cache.set_frame_index(frame_index);
                let ready_retired = self.cache.drain_completed_retirements(&completed_tickets);
                let mut timing_outcome = self
                    .cache
                    .ingest_pipeline_timings(&device_timings, latest_gpu_ticket);
                self.cache
                    .expire_abandoned_trials(latest_gpu_ticket, &mut timing_outcome);
                let (drain_swaps, discarded, drain_winners) =
                    self.cache.apply_worker_drain(drain, latest_gpu_ticket);
                if drain_winners || timing_outcome.winners_updated {
                    self.publish_winners();
                }
                self.publish_activity_flags();
                self.publish_stats();
                reply.send(FrameBoundaryOutcome {
                    ready_retired,
                    completed_swaps: drain_swaps.saturating_add(timing_outcome.rollback_swaps),
                    discarded,
                    queued_tier2_jobs: self.cache.stats.tier2_pending,
                    followup_tier2_jobs: timing_outcome.followup_jobs,
                });
            }
            PipelineCacheMsg::ApplyWorkerDrain(drain, retire_after, reply) => {
                let (_, discarded, winners_updated) =
                    self.cache.apply_worker_drain(drain, retire_after);
                if winners_updated {
                    self.publish_winners();
                }
                self.publish_activity_flags();
                self.publish_stats();
                reply.send(WorkerDrainOutcome {
                    discarded,
                    retiring_watermark: self.cache.next_retirement_seq,
                });
            }
            PipelineCacheMsg::TakeRetiringPipelinesThrough(max_seq, reply) => {
                let handles = self.cache.take_retiring_pipelines_through(max_seq);
                self.publish_activity_flags();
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
                self.disable_timestamps();
                reply.send(self.cache.take_teardown_handles());
                return Flow::Stop;
            }
        }
        Flow::Continue
    }
}

impl Drop for CacheActor {
    fn drop(&mut self) {
        self.disable_timestamps();
    }
}
