// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};

use uvr_actor::{Actor, ConsistentCell, Flow, ReplySender};
use uvr_gfx_core::{
    ContentDigest, GfxError, PipelineCacheStats, PipelineHandle, PipelineLayoutHandle,
    PipelineLibraryHandle, SubmissionTicket,
};

use crate::cache::{
    CacheInsertOutcome, CacheLookupOutcome, FrameBoundaryOutcome, LibraryKind, PipelineCacheKind,
    ReadyPipelineInsert, ResolverCache, TeardownHandles, WorkerDrainOutcome,
};
use crate::cache_types::ObservedPipelineInput;
use crate::compile::{CompiledStageEntry, LiftedStageEntry};
use crate::disk_cache::WinnerRecord;
use crate::observed_cache::{ObservedPipelineMap, record_observed_entry};
use crate::worker::WorkerDrain;

pub(crate) enum StageCacheMsg {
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

pub(crate) enum PipelineCacheMsg {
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

pub(crate) enum CacheMessage {
    Stage(StageCacheMsg),
    Pipeline(Box<PipelineCacheMsg>),
    ShutdownAndTakeHandles(ReplySender<TeardownHandles>),
}

pub(crate) struct CacheActor {
    pub(crate) cache: ResolverCache,
    pub(crate) stats: ConsistentCell<PipelineCacheStats>,
    pub(crate) winners: ConsistentCell<BTreeMap<ContentDigest, WinnerRecord>>,
    pub(crate) observed: ConsistentCell<ObservedPipelineMap>,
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

    fn publish_observed(&self) {
        let current = self.cache.observed_pipelines.clone();
        self.observed.modify(|_| (current, ()));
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
                    self.publish_observed();
                }
                reply.send(outcome);
            }
            PipelineCacheMsg::InsertPipelineReady(kind, key, insert, reply) => {
                let has_observed = insert.observed.is_some();
                let outcome = self.cache.insert_pipeline_ready(kind, key, *insert);
                if has_observed {
                    self.publish_observed();
                }
                self.publish_stats();
                reply.send(outcome);
            }
            PipelineCacheMsg::RecordObserved(kind, key, obs) => {
                record_observed_entry(
                    &mut self.cache.observed_pipelines,
                    &mut self.cache.next_observed_ordinal,
                    kind,
                    key,
                    &obs.desc,
                    obs.variant.as_ref(),
                    &obs.stage_digests,
                );
                self.publish_observed();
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
