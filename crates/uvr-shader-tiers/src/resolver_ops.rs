// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, FrameOptimizationReport, GfxError, GraphicsDevice,
    GraphicsResolveOutcome, PipelineResolver, PipelineStateDescriptor, ResolvedPipeline,
    StageBytecodeOwned, StageBytecodeRef, SubmissionTicket,
};

use crate::cache::{
    CacheInsertOutcome, PipelineCacheKind, PipelineInsertOrigin, ReadyPipelineInsert,
};
use crate::cache_actor::CacheStore;
use crate::cache_types::{
    AsyncGraphicsPendingGuard, ObservedPipelineInput, build_observed_input,
    destroy_pipeline_handles, destroy_pipelines, map_actor_ask_error,
};
use crate::gpl_build::BuiltPipeline;
use crate::gpl_link::can_fast_link_cached_gpl;
use crate::keys::graphics_pipeline_key;
use crate::prewarm::PrewarmContext;
use crate::resolver::{Tier1PipelineResolver, map_snapshot_error};
use crate::snapshot_worker::CacheSnapshotWorker;
use crate::worker::{
    CompileJob, CompileKey, CompilePriority, HeadroomRegime, Tier2Job, Tier2Submitter,
};

enum FinalizedPipeline {
    Inserted(ResolvedPipeline),
    Existing(ResolvedPipeline),
}

#[derive(Clone, Copy)]
struct FinalizeTarget<'a> {
    device: &'a dyn GraphicsDevice,
    cache: &'a CacheStore,
    snapshot_worker: Option<&'a CacheSnapshotWorker>,
    kind: PipelineCacheKind,
    pipe_key: ContentDigest,
    origin: PipelineInsertOrigin,
}

fn finalize_built_pipeline(
    target: FinalizeTarget<'_>,
    build_result: Result<BuiltPipeline, GfxError>,
    observed: Option<ObservedPipelineInput>,
    enqueue_tier2: impl FnOnce(Option<Box<Tier2Job>>),
) -> Result<FinalizedPipeline, GfxError> {
    match build_result {
        Ok(pipeline) => {
            let built_handle = pipeline.handle;
            let has_observed = observed.is_some();
            let inserted = match target.cache.insert_pipeline_ready(
                target.kind,
                target.pipe_key,
                ReadyPipelineInsert {
                    handle: built_handle,
                    tier: pipeline.tier,
                    driver_cache_hit: pipeline.driver_cache_hit,
                    compile_nanos: pipeline.compile_nanos,
                    tier2_template: pipeline.tier2_template,
                    metadata: pipeline.metadata,
                    observed,
                    origin: target.origin,
                    already_observed: false,
                },
            ) {
                Ok(outcome) => outcome,
                Err(err) => {
                    if let Err(destroy_err) = target.device.destroy_pipeline(built_handle) {
                        eprintln!(
                            "uvr-shader-tiers: failed destroying pipeline {built_handle} after cache error: {destroy_err}"
                        );
                    }
                    return Err(map_actor_ask_error("cache", err));
                }
            };
            match inserted {
                CacheInsertOutcome::Inserted {
                    resolved,
                    tier2_job,
                } => {
                    enqueue_tier2(tier2_job);
                    if has_observed
                        && let Some(worker) = target.snapshot_worker
                        && let Err(err) = worker.schedule()
                    {
                        eprintln!(
                            "uvr-shader-tiers: failed scheduling snapshot after inserting pipeline {}: {err}",
                            target.pipe_key
                        );
                    }
                    Ok(FinalizedPipeline::Inserted(resolved))
                }
                CacheInsertOutcome::Existing {
                    resolved,
                    tier2_job,
                } => {
                    if let Err(err) = target.device.destroy_pipeline(built_handle) {
                        eprintln!(
                            "uvr-shader-tiers: failed destroying duplicate pipeline {built_handle}: {err}"
                        );
                    }
                    enqueue_tier2(tier2_job);
                    Ok(FinalizedPipeline::Existing(resolved))
                }
            }
        }
        Err(err) => {
            if let Err(cache_err) =
                target
                    .cache
                    .record_pipeline_failure(target.kind, target.pipe_key, err.clone())
            {
                eprintln!(
                    "uvr-shader-tiers: failed recording pipeline failure in cache actor: {cache_err}"
                );
            }
            Err(err)
        }
    }
}

impl Tier1PipelineResolver {
    fn collect_completed_retirement_tickets(&self) -> Result<HashSet<SubmissionTicket>, GfxError> {
        let tickets_to_check = self
            .cache
            .retiring_tickets()
            .map_err(|err| map_actor_ask_error("cache", err))?;
        let mut completed = HashSet::new();
        for ticket in tickets_to_check {
            if self.device.is_ticket_completed(ticket)? {
                completed.extend([ticket]);
            }
        }
        Ok(completed)
    }

    pub(crate) fn apply_frame_boundary(
        &self,
        latest_gpu_ticket: Option<SubmissionTicket>,
        regime: HeadroomRegime,
    ) -> Result<FrameOptimizationReport, GfxError> {
        let headroom_available = matches!(regime, HeadroomRegime::Open { .. });
        let drain = self
            .worker
            .set_regime_and_drain(regime)
            .map_err(|err| map_actor_ask_error("compile worker pool", err))?;
        let device_timings = self.device.drain_pipeline_timestamps()?;
        let has_retiring = self.cache.has_retiring_pipelines();
        let has_timings =
            !device_timings.is_empty() || self.cache.has_pending_timings_or_evaluations();
        if !has_retiring && drain.is_empty() && !has_timings {
            return Ok(FrameOptimizationReport {
                headroom_available,
                queued_tier2_jobs: self.cache.stats().tier2_pending,
                completed_swaps: 0,
                retired_handles: 0,
            });
        }
        let completed_tickets = if has_retiring {
            self.collect_completed_retirement_tickets()?
        } else {
            HashSet::new()
        };
        let outcome = self
            .cache
            .finish_frame_boundary(completed_tickets, drain, device_timings, latest_gpu_ticket)
            .map_err(|err| map_actor_ask_error("cache", err))?;
        if !outcome.followup_tier2_jobs.is_empty() {
            let env = self.tier2_build_env();
            for job in outcome.followup_tier2_jobs {
                self.worker
                    .enqueue_optional_tier2(&env, Some(Box::new(job)));
            }
        }
        let retired = destroy_pipeline_handles(&outcome.ready_retired, self.device.as_ref());
        let discarded = destroy_pipeline_handles(&outcome.discarded, self.device.as_ref());
        Ok(FrameOptimizationReport {
            headroom_available,
            queued_tier2_jobs: outcome.queued_tier2_jobs,
            completed_swaps: outcome.completed_swaps,
            retired_handles: retired.saturating_add(discarded),
        })
    }

    pub(crate) fn persist_cache_with_mode(&self, drain_pending: bool) -> Result<u64, GfxError> {
        let drain = if drain_pending {
            self.worker.flush_and_drain()
        } else {
            self.worker.cancel_pending_and_wait_in_flight()
        }
        .map_err(|err| map_actor_ask_error("compile worker pool", err))?;
        let drain_outcome = self
            .cache
            .apply_worker_drain(drain, None)
            .map_err(|err| map_actor_ask_error("cache", err))?;
        if let Err(err) = self.device.wait_idle() {
            destroy_pipelines(&drain_outcome.discarded, self.device.as_ref());
            return Err(err);
        }
        let to_destroy = self
            .cache
            .take_retiring_pipelines_through(drain_outcome.retiring_watermark)
            .map_err(|err| map_actor_ask_error("cache", err))?;
        destroy_pipelines(&to_destroy, self.device.as_ref());
        destroy_pipelines(&drain_outcome.discarded, self.device.as_ref());
        match &self.snapshot_worker {
            Some(worker) => worker.write_snapshot_sync(true).map_err(map_snapshot_error),
            None => Ok(0),
        }
    }

    fn record_observation_and_schedule(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
        obs: ObservedPipelineInput,
    ) {
        self.cache.record_observed_pipeline(kind, pipe_key, obs);
        if let Err(err) = self.schedule_cache_snapshot() {
            eprintln!(
                "uvr-shader-tiers: failed scheduling snapshot after observing pipeline {pipe_key}: {err}"
            );
        }
    }

    fn lookup_published_or_observe<O>(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
        build_observed: &O,
    ) -> Option<Result<ResolvedPipeline, GfxError>>
    where
        O: Fn() -> Option<ObservedPipelineInput>,
    {
        let lookup = self.cache.lookup_published_pipeline(kind, pipe_key)?;
        if lookup.needs_observation
            && let Some(obs) = build_observed()
        {
            self.record_observation_and_schedule(kind, pipe_key, obs);
        }
        Some(lookup.result)
    }

    fn lookup_actor_or_observe<O>(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
        build_observed: &O,
    ) -> Result<Option<Result<ResolvedPipeline, GfxError>>, GfxError>
    where
        O: Fn() -> Option<ObservedPipelineInput>,
    {
        let Some(outcome) = self
            .cache
            .lookup_pipeline(kind, pipe_key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        else {
            return Ok(None);
        };
        if outcome.needs_observation
            && let Some(obs) = build_observed()
        {
            self.record_observation_and_schedule(kind, pipe_key, obs);
        }
        if outcome.tier2_job.is_some() {
            let env = self.tier2_build_env();
            self.worker.enqueue_optional_tier2(&env, outcome.tier2_job);
        }
        Ok(Some(outcome.result))
    }

    pub(crate) fn resolve_or_cache<O, F>(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
        build_observed: O,
        build: F,
    ) -> Result<ResolvedPipeline, GfxError>
    where
        O: Fn() -> Option<ObservedPipelineInput>,
        F: FnOnce() -> Result<BuiltPipeline, GfxError>,
    {
        if let Some(result) = self.lookup_published_or_observe(kind, pipe_key, &build_observed) {
            return result;
        }
        if let Some(result) = self.lookup_actor_or_observe(kind, pipe_key, &build_observed)? {
            return result;
        }
        if let Err(err) = self.worker.cancel_key(CompileKey::Pipeline(kind, pipe_key)) {
            eprintln!("uvr-shader-tiers: failed cancelling pending prewarm for {pipe_key}: {err}");
        }
        let build_result = build();
        let observed = build_result.is_ok().then(&build_observed).flatten();
        let finalized = finalize_built_pipeline(
            FinalizeTarget {
                device: self.device.as_ref(),
                cache: &self.cache,
                snapshot_worker: self.snapshot_worker.as_deref(),
                kind,
                pipe_key,
                origin: PipelineInsertOrigin::SyncDraw,
            },
            build_result,
            observed,
            |job| {
                if job.is_some() {
                    let env = self.tier2_build_env();
                    self.worker.enqueue_optional_tier2(&env, job);
                }
            },
        )?;
        match finalized {
            FinalizedPipeline::Inserted(resolved) | FinalizedPipeline::Existing(resolved) => {
                Ok(resolved)
            }
        }
    }

    fn resolve_graphics_sync_owned(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        let stage_refs: Vec<StageBytecodeRef<'_>> =
            stages.iter().map(StageBytecodeOwned::as_ref).collect();
        self.resolve_graphics(desc, variant, &stage_refs)
            .map(GraphicsResolveOutcome::Ready)
    }

    pub(crate) fn resolve_graphics_non_blocking_impl(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        if !self.async_graphics_compile {
            return self.resolve_graphics_sync_owned(desc, variant, stages);
        }
        let pipe_key = graphics_pipeline_key(desc, variant)?;
        let build_observed = || {
            build_observed_input(
                self.cache_dir.is_some(),
                desc,
                Some(variant),
                stages.iter().map(|s| (s.stage, s.digest)),
            )
        };
        if let Some(result) =
            self.lookup_published_or_observe(PipelineCacheKind::Graphics, pipe_key, &build_observed)
        {
            return result.map(GraphicsResolveOutcome::Ready);
        }
        if self.cache.is_async_graphics_pending(pipe_key) {
            return Ok(GraphicsResolveOutcome::CompilingAsync { job_key: pipe_key });
        }
        if let Some(result) =
            self.lookup_actor_or_observe(PipelineCacheKind::Graphics, pipe_key, &build_observed)?
        {
            return result.map(GraphicsResolveOutcome::Ready);
        }
        if self.gpl_active
            && can_fast_link_cached_gpl(self.device.as_ref(), &self.cache, desc, variant, stages)
        {
            return self.resolve_graphics_sync_owned(desc, variant, stages);
        }

        let task = AsyncGraphicsCompileTask {
            ctx: self.prewarm_context(),
            tier2_submitter: self.worker.tier2_submitter(self.tier2_build_env()),
            pipe_key,
            desc: Arc::clone(desc),
            variant: variant.clone(),
            stages: stages.to_vec(),
            started: Instant::now(),
            pending_guard: self.cache.acquire_async_graphics_pending(pipe_key),
        };
        if let Err(err) = self.worker.enqueue(CompileJob {
            key: CompileKey::Pipeline(PipelineCacheKind::Graphics, pipe_key),
            priority: CompilePriority::UrgentAsyncDraw,
            secondary_rank: 0,
            tertiary_rank: 0,
            tier2_key: None,
            counts_as_prewarm_pipeline: false,
            pso_warm_permit: None,
            work: Box::new(move || {
                execute_async_graphics_compile(task);
                None
            }),
        }) {
            eprintln!(
                "uvr-shader-tiers: async compile worker unavailable for {pipe_key}, falling back to sync compile: {err}"
            );
            return self.resolve_graphics_sync_owned(desc, variant, stages);
        }
        Ok(GraphicsResolveOutcome::CompilingAsync { job_key: pipe_key })
    }
}

struct AsyncGraphicsCompileTask {
    ctx: PrewarmContext,
    tier2_submitter: Tier2Submitter,
    pipe_key: ContentDigest,
    desc: Arc<PipelineStateDescriptor>,
    variant: DrawVariantKey,
    stages: Vec<StageBytecodeOwned>,
    started: Instant,
    pending_guard: AsyncGraphicsPendingGuard,
}

fn execute_async_graphics_compile(task: AsyncGraphicsCompileTask) {
    let AsyncGraphicsCompileTask {
        ctx,
        tier2_submitter,
        pipe_key,
        desc,
        variant,
        stages,
        started,
        pending_guard,
    } = task;
    match ctx
        .cache
        .has_pipeline(PipelineCacheKind::Graphics, pipe_key)
    {
        Ok(true) => {
            ctx.cache.record_async_graphics_cancelled();
            drop(pending_guard);
            return;
        }
        Ok(false) => {}
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: cache lookup unavailable before async graphics compile for {pipe_key}: {err}"
            );
            ctx.cache.record_async_graphics_failed();
            drop(pending_guard);
            return;
        }
    }
    let stage_refs: Vec<StageBytecodeRef<'_>> =
        stages.iter().map(StageBytecodeOwned::as_ref).collect();
    let build_result = ctx
        .builder(true)
        .build_graphics_pipeline(&desc, &variant, &stage_refs);
    let observed = build_result
        .is_ok()
        .then(|| {
            build_observed_input(
                ctx.cache_dir.is_some(),
                &desc,
                Some(&variant),
                stages.iter().map(|s| (s.stage, s.digest)),
            )
        })
        .flatten();
    let finalized = finalize_built_pipeline(
        FinalizeTarget {
            device: ctx.device.as_ref(),
            cache: &ctx.cache,
            snapshot_worker: ctx.snapshot_worker.as_deref(),
            kind: PipelineCacheKind::Graphics,
            pipe_key,
            origin: PipelineInsertOrigin::AsyncGraphics,
        },
        build_result,
        observed,
        |job| tier2_submitter.enqueue_optional_tier2(job),
    );
    let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    match finalized {
        Ok(FinalizedPipeline::Inserted(_)) => {
            ctx.cache.record_async_graphics_completed(elapsed_us);
        }
        Ok(FinalizedPipeline::Existing(_)) => {
            ctx.cache.record_async_graphics_cancelled();
        }
        Err(err) => {
            eprintln!("uvr-shader-tiers: async graphics compile failed for {pipe_key}: {err}");
            ctx.cache.record_async_graphics_failed();
        }
    }
    drop(pending_guard);
}
