// SPDX-License-Identifier: MIT

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, FrameOptimizationReport, GfxError, GraphicsResolveOutcome,
    PipelineResolver, PipelineStateDescriptor, ResolvedPipeline, StageBytecodeOwned,
    StageBytecodeRef, SubmissionTicket,
};

use crate::cache::{CacheInsertOutcome, PipelineCacheKind, ReadyPipelineInsert};
use crate::cache_types::{
    ObservedPipelineInput, destroy_pipeline_handles, destroy_pipelines, map_actor_ask_error,
};
use crate::gpl_build::BuiltPipeline;
use crate::gpl_link::can_fast_link_cached_gpl;
use crate::keys::graphics_pipeline_key;
use crate::prewarm::PrewarmContext;
use crate::resolver::{Tier1PipelineResolver, map_snapshot_error};
use crate::worker::{
    CompileJob, CompileKey, CompilePriority, HeadroomRegime, Tier2Job, Tier2Submitter,
};

impl Tier1PipelineResolver {
    pub(crate) fn enqueue_optional_job(&self, job: Option<Box<Tier2Job>>) {
        if let Some(job) = job {
            let key = job.key;
            if let Err(err) = self.worker.enqueue_tier2(*job) {
                eprintln!(
                    "uvr-shader-tiers: compile worker unavailable while queueing {key}: {err}"
                );
                if let Err(cache_err) = self.cache.mark_tier2_enqueue_failed(key) {
                    eprintln!(
                        "uvr-shader-tiers: failed marking tier2 enqueue failure for {key}: {cache_err}"
                    );
                }
            }
        }
    }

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
        let completed_tickets = self.collect_completed_retirement_tickets()?;
        let outcome = self
            .cache
            .finish_frame_boundary(completed_tickets, drain, latest_gpu_ticket)
            .map_err(|err| map_actor_ask_error("cache", err))?;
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

    pub(crate) fn resolve_or_cache<O, F>(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
        build_observed: O,
        build: F,
    ) -> Result<ResolvedPipeline, GfxError>
    where
        O: FnOnce() -> Option<ObservedPipelineInput>,
        F: FnOnce() -> Result<BuiltPipeline, GfxError>,
    {
        if let Some(lookup) = self.cache.lookup_published_pipeline(kind, pipe_key) {
            if lookup.needs_observation
                && let Some(obs) = build_observed()
            {
                self.record_observation_and_schedule(kind, pipe_key, obs);
            }
            return lookup.result;
        }
        if let Some(outcome) = self
            .cache
            .lookup_pipeline(kind, pipe_key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            if outcome.needs_observation
                && let Some(obs) = build_observed()
            {
                self.record_observation_and_schedule(kind, pipe_key, obs);
            }
            self.enqueue_optional_job(outcome.tier2_job);
            return outcome.result;
        }
        if let Err(err) = self.worker.cancel_key(CompileKey::Pipeline(kind, pipe_key)) {
            eprintln!("uvr-shader-tiers: failed cancelling pending prewarm for {pipe_key}: {err}");
        }
        match build() {
            Ok(pipeline) => {
                let built_handle = pipeline.handle;
                let inserted = match self.cache.insert_pipeline_ready(
                    kind,
                    pipe_key,
                    ReadyPipelineInsert {
                        handle: built_handle,
                        tier: pipeline.tier,
                        driver_cache_hit: pipeline.driver_cache_hit,
                        tier2_template: pipeline.tier2_template,
                        metadata: pipeline.metadata,
                        observed: build_observed(),
                        is_prewarm: false,
                        already_observed: false,
                    },
                ) {
                    Ok(outcome) => outcome,
                    Err(err) => {
                        if let Err(destroy_err) = self.device.destroy_pipeline(built_handle) {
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
                        self.enqueue_optional_job(tier2_job);
                        Ok(resolved)
                    }
                    CacheInsertOutcome::Existing {
                        resolved,
                        tier2_job,
                    } => {
                        if let Err(err) = self.device.destroy_pipeline(built_handle) {
                            eprintln!(
                                "uvr-shader-tiers: failed destroying duplicate pipeline {built_handle}: {err}"
                            );
                        }
                        self.enqueue_optional_job(tier2_job);
                        Ok(resolved)
                    }
                }
            }
            Err(err) => {
                if let Err(cache_err) =
                    self.cache
                        .record_pipeline_failure(kind, pipe_key, err.clone())
                {
                    eprintln!(
                        "uvr-shader-tiers: failed recording pipeline failure in cache actor: {cache_err}"
                    );
                }
                Err(err)
            }
        }
    }

    fn build_graphics_observed(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
    ) -> Option<ObservedPipelineInput> {
        self.cache_dir.is_some().then(|| ObservedPipelineInput {
            desc: desc.clone(),
            variant: Some(variant.clone()),
            stage_digests: stages.iter().map(|s| (s.stage, s.digest)).collect(),
        })
    }

    pub(crate) fn resolve_graphics_non_blocking_impl(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        let pipe_key = graphics_pipeline_key(desc, variant)?;
        if let Some(lookup) = self
            .cache
            .lookup_published_pipeline(PipelineCacheKind::Graphics, pipe_key)
        {
            if lookup.needs_observation
                && let Some(obs) = self.build_graphics_observed(desc, variant, stages)
            {
                self.record_observation_and_schedule(PipelineCacheKind::Graphics, pipe_key, obs);
            }
            return lookup.result.map(GraphicsResolveOutcome::Ready);
        }
        if let Some(outcome) = self
            .cache
            .lookup_pipeline(PipelineCacheKind::Graphics, pipe_key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            if outcome.needs_observation
                && let Some(obs) = self.build_graphics_observed(desc, variant, stages)
            {
                self.record_observation_and_schedule(PipelineCacheKind::Graphics, pipe_key, obs);
            }
            self.enqueue_optional_job(outcome.tier2_job);
            return outcome.result.map(GraphicsResolveOutcome::Ready);
        }
        if !self.async_graphics_compile
            || (self.gpl_active
                && can_fast_link_cached_gpl(
                    self.device.as_ref(),
                    &self.cache,
                    desc,
                    variant,
                    stages,
                )?)
        {
            let stage_refs: Vec<StageBytecodeRef<'_>> =
                stages.iter().map(StageBytecodeOwned::as_ref).collect();
            return self
                .resolve_graphics(desc, variant, &stage_refs)
                .map(GraphicsResolveOutcome::Ready);
        }

        let ctx = self.prewarm_context();
        let tier2_submitter = self.worker.tier2_submitter();
        let owned_desc = Arc::clone(desc);
        let owned_variant = variant.clone();
        let owned_stages = stages.to_vec();
        let started = Instant::now();
        self.worker
            .enqueue(CompileJob {
                key: CompileKey::Pipeline(PipelineCacheKind::Graphics, pipe_key),
                priority: CompilePriority::UrgentAsyncDraw,
                secondary_rank: 0,
                tertiary_rank: 0,
                tier2_key: None,
                counts_as_prewarm_pipeline: false,
                pso_warm_permit: None,
                work: Box::new(move || {
                    execute_async_graphics_compile(
                        &ctx,
                        &tier2_submitter,
                        pipe_key,
                        &owned_desc,
                        &owned_variant,
                        &owned_stages,
                        started,
                    );
                    None
                }),
            })
            .map_err(|err| map_actor_ask_error("compile worker pool", err))?;
        self.cache.record_async_graphics_deferred_draw();
        Ok(GraphicsResolveOutcome::CompilingAsync { job_key: pipe_key })
    }
}

fn execute_async_graphics_compile(
    ctx: &PrewarmContext,
    tier2_submitter: &Tier2Submitter,
    pipe_key: ContentDigest,
    desc: &PipelineStateDescriptor,
    variant: &DrawVariantKey,
    stages: &[StageBytecodeOwned],
    started: Instant,
) {
    if ctx.has_existing_pipeline(PipelineCacheKind::Graphics, pipe_key) {
        return;
    }
    let stage_refs: Vec<StageBytecodeRef<'_>> =
        stages.iter().map(StageBytecodeOwned::as_ref).collect();
    match ctx
        .builder(true)
        .build_graphics_pipeline(desc, variant, &stage_refs)
    {
        Ok(pipeline) => {
            let built_handle = pipeline.handle;
            let observed = ctx.cache_dir.is_some().then(|| ObservedPipelineInput {
                desc: desc.clone(),
                variant: Some(variant.clone()),
                stage_digests: stages.iter().map(|s| (s.stage, s.digest)).collect(),
            });
            let inserted = match ctx.cache.insert_pipeline_ready(
                PipelineCacheKind::Graphics,
                pipe_key,
                ReadyPipelineInsert {
                    handle: built_handle,
                    tier: pipeline.tier,
                    driver_cache_hit: pipeline.driver_cache_hit,
                    tier2_template: pipeline.tier2_template,
                    metadata: pipeline.metadata,
                    observed,
                    is_prewarm: false,
                    already_observed: false,
                },
            ) {
                Ok(outcome) => outcome,
                Err(err) => {
                    if let Err(destroy_err) = ctx.device.destroy_pipeline(built_handle) {
                        eprintln!(
                            "uvr-shader-tiers: failed destroying async pipeline {built_handle} after cache error: {destroy_err}"
                        );
                    }
                    eprintln!(
                        "uvr-shader-tiers: async graphics cache insert failed for {pipe_key}: {err}"
                    );
                    return;
                }
            };
            let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            match inserted {
                CacheInsertOutcome::Inserted { tier2_job, .. } => {
                    ctx.cache.record_async_graphics_completed(elapsed_us);
                    if let Some(job) = tier2_job {
                        tier2_submitter.enqueue_tier2(*job, &ctx.cache);
                    }
                    if ctx.cache_dir.is_some() {
                        ctx.schedule_snapshot_if_needed("after async graphics compile");
                    }
                }
                CacheInsertOutcome::Existing { tier2_job, .. } => {
                    if let Err(err) = ctx.device.destroy_pipeline(built_handle) {
                        eprintln!(
                            "uvr-shader-tiers: failed destroying duplicate async pipeline {built_handle}: {err}"
                        );
                    }
                    if let Some(job) = tier2_job {
                        tier2_submitter.enqueue_tier2(*job, &ctx.cache);
                    }
                }
            }
        }
        Err(err) => {
            if let Err(cache_err) =
                ctx.cache
                    .record_pipeline_failure(PipelineCacheKind::Graphics, pipe_key, err)
            {
                eprintln!(
                    "uvr-shader-tiers: failed recording async pipeline failure for {pipe_key}: {cache_err}"
                );
            }
        }
    }
}
