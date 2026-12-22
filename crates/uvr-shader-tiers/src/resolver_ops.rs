// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, FrameOptimizationReport, FramePaceSample, GfxError,
    GraphicsDevice, PipelineResolver, PipelineStateDescriptor, PipelineTimestampSample,
    ResolvedPipeline, ShaderStage, SubmissionTicket,
};
use uvr_shader_core::FragmentOutputTypes;

use crate::cache::{
    CacheInsertOutcome, PipelineCacheKind, PipelineInsertOrigin, ReadyPipelineInsert,
};
use crate::cache_actor::CacheStore;
use crate::cache_types::{
    ObservedPipelineInput, destroy_pipeline_handles, destroy_pipelines, map_actor_ask_error,
};
use crate::gpl_build::BuiltPipeline;
use crate::headroom::read_cpu_ticks;
use crate::keys::pso_stage_set_key;
use crate::resolver::{Tier1PipelineResolver, TimestampQueryMode, map_snapshot_error};
use crate::snapshot_worker::CacheSnapshotWorker;
use crate::worker::{CompileKey, HeadroomRegime, Tier2Job};

pub(crate) enum FinalizedPipeline {
    Inserted(ResolvedPipeline),
    Existing(ResolvedPipeline),
}

#[derive(Clone, Copy)]
pub(crate) struct FinalizeTarget<'a> {
    pub(crate) device: &'a dyn GraphicsDevice,
    pub(crate) cache: &'a CacheStore,
    pub(crate) snapshot_worker: Option<&'a CacheSnapshotWorker>,
    pub(crate) kind: PipelineCacheKind,
    pub(crate) pipe_key: ContentDigest,
    pub(crate) origin: PipelineInsertOrigin,
}

pub(crate) fn finalize_built_pipeline(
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

    pub(crate) fn apply_frame_boundary_at(
        &self,
        frame_index: u64,
        latest_gpu_ticket: Option<SubmissionTicket>,
        regime: HeadroomRegime,
    ) -> Result<FrameOptimizationReport, GfxError> {
        let device_timings = if self.enable_tier2
            && self.timestamp_mode == TimestampQueryMode::Supported
            && self.cache.needs_timing_samples()
        {
            self.device.drain_pipeline_timestamps()?
        } else {
            Vec::new()
        };
        self.apply_frame_boundary_with_timings_at(
            frame_index,
            latest_gpu_ticket,
            regime,
            device_timings,
        )
    }

    pub(crate) fn refresh_headroom_if_needed(&self) {
        if !self.headroom.try_claim_non_present_probe() {
            return;
        }
        let Some(cpu_sample) = read_cpu_ticks() else {
            return;
        };
        if !self.headroom.check_or_seed_cpu_advance(cpu_sample) {
            return;
        }
        let budget_snapshot = match self.device.refresh_memory_budgets() {
            Ok(snapshot) => snapshot,
            Err(err) => {
                eprintln!(
                    "uvr-shader-tiers: failed refreshing memory budgets during registration headroom check: {err}"
                );
                return;
            }
        };
        let regime = self.headroom.evaluate_regime_with_samples(
            FramePaceSample {
                frame_duration_ns: None,
                target_frame_ns: None,
                latest_gpu_ticket: None,
            },
            budget_snapshot.budgets.is_some(),
            budget_snapshot.pressure,
            Some(cpu_sample),
            self.worker.active_background_count(),
        );
        if regime != HeadroomRegime::Boot
            && let Err(err) = self.worker.set_regime(regime)
        {
            eprintln!(
                "uvr-shader-tiers: failed updating compile headroom regime during registration: {err}"
            );
        }
    }

    pub(crate) fn cancel_graphics_stage_backlog(
        &self,
        desc: &PipelineStateDescriptor,
        stages: impl IntoIterator<Item = (ShaderStage, ContentDigest)>,
    ) {
        let (color_formats, _) = desc.effective_render_target_formats(&DrawVariantKey::default());
        match pso_stage_set_key(
            desc.root_argument_layout.as_ref(),
            desc.blend.uses_dual_src_blend(),
            FragmentOutputTypes::from_pixel_formats(&color_formats),
            stages,
        ) {
            Ok(stage_set_digest) => {
                if let Err(err) = self
                    .worker
                    .cancel_key(CompileKey::PsoStages(stage_set_digest))
                {
                    eprintln!(
                        "uvr-shader-tiers: failed cancelling pending graphics stage warm for {stage_set_digest}: {err}"
                    );
                }
            }
            Err(err) => {
                eprintln!(
                    "uvr-shader-tiers: failed hashing graphics stage set for cancel {}: {err}",
                    desc.pipeline_digest
                );
            }
        }
    }

    pub(crate) fn apply_frame_boundary_with_timings_at(
        &self,
        frame_index: u64,
        latest_gpu_ticket: Option<SubmissionTicket>,
        regime: HeadroomRegime,
        device_timings: Vec<PipelineTimestampSample>,
    ) -> Result<FrameOptimizationReport, GfxError> {
        self.headroom.mark_regime_observed();
        let headroom_available = matches!(regime, HeadroomRegime::Open { .. });
        let has_retiring = self.cache.has_retiring_pipelines();
        let completed_tickets = if has_retiring {
            self.collect_completed_retirement_tickets()?
        } else {
            HashSet::new()
        };
        let drain = self
            .worker
            .set_regime_and_drain(regime)
            .map_err(|err| map_actor_ask_error("compile worker pool", err))?;
        let has_evals = self.cache.has_active_evaluations();
        if !has_retiring && drain.is_empty() && device_timings.is_empty() && !has_evals {
            return Ok(FrameOptimizationReport {
                headroom_available,
                queued_tier2_jobs: self.cache.stats().tier2_pending,
                completed_swaps: 0,
                retired_handles: 0,
            });
        }
        let outcome = self
            .cache
            .finish_frame_boundary(
                frame_index,
                completed_tickets,
                drain,
                device_timings,
                latest_gpu_ticket,
            )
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

    pub(crate) fn lookup_published_or_observe<O>(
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

    pub(crate) fn lookup_actor_or_observe<O>(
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
}
