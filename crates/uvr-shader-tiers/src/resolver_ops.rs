// SPDX-License-Identifier: MIT

use std::collections::HashSet;

use uvr_gfx_core::{
    ContentDigest, FrameOptimizationReport, GfxError, PipelineResolver, ResolvedPipeline,
    SubmissionTicket,
};

use crate::cache::{CacheInsertOutcome, PipelineCacheKind, ReadyPipelineInsert};
use crate::cache_types::{
    ObservedPipelineInput, destroy_pipeline_handles, destroy_pipelines, map_actor_ask_error,
};
use crate::gpl_build::BuiltPipeline;
use crate::resolver::{Tier1PipelineResolver, map_snapshot_error};
use crate::worker::{CompileKey, HeadroomRegime, Tier2Job};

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
}
