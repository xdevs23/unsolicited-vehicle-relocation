// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    CompileActivityObserver, ContentDigest, DrawVariantKey, GfxError, PipelineResolver,
    PipelineStateDescriptor, ResolvedPipeline, StageBytecodeRef,
};

use crate::cache::{PipelineCacheKind, PipelineInsertOrigin};
use crate::cache_types::{ObservedPipelineInput, build_observed_input, map_actor_ask_error};
use crate::compile_lease::CompileAdmission;
use crate::gpl_build::BuiltPipeline;
use crate::keys::{compute_pipeline_key, graphics_pipeline_key};
use crate::resolver::Tier1PipelineResolver;
use crate::resolver_ops::{FinalizeTarget, FinalizedPipeline, finalize_built_pipeline};
use crate::worker::CompileKey;

struct BlockingCompileGuard<'a> {
    observer: Option<&'a mut dyn CompileActivityObserver>,
    compile_active: bool,
}

impl<'a> BlockingCompileGuard<'a> {
    fn enter_wait(mut observer: Option<&'a mut dyn CompileActivityObserver>) -> Self {
        if let Some(obs) = observer.as_deref_mut() {
            obs.compile_wait_started();
        }
        Self {
            observer,
            compile_active: false,
        }
    }

    fn enter_compile(&mut self) {
        if !self.compile_active {
            self.compile_active = true;
            if let Some(obs) = self.observer.as_deref_mut() {
                obs.compile_started();
            }
        }
    }
}

impl Drop for BlockingCompileGuard<'_> {
    fn drop(&mut self) {
        if let Some(obs) = self.observer.as_deref_mut() {
            if self.compile_active {
                obs.compile_finished();
            }
            obs.compile_wait_finished();
        }
    }
}

impl Tier1PipelineResolver {
    fn has_cached_pipeline(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
    ) -> Result<bool, GfxError> {
        self.cache
            .has_pipeline(kind, pipe_key)
            .map_err(|err| map_actor_ask_error("cache", err))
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

    pub(crate) fn resolve_graphics_with_observer(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
        observer: Option<&mut dyn CompileActivityObserver>,
    ) -> Result<ResolvedPipeline, GfxError> {
        let pipe_key = graphics_pipeline_key(desc, variant)?;
        let estimated_cost = self.stage_costs.estimate_refs(&self.tools, stages);
        self.resolve_or_cache(
            PipelineCacheKind::Graphics,
            pipe_key,
            estimated_cost,
            observer,
            || {
                build_observed_input(
                    self.cache_dir.is_some(),
                    desc,
                    Some(variant),
                    stages.iter().map(|s| (s.stage, s.digest)),
                )
            },
            || {
                self.cancel_graphics_stage_backlog(
                    desc,
                    stages.iter().map(|s| (s.stage, s.digest)),
                );
                self.builder()
                    .build_graphics_pipeline(desc, variant, stages)
            },
        )
    }

    pub(crate) fn resolve_compute_with_observer(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
        observer: Option<&mut dyn CompileActivityObserver>,
    ) -> Result<ResolvedPipeline, GfxError> {
        let pipe_key = compute_pipeline_key(desc, stage.digest);
        let estimated_cost = self
            .stage_costs
            .estimate_refs(&self.tools, std::slice::from_ref(&stage));
        self.resolve_or_cache(
            PipelineCacheKind::Compute,
            pipe_key,
            estimated_cost,
            observer,
            || {
                build_observed_input(
                    self.cache_dir.is_some(),
                    desc,
                    None,
                    std::iter::once((stage.stage, stage.digest)),
                )
            },
            || self.builder().build_compute_pipeline(desc, stage),
        )
    }

    pub(crate) fn resolve_or_cache<O, F>(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
        estimated_cost: Option<u64>,
        activity: Option<&mut dyn CompileActivityObserver>,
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
        let mut blocking_guard = BlockingCompileGuard::enter_wait(activity);
        let lease = loop {
            let admission = self.worker.acquire_compile_lease(
                CompileKey::Pipeline(kind, pipe_key),
                estimated_cost.unwrap_or(0),
            );
            if let Some(result) = self.lookup_published_or_observe(kind, pipe_key, &build_observed)
            {
                return result;
            }
            if self.has_cached_pipeline(kind, pipe_key)?
                && let Some(result) =
                    self.lookup_actor_or_observe(kind, pipe_key, &build_observed)?
            {
                return result;
            }
            match admission {
                Ok(CompileAdmission::Granted(lease)) => break Some(lease),
                Ok(CompileAdmission::InFlightFinished) => {}
                Err(err) => {
                    eprintln!(
                        "uvr-shader-tiers: compile coordinator unavailable, compiling {pipe_key} without a lane: {err}"
                    );
                    break None;
                }
            }
        };
        blocking_guard.enter_compile();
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
        drop(blocking_guard);
        drop(lease);
        match finalized {
            FinalizedPipeline::Inserted(resolved) | FinalizedPipeline::Existing(resolved) => {
                Ok(resolved)
            }
        }
    }
}
