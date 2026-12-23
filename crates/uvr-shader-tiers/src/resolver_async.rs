// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::Instant;

use uvr_gfx_core::{
    CompileActivityObserver, ContentDigest, DrawVariantKey, GfxError, GraphicsResolveOutcome,
    PipelineStateDescriptor, StageBytecodeOwned, StageBytecodeRef,
};

use crate::cache::{PipelineCacheKind, PipelineInsertOrigin};
use crate::cache_types::{AsyncGraphicsPendingGuard, build_observed_input};
use crate::gpl_link::can_fast_link_cached_gpl;
use crate::keys::graphics_pipeline_key;
use crate::prewarm::PrewarmContext;
use crate::resolver::Tier1PipelineResolver;
use crate::resolver_ops::{FinalizeTarget, FinalizedPipeline, finalize_built_pipeline};
use crate::worker::{CompileJob, CompileKey, CompilePriority, Tier2Submitter};

impl Tier1PipelineResolver {
    fn resolve_graphics_sync_owned(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
        observer: Option<&mut dyn CompileActivityObserver>,
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        let stage_refs: Vec<StageBytecodeRef<'_>> =
            stages.iter().map(StageBytecodeOwned::as_ref).collect();
        self.resolve_graphics_with_observer(desc, variant, &stage_refs, observer)
            .map(GraphicsResolveOutcome::Ready)
    }

    pub(crate) fn resolve_graphics_non_blocking_impl(
        &self,
        desc: &Arc<PipelineStateDescriptor>,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeOwned],
        observer: Option<&mut dyn CompileActivityObserver>,
    ) -> Result<GraphicsResolveOutcome, GfxError> {
        if !self.async_graphics_compile {
            return self.resolve_graphics_sync_owned(desc, variant, stages, observer);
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
            return self.resolve_graphics_sync_owned(desc, variant, stages, observer);
        }

        self.cancel_graphics_stage_backlog(desc, stages.iter().map(|s| (s.stage, s.digest)));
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
        let pipeline_digest = Some(desc.pipeline_digest);
        let estimated_cost = self.stage_costs.estimate(&self.tools, stages);
        if let Err(err) = self.worker.enqueue(CompileJob {
            key: CompileKey::Pipeline(PipelineCacheKind::Graphics, pipe_key),
            pipeline_digest,
            priority: CompilePriority::UrgentAsyncDraw,
            secondary_rank: 0,
            tertiary_rank: 0,
            tier2_key: None,
            counts_as_prewarm_pipeline: false,
            estimated_cost,
            work: Box::new(move || {
                execute_async_graphics_compile(task);
                None
            }),
        }) {
            eprintln!(
                "uvr-shader-tiers: async compile worker unavailable for {pipe_key}, falling back to sync compile: {err}"
            );
            return self.resolve_graphics_sync_owned(desc, variant, stages, observer);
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
        .live_builder()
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
