// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::path::PathBuf;
use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, GraphicsDevice, PipelineKind, PipelineStateDescriptor, ShaderStage,
    StageBytecodeRef,
};
use uvr_shader_core::{LoweringTarget, ShaderStageTools};

use crate::cache::{CacheInsertOutcome, PipelineCacheKind, ReadyPipelineInsert};
use crate::cache_actor::CacheStore;
use crate::gpl_build::{BuiltPipeline, PipelineBuilder};
use crate::keys::{compute_pipeline_key, stage_cache_key};
use crate::observed_cache::{ObservedPipelineEntry, ObservedPipelineMap};
use crate::snapshot_worker::CacheSnapshotWorker;
use crate::stage_cache::{STAGE_COMPILER_VERSION, StageArtifactKey, load_stage_artifact};
use crate::worker::{CompileJob, CompilePriority, CompileWorkerPool};

#[derive(Clone)]
pub(crate) struct PrewarmContext {
    pub(crate) device: Arc<dyn GraphicsDevice>,
    pub(crate) tools: Arc<ShaderStageTools>,
    pub(crate) target: LoweringTarget,
    pub(crate) target_fingerprint: ContentDigest,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) gpl_active: bool,
    pub(crate) enable_tier2: bool,
    pub(crate) cache: Arc<CacheStore>,
    pub(crate) snapshot_worker: Option<Arc<CacheSnapshotWorker>>,
}

impl PrewarmContext {
    fn builder(&self) -> PipelineBuilder<'_> {
        PipelineBuilder {
            device: self.device.as_ref(),
            tools: self.tools.as_ref(),
            target: &self.target,
            target_fingerprint: self.target_fingerprint,
            cache_dir: self.cache_dir.as_deref(),
            gpl_active: self.gpl_active,
            capture_tier2_template: self.enable_tier2,
            cache: &self.cache,
        }
    }

    fn insert_prewarmed(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
        pipeline: BuiltPipeline,
        already_observed: bool,
    ) {
        let built_handle = pipeline.handle;
        let outcome = match self.cache.insert_pipeline_ready(
            kind,
            pipe_key,
            ReadyPipelineInsert {
                handle: built_handle,
                tier: pipeline.tier,
                driver_cache_hit: pipeline.driver_cache_hit,
                tier2_template: pipeline.tier2_template,
                metadata: pipeline.metadata,
                observed: None,
                is_prewarm: true,
                already_observed,
            },
        ) {
            Ok(outcome) => outcome,
            Err(err) => {
                if let Err(destroy_err) = self.device.destroy_pipeline(built_handle) {
                    eprintln!(
                        "uvr-shader-tiers: failed destroying prewarmed pipeline {built_handle} after cache error: {destroy_err}"
                    );
                }
                eprintln!("uvr-shader-tiers: prewarm cache insert failed for {pipe_key}: {err}");
                return;
            }
        };
        match outcome {
            CacheInsertOutcome::Inserted { .. } => {
                self.cache.record_prewarm_completed();
                if let Some(snapshot_worker) = &self.snapshot_worker
                    && self.cache.has_pending_stage_artifacts()
                    && let Err(err) = snapshot_worker.schedule()
                {
                    eprintln!("uvr-shader-tiers: failed scheduling snapshot after prewarm: {err}");
                }
            }
            CacheInsertOutcome::Existing { .. } => {
                if let Err(err) = self.device.destroy_pipeline(built_handle) {
                    eprintln!(
                        "uvr-shader-tiers: failed destroying duplicate prewarmed pipeline {built_handle}: {err}"
                    );
                }
            }
        }
    }
}

fn execute_observed_prewarm(
    ctx: &PrewarmContext,
    kind: PipelineCacheKind,
    pipe_key: ContentDigest,
    entry: &ObservedPipelineEntry,
) {
    if ctx.cache.has_published_pipeline(kind, pipe_key) {
        return;
    }
    let Some(cache_dir) = ctx.cache_dir.as_deref() else {
        return;
    };
    let identity = ctx.device.capabilities().pipeline_cache_id;
    let stage_list = if entry.stage_digests.is_empty() {
        &entry.desc.stage_digests
    } else {
        &entry.stage_digests
    };
    if stage_list.is_empty() {
        return;
    }
    let mut loaded_stages: Vec<(ShaderStage, ContentDigest, Vec<u8>)> =
        Vec::with_capacity(stage_list.len());
    for &(stage, stage_digest) in stage_list {
        let key = StageArtifactKey {
            stage_digest,
            target_fingerprint: ctx.target_fingerprint,
            compiler_version: STAGE_COMPILER_VERSION,
        };
        let Some(artifact) = load_stage_artifact(cache_dir, &identity, key) else {
            return;
        };
        for variant in artifact.compiled_variants {
            if let Err(err) = ctx
                .cache
                .insert_compiled_stage(variant.emitted_key, variant.entry)
            {
                eprintln!("uvr-shader-tiers: failed seeding compiled stage during prewarm: {err}");
                return;
            }
        }
        loaded_stages.push((stage, stage_digest, artifact.raw_bytecode));
    }

    let builder = ctx.builder();
    let built = match (kind, &entry.variant) {
        (PipelineCacheKind::Compute, None) => {
            let Some((stage, digest, bytes)) = loaded_stages
                .iter()
                .find(|(st, _, _)| *st == ShaderStage::Compute)
            else {
                return;
            };
            let stage_ref = StageBytecodeRef {
                stage: *stage,
                digest: *digest,
                bytes: bytes.as_slice(),
            };
            builder.build_compute_pipeline(&entry.desc, stage_ref)
        }
        (PipelineCacheKind::Graphics, Some(variant)) => {
            let stage_refs: Vec<StageBytecodeRef<'_>> = loaded_stages
                .iter()
                .map(|(stage, digest, bytes)| StageBytecodeRef {
                    stage: *stage,
                    digest: *digest,
                    bytes: bytes.as_slice(),
                })
                .collect();
            builder.build_graphics_pipeline(&entry.desc, variant, &stage_refs)
        }
        _ => return,
    };

    match built {
        Ok(pipeline) => ctx.insert_prewarmed(kind, pipe_key, pipeline, true),
        Err(err) => {
            eprintln!("uvr-shader-tiers: observed prewarm skipped for {pipe_key}: {err}");
        }
    }
}

pub(crate) fn schedule_observed_prewarm(
    ctx: &PrewarmContext,
    worker: &CompileWorkerPool,
    observed: &ObservedPipelineMap,
) {
    if ctx.cache_dir.is_none() || observed.is_empty() {
        return;
    }
    let mut ordered: Vec<((PipelineCacheKind, ContentDigest), ObservedPipelineEntry)> = observed
        .iter()
        .map(|(&key, entry)| (key, entry.clone()))
        .collect();
    ordered.sort_by_key(|(key, entry)| (entry.first_seen_ordinal, Reverse(entry.hit_count), *key));
    for ((kind, pipe_key), entry) in ordered {
        let job_ctx = ctx.clone();
        let secondary_rank = u64::MAX.saturating_sub(entry.first_seen_ordinal);
        let tertiary_rank = entry.hit_count;
        let job = CompileJob {
            key: (kind, pipe_key),
            priority: CompilePriority::ObservedPrewarm,
            secondary_rank,
            tertiary_rank,
            tier2_key: None,
            work: Box::new(move || {
                execute_observed_prewarm(&job_ctx, kind, pipe_key, &entry);
                None
            }),
        };
        if worker.enqueue(job).is_ok() {
            ctx.cache.record_prewarm_queued();
        }
    }
}

fn execute_compute_registration_warm(
    ctx: &PrewarmContext,
    pipe_key: ContentDigest,
    desc: &PipelineStateDescriptor,
    stage_digest: ContentDigest,
    bytecode: &[u8],
) {
    if ctx
        .cache
        .has_published_pipeline(PipelineCacheKind::Compute, pipe_key)
    {
        return;
    }
    let stage_ref = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: stage_digest,
        bytes: bytecode,
    };
    match ctx.builder().build_compute_pipeline(desc, stage_ref) {
        Ok(pipeline) => ctx.insert_prewarmed(PipelineCacheKind::Compute, pipe_key, pipeline, false),
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: registration compute prewarm skipped for {pipe_key}: {err}"
            );
        }
    }
}

pub(crate) fn schedule_pso_registration_hint(
    ctx: &PrewarmContext,
    worker: &CompileWorkerPool,
    desc: &PipelineStateDescriptor,
    stages: &[StageBytecodeRef<'_>],
) {
    if desc.kind == PipelineKind::Compute {
        let Some(cs) = stages.iter().find(|s| s.stage == ShaderStage::Compute) else {
            return;
        };
        let pipe_key = compute_pipeline_key(desc, cs.digest);
        if ctx
            .cache
            .has_published_pipeline(PipelineCacheKind::Compute, pipe_key)
        {
            return;
        }
        let job_ctx = ctx.clone();
        let owned_desc = desc.clone();
        let cs_digest = cs.digest;
        let owned_bytes = cs.bytes.to_vec();
        let job = CompileJob {
            key: (PipelineCacheKind::Compute, pipe_key),
            priority: CompilePriority::PsoRegistrationWarm,
            secondary_rank: 1,
            tertiary_rank: 0,
            tier2_key: None,
            work: Box::new(move || {
                execute_compute_registration_warm(
                    &job_ctx,
                    pipe_key,
                    &owned_desc,
                    cs_digest,
                    &owned_bytes,
                );
                None
            }),
        };
        if worker.enqueue(job).is_ok() {
            ctx.cache.record_prewarm_queued();
        }
        return;
    }

    let limit = worker.worker_count();
    let dual_src_blend = desc.blend.uses_dual_src_blend();
    for stage in stages {
        if worker.pending_pso_warm_count() >= limit {
            break;
        }
        let Ok(stage_key) = stage_cache_key(
            stage.stage,
            stage.digest,
            desc.root_argument_layout.as_ref(),
        ) else {
            continue;
        };
        let job_ctx = ctx.clone();
        let stage_kind = stage.stage;
        let stage_digest = stage.digest;
        let owned_bytes = stage.bytes.to_vec();
        let root_layout = desc.root_argument_layout.clone();
        let job = CompileJob {
            key: (PipelineCacheKind::Graphics, stage_key),
            priority: CompilePriority::PsoRegistrationWarm,
            secondary_rank: 0,
            tertiary_rank: 0,
            tier2_key: None,
            work: Box::new(move || {
                let stage_ref = StageBytecodeRef {
                    stage: stage_kind,
                    digest: stage_digest,
                    bytes: &owned_bytes,
                };
                if job_ctx
                    .builder()
                    .warm_stage(stage_ref, root_layout.as_ref(), dual_src_blend)
                    .is_ok()
                {
                    job_ctx.cache.record_prewarm_completed();
                }
                None
            }),
        };
        if worker.enqueue(job).is_ok() {
            ctx.cache.record_prewarm_queued();
        }
    }
}
