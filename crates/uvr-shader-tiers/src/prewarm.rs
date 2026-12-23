// SPDX-License-Identifier: MIT

use std::cmp::Reverse;
use std::path::PathBuf;
use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, DrawVariantKey, GfxError, GraphicsDevice, PipelineErrorKind, PipelineKind,
    PipelineStateDescriptor, ShaderStage, StageBytecodeOwned, StageBytecodeRef,
};
use uvr_shader_core::{FragmentOutputTypes, LoweringTarget, ShaderStageTools};

use crate::cache::{
    CacheInsertOutcome, PipelineCacheKind, PipelineInsertOrigin, ReadyPipelineInsert,
};
use crate::cache_actor::CacheStore;
use crate::cache_actor_state::SeededStageArtifact;
use crate::gpl_build::{BuiltPipeline, LiftedIrRetention, PipelineBuilder};
use crate::keys::{compute_pipeline_key, pso_stage_set_key};
use crate::observed_cache::ObservedPipelineEntry;
use crate::registration_backlog::{RegistrationEntry, RegistrationTier};
use crate::snapshot_worker::CacheSnapshotWorker;
use crate::stage_cache::{
    StageArtifactKey, load_stage_artifact, stage_artifact_path, stage_compiler_fingerprint,
};
use crate::worker::{CompileJob, CompileKey, CompilePriority, CompileWorkerPool};

#[derive(Clone)]
pub(crate) struct PrewarmContext {
    pub(crate) device: Arc<dyn GraphicsDevice>,
    pub(crate) tools: Arc<ShaderStageTools>,
    pub(crate) target: LoweringTarget,
    pub(crate) target_fingerprint: ContentDigest,
    pub(crate) compiler_fingerprint: ContentDigest,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) gpl_active: bool,
    pub(crate) enable_tier2: bool,
    pub(crate) cache: Arc<CacheStore>,
    pub(crate) snapshot_worker: Option<Arc<CacheSnapshotWorker>>,
}

impl PrewarmContext {
    fn build_pipeline_builder(
        &self,
        lifted_ir_retention: LiftedIrRetention,
    ) -> PipelineBuilder<'_> {
        PipelineBuilder {
            device: self.device.as_ref(),
            tools: self.tools.as_ref(),
            target: &self.target,
            target_fingerprint: self.target_fingerprint,
            compiler_fingerprint: self.compiler_fingerprint,
            cache_dir: self.cache_dir.as_deref(),
            persist_stage_artifacts: true,
            lifted_ir_retention,
            gpl_active: self.gpl_active,
            capture_tier2_template: self.enable_tier2,
            cache: &self.cache,
        }
    }

    pub(crate) fn live_builder(&self) -> PipelineBuilder<'_> {
        self.build_pipeline_builder(LiftedIrRetention::RetainInRam)
    }

    pub(crate) fn background_builder(&self) -> PipelineBuilder<'_> {
        self.build_pipeline_builder(LiftedIrRetention::DiscardAfterEmit)
    }

    pub(crate) fn schedule_snapshot_if_needed(&self, reason: &str) {
        if let Some(snapshot_worker) = &self.snapshot_worker
            && let Err(err) = snapshot_worker.schedule()
        {
            eprintln!("uvr-shader-tiers: failed scheduling snapshot {reason}: {err}");
        }
    }

    pub(crate) fn schedule_stages_snapshot_if_needed(&self, reason: &str) {
        if let Some(snapshot_worker) = &self.snapshot_worker
            && let Err(err) = snapshot_worker.schedule_stages_only()
        {
            eprintln!("uvr-shader-tiers: failed scheduling stage snapshot {reason}: {err}");
        }
    }

    pub(crate) fn has_existing_pipeline(
        &self,
        kind: PipelineCacheKind,
        pipe_key: ContentDigest,
    ) -> bool {
        match self.cache.has_pipeline(kind, pipe_key) {
            Ok(exists) => exists,
            Err(err) => {
                eprintln!(
                    "uvr-shader-tiers: cache lookup unavailable during prewarm for {pipe_key}: {err}"
                );
                true
            }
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
                compile_nanos: pipeline.compile_nanos,
                tier2_template: pipeline.tier2_template,
                metadata: pipeline.metadata,
                observed: None,
                origin: PipelineInsertOrigin::Prewarm,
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
                if self.cache.has_pending_stage_artifacts() {
                    self.schedule_stages_snapshot_if_needed("after prewarm");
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
    if ctx.has_existing_pipeline(kind, pipe_key) {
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
    let compiler_fingerprint = stage_compiler_fingerprint();
    let mut loaded_stages: Vec<(ShaderStage, ContentDigest, Vec<u8>)> =
        Vec::with_capacity(stage_list.len());
    for &(stage, stage_digest) in stage_list {
        let key = StageArtifactKey {
            stage_digest,
            target_fingerprint: ctx.target_fingerprint,
            compiler_fingerprint,
        };
        let Some(artifact) = load_stage_artifact(cache_dir, &identity, key) else {
            ctx.cache.prune_observed_pipeline(kind, pipe_key);
            ctx.schedule_snapshot_if_needed("after pruning dead observed pipeline");
            return;
        };
        let batch = SeededStageArtifact::from_parts(
            artifact.pre_remap_bindings,
            artifact.compiled_variants,
        );
        if !batch.is_empty() {
            match ctx.cache.insert_stage_artifact_batch(batch, None, None) {
                Ok(_) => {}
                Err(err) => {
                    eprintln!(
                        "uvr-shader-tiers: failed seeding compiled stages during prewarm: {err}"
                    );
                    return;
                }
            }
        }
        loaded_stages.push((stage, stage_digest, artifact.raw_bytecode));
    }

    let builder = ctx.background_builder();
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
    mut ordered: Vec<(
        (PipelineCacheKind, ContentDigest),
        Arc<ObservedPipelineEntry>,
    )>,
) {
    let Some(cache_dir) = ctx.cache_dir.as_deref() else {
        return;
    };
    if ordered.is_empty() {
        return;
    }
    let identity = ctx.device.capabilities().pipeline_cache_id;
    let compiler_fingerprint = stage_compiler_fingerprint();
    ordered.sort_by_key(|(key, entry)| (entry.first_seen_ordinal, Reverse(entry.hit_count), *key));
    let mut jobs = Vec::with_capacity(ordered.len());
    for ((kind, pipe_key), entry) in ordered {
        let job_ctx = ctx.clone();
        let secondary_rank = (u64::MAX >> 1).saturating_sub(entry.first_seen_ordinal);
        let tertiary_rank = entry.hit_count;
        let pipeline_digest = Some(entry.desc.pipeline_digest);
        let stage_list = if entry.stage_digests.is_empty() {
            &entry.desc.stage_digests
        } else {
            &entry.stage_digests
        };
        let estimated_cost = stage_list
            .iter()
            .filter_map(|&(_, stage_digest)| {
                let path = stage_artifact_path(
                    cache_dir,
                    &identity,
                    StageArtifactKey {
                        stage_digest,
                        target_fingerprint: ctx.target_fingerprint,
                        compiler_fingerprint,
                    },
                );
                std::fs::metadata(path).ok().map(|meta| meta.len())
            })
            .reduce(u64::saturating_add);
        jobs.push(CompileJob {
            key: CompileKey::Pipeline(kind, pipe_key),
            pipeline_digest,
            priority: CompilePriority::ObservedPrewarm,
            secondary_rank,
            tertiary_rank,
            tier2_key: None,
            counts_as_prewarm_pipeline: true,
            estimated_cost,
            work: Box::new(move || {
                execute_observed_prewarm(&job_ctx, kind, pipe_key, &entry);
                None
            }),
        });
    }
    if let Err(err) = worker.enqueue_batch(jobs) {
        eprintln!("uvr-shader-tiers: failed enqueueing observed prewarm batch: {err}");
    }
}

fn execute_compute_registration_warm(
    ctx: &PrewarmContext,
    pipe_key: ContentDigest,
    desc: &PipelineStateDescriptor,
    stage_digest: ContentDigest,
    bytecode: &[u8],
) {
    if ctx.has_existing_pipeline(PipelineCacheKind::Compute, pipe_key) {
        return;
    }
    let stage_ref = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: stage_digest,
        bytes: bytecode,
    };
    match ctx
        .background_builder()
        .build_compute_pipeline(desc, stage_ref)
    {
        Ok(pipeline) => ctx.insert_prewarmed(PipelineCacheKind::Compute, pipe_key, pipeline, false),
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: registration compute prewarm skipped for {pipe_key}: {err}"
            );
        }
    }
}

fn execute_graphics_stage_registration_warm(
    ctx: &PrewarmContext,
    desc: &PipelineStateDescriptor,
    stages: &[StageBytecodeOwned],
) {
    let stage_refs: Vec<StageBytecodeRef<'_>> =
        stages.iter().map(StageBytecodeOwned::as_ref).collect();
    let (color_formats, _) = desc.effective_render_target_formats(&DrawVariantKey::default());
    match ctx.background_builder().warm_pipeline_stages(
        &stage_refs,
        desc.root_argument_layout.as_ref(),
        desc.blend.uses_dual_src_blend(),
        FragmentOutputTypes::from_pixel_formats(&color_formats),
    ) {
        Ok(()) => {
            if ctx.cache.has_pending_stage_artifacts() {
                ctx.schedule_stages_snapshot_if_needed("after graphics stage registration warm");
            }
        }
        Err(GfxError::PipelineFailed {
            reason:
                PipelineErrorKind::ShaderCompilationFailed { .. }
                | PipelineErrorKind::StageMismatch { .. }
                | PipelineErrorKind::UnsupportedShaderStage { .. },
        }) => {}
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: graphics stage registration warm failed for {}: {err}",
                desc.pipeline_digest
            );
        }
    }
}

pub(crate) fn build_registration_compile_job(
    ctx: &PrewarmContext,
    entry: RegistrationEntry,
) -> Option<CompileJob> {
    let key = entry.key;
    let priority = entry.priority();
    let job_ctx = ctx.clone();
    match entry.tier {
        RegistrationTier::Compute => {
            let cs = entry
                .stages
                .into_iter()
                .find(|s| s.stage == ShaderStage::Compute)?;
            let pipe_key = key.digest();
            let owned_desc = entry.desc;
            let pipeline_digest = Some(owned_desc.pipeline_digest);
            let cs_digest = cs.digest;
            let owned_bytes = cs.bytes;
            Some(CompileJob {
                key,
                pipeline_digest,
                priority,
                secondary_rank: 0,
                tertiary_rank: 0,
                tier2_key: None,
                counts_as_prewarm_pipeline: true,
                estimated_cost: entry.estimated_cost,
                work: Box::new(move || {
                    execute_compute_registration_warm(
                        &job_ctx,
                        pipe_key,
                        &owned_desc,
                        cs_digest,
                        owned_bytes.as_ref(),
                    );
                    None
                }),
            })
        }
        RegistrationTier::Mesh | RegistrationTier::Graphics => {
            let owned_desc = entry.desc;
            let pipeline_digest = Some(owned_desc.pipeline_digest);
            let owned_stages = entry.stages;
            Some(CompileJob {
                key,
                pipeline_digest,
                priority,
                secondary_rank: 0,
                tertiary_rank: 0,
                tier2_key: None,
                counts_as_prewarm_pipeline: false,
                estimated_cost: entry.estimated_cost,
                work: Box::new(move || {
                    execute_graphics_stage_registration_warm(&job_ctx, &owned_desc, &owned_stages);
                    None
                }),
            })
        }
    }
}

pub(crate) fn schedule_pso_registration_hint(
    cache: &CacheStore,
    worker: &CompileWorkerPool,
    estimate_cost: impl FnOnce(&[StageBytecodeOwned]) -> Option<u64>,
    desc: &Arc<PipelineStateDescriptor>,
    stages: &[StageBytecodeOwned],
) {
    if desc.kind == PipelineKind::Compute {
        let Some(cs) = stages.iter().find(|s| s.stage == ShaderStage::Compute) else {
            return;
        };
        let pipe_key = compute_pipeline_key(desc, cs.digest);
        if cache.has_published_pipeline(PipelineCacheKind::Compute, pipe_key) {
            return;
        }
        let entry = RegistrationEntry {
            key: CompileKey::Pipeline(PipelineCacheKind::Compute, pipe_key),
            tier: RegistrationTier::Compute,
            desc: Arc::clone(desc),
            stages: vec![cs.clone()],
            estimated_cost: estimate_cost(std::slice::from_ref(cs)),
        };
        if let Err(err) = worker.register_pso_hint(entry) {
            eprintln!(
                "uvr-shader-tiers: failed enqueueing compute registration prewarm for {pipe_key}: {err}"
            );
        }
        return;
    }

    if stages.is_empty() {
        return;
    }
    let (color_formats, _) = desc.effective_render_target_formats(&DrawVariantKey::default());
    let stage_set_digest = match pso_stage_set_key(
        desc.root_argument_layout.as_ref(),
        desc.blend.uses_dual_src_blend(),
        FragmentOutputTypes::from_pixel_formats(&color_formats),
        stages.iter().map(|s| (s.stage, s.digest)),
    ) {
        Ok(digest) => digest,
        Err(err) => {
            eprintln!(
                "uvr-shader-tiers: failed hashing graphics stage set for {}: {err}",
                desc.pipeline_digest
            );
            return;
        }
    };
    let tier = match desc.kind {
        PipelineKind::Mesh => RegistrationTier::Mesh,
        PipelineKind::Graphics | PipelineKind::Compute => RegistrationTier::Graphics,
    };
    let entry = RegistrationEntry {
        key: CompileKey::PsoStages(stage_set_digest),
        tier,
        desc: Arc::clone(desc),
        stages: stages.to_vec(),
        estimated_cost: estimate_cost(stages),
    };
    if let Err(err) = worker.register_pso_hint(entry) {
        eprintln!(
            "uvr-shader-tiers: failed enqueueing graphics stage registration warm for {}: {err}",
            desc.pipeline_digest
        );
    }
}
