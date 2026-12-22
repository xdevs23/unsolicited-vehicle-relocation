// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    ContentDigest, GfxError, InlineSamplerBinding, RootArgumentLayout, ShaderStage,
    StageBytecodeRef,
};
use uvr_shader_core::{
    FragmentOutputTypes, IrModule, LoweringProfile, ResourceBinding, VertexInputSemantic,
};

use crate::cache_actor::map_actor_ask_error;
use crate::cache_actor_state::{SeededStageArtifact, SeededStageArtifactReply};
use crate::compile::{CompiledStageEntry, LiftedStageEntry, emit_stage_with_profile, lift_stage};
use crate::gpl_build::{LiftedIrRetention, PipelineBuilder};
use crate::inline_samplers::{assign_pipeline_inline_samplers, plan_pipeline_inline_samplers};
use crate::keys::{emitted_stage_cache_key, stage_cache_key};
use crate::stage_cache::{
    StageArtifactKey, StageArtifactRecord, StageRecordContext, load_stage_artifact,
    record_stage_artifact_if_needed,
};
use crate::stage_slots::CompiledStageList;

struct EmitStageRequest<'a> {
    stage_ref: StageBytecodeRef<'a>,
    stage_key: ContentDigest,
    pre_bindings: &'a [ResourceBinding],
    root_layout: Option<&'a RootArgumentLayout>,
    inline_remap: &'a [(u32, u32)],
    module: &'a IrModule,
    vertex_inputs: &'a [VertexInputSemantic],
    dual_src_blend: bool,
    fragment_output_types: FragmentOutputTypes,
    disk_already_loaded: bool,
}

impl PipelineBuilder<'_> {
    fn get_or_lift_stage(
        &self,
        key: ContentDigest,
        stage_ref: StageBytecodeRef<'_>,
        root_layout: Option<&RootArgumentLayout>,
    ) -> Result<Arc<LiftedStageEntry>, GfxError> {
        if let Some(existing) = self
            .cache
            .get_lifted_stage(key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            return Ok(existing);
        }
        let lifted = Arc::new(lift_stage(self.tools, stage_ref, root_layout)?);
        if self.lifted_ir_retention == LiftedIrRetention::DiscardAfterEmit {
            return Ok(lifted);
        }
        self.cache
            .insert_lifted_stage(key, lifted)
            .map_err(|err| map_actor_ask_error("cache", err))
    }

    fn load_disk_stage_artifact(
        &self,
        stage_digest: ContentDigest,
        wanted_stage_key: Option<ContentDigest>,
        wanted_emitted_key: Option<ContentDigest>,
    ) -> Result<SeededStageArtifactReply, GfxError> {
        let Some(cache_dir) = self.cache_dir else {
            return Ok(SeededStageArtifactReply {
                pre_bindings: None,
                compiled: None,
            });
        };
        let identity = self.device.capabilities().pipeline_cache_id;
        let key = StageArtifactKey {
            stage_digest,
            target_fingerprint: self.target_fingerprint,
            compiler_fingerprint: self.compiler_fingerprint,
        };
        let Some(artifact) = load_stage_artifact(cache_dir, &identity, key) else {
            return Ok(SeededStageArtifactReply {
                pre_bindings: None,
                compiled: None,
            });
        };
        let batch = SeededStageArtifact::from_parts(
            artifact.pre_remap_bindings,
            artifact.compiled_variants,
        );
        self.cache
            .insert_stage_artifact_batch(batch, wanted_stage_key, wanted_emitted_key)
            .map_err(|err| map_actor_ask_error("cache", err))
    }

    fn record_stage_if_persistent(&self, record: &StageArtifactRecord<'_>) {
        let ctx = StageRecordContext {
            cache: self.cache,
            cache_dir: self.cache_dir,
            identity: &self.device.capabilities().pipeline_cache_id,
            target_fingerprint: self.target_fingerprint,
            persist_stage_artifacts: self.persist_stage_artifacts,
        };
        record_stage_artifact_if_needed(&ctx, record);
    }

    fn try_cached_stages_without_lift(
        &self,
        stages: &[StageBytecodeRef<'_>],
        root_layout: Option<&RootArgumentLayout>,
        dual_src_blend: bool,
        fragment_output_types: FragmentOutputTypes,
        disk_loaded: &mut [bool],
    ) -> Result<Option<(CompiledStageList, Vec<InlineSamplerBinding>)>, GfxError> {
        let mut stage_keys = Vec::with_capacity(stages.len());
        let mut pre_bindings = Vec::with_capacity(stages.len());
        for (idx, &stage_ref) in stages.iter().enumerate() {
            let skey = stage_cache_key(stage_ref.stage, stage_ref.digest, root_layout)?;
            let cached = self
                .cache
                .get_stage_pre_bindings(skey)
                .map_err(|err| map_actor_ask_error("cache", err))?;
            let found = match cached {
                Some(existing) => Some(existing),
                None if self.cache_dir.is_some() => {
                    disk_loaded[idx] = true;
                    self.load_disk_stage_artifact(stage_ref.digest, Some(skey), None)?
                        .pre_bindings
                }
                None => None,
            };
            let Some(bindings) = found else {
                return Ok(None);
            };
            stage_keys.push(skey);
            pre_bindings.push(bindings);
        }
        let stage_slices: Vec<(ShaderStage, &[ResourceBinding])> = stages
            .iter()
            .zip(&pre_bindings)
            .map(|(s, b)| (s.stage, b.as_ref()))
            .collect();
        let planned = plan_pipeline_inline_samplers(&stage_slices)?;
        let mut out = Vec::with_capacity(stages.len());
        for (idx, &stage_ref) in stages.iter().enumerate() {
            let stage_dual_src = stage_ref.stage == ShaderStage::Fragment && dual_src_blend;
            let stage_output_types = if stage_ref.stage == ShaderStage::Fragment {
                fragment_output_types
            } else {
                FragmentOutputTypes::default()
            };
            let emitted_key = emitted_stage_cache_key(
                stage_ref.stage,
                stage_ref.digest,
                root_layout,
                &planned.stage_remaps[idx],
                stage_dual_src,
                stage_output_types,
            )?;
            let cached = self
                .cache
                .get_compiled_stage(emitted_key)
                .map_err(|err| map_actor_ask_error("cache", err))?;
            let found = match cached {
                Some(entry) => Some(entry),
                None if !disk_loaded[idx] && self.cache_dir.is_some() => {
                    disk_loaded[idx] = true;
                    self.load_disk_stage_artifact(stage_ref.digest, None, Some(emitted_key))?
                        .compiled
                }
                None => None,
            };
            let Some(entry) = found else {
                return Ok(None);
            };
            out.push((stage_ref.stage, emitted_key, entry));
        }
        for (idx, &stage_ref) in stages.iter().enumerate() {
            if !disk_loaded[idx] {
                let (_, emitted_key, ref entry) = out[idx];
                self.record_stage_if_persistent(&StageArtifactRecord {
                    stage_ref,
                    stage_key: stage_keys[idx],
                    pre_bindings: pre_bindings[idx].as_ref(),
                    emitted_key,
                    entry: entry.as_ref(),
                    only_if_missing_on_disk: true,
                });
            }
        }
        Ok(Some((out, planned.bindings)))
    }

    fn get_or_emit_stage(
        &self,
        req: &EmitStageRequest<'_>,
    ) -> Result<(ContentDigest, Arc<CompiledStageEntry>), GfxError> {
        let stage_dual_src = req.stage_ref.stage == ShaderStage::Fragment && req.dual_src_blend;
        let stage_output_types = if req.stage_ref.stage == ShaderStage::Fragment {
            req.fragment_output_types
        } else {
            FragmentOutputTypes::default()
        };
        let key = emitted_stage_cache_key(
            req.stage_ref.stage,
            req.stage_ref.digest,
            req.root_layout,
            req.inline_remap,
            stage_dual_src,
            stage_output_types,
        )?;
        if let Some(existing) = self
            .cache
            .get_compiled_stage(key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            self.record_stage_if_persistent(&StageArtifactRecord {
                stage_ref: req.stage_ref,
                stage_key: req.stage_key,
                pre_bindings: req.pre_bindings,
                emitted_key: key,
                entry: existing.as_ref(),
                only_if_missing_on_disk: true,
            });
            return Ok((key, existing));
        }
        if !req.disk_already_loaded
            && let Some(from_disk) = self
                .load_disk_stage_artifact(req.stage_ref.digest, None, Some(key))?
                .compiled
        {
            return Ok((key, from_disk));
        }
        let target = self.target.with_dual_src_blend(stage_dual_src);
        let profile =
            LoweringProfile::from_target(target).with_fragment_output_types(stage_output_types);
        let compiled = Arc::new(emit_stage_with_profile(
            self.tools,
            &profile,
            req.stage_ref,
            req.module,
            req.vertex_inputs.to_vec(),
        )?);
        let stored = self
            .cache
            .insert_compiled_stage(key, compiled)
            .map_err(|err| map_actor_ask_error("cache", err))?;
        self.record_stage_if_persistent(&StageArtifactRecord {
            stage_ref: req.stage_ref,
            stage_key: req.stage_key,
            pre_bindings: req.pre_bindings,
            emitted_key: key,
            entry: stored.as_ref(),
            only_if_missing_on_disk: false,
        });
        Ok((key, stored))
    }

    pub(crate) fn compile_pipeline_stages(
        &self,
        stages: &[StageBytecodeRef<'_>],
        root_layout: Option<&RootArgumentLayout>,
        dual_src_blend: bool,
        fragment_output_types: FragmentOutputTypes,
    ) -> Result<(CompiledStageList, Vec<InlineSamplerBinding>), GfxError> {
        let mut disk_loaded = vec![false; stages.len()];
        if let Some(cached) = self.try_cached_stages_without_lift(
            stages,
            root_layout,
            dual_src_blend,
            fragment_output_types,
            &mut disk_loaded,
        )? {
            return Ok(cached);
        }
        let mut stage_keys = Vec::with_capacity(stages.len());
        let mut lifted_entries = Vec::with_capacity(stages.len());
        let mut pre_bindings = Vec::with_capacity(stages.len());
        let mut has_inline_samplers = false;
        for &stage_ref in stages {
            let skey = stage_cache_key(stage_ref.stage, stage_ref.digest, root_layout)?;
            let lifted = self.get_or_lift_stage(skey, stage_ref, root_layout)?;
            let bindings: Arc<[ResourceBinding]> = Arc::from(lifted.module.bindings.as_slice());
            let stored_pre = self
                .cache
                .insert_stage_pre_bindings(skey, bindings)
                .map_err(|err| map_actor_ask_error("cache", err))?;
            if lifted
                .module
                .bindings
                .iter()
                .any(|b| b.kind.inline_sampler().is_some())
            {
                has_inline_samplers = true;
            }
            stage_keys.push(skey);
            lifted_entries.push(lifted);
            pre_bindings.push(stored_pre);
        }
        let (rewritten_modules, stage_remaps, inline_bindings) = if has_inline_samplers {
            let mut modules: Vec<IrModule> =
                lifted_entries.iter().map(|e| e.module.clone()).collect();
            let assigned = assign_pipeline_inline_samplers(&mut modules)?;
            (Some(modules), assigned.stage_remaps, assigned.bindings)
        } else {
            (None, vec![Vec::new(); stages.len()], Vec::new())
        };
        let mut compiled_entries = Vec::with_capacity(stages.len());
        for (idx, &stage_ref) in stages.iter().enumerate() {
            let module = rewritten_modules
                .as_ref()
                .map_or(&lifted_entries[idx].module, |modules| &modules[idx]);
            let req = EmitStageRequest {
                stage_ref,
                stage_key: stage_keys[idx],
                pre_bindings: pre_bindings[idx].as_ref(),
                root_layout,
                inline_remap: &stage_remaps[idx],
                module,
                vertex_inputs: &lifted_entries[idx].vertex_inputs,
                dual_src_blend,
                fragment_output_types,
                disk_already_loaded: disk_loaded[idx],
            };
            let (emitted_key, entry) = self.get_or_emit_stage(&req)?;
            compiled_entries.push((stage_ref.stage, emitted_key, entry));
        }
        Ok((compiled_entries, inline_bindings))
    }
}
