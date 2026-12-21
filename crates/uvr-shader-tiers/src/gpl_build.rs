// SPDX-License-Identifier: MIT

use std::path::Path;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, GfxError, GpuFeatureFlags, GraphicsDevice,
    InlineSamplerBinding, PipelineErrorKind, PipelineHandle, PipelineLayoutDesc,
    PipelineLayoutHandle, PipelineStateDescriptor, PipelineTier, RootArgumentLayout, ShaderStage,
    StageBytecodeRef,
};
use uvr_shader_core::{IrModule, LoweringTarget, ShaderStageTools, VertexInputSemantic};

use crate::cache::{PipelineMetadata, Tier2BuildTemplate};
use crate::cache_actor::{CacheStore, map_actor_ask_error};
use crate::compile::{
    CompiledStageEntry, LiftedStageEntry, build_pipeline_layout_desc, emit_stage, lift_stage,
    validate_graphics_stages,
};
use crate::gpl_link::{GplLinkRequest, link_gpl_graphics};
use crate::inline_samplers::assign_pipeline_inline_samplers;
use crate::keys::{emitted_stage_cache_key, layout_cache_key, stage_cache_key};
use crate::stage_cache::{
    PersistedCompiledVariant, StageArtifact, StageArtifactKey, load_stage_artifact,
    stage_artifact_path, stage_compiler_fingerprint,
};
use crate::stage_slots::{
    CompiledStageList, apply_vertex_input_semantics, layout_uses_buffer_stride_table,
    layout_uses_global_va_table, layout_uses_sampler_heap, stage_slot_counts,
};

struct EmitStageRequest<'a> {
    stage_ref: StageBytecodeRef<'a>,
    root_layout: Option<&'a RootArgumentLayout>,
    inline_remap: &'a [(u32, u32)],
    module: &'a IrModule,
    vertex_inputs: Vec<VertexInputSemantic>,
    dual_src_blend: bool,
    disk_already_loaded: bool,
}

pub struct BuiltPipeline {
    pub handle: PipelineHandle,
    pub tier: PipelineTier,
    pub driver_cache_hit: bool,
    pub tier2_template: Option<Box<Tier2BuildTemplate>>,
    pub metadata: PipelineMetadata,
}

pub struct PipelineBuilder<'a> {
    pub device: &'a dyn GraphicsDevice,
    pub tools: &'a ShaderStageTools,
    pub target: &'a LoweringTarget,
    pub target_fingerprint: ContentDigest,
    pub cache_dir: Option<&'a Path>,
    pub persist_stage_artifacts: bool,
    pub gpl_active: bool,
    pub capture_tier2_template: bool,
    pub cache: &'a CacheStore,
}

impl PipelineBuilder<'_> {
    fn supports_mesh_shaders(&self) -> bool {
        self.device
            .capabilities()
            .features
            .contains(GpuFeatureFlags::MESH_SHADERS)
    }

    fn get_or_lift_stage(
        &self,
        stage_ref: StageBytecodeRef<'_>,
        root_layout: Option<&RootArgumentLayout>,
    ) -> Result<LiftedStageEntry, GfxError> {
        let key = stage_cache_key(stage_ref.stage, stage_ref.digest, root_layout)?;
        if let Some(existing) = self
            .cache
            .get_lifted_stage(key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            return Ok(existing);
        }
        let lifted = lift_stage(self.tools, stage_ref, root_layout)?;
        self.cache
            .insert_lifted_stage(key, lifted)
            .map_err(|err| map_actor_ask_error("cache", err))
    }

    fn load_disk_compiled_stage(
        &self,
        stage_digest: ContentDigest,
        emitted_key: ContentDigest,
    ) -> Result<Option<CompiledStageEntry>, GfxError> {
        let Some(cache_dir) = self.cache_dir else {
            return Ok(None);
        };
        let identity = self.device.capabilities().pipeline_cache_id;
        let key = StageArtifactKey {
            stage_digest,
            target_fingerprint: self.target_fingerprint,
            compiler_fingerprint: stage_compiler_fingerprint(),
        };
        let Some(artifact) = load_stage_artifact(cache_dir, &identity, key) else {
            return Ok(None);
        };
        let variants: Vec<(ContentDigest, CompiledStageEntry)> = artifact
            .compiled_variants
            .into_iter()
            .map(|variant| (variant.emitted_key, variant.entry))
            .collect();
        self.cache
            .insert_compiled_stages_batch(variants, Some(emitted_key))
            .map_err(|err| map_actor_ask_error("cache", err))
    }

    fn record_stage_if_persistent(
        &self,
        stage_ref: StageBytecodeRef<'_>,
        emitted_key: ContentDigest,
        entry: &CompiledStageEntry,
        only_if_missing_on_disk: bool,
    ) {
        let (true, Some(cache_dir)) = (self.persist_stage_artifacts, self.cache_dir) else {
            return;
        };
        let compiler_fingerprint = stage_compiler_fingerprint();
        let key = StageArtifactKey {
            stage_digest: stage_ref.digest,
            target_fingerprint: self.target_fingerprint,
            compiler_fingerprint,
        };
        if only_if_missing_on_disk
            && stage_artifact_path(
                cache_dir,
                &self.device.capabilities().pipeline_cache_id,
                key,
            )
            .exists()
        {
            return;
        }
        self.cache.record_stage_artifact(StageArtifact {
            stage: stage_ref.stage,
            stage_digest: stage_ref.digest,
            target_fingerprint: self.target_fingerprint,
            compiler_fingerprint,
            raw_bytecode: stage_ref.bytes.to_vec(),
            compiled_variants: vec![PersistedCompiledVariant {
                emitted_key,
                entry: entry.clone(),
            }],
        });
    }

    fn try_cached_stages_without_lift(
        &self,
        stages: &[StageBytecodeRef<'_>],
        root_layout: Option<&RootArgumentLayout>,
        dual_src_blend: bool,
        disk_loaded: &mut [bool],
    ) -> Result<Option<CompiledStageList>, GfxError> {
        if self.cache_dir.is_none() {
            return Ok(None);
        }
        let mut out = Vec::with_capacity(stages.len());
        for (idx, &stage_ref) in stages.iter().enumerate() {
            let stage_dual_src = stage_ref.stage == ShaderStage::Fragment && dual_src_blend;
            let key = emitted_stage_cache_key(
                stage_ref.stage,
                stage_ref.digest,
                root_layout,
                &[],
                stage_dual_src,
            )?;
            let found = if let Some(entry) = self
                .cache
                .get_compiled_stage(key)
                .map_err(|err| map_actor_ask_error("cache", err))?
            {
                Some(entry)
            } else {
                disk_loaded[idx] = true;
                self.load_disk_compiled_stage(stage_ref.digest, key)?
            };
            let Some(entry) = found else {
                return Ok(None);
            };
            if entry
                .bindings
                .iter()
                .any(|b| b.kind.inline_sampler().is_some())
            {
                return Ok(None);
            }
            if !disk_loaded[idx] {
                self.record_stage_if_persistent(stage_ref, key, &entry, true);
            }
            out.push((stage_ref.stage, key, entry));
        }
        Ok(Some(out))
    }

    fn get_or_emit_stage(
        &self,
        req: EmitStageRequest<'_>,
    ) -> Result<(ContentDigest, CompiledStageEntry), GfxError> {
        let stage_dual_src = req.stage_ref.stage == ShaderStage::Fragment && req.dual_src_blend;
        let key = emitted_stage_cache_key(
            req.stage_ref.stage,
            req.stage_ref.digest,
            req.root_layout,
            req.inline_remap,
            stage_dual_src,
        )?;
        if let Some(existing) = self
            .cache
            .get_compiled_stage(key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            self.record_stage_if_persistent(req.stage_ref, key, &existing, true);
            return Ok((key, existing));
        }
        if !req.disk_already_loaded
            && let Some(from_disk) = self.load_disk_compiled_stage(req.stage_ref.digest, key)?
        {
            return Ok((key, from_disk));
        }
        let target = self.target.with_dual_src_blend(stage_dual_src);
        let compiled = emit_stage(
            self.tools,
            &target,
            req.stage_ref,
            req.module,
            req.vertex_inputs,
        )?;
        let stored = self
            .cache
            .insert_compiled_stage(key, compiled)
            .map_err(|err| map_actor_ask_error("cache", err))?;
        self.record_stage_if_persistent(req.stage_ref, key, &stored, false);
        Ok((key, stored))
    }

    fn get_or_create_layout(
        &self,
        layout_desc: &PipelineLayoutDesc,
    ) -> Result<(ContentDigest, PipelineLayoutHandle), GfxError> {
        let key = layout_cache_key(layout_desc)?;
        if let Some(handle) = self
            .cache
            .get_layout(key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            return Ok((key, handle));
        }
        let handle = self.device.create_pipeline_layout(layout_desc)?;
        let winner = match self.cache.insert_layout(key, handle) {
            Ok(winner) => winner,
            Err(err) => {
                if let Err(destroy_err) = self.device.destroy_pipeline_layout(handle) {
                    eprintln!(
                        "uvr-shader-tiers: failed destroying layout {handle} after cache error: {destroy_err}"
                    );
                }
                return Err(map_actor_ask_error("cache", err));
            }
        };
        if let Some(existing) = winner {
            if let Err(err) = self.device.destroy_pipeline_layout(handle) {
                eprintln!("uvr-shader-tiers: failed destroying duplicate layout {handle}: {err}");
            }
            return Ok((key, existing));
        }
        Ok((key, handle))
    }

    fn compile_pipeline_stages(
        &self,
        stages: &[StageBytecodeRef<'_>],
        root_layout: Option<&RootArgumentLayout>,
        dual_src_blend: bool,
    ) -> Result<(CompiledStageList, Vec<InlineSamplerBinding>), GfxError> {
        let mut disk_loaded = vec![false; stages.len()];
        if let Some(cached) = self.try_cached_stages_without_lift(
            stages,
            root_layout,
            dual_src_blend,
            &mut disk_loaded,
        )? {
            return Ok((cached, Vec::new()));
        }
        let mut lifted_modules = Vec::with_capacity(stages.len());
        let mut lifted_vertex_inputs = Vec::with_capacity(stages.len());
        for &stage_ref in stages {
            let lifted = self.get_or_lift_stage(stage_ref, root_layout)?;
            lifted_modules.push(lifted.module);
            lifted_vertex_inputs.push(lifted.vertex_inputs);
        }
        let assigned_inline = assign_pipeline_inline_samplers(&mut lifted_modules)?;
        let mut compiled_entries = Vec::with_capacity(stages.len());
        for ((((&stage_ref, remap), module), vertex_inputs), already_loaded) in stages
            .iter()
            .zip(&assigned_inline.stage_remaps)
            .zip(&lifted_modules)
            .zip(lifted_vertex_inputs)
            .zip(disk_loaded)
        {
            let (emitted_key, entry) = self.get_or_emit_stage(EmitStageRequest {
                stage_ref,
                root_layout,
                inline_remap: remap,
                module,
                vertex_inputs,
                dual_src_blend,
                disk_already_loaded: already_loaded,
            })?;
            compiled_entries.push((stage_ref.stage, emitted_key, entry));
        }
        Ok((compiled_entries, assigned_inline.bindings))
    }

    pub fn warm_pipeline_stages(
        &self,
        stages: &[StageBytecodeRef<'_>],
        root_layout: Option<&RootArgumentLayout>,
        dual_src_blend: bool,
    ) -> Result<(), GfxError> {
        self.compile_pipeline_stages(stages, root_layout, dual_src_blend)
            .map(|_| ())
    }

    pub fn build_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<BuiltPipeline, GfxError> {
        let only_vs_fs =
            validate_graphics_stages(desc, stages, self.device.capabilities().features)?;
        let (compiled_entries, inline_samplers) = self.compile_pipeline_stages(
            stages,
            desc.root_argument_layout.as_ref(),
            desc.blend.uses_dual_src_blend(),
        )?;

        let entry_refs: Vec<&CompiledStageEntry> =
            compiled_entries.iter().map(|(_, _, e)| e).collect();
        let layout_desc = build_pipeline_layout_desc(&entry_refs, self.supports_mesh_shaders())?;
        let uses_sampler_heap = layout_uses_sampler_heap(&layout_desc);
        let uses_global_va_table = layout_uses_global_va_table(&layout_desc);
        let uses_buffer_stride_table = layout_uses_buffer_stride_table(&layout_desc);
        let slots = stage_slot_counts(&entry_refs, desc.root_argument_layout.as_ref());
        let (layout_digest, layout_handle) = self.get_or_create_layout(&layout_desc)?;
        let (resolved_desc, resolved_variant) =
            apply_vertex_input_semantics(desc, variant, &compiled_entries);
        let effective_desc = resolved_desc.as_ref().unwrap_or(desc);
        let effective_variant = resolved_variant.as_ref().unwrap_or(variant);
        let metadata = PipelineMetadata {
            descriptor_slot_count: slots.descriptor_slot_count,
            sampler_slot_count: slots.sampler_slot_count,
            table_slot_limits: slots.table_slot_limits,
            sampler_table_slot_limits: slots.sampler_table_slot_limits,
            inline_samplers,
            uses_sampler_heap,
            uses_global_va_table,
            uses_buffer_stride_table,
            compute_workgroup_size: None,
        };

        if self.gpl_active && only_vs_fs {
            let (vs_digest, vs_stage) = compiled_entries
                .iter()
                .find(|(st, _, _)| *st == ShaderStage::Vertex)
                .map(|(_, emitted_key, entry)| (*emitted_key, &entry.stage))
                .ok_or(GfxError::PipelineFailed {
                    reason: PipelineErrorKind::MissingRequiredStage {
                        stage: ShaderStage::Vertex,
                    },
                })?;
            let fs = compiled_entries
                .iter()
                .find(|(st, _, _)| *st == ShaderStage::Fragment)
                .map(|(_, emitted_key, entry)| (*emitted_key, &entry.stage));
            let req = GplLinkRequest {
                desc: effective_desc,
                variant: effective_variant,
                vs_digest,
                vs_stage,
                fs,
                layout_digest,
                layout_handle,
            };
            let linked = link_gpl_graphics(self.device, self.cache, &req)?;
            let tier2_template = self.capture_tier2_template.then(|| {
                Box::new(Tier2BuildTemplate {
                    layout: layout_handle,
                    gpl_libraries: Some(linked.libraries),
                    desc: effective_desc.clone(),
                    variant: effective_variant.clone(),
                    compiled_stages: compiled_entries
                        .into_iter()
                        .map(|(_, _, entry)| entry.stage)
                        .collect(),
                })
            });
            return Ok(BuiltPipeline {
                handle: linked.handle,
                tier: PipelineTier::Tier1FastLinked,
                driver_cache_hit: linked.driver_cache_hit,
                tier2_template,
                metadata,
            });
        }

        let compiled_stages: Vec<CompiledShaderStage> = compiled_entries
            .into_iter()
            .map(|(_, _, entry)| entry.stage)
            .collect();
        let created = self.device.create_monolithic_graphics_pipeline(
            effective_desc,
            effective_variant,
            &compiled_stages,
            layout_handle,
        )?;
        Ok(BuiltPipeline {
            handle: created.handle,
            tier: PipelineTier::Tier1Monolithic,
            driver_cache_hit: created.driver_cache_hit,
            tier2_template: None,
            metadata,
        })
    }

    pub fn build_compute_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
    ) -> Result<BuiltPipeline, GfxError> {
        if stage.stage != ShaderStage::Compute {
            return Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::StageMismatch {
                    expected: ShaderStage::Compute,
                    actual: stage.stage,
                },
            });
        }
        for &(req_stage, req_digest) in &desc.stage_digests {
            if req_stage != ShaderStage::Compute || req_digest != stage.digest {
                return Err(GfxError::PipelineFailed {
                    reason: PipelineErrorKind::MissingRequiredStage { stage: req_stage },
                });
            }
        }
        let root_layout = desc.root_argument_layout.as_ref();
        let (compiled_entries, inline_samplers) =
            self.compile_pipeline_stages(&[stage], root_layout, false)?;
        let (_, _, compiled) =
            compiled_entries
                .into_iter()
                .next()
                .ok_or(GfxError::PipelineFailed {
                    reason: PipelineErrorKind::MissingRequiredStage {
                        stage: ShaderStage::Compute,
                    },
                })?;
        let layout_desc = build_pipeline_layout_desc(&[&compiled], self.supports_mesh_shaders())?;
        let uses_sampler_heap = layout_uses_sampler_heap(&layout_desc);
        let uses_global_va_table = layout_uses_global_va_table(&layout_desc);
        let uses_buffer_stride_table = layout_uses_buffer_stride_table(&layout_desc);
        let slots = stage_slot_counts(&[&compiled], root_layout);
        let (_, layout_handle) = self.get_or_create_layout(&layout_desc)?;
        let created = self
            .device
            .create_compute_pipeline(&compiled.stage, layout_handle)?;
        Ok(BuiltPipeline {
            handle: created.handle,
            tier: PipelineTier::Tier1Monolithic,
            driver_cache_hit: created.driver_cache_hit,
            tier2_template: None,
            metadata: PipelineMetadata {
                descriptor_slot_count: slots.descriptor_slot_count,
                sampler_slot_count: slots.sampler_slot_count,
                table_slot_limits: slots.table_slot_limits,
                sampler_table_slot_limits: slots.sampler_table_slot_limits,
                inline_samplers,
                uses_sampler_heap,
                uses_global_va_table,
                uses_buffer_stride_table,
                compute_workgroup_size: Some(compiled.workgroup_size),
            },
        })
    }
}
