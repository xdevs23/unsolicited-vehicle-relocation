// SPDX-License-Identifier: MIT

use std::path::Path;
use std::time::Instant;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, GfxError, GpuFeatureFlags, GraphicsDevice,
    PipelineErrorKind, PipelineHandle, PipelineLayoutDesc, PipelineLayoutHandle,
    PipelineStateDescriptor, PipelineTier, RootArgumentLayout, ShaderStage, StageBytecodeRef,
};
use uvr_shader_core::{FragmentOutputTypes, LoweringTarget, ShaderStageTools};

use crate::cache::PipelineMetadata;
use crate::cache_actor::{CacheStore, map_actor_ask_error};
use crate::compile::{
    CompiledStageEntry, LayoutHeapCaps, build_pipeline_layout_desc, validate_graphics_stages,
};
use crate::gpl_link::{FinishGplArgs, finish_gpl_graphics_pipeline};
use crate::keys::layout_cache_key;
use crate::rectlist_stage::{build_rectlist_geometry_stage, needs_rectlist_geometry_stage};
use crate::stage_slots::{apply_vertex_input_semantics, build_pipeline_metadata};
use crate::tier2_build::{
    Tier2BuildTemplate, build_compute_tier2_template, build_graphics_tier2_template,
};

fn elapsed_nanos(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

pub struct BuiltPipeline {
    pub handle: PipelineHandle,
    pub tier: PipelineTier,
    pub driver_cache_hit: bool,
    pub compile_nanos: u64,
    pub tier2_template: Option<Box<Tier2BuildTemplate>>,
    pub metadata: PipelineMetadata,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LiftedIrRetention {
    RetainInRam,
    DiscardAfterEmit,
}

pub struct PipelineBuilder<'a> {
    pub device: &'a dyn GraphicsDevice,
    pub tools: &'a ShaderStageTools,
    pub target: &'a LoweringTarget,
    pub target_fingerprint: ContentDigest,
    pub compiler_fingerprint: ContentDigest,
    pub cache_dir: Option<&'a Path>,
    pub persist_stage_artifacts: bool,
    pub(crate) lifted_ir_retention: LiftedIrRetention,
    pub gpl_active: bool,
    pub capture_tier2_template: bool,
    pub cache: &'a CacheStore,
}

impl PipelineBuilder<'_> {
    fn layout_heap_caps(&self) -> LayoutHeapCaps {
        LayoutHeapCaps::from_capabilities(self.device.capabilities())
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

    pub fn warm_pipeline_stages(
        &self,
        stages: &[StageBytecodeRef<'_>],
        root_layout: Option<&RootArgumentLayout>,
        dual_src_blend: bool,
        fragment_output_types: FragmentOutputTypes,
    ) -> Result<(), GfxError> {
        self.compile_pipeline_stages(stages, root_layout, dual_src_blend, fragment_output_types)
            .map(|_| ())
    }

    fn maybe_build_rectlist_gs(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
        compiled_entries: &crate::stage_slots::CompiledStageList,
    ) -> Result<Option<([u8; 32], CompiledShaderStage)>, GfxError> {
        let has_explicit_gs = stages.iter().any(|s| s.stage == ShaderStage::Geometry);
        let has_gs_feature = self
            .device
            .capabilities()
            .features
            .contains(GpuFeatureFlags::GEOMETRY_SHADER);
        if !needs_rectlist_geometry_stage(desc, variant, has_explicit_gs, has_gs_feature) {
            return Ok(None);
        }
        let vs_outputs = compiled_entries
            .iter()
            .find(|(st, _, _)| *st == ShaderStage::Vertex)
            .map_or(&[][..], |(_, _, e)| e.vs_outputs.as_slice());
        let ps_flat_inputs = compiled_entries
            .iter()
            .find(|(st, _, _)| *st == ShaderStage::Fragment)
            .map_or(&[][..], |(_, _, e)| e.ps_flat_inputs.as_slice());
        build_rectlist_geometry_stage(self.tools, vs_outputs, ps_flat_inputs).map(Some)
    }

    pub fn build_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<BuiltPipeline, GfxError> {
        let started = Instant::now();
        let only_vs_fs =
            validate_graphics_stages(desc, stages, self.device.capabilities().features)?;
        let (color_formats, _) = desc.effective_render_target_formats(variant);
        let fragment_output_types = FragmentOutputTypes::from_pixel_formats(&color_formats);
        let (compiled_entries, inline_samplers) = self.compile_pipeline_stages(
            stages,
            desc.root_argument_layout.as_ref(),
            desc.blend.uses_dual_src_blend(),
            fragment_output_types,
        )?;
        let entry_refs: Vec<&CompiledStageEntry> = compiled_entries
            .iter()
            .map(|(_, _, e)| e.as_ref())
            .collect();
        let layout_desc = build_pipeline_layout_desc(&entry_refs, self.layout_heap_caps())?;
        let (layout_digest, layout_handle) = self.get_or_create_layout(&layout_desc)?;
        let (resolved_desc, resolved_variant) =
            apply_vertex_input_semantics(desc, variant, &compiled_entries);
        let effective_desc = resolved_desc.as_ref().unwrap_or(desc);
        let effective_variant = resolved_variant.as_ref().unwrap_or(variant);
        let metadata = build_pipeline_metadata(
            &layout_desc,
            &entry_refs,
            desc.root_argument_layout.as_ref(),
            inline_samplers,
            None,
        );
        let rectlist_gs = self.maybe_build_rectlist_gs(
            effective_desc,
            effective_variant,
            stages,
            &compiled_entries,
        )?;
        if self.gpl_active && only_vs_fs {
            let (handle, driver_cache_hit, tier2_template) = finish_gpl_graphics_pipeline(
                self.device,
                self.cache,
                FinishGplArgs {
                    desc: effective_desc,
                    variant: effective_variant,
                    stages,
                    compiled_entries,
                    geometry: rectlist_gs,
                    layout_digest,
                    layout_handle,
                    capture_tier2_template: self.capture_tier2_template,
                },
            )?;
            return Ok(BuiltPipeline {
                handle,
                tier: PipelineTier::Tier1FastLinked,
                driver_cache_hit,
                compile_nanos: elapsed_nanos(started),
                tier2_template,
                metadata,
            });
        }
        let mut compiled_stages: Vec<CompiledShaderStage> = compiled_entries
            .into_iter()
            .map(|(_, _, entry)| entry.stage.clone())
            .collect();
        if let Some((_, gs_stage)) = rectlist_gs {
            compiled_stages.push(gs_stage);
        }
        let created = self.device.create_monolithic_graphics_pipeline(
            effective_desc,
            effective_variant,
            &compiled_stages,
            layout_handle,
        )?;
        let tier2_template = self.capture_tier2_template.then(|| {
            build_graphics_tier2_template(
                layout_handle,
                None,
                effective_desc,
                effective_variant,
                stages,
                compiled_stages,
            )
        });
        Ok(BuiltPipeline {
            handle: created.handle,
            tier: PipelineTier::Tier1Monolithic,
            driver_cache_hit: created.driver_cache_hit,
            compile_nanos: elapsed_nanos(started),
            tier2_template,
            metadata,
        })
    }

    pub fn build_compute_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        stage: StageBytecodeRef<'_>,
    ) -> Result<BuiltPipeline, GfxError> {
        let started = Instant::now();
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
        let (compiled_entries, inline_samplers) = self.compile_pipeline_stages(
            &[stage],
            root_layout,
            false,
            FragmentOutputTypes::default(),
        )?;
        let (_, _, compiled) =
            compiled_entries
                .into_iter()
                .next()
                .ok_or(GfxError::PipelineFailed {
                    reason: PipelineErrorKind::MissingRequiredStage {
                        stage: ShaderStage::Compute,
                    },
                })?;
        let layout_desc =
            build_pipeline_layout_desc(&[compiled.as_ref()], self.layout_heap_caps())?;
        let metadata = build_pipeline_metadata(
            &layout_desc,
            &[compiled.as_ref()],
            root_layout,
            inline_samplers,
            Some(compiled.workgroup_size),
        );
        let (_, layout_handle) = self.get_or_create_layout(&layout_desc)?;
        let created = self
            .device
            .create_compute_pipeline(&compiled.stage, layout_handle)?;
        let tier2_template = self.capture_tier2_template.then(|| {
            build_compute_tier2_template(layout_handle, desc, stage, compiled.stage.clone())
        });
        Ok(BuiltPipeline {
            handle: created.handle,
            tier: PipelineTier::Tier1Monolithic,
            driver_cache_hit: created.driver_cache_hit,
            compile_nanos: elapsed_nanos(started),
            tier2_template,
            metadata,
        })
    }
}
