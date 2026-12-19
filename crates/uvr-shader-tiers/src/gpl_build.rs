// SPDX-License-Identifier: MIT

use std::sync::{Mutex, MutexGuard};

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DescriptorBindingKind, DrawVariantKey, GfxError,
    GraphicsDevice, InlineSamplerBinding, PipelineErrorKind, PipelineHandle, PipelineKind,
    PipelineLayoutDesc, PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart,
    PipelineLinkMode, PipelineStateDescriptor, PipelineTier, ShaderStage, StageBytecodeRef,
};
use uvr_shader_core::{IrModule, LoweringTarget, ShaderStageTools, VertexInputSemantic};

use crate::cache::{LibraryKind, ResolverCache, Tier2BuildTemplate};
use crate::compile::{
    CompiledStageEntry, LiftedStageEntry, build_pipeline_layout_desc, emit_stage, lift_stage,
    resolve_vertex_inputs,
};
use crate::inline_samplers::assign_pipeline_inline_samplers;
use crate::keys::{
    emitted_stage_cache_key, fragment_output_key, fragment_shader_key, layout_cache_key,
    pre_raster_key, stage_cache_key, vertex_input_key,
};

pub struct BuiltPipeline {
    pub handle: PipelineHandle,
    pub tier: PipelineTier,
    pub tier2_template: Option<Box<Tier2BuildTemplate>>,
    pub descriptor_slot_count: u32,
    pub sampler_slot_count: u32,
    pub inline_samplers: Vec<InlineSamplerBinding>,
    pub compute_workgroup_size: Option<[u32; 3]>,
}

fn layout_slot_counts(layout_desc: &PipelineLayoutDesc) -> (u32, u32) {
    layout_desc
        .bindings
        .iter()
        .fold((0u32, 0u32), |(desc, samp), b| {
            let next = b.binding.saturating_add(1);
            if b.kind == DescriptorBindingKind::Sampler {
                (desc, samp.max(next))
            } else {
                (desc.max(next), samp)
            }
        })
}

pub struct PipelineBuilder<'a> {
    pub device: &'a dyn GraphicsDevice,
    pub tools: &'a ShaderStageTools,
    pub target: &'a LoweringTarget,
    pub gpl_active: bool,
    pub capture_tier2_template: bool,
    pub cache: &'a Mutex<ResolverCache>,
}

struct GplLinkRequest<'a> {
    desc: &'a PipelineStateDescriptor,
    variant: &'a DrawVariantKey,
    vs_digest: ContentDigest,
    vs_stage: &'a CompiledShaderStage,
    fs: Option<(ContentDigest, &'a CompiledShaderStage)>,
    layout_digest: ContentDigest,
    layout_handle: PipelineLayoutHandle,
}

fn validate_graphics_stages(
    desc: &PipelineStateDescriptor,
    stages: &[StageBytecodeRef<'_>],
) -> Result<bool, GfxError> {
    if desc.kind == PipelineKind::Mesh {
        return Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Mesh,
            },
        });
    }
    if desc.kind != PipelineKind::Graphics {
        return Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::UnsupportedShaderStage {
                stage: ShaderStage::Compute,
            },
        });
    }
    for &(req_stage, req_digest) in &desc.stage_digests {
        if !stages
            .iter()
            .any(|s| s.stage == req_stage && s.digest == req_digest)
        {
            return Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::MissingRequiredStage { stage: req_stage },
            });
        }
    }
    if !stages.iter().any(|s| s.stage == ShaderStage::Vertex) {
        return Err(GfxError::PipelineFailed {
            reason: PipelineErrorKind::MissingRequiredStage {
                stage: ShaderStage::Vertex,
            },
        });
    }
    let only_vs_fs = stages
        .iter()
        .all(|s| matches!(s.stage, ShaderStage::Vertex | ShaderStage::Fragment));
    Ok(only_vs_fs)
}

type CompiledStageList = Vec<(ShaderStage, ContentDigest, CompiledStageEntry)>;

impl PipelineBuilder<'_> {
    fn lock_cache(&self) -> Result<MutexGuard<'_, ResolverCache>, GfxError> {
        self.cache
            .lock()
            .map_err(|_| GfxError::SynchronizationPoisoned)
    }

    fn get_or_lift_stage(
        &self,
        stage_ref: StageBytecodeRef<'_>,
    ) -> Result<LiftedStageEntry, GfxError> {
        let key = stage_cache_key(stage_ref.stage, stage_ref.digest);
        {
            let cache = self.lock_cache()?;
            if let Some(existing) = cache.lifted_stages.get(&key) {
                return Ok(existing.clone());
            }
        }
        let lifted = lift_stage(self.tools, stage_ref)?;
        let mut cache = self.lock_cache()?;
        if let Some(existing) = cache.lifted_stages.get(&key) {
            return Ok(existing.clone());
        }
        cache.lifted_stages.extend([(key, lifted.clone())]);
        Ok(lifted)
    }

    fn get_or_emit_stage(
        &self,
        stage_ref: StageBytecodeRef<'_>,
        inline_remap: &[(u32, u32)],
        module: &IrModule,
        vertex_inputs: Vec<VertexInputSemantic>,
    ) -> Result<(ContentDigest, CompiledStageEntry), GfxError> {
        let key = emitted_stage_cache_key(stage_ref.stage, stage_ref.digest, inline_remap)?;
        {
            let cache = self.lock_cache()?;
            if let Some(existing) = cache.compiled_stages.get(&key) {
                return Ok((key, existing.clone()));
            }
        }
        let compiled = emit_stage(self.tools, self.target, stage_ref, module, vertex_inputs)?;
        let mut cache = self.lock_cache()?;
        if let Some(existing) = cache.compiled_stages.get(&key) {
            return Ok((key, existing.clone()));
        }
        cache.compiled_stages.extend([(key, compiled.clone())]);
        Ok((key, compiled))
    }

    fn get_or_create_layout(
        &self,
        layout_desc: &PipelineLayoutDesc,
    ) -> Result<(ContentDigest, PipelineLayoutHandle), GfxError> {
        let key = layout_cache_key(layout_desc)?;
        {
            let cache = self.lock_cache()?;
            if let Some(&handle) = cache.layouts.get(&key) {
                return Ok((key, handle));
            }
        }
        let handle = self.device.create_pipeline_layout(layout_desc)?;
        let winner = {
            let mut cache = self.lock_cache()?;
            if let Some(&existing) = cache.layouts.get(&key) {
                Some(existing)
            } else {
                cache.layouts.extend([(key, handle)]);
                None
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

    fn get_or_create_library(
        &self,
        kind: LibraryKind,
        key: ContentDigest,
        part: &PipelineLibraryPart,
        layout: PipelineLayoutHandle,
    ) -> Result<PipelineLibraryHandle, GfxError> {
        {
            let cache = self.lock_cache()?;
            if let Some(handle) = cache.lookup_library(kind, key) {
                return Ok(handle);
            }
        }
        let handle = self.device.create_graphics_pipeline_library(part, layout)?;
        let insert_res = {
            let mut cache = self.lock_cache()?;
            cache.insert_library(kind, key, handle)
        };
        match insert_res {
            Ok(inserted) => Ok(inserted),
            Err(existing) => {
                if let Err(err) = self.device.destroy_pipeline_library(handle) {
                    eprintln!(
                        "uvr-shader-tiers: failed destroying duplicate library {handle}: {err}"
                    );
                }
                Ok(existing)
            }
        }
    }

    fn link_gpl_graphics(
        &self,
        req: &GplLinkRequest<'_>,
    ) -> Result<(PipelineHandle, [PipelineLibraryHandle; 4]), GfxError> {
        let (color_formats, depth_format) = req.desc.effective_render_target_formats(req.variant);
        let rasterizer = req.desc.effective_rasterizer(req.variant);

        let vi_key = vertex_input_key(
            &req.desc.input_elements,
            &req.variant.vertex_strides,
            req.desc.topology_class,
            req.variant.primitive_topology,
            req.desc.strip_cut,
        )?;
        let vi_part = PipelineLibraryPart::VertexInput {
            input_elements: req.desc.input_elements.clone(),
            vertex_strides: req.variant.vertex_strides.clone(),
            topology_class: req.desc.topology_class,
            primitive_topology: req.variant.primitive_topology,
            strip_cut: req.desc.strip_cut,
        };
        let vi_handle = self.get_or_create_library(
            LibraryKind::VertexInput,
            vi_key,
            &vi_part,
            req.layout_handle,
        )?;

        let pr_key = pre_raster_key(
            req.vs_digest,
            &rasterizer,
            req.desc.topology_class,
            req.layout_digest,
        );
        let pr_part = PipelineLibraryPart::PreRasterization {
            vertex: req.vs_stage.clone(),
            rasterizer,
            topology_class: req.desc.topology_class,
        };
        let pr_handle = self.get_or_create_library(
            LibraryKind::PreRasterization,
            pr_key,
            &pr_part,
            req.layout_handle,
        )?;

        let frag_shader_key = fragment_shader_key(
            req.fs.map(|(digest, _)| digest),
            &req.desc.depth_stencil,
            depth_format,
            req.desc.sample_count,
            req.desc.sample_mask,
            req.desc.blend.alpha_to_coverage_enable,
            req.layout_digest,
        );
        let frag_shader_part = PipelineLibraryPart::FragmentShader {
            fragment: req.fs.map(|(_, stage)| stage.clone()),
            depth_stencil: req.desc.depth_stencil,
            depth_format,
            sample_count: req.desc.sample_count,
            sample_mask: req.desc.sample_mask,
            alpha_to_coverage_enable: req.desc.blend.alpha_to_coverage_enable,
        };
        let frag_shader_lib = self.get_or_create_library(
            LibraryKind::FragmentShader,
            frag_shader_key,
            &frag_shader_part,
            req.layout_handle,
        )?;

        let frag_output_key = fragment_output_key(
            &color_formats,
            depth_format,
            &req.desc.blend,
            req.desc.sample_count,
            req.desc.sample_mask,
        )?;
        let frag_output_part = PipelineLibraryPart::FragmentOutput {
            color_formats,
            depth_format,
            blend: req.desc.blend,
            sample_count: req.desc.sample_count,
            sample_mask: req.desc.sample_mask,
        };
        let frag_output_lib = self.get_or_create_library(
            LibraryKind::FragmentOutput,
            frag_output_key,
            &frag_output_part,
            req.layout_handle,
        )?;

        let libs = [vi_handle, pr_handle, frag_shader_lib, frag_output_lib];
        let handle = self.device.link_graphics_pipeline(
            &libs,
            req.layout_handle,
            PipelineLinkMode::FastLink,
        )?;
        Ok((handle, libs))
    }

    fn compile_pipeline_stages(
        &self,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<(CompiledStageList, Vec<InlineSamplerBinding>), GfxError> {
        let mut lifted_modules = Vec::with_capacity(stages.len());
        let mut lifted_vertex_inputs = Vec::with_capacity(stages.len());
        for &stage_ref in stages {
            let lifted = self.get_or_lift_stage(stage_ref)?;
            lifted_modules.push(lifted.module);
            lifted_vertex_inputs.push(lifted.vertex_inputs);
        }
        let assigned_inline = assign_pipeline_inline_samplers(&mut lifted_modules)?;
        let mut compiled_entries = Vec::with_capacity(stages.len());
        for (((&stage_ref, remap), module), vertex_inputs) in stages
            .iter()
            .zip(&assigned_inline.stage_remaps)
            .zip(&lifted_modules)
            .zip(lifted_vertex_inputs)
        {
            let (emitted_key, entry) =
                self.get_or_emit_stage(stage_ref, remap, module, vertex_inputs)?;
            compiled_entries.push((stage_ref.stage, emitted_key, entry));
        }
        Ok((compiled_entries, assigned_inline.bindings))
    }

    pub fn build_graphics_pipeline(
        &self,
        desc: &PipelineStateDescriptor,
        variant: &DrawVariantKey,
        stages: &[StageBytecodeRef<'_>],
    ) -> Result<BuiltPipeline, GfxError> {
        let only_vs_fs = validate_graphics_stages(desc, stages)?;
        let (compiled_entries, inline_samplers) = self.compile_pipeline_stages(stages)?;

        let entry_refs: Vec<&CompiledStageEntry> =
            compiled_entries.iter().map(|(_, _, e)| e).collect();
        let layout_desc = build_pipeline_layout_desc(&entry_refs)?;
        let (descriptor_slot_count, sampler_slot_count) = layout_slot_counts(&layout_desc);
        let (layout_digest, layout_handle) = self.get_or_create_layout(&layout_desc)?;

        let vs_inputs = compiled_entries
            .iter()
            .find(|(st, _, _)| *st == ShaderStage::Vertex)
            .map_or(&[][..], |(_, _, entry)| entry.vertex_inputs.as_slice());
        let (resolved_desc, resolved_variant) =
            if !vs_inputs.is_empty() && !desc.input_elements.is_empty() {
                let (input_elements, vertex_strides) =
                    resolve_vertex_inputs(&desc.input_elements, &variant.vertex_strides, vs_inputs);
                let mut next_desc = desc.clone();
                next_desc.input_elements = input_elements;
                let mut next_variant = variant.clone();
                next_variant.vertex_strides = vertex_strides;
                (Some(next_desc), Some(next_variant))
            } else {
                (None, None)
            };
        let effective_desc = resolved_desc.as_ref().unwrap_or(desc);
        let effective_variant = resolved_variant.as_ref().unwrap_or(variant);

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
            let (handle, libs) = self.link_gpl_graphics(&req)?;
            let tier2_template = self.capture_tier2_template.then(|| {
                Box::new(Tier2BuildTemplate {
                    layout: layout_handle,
                    gpl_libraries: Some(libs),
                    desc: effective_desc.clone(),
                    variant: effective_variant.clone(),
                    compiled_stages: compiled_entries
                        .into_iter()
                        .map(|(_, _, entry)| entry.stage)
                        .collect(),
                })
            });
            return Ok(BuiltPipeline {
                handle,
                tier: PipelineTier::Tier1FastLinked,
                tier2_template,
                descriptor_slot_count,
                sampler_slot_count,
                inline_samplers,
                compute_workgroup_size: None,
            });
        }

        let compiled_stages: Vec<CompiledShaderStage> = compiled_entries
            .into_iter()
            .map(|(_, _, entry)| entry.stage)
            .collect();
        let handle = self.device.create_monolithic_graphics_pipeline(
            effective_desc,
            effective_variant,
            &compiled_stages,
            layout_handle,
        )?;
        Ok(BuiltPipeline {
            handle,
            tier: PipelineTier::Tier1Monolithic,
            tier2_template: None,
            descriptor_slot_count,
            sampler_slot_count,
            inline_samplers,
            compute_workgroup_size: None,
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
        let lifted = self.get_or_lift_stage(stage)?;
        let mut modules = [lifted.module];
        let assigned_inline = assign_pipeline_inline_samplers(&mut modules)?;
        let (_, compiled) = self.get_or_emit_stage(
            stage,
            &assigned_inline.stage_remaps[0],
            &modules[0],
            lifted.vertex_inputs,
        )?;
        let layout_desc = build_pipeline_layout_desc(&[&compiled])?;
        let inline_samplers = assigned_inline.bindings;
        let (descriptor_slot_count, sampler_slot_count) = layout_slot_counts(&layout_desc);
        let (_, layout_handle) = self.get_or_create_layout(&layout_desc)?;
        let handle = self
            .device
            .create_compute_pipeline(&compiled.stage, layout_handle)?;
        Ok(BuiltPipeline {
            handle,
            tier: PipelineTier::Tier1Monolithic,
            tier2_template: None,
            descriptor_slot_count,
            sampler_slot_count,
            inline_samplers,
            compute_workgroup_size: Some(compiled.workgroup_size),
        })
    }
}
