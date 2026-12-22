// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, GfxError, GpuFeatureFlags, GraphicsDevice,
    PipelineErrorKind, PipelineHandle, PipelineLayoutHandle, PipelineLibraryHandle,
    PipelineLibraryPart, PipelineLinkMode, PipelineStateDescriptor, PixelFormat, ShaderStage,
    StageBytecodeRef,
};
use uvr_shader_core::{
    FragmentOutputTypes, IrModule, LoweringProfile, OptimizationProfile, RectListVaryingDesc,
    ShaderStageTools, optimize_module,
};

use crate::cache_actor::{CacheStore, map_actor_ask_error};
use crate::compile::{emit_stage_with_profile, lift_stage};
use crate::cost_model::{IrCharacteristics, Tier2Candidate, scan_ir_characteristics};
use crate::inline_samplers::rewrite_pipeline_inline_samplers;
use crate::keys::stage_cache_key;
use crate::rectlist_stage::{build_rectlist_geometry_stage, needs_rectlist_geometry_stage};
use crate::winners_codec::Tier2Strategy;
use crate::worker_types::Tier2Job;

#[derive(Debug, Clone)]
pub struct Tier2StageSource {
    pub stage: ShaderStage,
    pub digest: ContentDigest,
    pub bytes: Arc<[u8]>,
}

#[derive(Debug, Clone)]
pub enum Tier2TemplateKind {
    Graphics {
        gpl_libraries: Option<[PipelineLibraryHandle; 4]>,
        variant: DrawVariantKey,
        color_formats: Vec<PixelFormat>,
        dual_src_blend: bool,
    },
    Compute,
}

#[derive(Debug, Clone)]
pub struct Tier2BuildTemplate {
    pub kind: Tier2TemplateKind,
    pub layout: PipelineLayoutHandle,
    pub desc: PipelineStateDescriptor,
    pub stage_sources: Vec<Tier2StageSource>,
    pub tier1_compiled_stages: Vec<CompiledShaderStage>,
}

impl Tier2BuildTemplate {
    #[must_use]
    pub const fn has_gpl_libraries(&self) -> bool {
        matches!(
            self.kind,
            Tier2TemplateKind::Graphics {
                gpl_libraries: Some(_),
                ..
            }
        )
    }

    #[must_use]
    pub fn color_formats(&self) -> &[PixelFormat] {
        match &self.kind {
            Tier2TemplateKind::Graphics { color_formats, .. } => color_formats,
            Tier2TemplateKind::Compute => &[],
        }
    }

    #[must_use]
    pub const fn dual_src_blend(&self) -> bool {
        match self.kind {
            Tier2TemplateKind::Graphics { dual_src_blend, .. } => dual_src_blend,
            Tier2TemplateKind::Compute => false,
        }
    }
}

#[derive(Clone)]
pub struct Tier2BuildEnv {
    pub device: Arc<dyn GraphicsDevice>,
    pub tools: Arc<ShaderStageTools>,
    pub cache: Arc<CacheStore>,
}

pub struct BuiltTier2 {
    pub handle: PipelineHandle,
    pub strategy: Tier2Strategy,
    pub profile: LoweringProfile,
    pub ir_chars: IrCharacteristics,
}

#[must_use]
pub fn build_graphics_tier2_template(
    layout: PipelineLayoutHandle,
    gpl_libraries: Option<[PipelineLibraryHandle; 4]>,
    desc: &PipelineStateDescriptor,
    variant: &DrawVariantKey,
    stages: &[StageBytecodeRef<'_>],
    tier1_compiled_stages: Vec<CompiledShaderStage>,
) -> Box<Tier2BuildTemplate> {
    let (color_formats, _) = desc.effective_render_target_formats(variant);
    let stage_sources = stages
        .iter()
        .map(|s| Tier2StageSource {
            stage: s.stage,
            digest: s.digest,
            bytes: Arc::from(s.bytes),
        })
        .collect();
    Box::new(Tier2BuildTemplate {
        kind: Tier2TemplateKind::Graphics {
            gpl_libraries,
            variant: variant.clone(),
            color_formats,
            dual_src_blend: desc.blend.uses_dual_src_blend(),
        },
        layout,
        desc: desc.clone(),
        stage_sources,
        tier1_compiled_stages,
    })
}

#[must_use]
pub fn build_compute_tier2_template(
    layout: PipelineLayoutHandle,
    desc: &PipelineStateDescriptor,
    stage: StageBytecodeRef<'_>,
    tier1_compiled_stage: CompiledShaderStage,
) -> Box<Tier2BuildTemplate> {
    Box::new(Tier2BuildTemplate {
        kind: Tier2TemplateKind::Compute,
        layout,
        desc: desc.clone(),
        stage_sources: vec![Tier2StageSource {
            stage: stage.stage,
            digest: stage.digest,
            bytes: Arc::from(stage.bytes),
        }],
        tier1_compiled_stages: vec![tier1_compiled_stage],
    })
}

struct TempLibraryGuard<'a> {
    device: &'a dyn GraphicsDevice,
    handles: Vec<PipelineLibraryHandle>,
}

impl Drop for TempLibraryGuard<'_> {
    fn drop(&mut self) {
        for handle in self.handles.drain(..) {
            if let Err(err) = self.device.destroy_pipeline_library(handle) {
                eprintln!(
                    "uvr-shader-tiers: failed destroying temporary tier2 library {handle}: {err}"
                );
            }
        }
    }
}

fn maybe_append_rectlist_gs(
    env: &Tier2BuildEnv,
    template: &Tier2BuildTemplate,
    vs_outputs: &[RectListVaryingDesc],
    ps_flat_inputs: &[u32],
    relowered: &mut Vec<CompiledShaderStage>,
) -> Result<(), GfxError> {
    if let Tier2TemplateKind::Graphics { variant, .. } = &template.kind
        && needs_rectlist_geometry_stage(
            &template.desc,
            variant,
            template
                .stage_sources
                .iter()
                .any(|s| s.stage == ShaderStage::Geometry),
            env.device
                .capabilities()
                .features
                .contains(GpuFeatureFlags::GEOMETRY_SHADER),
        )
    {
        let (_, gs_stage) = build_rectlist_geometry_stage(&env.tools, vs_outputs, ps_flat_inputs)?;
        relowered.push(gs_stage);
    }
    Ok(())
}

fn reoptimize_and_emit_stages(
    env: &Tier2BuildEnv,
    template: &Tier2BuildTemplate,
    candidate: Tier2Candidate,
) -> Result<(Vec<CompiledShaderStage>, IrCharacteristics), GfxError> {
    let root_layout = template.desc.root_argument_layout.as_ref();
    let mut lifted_entries = Vec::with_capacity(template.stage_sources.len());
    let mut has_inline_samplers = false;
    for src in &template.stage_sources {
        let stage_ref = StageBytecodeRef {
            stage: src.stage,
            digest: src.digest,
            bytes: src.bytes.as_ref(),
        };
        let key = stage_cache_key(src.stage, src.digest, root_layout)?;
        let lifted = match env
            .cache
            .get_lifted_stage(key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        {
            Some(existing) => existing,
            None => Arc::new(lift_stage(&env.tools, stage_ref, root_layout)?),
        };
        if lifted
            .module
            .bindings
            .iter()
            .any(|b| b.kind.inline_sampler().is_some())
        {
            has_inline_samplers = true;
        }
        lifted_entries.push(lifted);
    }
    let rewritten_modules = if has_inline_samplers {
        let mut modules: Vec<IrModule> = lifted_entries.iter().map(|e| e.module.clone()).collect();
        rewrite_pipeline_inline_samplers(&mut modules)?;
        Some(modules)
    } else {
        None
    };
    let module_refs: Vec<&IrModule> = match &rewritten_modules {
        Some(modules) => modules.iter().collect(),
        None => lifted_entries.iter().map(|e| &e.module).collect(),
    };
    let ir_chars = scan_ir_characteristics(&module_refs);
    let dual_src_blend = template.dual_src_blend();

    let mut relowered = Vec::with_capacity(template.stage_sources.len());
    let mut vs_outputs: Vec<RectListVaryingDesc> = Vec::new();
    let mut ps_flat_inputs: Vec<u32> = Vec::new();
    for ((src, &module), lifted) in template
        .stage_sources
        .iter()
        .zip(&module_refs)
        .zip(&lifted_entries)
    {
        let optimized =
            optimize_module(module, OptimizationProfile::Tier2HotThroughput).map_err(|err| {
                eprintln!(
                    "uvr-shader-tiers: tier2 IR optimization failed stage={:?} digest={} err={err}",
                    src.stage, src.digest
                );
                GfxError::PipelineFailed {
                    reason: PipelineErrorKind::ShaderCompilationFailed { stage: src.stage },
                }
            })?;
        let stage_dual_src = src.stage == ShaderStage::Fragment && dual_src_blend;
        let mut stage_profile = candidate.profile.sanitized();
        stage_profile.target = stage_profile.target.with_dual_src_blend(stage_dual_src);
        stage_profile.fragment_output_types = if src.stage == ShaderStage::Fragment {
            FragmentOutputTypes::from_pixel_formats(template.color_formats())
        } else {
            FragmentOutputTypes::default()
        };
        let stage_profile = stage_profile.sanitized();
        let stage_ref = StageBytecodeRef {
            stage: src.stage,
            digest: src.digest,
            bytes: src.bytes.as_ref(),
        };
        let compiled = emit_stage_with_profile(
            &env.tools,
            &stage_profile,
            stage_ref,
            &optimized,
            lifted.vertex_inputs.clone(),
        )?;
        if src.stage == ShaderStage::Vertex {
            vs_outputs = compiled.vs_outputs;
        } else if src.stage == ShaderStage::Fragment {
            ps_flat_inputs = compiled.ps_flat_inputs;
        }
        relowered.push(compiled.stage);
    }
    maybe_append_rectlist_gs(env, template, &vs_outputs, &ps_flat_inputs, &mut relowered)?;
    Ok((relowered, ir_chars))
}

fn link_tier2_gpl(
    device: &dyn GraphicsDevice,
    template: &Tier2BuildTemplate,
    variant: &DrawVariantKey,
    base_libs: [PipelineLibraryHandle; 4],
    relowered: &[CompiledShaderStage],
) -> Result<PipelineHandle, GfxError> {
    if relowered == template.tier1_compiled_stages.as_slice() {
        let created = device.link_graphics_pipeline(
            &base_libs,
            template.layout,
            PipelineLinkMode::LinkTimeOptimized,
        )?;
        return Ok(created.handle);
    }
    let mut temp = TempLibraryGuard {
        device,
        handles: Vec::new(),
    };
    let (_, depth_format) = template.desc.effective_render_target_formats(variant);
    let rasterizer = template.desc.effective_rasterizer(variant);
    let vs_stage = relowered
        .iter()
        .find(|s| s.stage == ShaderStage::Vertex)
        .ok_or(GfxError::PipelineFailed {
            reason: PipelineErrorKind::MissingRequiredStage {
                stage: ShaderStage::Vertex,
            },
        })?;
    let gs_stage = relowered
        .iter()
        .find(|s| s.stage == ShaderStage::Geometry)
        .cloned();
    let pr_part = PipelineLibraryPart::PreRasterization {
        vertex: vs_stage.clone(),
        geometry: gs_stage,
        rasterizer,
        topology_class: template.desc.topology_class,
    };
    let pr_lib = device.create_graphics_pipeline_library(&pr_part, template.layout)?;
    temp.handles.push(pr_lib.handle);

    let fs_stage = relowered
        .iter()
        .find(|s| s.stage == ShaderStage::Fragment)
        .cloned();
    let fs_part = PipelineLibraryPart::FragmentShader {
        fragment: fs_stage,
        depth_stencil: template.desc.depth_stencil,
        depth_format,
        sample_count: template.desc.sample_count,
        sample_mask: template.desc.sample_mask,
        alpha_to_coverage_enable: template.desc.blend.alpha_to_coverage_enable,
    };
    let fs_lib = device.create_graphics_pipeline_library(&fs_part, template.layout)?;
    temp.handles.push(fs_lib.handle);

    let libs = [base_libs[0], pr_lib.handle, fs_lib.handle, base_libs[3]];
    let created = device.link_graphics_pipeline(
        &libs,
        template.layout,
        PipelineLinkMode::LinkTimeOptimized,
    )?;
    drop(temp);
    Ok(created.handle)
}

pub fn build_tier2_pipeline(env: &Tier2BuildEnv, job: &Tier2Job) -> Result<BuiltTier2, GfxError> {
    let template = &job.template;
    let (relowered, ir_chars) = reoptimize_and_emit_stages(env, template, job.candidate)?;
    match &template.kind {
        Tier2TemplateKind::Compute => {
            let stage = relowered.first().ok_or(GfxError::PipelineFailed {
                reason: PipelineErrorKind::MissingRequiredStage {
                    stage: ShaderStage::Compute,
                },
            })?;
            let created = env.device.create_compute_pipeline(stage, template.layout)?;
            Ok(BuiltTier2 {
                handle: created.handle,
                strategy: Tier2Strategy::Monolithic,
                profile: job.candidate.profile.sanitized(),
                ir_chars,
            })
        }
        Tier2TemplateKind::Graphics {
            gpl_libraries,
            variant,
            ..
        } => {
            if job.candidate.strategy == Tier2Strategy::LinkTimeOptimized
                && let Some(base_libs) = *gpl_libraries
            {
                match link_tier2_gpl(
                    env.device.as_ref(),
                    template,
                    variant,
                    base_libs,
                    &relowered,
                ) {
                    Ok(handle) => {
                        return Ok(BuiltTier2 {
                            handle,
                            strategy: Tier2Strategy::LinkTimeOptimized,
                            profile: job.candidate.profile.sanitized(),
                            ir_chars,
                        });
                    }
                    Err(err) => {
                        eprintln!(
                            "uvr-shader-tiers: LTO link failed for {}, trying monolithic fallback: {err}",
                            job.key.digest
                        );
                    }
                }
            }
            let created = env.device.create_monolithic_graphics_pipeline(
                &template.desc,
                variant,
                &relowered,
                template.layout,
            )?;
            Ok(BuiltTier2 {
                handle: created.handle,
                strategy: Tier2Strategy::Monolithic,
                profile: job.candidate.profile.sanitized(),
                ir_chars,
            })
        }
    }
}
