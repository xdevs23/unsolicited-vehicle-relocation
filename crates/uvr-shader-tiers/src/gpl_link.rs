// SPDX-License-Identifier: MIT

use std::sync::Arc;

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, GfxError, GpuFeatureFlags, GraphicsDevice,
    PipelineErrorKind, PipelineHandle, PipelineLayoutHandle, PipelineLibraryHandle,
    PipelineLibraryPart, PipelineLinkMode, PipelineStateDescriptor, PixelFormat, ShaderStage,
    StageBytecodeOwned, StageBytecodeRef,
};
use uvr_shader_core::{FragmentOutputTypes, RectListVaryingDesc, VertexInputSemantic};

use crate::cache::{LibraryKind, ResolverCache};
use crate::cache_actor::{CacheStore, map_actor_ask_error};
use crate::compile::{
    CompiledStageEntry, LayoutHeapCaps, build_pipeline_layout_desc, resolve_vertex_inputs,
    validate_graphics_stages,
};
use crate::keys::{
    emitted_stage_cache_key, fragment_output_key, fragment_shader_key, layout_cache_key,
    pre_raster_key, vertex_input_key,
};
use crate::rectlist_stage::{
    merge_rectlist_varyings, needs_rectlist_geometry_stage, rectlist_geometry_digest,
};
use crate::stage_slots::CompiledStageList;
use crate::tier2_build::{Tier2BuildTemplate, build_graphics_tier2_template};

pub struct GplLinkRequest<'a> {
    pub desc: &'a PipelineStateDescriptor,
    pub variant: &'a DrawVariantKey,
    pub vs_digest: ContentDigest,
    pub vs_stage: &'a CompiledShaderStage,
    pub geometry: Option<([u8; 32], &'a CompiledShaderStage)>,
    pub fs: Option<(ContentDigest, &'a CompiledShaderStage)>,
    pub layout_digest: ContentDigest,
    pub layout_handle: PipelineLayoutHandle,
}

pub struct LinkedGplPipeline {
    pub handle: PipelineHandle,
    pub libraries: [PipelineLibraryHandle; 4],
    pub driver_cache_hit: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LibraryLoadSource {
    InMemory,
    DriverCacheHit,
    DriverCompiled,
}

struct ResolvedLibrary {
    handle: PipelineLibraryHandle,
    source: LibraryLoadSource,
}

fn get_or_create_library(
    device: &dyn GraphicsDevice,
    cache: &CacheStore,
    kind: LibraryKind,
    key: ContentDigest,
    part: &PipelineLibraryPart,
    layout: PipelineLayoutHandle,
) -> Result<ResolvedLibrary, GfxError> {
    if let Some(handle) = cache
        .get_library(kind, key)
        .map_err(|err| map_actor_ask_error("cache", err))?
    {
        return Ok(ResolvedLibrary {
            handle,
            source: LibraryLoadSource::InMemory,
        });
    }
    let created = device.create_graphics_pipeline_library(part, layout)?;
    let insert_res = match cache.insert_library(kind, key, created.handle) {
        Ok(res) => res,
        Err(err) => {
            if let Err(destroy_err) = device.destroy_pipeline_library(created.handle) {
                eprintln!(
                    "uvr-shader-tiers: failed destroying library {} after cache error: {destroy_err}",
                    created.handle
                );
            }
            return Err(map_actor_ask_error("cache", err));
        }
    };
    match insert_res {
        Ok(inserted) => Ok(ResolvedLibrary {
            handle: inserted,
            source: if created.driver_cache_hit {
                LibraryLoadSource::DriverCacheHit
            } else {
                LibraryLoadSource::DriverCompiled
            },
        }),
        Err(existing) => {
            if let Err(err) = device.destroy_pipeline_library(created.handle) {
                eprintln!(
                    "uvr-shader-tiers: failed destroying duplicate library {}: {err}",
                    created.handle
                );
            }
            Ok(ResolvedLibrary {
                handle: existing,
                source: LibraryLoadSource::InMemory,
            })
        }
    }
}

fn resolve_non_shader_libraries(
    device: &dyn GraphicsDevice,
    cache: &CacheStore,
    req: &GplLinkRequest<'_>,
    color_formats: Vec<PixelFormat>,
    depth_format: PixelFormat,
) -> Result<(PipelineLibraryHandle, PipelineLibraryHandle), GfxError> {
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
    let vi_lib = get_or_create_library(
        device,
        cache,
        LibraryKind::VertexInput,
        vi_key,
        &vi_part,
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
    let frag_output_lib = get_or_create_library(
        device,
        cache,
        LibraryKind::FragmentOutput,
        frag_output_key,
        &frag_output_part,
        req.layout_handle,
    )?;

    Ok((vi_lib.handle, frag_output_lib.handle))
}

pub fn link_gpl_graphics(
    device: &dyn GraphicsDevice,
    cache: &CacheStore,
    req: &GplLinkRequest<'_>,
) -> Result<LinkedGplPipeline, GfxError> {
    let (color_formats, depth_format) = req.desc.effective_render_target_formats(req.variant);
    let rasterizer = req.desc.effective_rasterizer(req.variant);

    let (vi_handle, frag_output_handle) =
        resolve_non_shader_libraries(device, cache, req, color_formats, depth_format)?;

    let pr_key = pre_raster_key(
        req.vs_digest,
        req.geometry.map(|(digest, _)| digest),
        &rasterizer,
        req.desc.topology_class,
        req.layout_digest,
    );
    let pr_part = PipelineLibraryPart::PreRasterization {
        vertex: req.vs_stage.clone(),
        geometry: req.geometry.map(|(_, stage)| stage.clone()),
        rasterizer,
        topology_class: req.desc.topology_class,
    };
    let pr_lib = get_or_create_library(
        device,
        cache,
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
    let frag_shader_lib = get_or_create_library(
        device,
        cache,
        LibraryKind::FragmentShader,
        frag_shader_key,
        &frag_shader_part,
        req.layout_handle,
    )?;

    let libraries = [
        vi_handle,
        pr_lib.handle,
        frag_shader_lib.handle,
        frag_output_handle,
    ];
    let linked =
        device.link_graphics_pipeline(&libraries, req.layout_handle, PipelineLinkMode::FastLink)?;
    let fragment_source = req.fs.map(|_| frag_shader_lib.source);
    let any_shader_compiled = matches!(pr_lib.source, LibraryLoadSource::DriverCompiled)
        || matches!(fragment_source, Some(LibraryLoadSource::DriverCompiled));
    let any_driver_hit = matches!(pr_lib.source, LibraryLoadSource::DriverCacheHit)
        || matches!(fragment_source, Some(LibraryLoadSource::DriverCacheHit))
        || linked.driver_cache_hit;
    let driver_cache_hit = !any_shader_compiled && any_driver_hit;
    Ok(LinkedGplPipeline {
        handle: linked.handle,
        libraries,
        driver_cache_hit,
    })
}

pub(crate) struct FinishGplArgs<'a> {
    pub(crate) desc: &'a PipelineStateDescriptor,
    pub(crate) variant: &'a DrawVariantKey,
    pub(crate) stages: &'a [StageBytecodeRef<'a>],
    pub(crate) compiled_entries: CompiledStageList,
    pub(crate) geometry: Option<([u8; 32], CompiledShaderStage)>,
    pub(crate) layout_digest: ContentDigest,
    pub(crate) layout_handle: PipelineLayoutHandle,
    pub(crate) capture_tier2_template: bool,
}

pub(crate) fn finish_gpl_graphics_pipeline(
    device: &dyn GraphicsDevice,
    cache: &CacheStore,
    args: FinishGplArgs<'_>,
) -> Result<(PipelineHandle, bool, Option<Box<Tier2BuildTemplate>>), GfxError> {
    let (vs_digest, vs_stage) = args
        .compiled_entries
        .iter()
        .find(|(st, _, _)| *st == ShaderStage::Vertex)
        .map(|(_, emitted_key, entry)| (*emitted_key, &entry.stage))
        .ok_or(GfxError::PipelineFailed {
            reason: PipelineErrorKind::MissingRequiredStage {
                stage: ShaderStage::Vertex,
            },
        })?;
    let fs = args
        .compiled_entries
        .iter()
        .find(|(st, _, _)| *st == ShaderStage::Fragment)
        .map(|(_, emitted_key, entry)| (*emitted_key, &entry.stage));
    let linked = link_gpl_graphics(
        device,
        cache,
        &GplLinkRequest {
            desc: args.desc,
            variant: args.variant,
            vs_digest,
            vs_stage,
            geometry: args.geometry.as_ref().map(|(d, s)| (*d, s)),
            fs,
            layout_digest: args.layout_digest,
            layout_handle: args.layout_handle,
        },
    )?;
    let tier2_template = args.capture_tier2_template.then(|| {
        let mut tier1_stages: Vec<CompiledShaderStage> = args
            .compiled_entries
            .into_iter()
            .map(|(_, _, e)| e.stage.clone())
            .collect();
        if let Some((_, gs_stage)) = args.geometry {
            tier1_stages.push(gs_stage);
        }
        build_graphics_tier2_template(
            args.layout_handle,
            Some(linked.libraries),
            args.desc,
            args.variant,
            args.stages,
            tier1_stages,
        )
    });
    Ok((linked.handle, linked.driver_cache_hit, tier2_template))
}

pub(crate) struct GplFastLinkProbe {
    pub(crate) desc: Arc<PipelineStateDescriptor>,
    pub(crate) variant: DrawVariantKey,
    pub(crate) stage_keys: Vec<(ShaderStage, ContentDigest)>,
    pub(crate) heap_caps: LayoutHeapCaps,
    pub(crate) geometry_shader_supported: bool,
}

fn resolve_probe_vi_key(
    probe: &GplFastLinkProbe,
    vs_inputs: &[VertexInputSemantic],
) -> Result<ContentDigest, GfxError> {
    if !vs_inputs.is_empty() && !probe.desc.input_elements.is_empty() {
        let (elems, strides) = resolve_vertex_inputs(
            &probe.desc.input_elements,
            &probe.variant.vertex_strides,
            vs_inputs,
        );
        vertex_input_key(
            &elems,
            &strides,
            probe.desc.topology_class,
            probe.variant.primitive_topology,
            probe.desc.strip_cut,
        )
    } else {
        vertex_input_key(
            &probe.desc.input_elements,
            &probe.variant.vertex_strides,
            probe.desc.topology_class,
            probe.variant.primitive_topology,
            probe.desc.strip_cut,
        )
    }
}

pub(crate) fn can_fast_link_cached_gpl_in_cache(
    cache: &ResolverCache,
    probe: &GplFastLinkProbe,
) -> Result<bool, GfxError> {
    let mut entry_refs: Vec<&CompiledStageEntry> = Vec::with_capacity(probe.stage_keys.len());
    let mut vs_digest = None;
    let mut vs_inputs: &[VertexInputSemantic] = &[];
    let mut vs_outputs: &[RectListVaryingDesc] = &[];
    let mut fs_digest = None;
    let mut ps_flat_inputs: &[u32] = &[];
    for &(stage, key) in &probe.stage_keys {
        let Some(entry) = cache.compiled_stages.get(&key) else {
            return Ok(false);
        };
        if entry
            .bindings
            .iter()
            .any(|b| b.kind.inline_sampler().is_some())
        {
            return Ok(false);
        }
        if stage == ShaderStage::Vertex {
            vs_digest = Some(key);
            vs_inputs = entry.vertex_inputs.as_slice();
            vs_outputs = entry.vs_outputs.as_slice();
        } else if stage == ShaderStage::Fragment {
            fs_digest = Some(key);
            ps_flat_inputs = entry.ps_flat_inputs.as_slice();
        }
        entry_refs.push(entry.as_ref());
    }
    let Some(vs_digest) = vs_digest else {
        return Ok(false);
    };
    let layout_desc = build_pipeline_layout_desc(&entry_refs, probe.heap_caps)?;
    let layout_digest = layout_cache_key(&layout_desc)?;
    if !cache.layouts.contains_key(&layout_digest) {
        return Ok(false);
    }
    let vi_key = resolve_probe_vi_key(probe, vs_inputs)?;
    if !cache.vertex_input_libs.contains_key(&vi_key) {
        return Ok(false);
    }
    let (color_formats, depth_format) = probe.desc.effective_render_target_formats(&probe.variant);
    let rasterizer = probe.desc.effective_rasterizer(&probe.variant);
    let geometry_digest = needs_rectlist_geometry_stage(
        &probe.desc,
        &probe.variant,
        false,
        probe.geometry_shader_supported,
    )
    .then(|| rectlist_geometry_digest(&merge_rectlist_varyings(vs_outputs, ps_flat_inputs)));
    let pr_key = pre_raster_key(
        vs_digest,
        geometry_digest,
        &rasterizer,
        probe.desc.topology_class,
        layout_digest,
    );
    if !cache.pre_raster_libs.contains_key(&pr_key) {
        return Ok(false);
    }
    let frag_shader_key = fragment_shader_key(
        fs_digest,
        &probe.desc.depth_stencil,
        depth_format,
        probe.desc.sample_count,
        probe.desc.sample_mask,
        probe.desc.blend.alpha_to_coverage_enable,
        layout_digest,
    );
    if !cache.fragment_shader_libs.contains_key(&frag_shader_key) {
        return Ok(false);
    }
    let frag_output_key = fragment_output_key(
        &color_formats,
        depth_format,
        &probe.desc.blend,
        probe.desc.sample_count,
        probe.desc.sample_mask,
    )?;
    Ok(cache.fragment_output_libs.contains_key(&frag_output_key))
}

pub(crate) fn can_fast_link_cached_gpl(
    device: &dyn GraphicsDevice,
    cache: &CacheStore,
    desc: &Arc<PipelineStateDescriptor>,
    variant: &DrawVariantKey,
    stages: &[StageBytecodeOwned],
) -> bool {
    let stage_refs: Vec<StageBytecodeRef<'_>> =
        stages.iter().map(StageBytecodeOwned::as_ref).collect();
    let features = device.capabilities().features;
    let Ok(true) = validate_graphics_stages(desc, &stage_refs, features) else {
        return false;
    };
    let root_layout = desc.root_argument_layout.as_ref();
    let dual_src_blend = desc.blend.uses_dual_src_blend();
    let (color_formats, _) = desc.effective_render_target_formats(variant);
    let fragment_output_types = FragmentOutputTypes::from_pixel_formats(&color_formats);
    let mut stage_keys = Vec::with_capacity(stages.len());
    for stage in stages {
        let stage_dual_src = stage.stage == ShaderStage::Fragment && dual_src_blend;
        let stage_output_types = if stage.stage == ShaderStage::Fragment {
            fragment_output_types
        } else {
            FragmentOutputTypes::default()
        };
        match emitted_stage_cache_key(
            stage.stage,
            stage.digest,
            root_layout,
            &[],
            stage_dual_src,
            stage_output_types,
        ) {
            Ok(key) => stage_keys.push((stage.stage, key)),
            Err(err) => {
                eprintln!(
                    "uvr-shader-tiers: GPL fast-link stage key probe deferred to async compile: {err}"
                );
                return false;
            }
        }
    }
    let probe = GplFastLinkProbe {
        desc: Arc::clone(desc),
        variant: variant.clone(),
        stage_keys,
        heap_caps: LayoutHeapCaps::from_capabilities(device.capabilities()),
        geometry_shader_supported: features.contains(GpuFeatureFlags::GEOMETRY_SHADER),
    };
    match cache.can_fast_link_gpl(probe) {
        Ok(Ok(ready)) => ready,
        Ok(Err(err)) => {
            eprintln!("uvr-shader-tiers: GPL fast-link probe deferred to async compile: {err}");
            false
        }
        Err(err) => {
            eprintln!("uvr-shader-tiers: GPL fast-link probe cache ask failed: {err}");
            false
        }
    }
}
