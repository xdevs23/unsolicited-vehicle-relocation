// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    CompiledShaderStage, ContentDigest, DrawVariantKey, GfxError, GpuFeatureFlags, GraphicsDevice,
    PipelineHandle, PipelineLayoutHandle, PipelineLibraryHandle, PipelineLibraryPart,
    PipelineLinkMode, PipelineStateDescriptor, ShaderStage, StageBytecodeOwned, StageBytecodeRef,
};

use crate::cache::LibraryKind;
use crate::cache_actor::{CacheStore, map_actor_ask_error};
use crate::compile::{CompiledStageEntry, build_pipeline_layout_desc, validate_graphics_stages};
use crate::keys::{
    emitted_stage_cache_key, fragment_output_key, fragment_shader_key, layout_cache_key,
    pre_raster_key, vertex_input_key,
};
use crate::stage_slots::apply_vertex_input_semantics;

pub struct GplLinkRequest<'a> {
    pub desc: &'a PipelineStateDescriptor,
    pub variant: &'a DrawVariantKey,
    pub vs_digest: ContentDigest,
    pub vs_stage: &'a CompiledShaderStage,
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
    color_formats: Vec<uvr_gfx_core::PixelFormat>,
    depth_format: uvr_gfx_core::PixelFormat,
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
        &rasterizer,
        req.desc.topology_class,
        req.layout_digest,
    );
    let pr_part = PipelineLibraryPart::PreRasterization {
        vertex: req.vs_stage.clone(),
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

pub(crate) fn can_fast_link_cached_gpl(
    device: &dyn GraphicsDevice,
    cache: &CacheStore,
    desc: &PipelineStateDescriptor,
    variant: &DrawVariantKey,
    stages: &[StageBytecodeOwned],
) -> Result<bool, GfxError> {
    let stage_refs: Vec<StageBytecodeRef<'_>> =
        stages.iter().map(StageBytecodeOwned::as_ref).collect();
    let Ok(true) = validate_graphics_stages(desc, &stage_refs, device.capabilities().features)
    else {
        return Ok(false);
    };
    let root_layout = desc.root_argument_layout.as_ref();
    let dual_src_blend = desc.blend.uses_dual_src_blend();
    let mut compiled_entries = Vec::with_capacity(stages.len());
    for stage in stages {
        let stage_dual_src = stage.stage == ShaderStage::Fragment && dual_src_blend;
        let key =
            emitted_stage_cache_key(stage.stage, stage.digest, root_layout, &[], stage_dual_src)?;
        let Some(entry) = cache
            .get_compiled_stage(key)
            .map_err(|err| map_actor_ask_error("cache", err))?
        else {
            return Ok(false);
        };
        if entry
            .bindings
            .iter()
            .any(|b| b.kind.inline_sampler().is_some())
        {
            return Ok(false);
        }
        compiled_entries.push((stage.stage, key, entry));
    }
    let entry_refs: Vec<&CompiledStageEntry> = compiled_entries.iter().map(|(_, _, e)| e).collect();
    let supports_mesh = device
        .capabilities()
        .features
        .contains(GpuFeatureFlags::MESH_SHADERS);
    let layout_desc = build_pipeline_layout_desc(&entry_refs, supports_mesh)?;
    let layout_digest = layout_cache_key(&layout_desc)?;
    let (resolved_desc, resolved_variant) =
        apply_vertex_input_semantics(desc, variant, &compiled_entries);
    let effective_desc = resolved_desc.as_ref().unwrap_or(desc);
    let effective_variant = resolved_variant.as_ref().unwrap_or(variant);
    let (_, depth_format) = effective_desc.effective_render_target_formats(effective_variant);
    let rasterizer = effective_desc.effective_rasterizer(effective_variant);
    let Some(vs_digest) = compiled_entries
        .iter()
        .find(|(st, _, _)| *st == ShaderStage::Vertex)
        .map(|(_, key, _)| *key)
    else {
        return Ok(false);
    };
    let fs_digest = compiled_entries
        .iter()
        .find(|(st, _, _)| *st == ShaderStage::Fragment)
        .map(|(_, key, _)| *key);
    let pr_key = pre_raster_key(
        vs_digest,
        &rasterizer,
        effective_desc.topology_class,
        layout_digest,
    );
    if cache
        .get_library(LibraryKind::PreRasterization, pr_key)
        .map_err(|err| map_actor_ask_error("cache", err))?
        .is_none()
    {
        return Ok(false);
    }
    let fs_key = fragment_shader_key(
        fs_digest,
        &effective_desc.depth_stencil,
        depth_format,
        effective_desc.sample_count,
        effective_desc.sample_mask,
        effective_desc.blend.alpha_to_coverage_enable,
        layout_digest,
    );
    Ok(cache
        .get_library(LibraryKind::FragmentShader, fs_key)
        .map_err(|err| map_actor_ask_error("cache", err))?
        .is_some())
}
