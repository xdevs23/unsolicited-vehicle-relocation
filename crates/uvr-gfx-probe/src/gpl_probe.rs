// SPDX-License-Identifier: MIT

use std::fs;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use uvr_gfx_core::{
    BlendFactor, BlendOp, CompareOp, ContentDigest, CullMode, DepthStencilFlags, DrawVariantKey,
    FillMode, FramePaceSample, GraphicsDevice, IndexStripCut, LogicOp, PipelineBlendSummary,
    PipelineDepthStencilSummary, PipelineKind, PipelineRasterizerSummary, PipelineResolver,
    PipelineResolverConfig, PipelineStageMask, PipelineStateDescriptor,
    PipelineStreamOutputSummary, PipelineTier, PipelineTopologyClass,
    PipelineViewInstancingSummary, PixelFormat, PrimitiveTopology, RasterizerFlags,
    RenderTargetBlendSummary, ShaderStage, StageBytecodeRef, StencilOp, StencilOpSummary,
};
use uvr_shader_core::{PipelineCompilerSlot, ShaderStageTools};

use crate::error::{GplProbeInvariantKind, ProbeCliError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderProbePaths {
    pub vs: Option<PathBuf>,
    pub fs: Option<PathBuf>,
    pub cs: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub enable_tier2: bool,
}

impl Default for ShaderProbePaths {
    fn default() -> Self {
        Self {
            vs: None,
            fs: None,
            cs: None,
            cache_dir: None,
            enable_tier2: true,
        }
    }
}

impl ShaderProbePaths {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.vs.is_none() && self.fs.is_none() && self.cs.is_none()
    }
}

fn build_resolver(
    device: Arc<dyn GraphicsDevice>,
    config: &PipelineResolverConfig,
) -> Result<Arc<dyn PipelineResolver>, ProbeCliError> {
    let mut shader_store = uvr_shader_registry::build_store();
    let tools = ShaderStageTools::from_store(&mut shader_store).map_err(ProbeCliError::Registry)?;
    let compiler = shader_store
        .one::<PipelineCompilerSlot>()
        .map_err(ProbeCliError::Registry)?;
    let factory = compiler.build_resolver_factory(tools);
    factory
        .create_resolver(device, config)
        .map_err(ProbeCliError::from)
}

fn read_shader_file(path: &Path) -> Result<(Vec<u8>, ContentDigest), ProbeCliError> {
    let bytes = fs::read(path).map_err(|source| ProbeCliError::ReadFile {
        path: path.to_path_buf(),
        source,
    })?;
    let digest = ContentDigest::from_bytes(*blake3::hash(&bytes).as_bytes());
    Ok((bytes, digest))
}

fn build_graphics_descriptor(
    tag: u8,
    alpha_blend: bool,
    vs_digest: ContentDigest,
    fs_digest: ContentDigest,
) -> PipelineStateDescriptor {
    let rt = RenderTargetBlendSummary {
        blend_enable: alpha_blend,
        logic_op_enable: false,
        src_blend: if alpha_blend {
            BlendFactor::SrcAlpha
        } else {
            BlendFactor::One
        },
        dst_blend: if alpha_blend {
            BlendFactor::InvSrcAlpha
        } else {
            BlendFactor::Zero
        },
        blend_op: BlendOp::Add,
        src_blend_alpha: BlendFactor::One,
        dst_blend_alpha: if alpha_blend {
            BlendFactor::InvSrcAlpha
        } else {
            BlendFactor::Zero
        },
        blend_op_alpha: BlendOp::Add,
        logic_op: LogicOp::Noop,
        write_mask: 0x0F,
    };
    let stencil = StencilOpSummary {
        fail_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        func: CompareOp::Always,
    };

    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-gfx-probe-graphics");
    h = h.update(&[tag, u8::from(alpha_blend)]);
    h = h.update(vs_digest.as_bytes());
    h = h.update(fs_digest.as_bytes());
    let pipeline_digest = ContentDigest::from_bytes(*h.finalize().as_bytes());

    PipelineStateDescriptor {
        pipeline_digest,
        kind: PipelineKind::Graphics,
        stages: PipelineStageMask::VERTEX | PipelineStageMask::FRAGMENT,
        stage_digests: vec![
            (ShaderStage::Vertex, vs_digest),
            (ShaderStage::Fragment, fs_digest),
        ],
        root_signature_digest: None,
        root_argument_layout: None,
        color_formats: vec![PixelFormat::Rgba8Unorm],
        depth_format: PixelFormat::Unknown,
        sample_count: 1,
        sample_quality: 0,
        topology_class: PipelineTopologyClass::Triangle,
        strip_cut: IndexStripCut::Disabled,
        blend: PipelineBlendSummary {
            alpha_to_coverage_enable: false,
            independent_blend_enable: false,
            render_targets: [rt; 8],
        },
        rasterizer: PipelineRasterizerSummary {
            fill_mode: FillMode::Solid,
            cull_mode: CullMode::None,
            depth_bias: 0,
            depth_bias_clamp_bits: 0,
            slope_scaled_depth_bias_bits: 0,
            forced_sample_count: 0,
            conservative_raster: 0,
            flags: RasterizerFlags::DEPTH_CLIP_ENABLE,
        },
        depth_stencil: PipelineDepthStencilSummary {
            depth_func: CompareOp::Less,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: stencil,
            back_face: stencil,
            flags: DepthStencilFlags::empty(),
        },
        input_elements: Vec::new(),
        stream_output: PipelineStreamOutputSummary::default(),
        view_instancing: PipelineViewInstancingSummary::default(),
        sample_mask: u32::MAX,
        flags: 0,
    }
}

fn build_compute_descriptor(cs_digest: ContentDigest) -> PipelineStateDescriptor {
    let mut desc = build_graphics_descriptor(0xFF, false, cs_digest, cs_digest);
    desc.kind = PipelineKind::Compute;
    desc.stages = PipelineStageMask::COMPUTE;
    desc.stage_digests = vec![(ShaderStage::Compute, cs_digest)];
    desc.color_formats.clear();
    desc
}

fn run_graphics_gpl_probe(
    resolver: &dyn PipelineResolver,
    vs_path: &Path,
    fs_path: &Path,
    enable_tier2: bool,
) -> Result<(), ProbeCliError> {
    let (vs_bytes, vs_digest) = read_shader_file(vs_path)?;
    let (fs_bytes, fs_digest) = read_shader_file(fs_path)?;
    let stages = [
        StageBytecodeRef {
            stage: ShaderStage::Vertex,
            digest: vs_digest,
            bytes: &vs_bytes,
        },
        StageBytecodeRef {
            stage: ShaderStage::Fragment,
            digest: fs_digest,
            bytes: &fs_bytes,
        },
    ];
    let variant = DrawVariantKey {
        primitive_topology: PrimitiveTopology::TriangleList,
        ..DrawVariantKey::default()
    };

    let opaque = build_graphics_descriptor(1, false, vs_digest, fs_digest);
    let blended = build_graphics_descriptor(2, true, vs_digest, fs_digest);

    let t1 = Instant::now();
    let r1 = resolver.resolve_graphics(&opaque, &variant, &stages)?;
    let perm1_elapsed = t1.elapsed();
    let perm1_us = perm1_elapsed.as_micros();
    let baseline_duration_ns = u64::try_from(perm1_elapsed.as_nanos()).unwrap_or(u64::MAX);
    if r1.cache_hit {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::UnexpectedCacheHit,
        ));
    }
    let target_frame_ns = NonZeroU64::new(16_666_667);
    let baseline_report = resolver.on_frame_boundary(FramePaceSample {
        frame_duration_ns: NonZeroU64::new(baseline_duration_ns.max(1)),
        target_frame_ns,
        latest_gpu_ticket: None,
    })?;

    let t2 = Instant::now();
    let r2 = resolver.resolve_graphics(&blended, &variant, &stages)?;
    let perm2_us = t2.elapsed().as_micros();
    if r2.cache_hit {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::UnexpectedCacheHit,
        ));
    }

    let t3 = Instant::now();
    let r2_hit = resolver.resolve_graphics(&blended, &variant, &stages)?;
    let hit_us = t3.elapsed().as_micros();
    if !r2_hit.cache_hit {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::MissingCacheHit,
        ));
    }
    if r2_hit.handle != r2.handle {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::HandleMismatch,
        ));
    }

    let stats = resolver.stats()?;
    if stats.gpl_active
        && (stats.vertex_input_libraries != 1
            || stats.pre_raster_libraries != 1
            || stats.fragment_shader_libraries != 1
            || stats.fragment_output_libraries != 2
            || stats.fast_linked_pipelines != 2)
    {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::LibraryNotReused,
        ));
    }

    println!(
        "gpl_probe: gpl_active={} vi={} pr={} fs={} fo={} fast_linked={} monolithic={} cache_hits={} driver_cache_hits={} perm1_us={perm1_us} perm2_us={perm2_us} hit_us={hit_us}",
        stats.gpl_active,
        stats.vertex_input_libraries,
        stats.pre_raster_libraries,
        stats.fragment_shader_libraries,
        stats.fragment_output_libraries,
        stats.fast_linked_pipelines,
        stats.monolithic_pipelines,
        stats.cache_hits,
        stats.driver_cache_hits,
    );

    run_tier2_probe(
        resolver,
        &opaque,
        &variant,
        &stages,
        enable_tier2,
        baseline_report.headroom_available,
    )
}

fn run_tier2_probe(
    resolver: &dyn PipelineResolver,
    opaque: &PipelineStateDescriptor,
    variant: &DrawVariantKey,
    stages: &[StageBytecodeRef<'_>],
    enable_tier2: bool,
    baseline_headroom: bool,
) -> Result<(), ProbeCliError> {
    let t_touch = Instant::now();
    let second_touch = resolver.resolve_graphics(opaque, variant, stages)?;
    let touch_ns = u64::try_from(t_touch.elapsed().as_nanos()).unwrap_or(u64::MAX);
    if !second_touch.cache_hit {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::MissingCacheHit,
        ));
    }
    let frame_report = resolver.on_frame_boundary(FramePaceSample {
        frame_duration_ns: NonZeroU64::new(touch_ns.max(1)),
        target_frame_ns: NonZeroU64::new(16_666_667),
        latest_gpu_ticket: None,
    })?;
    let saved_bytes = resolver.flush_and_persist_cache()?;
    let after_swap = resolver.resolve_graphics(opaque, variant, stages)?;
    if !after_swap.cache_hit {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::MissingCacheHit,
        ));
    }
    let tier2_stats = resolver.stats()?;
    if enable_tier2 && tier2_stats.gpl_active && after_swap.tier != PipelineTier::Tier2Optimized {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::Tier2NotPromoted,
        ));
    }

    println!(
        "tier2_probe: enabled={} baseline_headroom={} headroom={} promoted={} swapped={} tier_after_swap={} loaded_bytes={} saved_bytes={} warm_winners={}",
        enable_tier2,
        baseline_headroom,
        frame_report.headroom_available,
        tier2_stats.tier2_promoted,
        tier2_stats.tier2_swapped,
        after_swap.tier,
        tier2_stats.disk_cache_loaded_bytes,
        saved_bytes,
        tier2_stats.warm_winners_loaded,
    );
    Ok(())
}

fn run_compute_probe(resolver: &dyn PipelineResolver, cs_path: &Path) -> Result<(), ProbeCliError> {
    let (cs_bytes, cs_digest) = read_shader_file(cs_path)?;
    let desc = build_compute_descriptor(cs_digest);
    let stage = StageBytecodeRef {
        stage: ShaderStage::Compute,
        digest: cs_digest,
        bytes: &cs_bytes,
    };

    let t1 = Instant::now();
    let c1 = resolver.resolve_compute(&desc, stage)?;
    let compile_us = t1.elapsed().as_micros();
    if c1.cache_hit {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::UnexpectedCacheHit,
        ));
    }

    let t2 = Instant::now();
    let c2 = resolver.resolve_compute(&desc, stage)?;
    let hit_us = t2.elapsed().as_micros();
    if !c2.cache_hit {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::MissingCacheHit,
        ));
    }
    if c2.handle != c1.handle {
        return Err(ProbeCliError::GplInvariant(
            GplProbeInvariantKind::HandleMismatch,
        ));
    }

    let stats = resolver.stats()?;
    println!(
        "compute_probe: compute_pipelines={} cache_hits={} driver_cache_hits={} compile_us={compile_us} hit_us={hit_us}",
        stats.compute_pipelines, stats.cache_hits, stats.driver_cache_hits,
    );
    Ok(())
}

pub fn run_shader_pipeline_probes(
    device: Arc<dyn GraphicsDevice>,
    paths: &ShaderProbePaths,
) -> Result<(), ProbeCliError> {
    if paths.is_empty() {
        return Ok(());
    }
    let resolver_config = PipelineResolverConfig {
        enable_tier2: paths.enable_tier2,
        cache_dir: paths.cache_dir.clone(),
        async_graphics_compile: false,
    };
    let resolver = build_resolver(device, &resolver_config)?;
    if let (Some(vs_path), Some(fs_path)) = (&paths.vs, &paths.fs) {
        run_graphics_gpl_probe(resolver.as_ref(), vs_path, fs_path, paths.enable_tier2)?;
    }
    if let Some(cs_path) = &paths.cs {
        run_compute_probe(resolver.as_ref(), cs_path)?;
    }
    Ok(())
}
