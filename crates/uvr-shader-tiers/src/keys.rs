// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    ContentDigest, DescriptorBindingKind, DescriptorBindingShape, DrawVariantKey, GfxError,
    ImageComponentType, ImageViewKind, IndexStripCut, InputElementSummary, PipelineBlendSummary,
    PipelineDepthStencilSummary, PipelineLayoutDesc, PipelineRasterizerSummary,
    PipelineStateDescriptor, PipelineTopologyClass, PixelFormat, PrimitiveTopology,
    RootArgumentKind, RootArgumentLayout, ShaderStage,
};
use uvr_shader_core::FragmentOutputTypes;

fn feed_u8(h: &mut blake3::Hasher, value: u8) -> &mut blake3::Hasher {
    h.update(&[value])
}

fn feed_bool(h: &mut blake3::Hasher, value: bool) -> &mut blake3::Hasher {
    feed_u8(h, u8::from(value))
}

fn feed_u16(h: &mut blake3::Hasher, value: u16) -> &mut blake3::Hasher {
    h.update(&value.to_le_bytes())
}

fn feed_u32(h: &mut blake3::Hasher, value: u32) -> &mut blake3::Hasher {
    h.update(&value.to_le_bytes())
}

fn feed_i32(h: &mut blake3::Hasher, value: i32) -> &mut blake3::Hasher {
    h.update(&value.to_le_bytes())
}

fn feed_len(h: &mut blake3::Hasher, value: usize) -> Result<&mut blake3::Hasher, GfxError> {
    let as_u64 = u64::try_from(value).map_err(|_| GfxError::HandleSpaceExhausted)?;
    Ok(h.update(&as_u64.to_le_bytes()))
}

fn feed_format(h: &mut blake3::Hasher, format: PixelFormat) -> &mut blake3::Hasher {
    feed_u16(h, format.tag())
}

fn feed_topology(h: &mut blake3::Hasher, topology: PrimitiveTopology) -> &mut blake3::Hasher {
    let (kind, count) = topology.tag();
    let h = feed_u8(h, kind);
    feed_u8(h, count)
}

const fn topology_tag(topo: PipelineTopologyClass) -> u8 {
    match topo {
        PipelineTopologyClass::Undefined => 0,
        PipelineTopologyClass::Point => 1,
        PipelineTopologyClass::Line => 2,
        PipelineTopologyClass::Triangle => 3,
        PipelineTopologyClass::Patch => 4,
    }
}

const fn strip_cut_tag(cut: IndexStripCut) -> u8 {
    match cut {
        IndexStripCut::Disabled => 0,
        IndexStripCut::Cut16 => 1,
        IndexStripCut::Cut32 => 2,
    }
}

const fn binding_kind_tag(kind: DescriptorBindingKind) -> u8 {
    match kind {
        DescriptorBindingKind::UniformBuffer => 0,
        DescriptorBindingKind::StorageBuffer => 1,
        DescriptorBindingKind::SampledTexture => 2,
        DescriptorBindingKind::StorageTexture => 3,
        DescriptorBindingKind::Sampler => 4,
    }
}

const fn image_component_type_tag(component: Option<ImageComponentType>) -> u8 {
    match component {
        None => 0,
        Some(ImageComponentType::Float) => 1,
        Some(ImageComponentType::Uint) => 2,
        Some(ImageComponentType::Sint) => 3,
        Some(ImageComponentType::DepthCompare) => 4,
        Some(ImageComponentType::AtomicUint) => 5,
        Some(ImageComponentType::AtomicUint64) => 6,
    }
}

const fn image_view_kind_tag(kind: Option<ImageViewKind>) -> u8 {
    match kind {
        None => 0,
        Some(ImageViewKind::Dim1D) => 1,
        Some(ImageViewKind::Dim1DArray) => 2,
        Some(ImageViewKind::Dim2D) => 3,
        Some(ImageViewKind::Dim2DArray) => 4,
        Some(ImageViewKind::Dim2DMs) => 5,
        Some(ImageViewKind::Dim2DArrayMs) => 6,
        Some(ImageViewKind::Dim3D) => 7,
        Some(ImageViewKind::Cube) => 8,
    }
}

fn feed_root_argument_layout<'a>(
    h: &'a mut blake3::Hasher,
    layout: Option<&RootArgumentLayout>,
) -> Result<&'a mut blake3::Hasher, GfxError> {
    match layout {
        None => Ok(feed_u8(h, 0)),
        Some(layout) => {
            let params = layout.parameters();
            let mut h = feed_u8(h, 1);
            h = feed_u32(h, layout.static_sampler_slot_end());
            h = feed_len(h, params.len())?;
            for &param in params {
                match param {
                    RootArgumentKind::DescriptorTable {
                        num_descriptors,
                        is_sampler,
                    } => {
                        h = feed_u8(h, 0);
                        h = feed_bool(h, is_sampler);
                        h = match num_descriptors {
                            Some(count) => {
                                let h = feed_u8(h, 1);
                                feed_u32(h, count)
                            }
                            None => feed_u8(h, 0),
                        };
                    }
                    RootArgumentKind::RootConstants { num_32bit_values } => {
                        h = feed_u8(h, 1);
                        h = feed_u32(h, num_32bit_values);
                    }
                    RootArgumentKind::RootCbv => {
                        h = feed_u8(h, 2);
                    }
                    RootArgumentKind::RootSrv => {
                        h = feed_u8(h, 3);
                    }
                    RootArgumentKind::RootUav => {
                        h = feed_u8(h, 4);
                    }
                }
            }
            Ok(h)
        }
    }
}

pub fn stage_cache_key(
    stage: ShaderStage,
    bytecode_digest: ContentDigest,
    root_layout: Option<&RootArgumentLayout>,
) -> Result<ContentDigest, GfxError> {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-stage-v4");
    h = feed_u8(h, stage.rank());
    h = h.update(bytecode_digest.as_bytes());
    h = feed_root_argument_layout(h, root_layout)?;
    Ok(ContentDigest::from_bytes(*h.finalize().as_bytes()))
}

pub fn emitted_stage_cache_key(
    stage: ShaderStage,
    bytecode_digest: ContentDigest,
    root_layout: Option<&RootArgumentLayout>,
    inline_remap: &[(u32, u32)],
    dual_src_blend: bool,
    fragment_output_types: FragmentOutputTypes,
) -> Result<ContentDigest, GfxError> {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-emitted-stage-v6");
    h = feed_u8(h, stage.rank());
    h = h.update(bytecode_digest.as_bytes());
    h = feed_root_argument_layout(h, root_layout)?;
    h = feed_len(h, inline_remap.len())?;
    for &(old_binding, new_binding) in inline_remap {
        h = feed_u32(h, old_binding);
        h = feed_u32(h, new_binding);
    }
    h = feed_bool(h, dual_src_blend);
    h = feed_u16(h, fragment_output_types.to_bits());
    Ok(ContentDigest::from_bytes(*h.finalize().as_bytes()))
}

pub fn layout_cache_key(layout: &PipelineLayoutDesc) -> Result<ContentDigest, GfxError> {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-layout-v2");
    h = feed_u32(h, layout.push_constant_bytes);
    h = feed_len(h, layout.bindings.len())?;
    for b in &layout.bindings {
        h = feed_u32(h, b.set);
        h = feed_u32(h, b.binding);
        h = feed_u8(h, binding_kind_tag(b.kind));
        h = feed_u32(h, b.count);
        h = feed_u32(h, b.stages.bits());
        h = match b.shape {
            DescriptorBindingShape::Fixed => feed_u8(h, 0),
            DescriptorBindingShape::VariableUpdateAfterBind { max_count } => {
                let h = feed_u8(h, 1);
                feed_u32(h, max_count)
            }
        };
        h = feed_u8(h, image_component_type_tag(b.image_component_type));
        h = feed_u8(h, image_view_kind_tag(b.image_view_kind));
    }
    Ok(ContentDigest::from_bytes(*h.finalize().as_bytes()))
}

pub fn vertex_input_key(
    input_elements: &[InputElementSummary],
    vertex_strides: &[u32],
    topology_class: PipelineTopologyClass,
    primitive_topology: PrimitiveTopology,
    strip_cut: IndexStripCut,
) -> Result<ContentDigest, GfxError> {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-gpl-vi-v2");
    h = feed_u8(h, topology_tag(topology_class));
    h = feed_topology(h, primitive_topology);
    h = feed_u8(h, strip_cut_tag(strip_cut));
    h = feed_len(h, vertex_strides.len())?;
    for &stride in vertex_strides {
        h = feed_u32(h, stride);
    }
    h = feed_len(h, input_elements.len())?;
    for elem in input_elements {
        h = feed_len(h, elem.semantic_name.len())?;
        for byte in elem.semantic_name.bytes() {
            h = feed_u8(h, byte.to_ascii_uppercase());
        }
        h = feed_u32(h, elem.semantic_index);
        h = feed_format(h, elem.format);
        h = feed_u32(h, elem.input_slot);
        match elem.aligned_byte_offset {
            Some(off) => {
                h = feed_u8(h, 1);
                h = feed_u32(h, off);
            }
            None => {
                h = feed_u8(h, 0);
            }
        }
        h = feed_bool(h, elem.per_instance);
        h = feed_u32(h, elem.instance_step_rate);
        match elem.shader_location {
            Some(loc) => {
                h = feed_u8(h, 1);
                h = feed_u32(h, loc);
            }
            None => {
                h = feed_u8(h, 0);
            }
        }
    }
    Ok(ContentDigest::from_bytes(*h.finalize().as_bytes()))
}

#[must_use]
pub fn pre_raster_key(
    vs_digest: ContentDigest,
    geometry_digest: Option<[u8; 32]>,
    rasterizer: &PipelineRasterizerSummary,
    topology_class: PipelineTopologyClass,
    layout_digest: ContentDigest,
) -> ContentDigest {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-gpl-pr-v3");
    h = h.update(vs_digest.as_bytes());
    match geometry_digest {
        Some(digest) => {
            h = feed_u8(h, 1);
            h = h.update(&digest);
        }
        None => {
            h = feed_u8(h, 0);
        }
    }
    h = h.update(layout_digest.as_bytes());
    h = feed_u8(h, topology_tag(topology_class));
    h = feed_u8(h, rasterizer.fill_mode.tag());
    h = feed_u8(h, rasterizer.cull_mode.tag());
    h = feed_i32(h, rasterizer.depth_bias);
    h = feed_u32(h, rasterizer.depth_bias_clamp_bits);
    h = feed_u32(h, rasterizer.slope_scaled_depth_bias_bits);
    h = feed_u32(h, rasterizer.forced_sample_count);
    h = feed_u32(h, rasterizer.conservative_raster);
    h = feed_u8(h, rasterizer.flags.bits());
    ContentDigest::from_bytes(*h.finalize().as_bytes())
}

#[must_use]
pub fn fragment_shader_key(
    fs_digest: Option<ContentDigest>,
    depth_stencil: &PipelineDepthStencilSummary,
    depth_format: PixelFormat,
    sample_count: u32,
    sample_mask: u32,
    alpha_to_coverage_enable: bool,
    layout_digest: ContentDigest,
) -> ContentDigest {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-gpl-fs-v2");
    match fs_digest {
        Some(digest) => {
            h = feed_u8(h, 1);
            h = h.update(digest.as_bytes());
        }
        None => {
            h = feed_u8(h, 0);
        }
    }
    h = h.update(layout_digest.as_bytes());
    h = feed_format(h, depth_format);
    h = feed_u32(h, sample_count);
    h = feed_u32(h, sample_mask);
    h = feed_bool(h, alpha_to_coverage_enable);
    h = feed_u8(h, depth_stencil.depth_func.tag());
    h = feed_u8(h, depth_stencil.stencil_read_mask);
    h = feed_u8(h, depth_stencil.stencil_write_mask);
    for face in [depth_stencil.front_face, depth_stencil.back_face] {
        h = feed_u8(h, face.fail_op.tag());
        h = feed_u8(h, face.depth_fail_op.tag());
        h = feed_u8(h, face.pass_op.tag());
        h = feed_u8(h, face.func.tag());
    }
    h = feed_u8(h, depth_stencil.flags.bits());
    ContentDigest::from_bytes(*h.finalize().as_bytes())
}

pub fn fragment_output_key(
    color_formats: &[PixelFormat],
    depth_format: PixelFormat,
    blend: &PipelineBlendSummary,
    sample_count: u32,
    sample_mask: u32,
) -> Result<ContentDigest, GfxError> {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-gpl-fo-v2");
    h = feed_len(h, color_formats.len())?;
    for &fmt in color_formats {
        h = feed_format(h, fmt);
    }
    h = feed_format(h, depth_format);
    h = feed_u32(h, sample_count);
    h = feed_u32(h, sample_mask);
    h = feed_bool(h, blend.alpha_to_coverage_enable);
    h = feed_bool(h, blend.independent_blend_enable);
    for rt in &blend.render_targets {
        h = feed_bool(h, rt.blend_enable);
        h = feed_bool(h, rt.logic_op_enable);
        h = feed_u8(h, rt.src_blend.tag());
        h = feed_u8(h, rt.dst_blend.tag());
        h = feed_u8(h, rt.blend_op.tag());
        h = feed_u8(h, rt.src_blend_alpha.tag());
        h = feed_u8(h, rt.dst_blend_alpha.tag());
        h = feed_u8(h, rt.blend_op_alpha.tag());
        h = feed_u8(h, rt.logic_op.tag());
        h = feed_u8(h, rt.write_mask);
    }
    Ok(ContentDigest::from_bytes(*h.finalize().as_bytes()))
}

pub fn graphics_pipeline_key_for_digest(
    pipeline_digest: ContentDigest,
    variant: &DrawVariantKey,
) -> Result<ContentDigest, GfxError> {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-gpl-link-v2");
    h = h.update(pipeline_digest.as_bytes());
    h = feed_topology(h, variant.primitive_topology);
    h = feed_len(h, variant.vertex_strides.len())?;
    for &stride in &variant.vertex_strides {
        h = feed_u32(h, stride);
    }
    h = feed_format(h, variant.index_format);
    h = feed_len(h, variant.bound_rtv_formats.len())?;
    for &fmt in &variant.bound_rtv_formats {
        h = feed_format(h, fmt);
    }
    h = feed_format(h, variant.bound_dsv_format);
    Ok(ContentDigest::from_bytes(*h.finalize().as_bytes()))
}

pub fn graphics_pipeline_key(
    desc: &PipelineStateDescriptor,
    variant: &DrawVariantKey,
) -> Result<ContentDigest, GfxError> {
    graphics_pipeline_key_for_digest(desc.pipeline_digest, variant)
}

#[must_use]
pub fn compute_pipeline_key_for_digest(
    pipeline_digest: ContentDigest,
    cs_digest: ContentDigest,
) -> ContentDigest {
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-compute-v1");
    h = h.update(pipeline_digest.as_bytes());
    h = h.update(cs_digest.as_bytes());
    ContentDigest::from_bytes(*h.finalize().as_bytes())
}

#[must_use]
pub fn compute_pipeline_key(
    desc: &PipelineStateDescriptor,
    cs_digest: ContentDigest,
) -> ContentDigest {
    compute_pipeline_key_for_digest(desc.pipeline_digest, cs_digest)
}

pub fn pso_stage_set_key(
    root_layout: Option<&RootArgumentLayout>,
    dual_src_blend: bool,
    fragment_output_types: FragmentOutputTypes,
    stages: impl IntoIterator<Item = (ShaderStage, ContentDigest)>,
) -> Result<ContentDigest, GfxError> {
    let mut sorted: Vec<(u8, ContentDigest)> = stages
        .into_iter()
        .map(|(stage, digest)| (stage.rank(), digest))
        .collect();
    sorted.sort_unstable();
    let mut hasher = blake3::Hasher::new();
    let mut h = hasher.update(b"uvr-pso-stages-v2");
    h = feed_root_argument_layout(h, root_layout)?;
    h = feed_bool(h, dual_src_blend);
    h = feed_u16(h, fragment_output_types.to_bits());
    h = feed_len(h, sorted.len())?;
    for (stage_rank, digest) in sorted {
        h = feed_u8(h, stage_rank);
        h = h.update(digest.as_bytes());
    }
    Ok(ContentDigest::from_bytes(*h.finalize().as_bytes()))
}
