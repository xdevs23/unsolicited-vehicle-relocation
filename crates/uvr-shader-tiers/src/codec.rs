// SPDX-License-Identifier: MIT

use uvr_gfx_core::{
    BlendFactor, BlendOp, CompareOp, CullMode, DepthStencilFlags, FillMode, GfxError,
    IndexStripCut, InputElementSummary, LogicOp, PipelineBlendSummary, PipelineDepthStencilSummary,
    PipelineKind, PipelineRasterizerSummary, PipelineStageMask, PipelineStateDescriptor,
    PipelineStreamOutputSummary, PipelineTopologyClass, PipelineViewInstancingSummary, PixelFormat,
    RasterizerFlags, RenderTargetBlendSummary, RootArgumentKind, RootArgumentLayout, ShaderStage,
    StencilOp, StencilOpSummary, StreamOutputEntrySummary, ViewInstanceLocationSummary,
};

use crate::bin_io::{BinReader, BinWriter};
use crate::disk_cache::CacheDecodeFailure;

const fn pipeline_kind_tag(kind: PipelineKind) -> u8 {
    match kind {
        PipelineKind::Graphics => 0,
        PipelineKind::Mesh => 1,
        PipelineKind::Compute => 2,
    }
}

const fn pipeline_kind_from_tag(tag: u8) -> Option<PipelineKind> {
    match tag {
        0 => Some(PipelineKind::Graphics),
        1 => Some(PipelineKind::Mesh),
        2 => Some(PipelineKind::Compute),
        _ => None,
    }
}

const fn topology_class_tag(topo: PipelineTopologyClass) -> u8 {
    match topo {
        PipelineTopologyClass::Undefined => 0,
        PipelineTopologyClass::Point => 1,
        PipelineTopologyClass::Line => 2,
        PipelineTopologyClass::Triangle => 3,
        PipelineTopologyClass::Patch => 4,
    }
}

const fn topology_class_from_tag(tag: u8) -> Option<PipelineTopologyClass> {
    match tag {
        0 => Some(PipelineTopologyClass::Undefined),
        1 => Some(PipelineTopologyClass::Point),
        2 => Some(PipelineTopologyClass::Line),
        3 => Some(PipelineTopologyClass::Triangle),
        4 => Some(PipelineTopologyClass::Patch),
        _ => None,
    }
}

const fn strip_cut_tag(cut: IndexStripCut) -> u8 {
    match cut {
        IndexStripCut::Disabled => 0,
        IndexStripCut::Cut16 => 1,
        IndexStripCut::Cut32 => 2,
    }
}

const fn strip_cut_from_tag(tag: u8) -> Option<IndexStripCut> {
    match tag {
        0 => Some(IndexStripCut::Disabled),
        1 => Some(IndexStripCut::Cut16),
        2 => Some(IndexStripCut::Cut32),
        _ => None,
    }
}

fn write_root_layout(
    w: &mut BinWriter,
    layout: Option<&RootArgumentLayout>,
) -> Result<(), GfxError> {
    let Some(layout) = layout else {
        w.write_u8(0);
        return Ok(());
    };
    w.write_u8(1);
    w.write_u32(layout.static_sampler_slot_end());
    let params = layout.parameters();
    w.write_len(params.len())?;
    for &param in params {
        match param {
            RootArgumentKind::DescriptorTable {
                num_descriptors,
                is_sampler,
            } => {
                w.write_u8(0);
                w.write_bool(is_sampler);
                w.write_opt_u32(num_descriptors);
            }
            RootArgumentKind::RootConstants { num_32bit_values } => {
                w.write_u8(1);
                w.write_u32(num_32bit_values);
            }
            RootArgumentKind::RootCbv => w.write_u8(2),
            RootArgumentKind::RootSrv => w.write_u8(3),
            RootArgumentKind::RootUav => w.write_u8(4),
        }
    }
    Ok(())
}

fn read_root_layout(
    r: &mut BinReader<'_>,
) -> Result<Option<RootArgumentLayout>, CacheDecodeFailure> {
    match r.read_u8()? {
        0 => Ok(None),
        1 => {
            let static_sampler_slot_end = r.read_u32()?;
            let count = r.read_len()?;
            let mut params = Vec::new();
            for _ in 0..count {
                let kind = match r.read_u8()? {
                    0 => {
                        let is_sampler = r.read_bool()?;
                        let num_descriptors = r.read_opt_u32()?;
                        RootArgumentKind::DescriptorTable {
                            num_descriptors,
                            is_sampler,
                        }
                    }
                    1 => RootArgumentKind::RootConstants {
                        num_32bit_values: r.read_u32()?,
                    },
                    2 => RootArgumentKind::RootCbv,
                    3 => RootArgumentKind::RootSrv,
                    4 => RootArgumentKind::RootUav,
                    _ => return Err(CacheDecodeFailure::PayloadMalformed),
                };
                params.push(kind);
            }
            Ok(Some(
                RootArgumentLayout::new(params)
                    .with_static_sampler_slot_end(static_sampler_slot_end),
            ))
        }
        _ => Err(CacheDecodeFailure::PayloadMalformed),
    }
}

fn write_blend_and_depth(w: &mut BinWriter, desc: &PipelineStateDescriptor) {
    w.write_bool(desc.blend.alpha_to_coverage_enable);
    w.write_bool(desc.blend.independent_blend_enable);
    for rt in &desc.blend.render_targets {
        w.write_bool(rt.blend_enable);
        w.write_bool(rt.logic_op_enable);
        w.write_u8(rt.src_blend.tag());
        w.write_u8(rt.dst_blend.tag());
        w.write_u8(rt.blend_op.tag());
        w.write_u8(rt.src_blend_alpha.tag());
        w.write_u8(rt.dst_blend_alpha.tag());
        w.write_u8(rt.blend_op_alpha.tag());
        w.write_u8(rt.logic_op.tag());
        w.write_u8(rt.write_mask);
    }
    w.write_u8(desc.rasterizer.fill_mode.tag());
    w.write_u8(desc.rasterizer.cull_mode.tag());
    w.write_i32(desc.rasterizer.depth_bias);
    w.write_u32(desc.rasterizer.depth_bias_clamp_bits);
    w.write_u32(desc.rasterizer.slope_scaled_depth_bias_bits);
    w.write_u32(desc.rasterizer.forced_sample_count);
    w.write_u32(desc.rasterizer.conservative_raster);
    w.write_u8(desc.rasterizer.flags.bits());
    w.write_u8(desc.depth_stencil.depth_func.tag());
    w.write_u8(desc.depth_stencil.stencil_read_mask);
    w.write_u8(desc.depth_stencil.stencil_write_mask);
    for face in [desc.depth_stencil.front_face, desc.depth_stencil.back_face] {
        w.write_u8(face.fail_op.tag());
        w.write_u8(face.depth_fail_op.tag());
        w.write_u8(face.pass_op.tag());
        w.write_u8(face.func.tag());
    }
    w.write_u8(desc.depth_stencil.flags.bits());
}

fn read_blend_and_depth(
    r: &mut BinReader<'_>,
) -> Result<
    (
        PipelineBlendSummary,
        PipelineRasterizerSummary,
        PipelineDepthStencilSummary,
    ),
    CacheDecodeFailure,
> {
    let alpha_to_coverage_enable = r.read_bool()?;
    let independent_blend_enable = r.read_bool()?;
    let mut render_targets = [RenderTargetBlendSummary {
        blend_enable: false,
        logic_op_enable: false,
        src_blend: BlendFactor::One,
        dst_blend: BlendFactor::Zero,
        blend_op: BlendOp::Add,
        src_blend_alpha: BlendFactor::One,
        dst_blend_alpha: BlendFactor::Zero,
        blend_op_alpha: BlendOp::Add,
        logic_op: LogicOp::Noop,
        write_mask: 0,
    }; 8];
    for rt in &mut render_targets {
        *rt = RenderTargetBlendSummary {
            blend_enable: r.read_bool()?,
            logic_op_enable: r.read_bool()?,
            src_blend: BlendFactor::from_tag(r.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            dst_blend: BlendFactor::from_tag(r.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            blend_op: BlendOp::from_tag(r.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            src_blend_alpha: BlendFactor::from_tag(r.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            dst_blend_alpha: BlendFactor::from_tag(r.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            blend_op_alpha: BlendOp::from_tag(r.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            logic_op: LogicOp::from_tag(r.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            write_mask: r.read_u8()?,
        };
    }
    let blend = PipelineBlendSummary {
        alpha_to_coverage_enable,
        independent_blend_enable,
        render_targets,
    };
    let rasterizer = PipelineRasterizerSummary {
        fill_mode: FillMode::from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?,
        cull_mode: CullMode::from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?,
        depth_bias: r.read_i32()?,
        depth_bias_clamp_bits: r.read_u32()?,
        slope_scaled_depth_bias_bits: r.read_u32()?,
        forced_sample_count: r.read_u32()?,
        conservative_raster: r.read_u32()?,
        flags: RasterizerFlags::from_bits(r.read_u8()?)
            .ok_or(CacheDecodeFailure::PayloadMalformed)?,
    };
    let depth_func =
        CompareOp::from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let stencil_read_mask = r.read_u8()?;
    let stencil_write_mask = r.read_u8()?;
    let read_face = |reader: &mut BinReader<'_>| -> Result<StencilOpSummary, CacheDecodeFailure> {
        Ok(StencilOpSummary {
            fail_op: StencilOp::from_tag(reader.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            depth_fail_op: StencilOp::from_tag(reader.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            pass_op: StencilOp::from_tag(reader.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            func: CompareOp::from_tag(reader.read_u8()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
        })
    };
    let front_face = read_face(r)?;
    let back_face = read_face(r)?;
    let ds_flags =
        DepthStencilFlags::from_bits(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let depth_stencil = PipelineDepthStencilSummary {
        depth_func,
        stencil_read_mask,
        stencil_write_mask,
        front_face,
        back_face,
        flags: ds_flags,
    };
    Ok((blend, rasterizer, depth_stencil))
}

fn read_input_and_aux(
    r: &mut BinReader<'_>,
) -> Result<
    (
        Vec<InputElementSummary>,
        PipelineStreamOutputSummary,
        PipelineViewInstancingSummary,
    ),
    CacheDecodeFailure,
> {
    let elem_count = r.read_len()?;
    let mut input_elements = Vec::new();
    for _ in 0..elem_count {
        input_elements.push(InputElementSummary {
            semantic_name: r.read_str()?,
            semantic_index: r.read_u32()?,
            format: PixelFormat::from_tag(r.read_u16()?)
                .ok_or(CacheDecodeFailure::PayloadMalformed)?,
            input_slot: r.read_u32()?,
            aligned_byte_offset: r.read_opt_u32()?,
            per_instance: r.read_bool()?,
            instance_step_rate: r.read_u32()?,
            shader_location: r.read_opt_u32()?,
        });
    }
    let so_count = r.read_len()?;
    let mut so_entries = Vec::new();
    for _ in 0..so_count {
        so_entries.push(StreamOutputEntrySummary {
            stream: r.read_u32()?,
            semantic_name: r.read_str()?,
            semantic_index: r.read_u32()?,
            start_component: r.read_u8()?,
            component_count: r.read_u8()?,
            output_slot: r.read_u8()?,
        });
    }
    let stride_count = r.read_len()?;
    let mut buffer_strides = Vec::new();
    for _ in 0..stride_count {
        buffer_strides.push(r.read_u32()?);
    }
    let rasterized_stream = r.read_u32()?;
    let vi_count = r.read_len()?;
    let mut locations = Vec::new();
    for _ in 0..vi_count {
        locations.push(ViewInstanceLocationSummary {
            viewport_array_index: r.read_u32()?,
            render_target_array_index: r.read_u32()?,
        });
    }
    let vi_flags = r.read_u32()?;
    Ok((
        input_elements,
        PipelineStreamOutputSummary {
            entries: so_entries,
            buffer_strides,
            rasterized_stream,
        },
        PipelineViewInstancingSummary {
            locations,
            flags: vi_flags,
        },
    ))
}

pub(crate) fn encode_descriptor(
    w: &mut BinWriter,
    desc: &PipelineStateDescriptor,
) -> Result<(), GfxError> {
    w.write_digest(desc.pipeline_digest);
    w.write_u8(pipeline_kind_tag(desc.kind));
    w.write_u32(desc.stages.bits());
    w.write_len(desc.stage_digests.len())?;
    for &(stage, digest) in &desc.stage_digests {
        w.write_u8(stage.rank());
        w.write_digest(digest);
    }
    match desc.root_signature_digest {
        Some(digest) => {
            w.write_u8(1);
            w.write_digest(digest);
        }
        None => w.write_u8(0),
    }
    write_root_layout(w, desc.root_argument_layout.as_ref())?;
    w.write_len(desc.color_formats.len())?;
    for &fmt in &desc.color_formats {
        w.write_u16(fmt.tag());
    }
    w.write_u16(desc.depth_format.tag());
    w.write_u32(desc.sample_count);
    w.write_u32(desc.sample_quality);
    w.write_u8(topology_class_tag(desc.topology_class));
    w.write_u8(strip_cut_tag(desc.strip_cut));
    write_blend_and_depth(w, desc);
    w.write_len(desc.input_elements.len())?;
    for elem in &desc.input_elements {
        w.write_str(&elem.semantic_name)?;
        w.write_u32(elem.semantic_index);
        w.write_u16(elem.format.tag());
        w.write_u32(elem.input_slot);
        w.write_opt_u32(elem.aligned_byte_offset);
        w.write_bool(elem.per_instance);
        w.write_u32(elem.instance_step_rate);
        w.write_opt_u32(elem.shader_location);
    }
    w.write_len(desc.stream_output.entries.len())?;
    for entry in &desc.stream_output.entries {
        w.write_u32(entry.stream);
        w.write_str(&entry.semantic_name)?;
        w.write_u32(entry.semantic_index);
        w.write_u8(entry.start_component);
        w.write_u8(entry.component_count);
        w.write_u8(entry.output_slot);
    }
    w.write_len(desc.stream_output.buffer_strides.len())?;
    for &stride in &desc.stream_output.buffer_strides {
        w.write_u32(stride);
    }
    w.write_u32(desc.stream_output.rasterized_stream);
    w.write_len(desc.view_instancing.locations.len())?;
    for loc in &desc.view_instancing.locations {
        w.write_u32(loc.viewport_array_index);
        w.write_u32(loc.render_target_array_index);
    }
    w.write_u32(desc.view_instancing.flags);
    w.write_u32(desc.sample_mask);
    w.write_u32(desc.flags);
    Ok(())
}

pub(crate) fn decode_descriptor(
    r: &mut BinReader<'_>,
) -> Result<PipelineStateDescriptor, CacheDecodeFailure> {
    let pipeline_digest = r.read_digest()?;
    let kind = pipeline_kind_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let stages =
        PipelineStageMask::from_bits(r.read_u32()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let stage_count = r.read_len()?;
    let mut stage_digests = Vec::new();
    for _ in 0..stage_count {
        let stage =
            ShaderStage::from_rank(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
        let digest = r.read_digest()?;
        stage_digests.push((stage, digest));
    }
    let root_signature_digest = match r.read_u8()? {
        0 => None,
        1 => Some(r.read_digest()?),
        _ => return Err(CacheDecodeFailure::PayloadMalformed),
    };
    let root_argument_layout = read_root_layout(r)?;
    let color_count = r.read_len()?;
    let mut color_formats = Vec::new();
    for _ in 0..color_count {
        color_formats.push(
            PixelFormat::from_tag(r.read_u16()?).ok_or(CacheDecodeFailure::PayloadMalformed)?,
        );
    }
    let depth_format =
        PixelFormat::from_tag(r.read_u16()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let sample_count = r.read_u32()?;
    let sample_quality = r.read_u32()?;
    let topology_class =
        topology_class_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let strip_cut = strip_cut_from_tag(r.read_u8()?).ok_or(CacheDecodeFailure::PayloadMalformed)?;
    let (blend, rasterizer, depth_stencil) = read_blend_and_depth(r)?;
    let (input_elements, stream_output, view_instancing) = read_input_and_aux(r)?;
    let sample_mask = r.read_u32()?;
    let flags = r.read_u32()?;
    Ok(PipelineStateDescriptor {
        pipeline_digest,
        kind,
        stages,
        stage_digests,
        root_signature_digest,
        root_argument_layout,
        color_formats,
        depth_format,
        sample_count,
        sample_quality,
        topology_class,
        strip_cut,
        blend,
        rasterizer,
        depth_stencil,
        input_elements,
        stream_output,
        view_instancing,
        sample_mask,
        flags,
    })
}
