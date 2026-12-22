// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    CompiledShaderStage, GfxOperation, GpuCapabilities, PipelineErrorKind, PipelineLibraryPart,
    PipelineLinkMode, ShaderStage,
};

use super::{
    PipelineBuildContext, PipelineCacheRunner, PipelineFeedback, RawCreatedPipeline,
    extract_single_pipeline, pipe_err,
};
use crate::error::VulkanError;
use crate::pipeline_formats::{
    map_sample_count, resolve_color_formats, resolve_depth_stencil_formats,
};
use crate::pipeline_state::{
    FRAGMENT_OUTPUT_DYNAMIC_STATES, ShaderModuleBatch, build_color_blend_attachments,
    build_depth_stencil_state, build_multisample_state, build_rasterization_state,
    build_stage_create_info, build_vertex_input_data, fragment_shader_dynamic_states,
    pre_raster_dynamic_states, prepare_shader_stage, validate_shader_stage_supported,
    viewport_and_scissor_state,
};
use crate::probe_queries::FormatSupport;

const GPL_LIB_FLAGS: vk::PipelineCreateFlags = vk::PipelineCreateFlags::from_raw(
    vk::PipelineCreateFlags::LIBRARY_KHR.as_raw()
        | vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT.as_raw(),
);

fn build_vi_library(
    ctx: &PipelineBuildContext<'_>,
    part: &PipelineLibraryPart,
    runner: &mut impl PipelineCacheRunner,
) -> Result<RawCreatedPipeline, VulkanError> {
    let PipelineLibraryPart::VertexInput {
        input_elements,
        vertex_strides,
        topology_class,
        primitive_topology,
        strip_cut,
    } = part
    else {
        return Err(pipe_err(PipelineErrorKind::EmptyStageMask));
    };
    let vi_data = build_vertex_input_data(
        input_elements,
        vertex_strides,
        *topology_class,
        *primitive_topology,
        *strip_cut,
    )?;
    let vi_state = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&vi_data.bindings)
        .vertex_attribute_descriptions(&vi_data.attributes);
    let ia_state = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vi_data.topology)
        .primitive_restart_enable(vi_data.primitive_restart_enable);
    runner.run(|cache, extra_flags| {
        let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
        let mut feedback = PipelineFeedback::default();
        let mut feedback_info = feedback.create_info();
        let mut create_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(GPL_LIB_FLAGS | extra_flags)
            .vertex_input_state(&vi_state)
            .input_assembly_state(&ia_state)
            .push_next(&mut gpl_info);
        if ctx.creation_feedback {
            create_info = create_info.push_next(&mut feedback_info);
        }
        let infos = [create_info];
        // SAFETY: All borrowed structs in `infos` live through `create_graphics_pipelines`.
        let res = unsafe { ctx.device.create_graphics_pipelines(cache, &infos, None) };
        let pipeline =
            extract_single_pipeline(ctx.device, res, GfxOperation::CreateGraphicsPipelineLibrary)?;
        Ok(RawCreatedPipeline {
            pipeline,
            driver_cache_hit: ctx.creation_feedback && feedback.is_cache_hit(),
        })
    })
}

pub(super) fn validate_pre_raster_stages(
    caps: &GpuCapabilities,
    vertex: &CompiledShaderStage,
    geometry: Option<&CompiledShaderStage>,
) -> Result<(), VulkanError> {
    if vertex.stage != ShaderStage::Vertex {
        return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
            stage: vertex.stage,
        }));
    }
    if let Some(gs) = geometry {
        if gs.stage != ShaderStage::Geometry {
            return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage: gs.stage,
            }));
        }
        validate_shader_stage_supported(caps, ShaderStage::Geometry)?;
    }
    Ok(())
}

fn build_pre_raster_library(
    ctx: &PipelineBuildContext<'_>,
    part: &PipelineLibraryPart,
    vk_layout: vk::PipelineLayout,
    runner: &mut impl PipelineCacheRunner,
) -> Result<RawCreatedPipeline, VulkanError> {
    let PipelineLibraryPart::PreRasterization {
        vertex,
        geometry,
        rasterizer,
        ..
    } = part
    else {
        return Err(pipe_err(PipelineErrorKind::EmptyStageMask));
    };
    validate_pre_raster_stages(ctx.caps, vertex, geometry.as_ref())?;
    let mut modules = ShaderModuleBatch::new(ctx.device);
    let mut prepared = Vec::with_capacity(1 + usize::from(geometry.is_some()));
    prepared.push(prepare_shader_stage(&mut modules, ctx.caps, vertex)?);
    if let Some(gs) = geometry {
        prepared.push(prepare_shader_stage(&mut modules, ctx.caps, gs)?);
    }
    let stage_infos: Vec<vk::PipelineShaderStageCreateInfo<'_>> =
        prepared.iter_mut().map(build_stage_create_info).collect();
    let raster_state = build_rasterization_state(ctx.caps, rasterizer)?;
    let viewport_state = viewport_and_scissor_state(ctx.use_viewport_with_count);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(pre_raster_dynamic_states(ctx.use_viewport_with_count));
    runner.run(|cache, extra_flags| {
        let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
        let mut feedback = PipelineFeedback::default();
        let mut feedback_info = feedback.create_info();
        let mut create_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(GPL_LIB_FLAGS | extra_flags)
            .stages(&stage_infos)
            .viewport_state(&viewport_state)
            .rasterization_state(&raster_state)
            .dynamic_state(&dynamic_state)
            .layout(vk_layout)
            .push_next(&mut gpl_info);
        if ctx.creation_feedback {
            create_info = create_info.push_next(&mut feedback_info);
        }
        let infos = [create_info];
        // SAFETY: `modules`, `prepared`, `vk_layout`, and chained structs outlive this call.
        let res = unsafe { ctx.device.create_graphics_pipelines(cache, &infos, None) };
        let pipeline =
            extract_single_pipeline(ctx.device, res, GfxOperation::CreateGraphicsPipelineLibrary)?;
        Ok(RawCreatedPipeline {
            pipeline,
            driver_cache_hit: ctx.creation_feedback && feedback.is_cache_hit(),
        })
    })
}

fn build_fragment_shader_library(
    ctx: &PipelineBuildContext<'_>,
    part: &PipelineLibraryPart,
    vk_layout: vk::PipelineLayout,
    runner: &mut impl PipelineCacheRunner,
) -> Result<RawCreatedPipeline, VulkanError> {
    let PipelineLibraryPart::FragmentShader {
        fragment,
        depth_stencil,
        depth_format,
        sample_count,
        sample_mask,
        alpha_to_coverage_enable,
    } = part
    else {
        return Err(pipe_err(PipelineErrorKind::EmptyStageMask));
    };
    let mut modules = ShaderModuleBatch::new(ctx.device);
    let mut prepared = if let Some(fs_stage) = fragment {
        if fs_stage.stage != ShaderStage::Fragment {
            return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage: fs_stage.stage,
            }));
        }
        Some(prepare_shader_stage(&mut modules, ctx.caps, fs_stage)?)
    } else {
        None
    };
    let stage_infos: Vec<vk::PipelineShaderStageCreateInfo<'_>> = prepared
        .as_mut()
        .map(build_stage_create_info)
        .into_iter()
        .collect();
    let ds_state = build_depth_stencil_state(ctx.caps, depth_stencil, *depth_format)?;
    let samples = map_sample_count(*sample_count)?;
    let sample_masks = [*sample_mask];
    let ms_state = build_multisample_state(samples, *alpha_to_coverage_enable, &sample_masks);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(fragment_shader_dynamic_states(ctx.caps));
    let (depth_vk, stencil_vk) = resolve_depth_stencil_formats(*depth_format, ctx.format_support)?;
    runner.run(|cache, extra_flags| {
        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .depth_attachment_format(depth_vk)
            .stencil_attachment_format(stencil_vk);
        let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
        let mut feedback = PipelineFeedback::default();
        let mut feedback_info = feedback.create_info();
        let mut create_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(GPL_LIB_FLAGS | extra_flags)
            .stages(&stage_infos)
            .depth_stencil_state(&ds_state)
            .multisample_state(&ms_state)
            .dynamic_state(&dynamic_state)
            .layout(vk_layout)
            .push_next(&mut rendering_info)
            .push_next(&mut gpl_info);
        if ctx.creation_feedback {
            create_info = create_info.push_next(&mut feedback_info);
        }
        let infos = [create_info];
        // SAFETY: `modules`, `prepared`, `sample_masks`, `vk_layout`, and chained structs outlive this call.
        let res = unsafe { ctx.device.create_graphics_pipelines(cache, &infos, None) };
        let pipeline =
            extract_single_pipeline(ctx.device, res, GfxOperation::CreateGraphicsPipelineLibrary)?;
        Ok(RawCreatedPipeline {
            pipeline,
            driver_cache_hit: ctx.creation_feedback && feedback.is_cache_hit(),
        })
    })
}

fn build_fragment_output_library(
    ctx: &PipelineBuildContext<'_>,
    part: &PipelineLibraryPart,
    runner: &mut impl PipelineCacheRunner,
) -> Result<RawCreatedPipeline, VulkanError> {
    let PipelineLibraryPart::FragmentOutput {
        color_formats,
        depth_format,
        blend,
        sample_count,
        sample_mask,
    } = part
    else {
        return Err(pipe_err(PipelineErrorKind::EmptyStageMask));
    };
    let vk_colors = resolve_color_formats(
        color_formats,
        ctx.format_support.contains(FormatSupport::A8_UNORM),
    );
    let (depth_vk, stencil_vk) = resolve_depth_stencil_formats(*depth_format, ctx.format_support)?;
    let blend_out = build_color_blend_attachments(ctx.caps, color_formats, blend)?;
    let samples = map_sample_count(*sample_count)?;
    let sample_masks = [*sample_mask];
    let ms_state = build_multisample_state(samples, blend.alpha_to_coverage_enable, &sample_masks);
    let blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(blend_out.logic_op_enable)
        .logic_op(blend_out.logic_op)
        .attachments(&blend_out.attachments);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(&FRAGMENT_OUTPUT_DYNAMIC_STATES);
    runner.run(|cache, extra_flags| {
        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&vk_colors)
            .depth_attachment_format(depth_vk)
            .stencil_attachment_format(stencil_vk);
        let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
        let mut feedback = PipelineFeedback::default();
        let mut feedback_info = feedback.create_info();
        let mut create_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(GPL_LIB_FLAGS | extra_flags)
            .multisample_state(&ms_state)
            .color_blend_state(&blend_state)
            .dynamic_state(&dynamic_state)
            .push_next(&mut rendering_info)
            .push_next(&mut gpl_info);
        if ctx.creation_feedback {
            create_info = create_info.push_next(&mut feedback_info);
        }
        let infos = [create_info];
        // SAFETY: `vk_colors`, `blend_out.attachments`, `sample_masks`, and chained structs outlive this call.
        let res = unsafe { ctx.device.create_graphics_pipelines(cache, &infos, None) };
        let pipeline =
            extract_single_pipeline(ctx.device, res, GfxOperation::CreateGraphicsPipelineLibrary)?;
        Ok(RawCreatedPipeline {
            pipeline,
            driver_cache_hit: ctx.creation_feedback && feedback.is_cache_hit(),
        })
    })
}

pub fn create_raw_gpl_library(
    ctx: &PipelineBuildContext<'_>,
    part: &PipelineLibraryPart,
    vk_layout: vk::PipelineLayout,
    runner: &mut impl PipelineCacheRunner,
) -> Result<RawCreatedPipeline, VulkanError> {
    match part {
        PipelineLibraryPart::VertexInput { .. } => build_vi_library(ctx, part, runner),
        PipelineLibraryPart::PreRasterization { .. } => {
            build_pre_raster_library(ctx, part, vk_layout, runner)
        }
        PipelineLibraryPart::FragmentShader { .. } => {
            build_fragment_shader_library(ctx, part, vk_layout, runner)
        }
        PipelineLibraryPart::FragmentOutput { .. } => {
            build_fragment_output_library(ctx, part, runner)
        }
    }
}

pub fn create_raw_linked_graphics_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    extra_flags: vk::PipelineCreateFlags,
    vk_libs: &[vk::Pipeline],
    vk_layout: vk::PipelineLayout,
    mode: PipelineLinkMode,
    creation_feedback: bool,
) -> Result<RawCreatedPipeline, VulkanError> {
    let base_flags = match mode {
        PipelineLinkMode::FastLink => vk::PipelineCreateFlags::empty(),
        PipelineLinkMode::LinkTimeOptimized => vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT,
    };
    let flags = base_flags | extra_flags;
    let mut lib_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(vk_libs);
    let mut feedback = PipelineFeedback::default();
    let mut feedback_info = feedback.create_info();
    let mut create_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .layout(vk_layout)
        .push_next(&mut lib_info);
    if creation_feedback {
        create_info = create_info.push_next(&mut feedback_info);
    }
    let infos = [create_info];
    // SAFETY: Every handle in `vk_libs` and `vk_layout` is live and owned by `device`, and
    // `lib_info` and `feedback_info` stay valid through `create_graphics_pipelines`.
    let res = unsafe { device.create_graphics_pipelines(cache, &infos, None) };
    let pipeline = extract_single_pipeline(device, res, GfxOperation::LinkGraphicsPipeline)?;
    Ok(RawCreatedPipeline {
        pipeline,
        driver_cache_hit: creation_feedback && feedback.is_cache_hit(),
    })
}
