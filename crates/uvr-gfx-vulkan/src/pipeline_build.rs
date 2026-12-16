// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    CompiledShaderStage, DrawVariantKey, GfxError, GfxOperation, GpuCapabilities,
    PipelineErrorKind, PipelineLibraryPart, PipelineLinkMode, PipelineStateDescriptor, ShaderStage,
};

use crate::error::VulkanError;
use crate::pipeline_formats::{
    map_sample_count, resolve_color_formats, resolve_depth_stencil_formats,
};
use crate::pipeline_state::{
    FRAGMENT_OUTPUT_DYNAMIC_STATES, FRAGMENT_SHADER_DYNAMIC_STATES, MONOLITHIC_DYNAMIC_STATES,
    PRE_RASTER_DYNAMIC_STATES, ShaderModuleBatch, build_color_blend_attachments,
    build_depth_stencil_state, build_multisample_state, build_rasterization_state,
    build_stage_create_info, build_vertex_input_data, prepare_shader_stage,
};
use crate::probe_queries::FormatSupport;

pub struct PipelineBuildContext<'a> {
    pub device: &'a ash::Device,
    pub cache: vk::PipelineCache,
    pub caps: &'a GpuCapabilities,
    pub format_support: FormatSupport,
}

fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

fn destroy_partial_pipelines(device: &ash::Device, pipelines: &[vk::Pipeline]) {
    for &pipe in pipelines {
        if pipe != vk::Pipeline::null() {
            // SAFETY: `pipe` is a non-null handle returned by Vulkan pipeline creation and is not in use.
            unsafe {
                device.destroy_pipeline(pipe, None);
            }
        }
    }
}

fn extract_single_pipeline(
    device: &ash::Device,
    result: Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)>,
    op: GfxOperation,
) -> Result<vk::Pipeline, VulkanError> {
    match result {
        Ok(pipelines) => {
            if let Some(&first) = pipelines.first()
                && first != vk::Pipeline::null()
            {
                destroy_partial_pipelines(device, &pipelines[1..]);
                Ok(first)
            } else {
                destroy_partial_pipelines(device, &pipelines);
                Err(VulkanError::driver(op, vk::Result::ERROR_UNKNOWN))
            }
        }
        Err((pipelines, err)) => {
            destroy_partial_pipelines(device, &pipelines);
            Err(VulkanError::driver(op, err))
        }
    }
}

const GPL_LIB_FLAGS: vk::PipelineCreateFlags = vk::PipelineCreateFlags::from_raw(
    vk::PipelineCreateFlags::LIBRARY_KHR.as_raw()
        | vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT.as_raw(),
);

fn build_vi_library(
    device: &ash::Device,
    cache: vk::PipelineCache,
    part: &PipelineLibraryPart,
) -> Result<vk::Pipeline, VulkanError> {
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
    let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
    let infos = [vk::GraphicsPipelineCreateInfo::default()
        .flags(GPL_LIB_FLAGS)
        .vertex_input_state(&vi_state)
        .input_assembly_state(&ia_state)
        .push_next(&mut gpl_info)];
    // SAFETY: All borrowed structs in `infos` live through `create_graphics_pipelines`.
    let res = unsafe { device.create_graphics_pipelines(cache, &infos, None) };
    extract_single_pipeline(device, res, GfxOperation::CreateGraphicsPipelineLibrary)
}

fn build_pre_raster_library(
    device: &ash::Device,
    cache: vk::PipelineCache,
    caps: &GpuCapabilities,
    part: &PipelineLibraryPart,
    vk_layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, VulkanError> {
    let PipelineLibraryPart::PreRasterization {
        vertex, rasterizer, ..
    } = part
    else {
        return Err(pipe_err(PipelineErrorKind::EmptyStageMask));
    };
    if vertex.stage != ShaderStage::Vertex {
        return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
            stage: vertex.stage,
        }));
    }
    let mut modules = ShaderModuleBatch::new(device);
    let mut prepared = prepare_shader_stage(&mut modules, caps, vertex)?;
    let stage_infos = [build_stage_create_info(&mut prepared)];
    let raster_state = build_rasterization_state(caps, rasterizer)?;
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&PRE_RASTER_DYNAMIC_STATES);
    let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
    let infos = [vk::GraphicsPipelineCreateInfo::default()
        .flags(GPL_LIB_FLAGS)
        .stages(&stage_infos)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster_state)
        .dynamic_state(&dynamic_state)
        .layout(vk_layout)
        .push_next(&mut gpl_info)];
    // SAFETY: `modules`, `prepared`, `vk_layout`, and chained structs outlive this call.
    let res = unsafe { device.create_graphics_pipelines(cache, &infos, None) };
    extract_single_pipeline(device, res, GfxOperation::CreateGraphicsPipelineLibrary)
}

fn build_fragment_shader_library(
    device: &ash::Device,
    cache: vk::PipelineCache,
    caps: &GpuCapabilities,
    format_support: FormatSupport,
    part: &PipelineLibraryPart,
    vk_layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, VulkanError> {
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
    let mut modules = ShaderModuleBatch::new(device);
    let mut prepared = if let Some(fs_stage) = fragment {
        if fs_stage.stage != ShaderStage::Fragment {
            return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage: fs_stage.stage,
            }));
        }
        Some(prepare_shader_stage(&mut modules, caps, fs_stage)?)
    } else {
        None
    };
    let stage_infos: Vec<vk::PipelineShaderStageCreateInfo<'_>> = prepared
        .as_mut()
        .map(build_stage_create_info)
        .into_iter()
        .collect();
    let ds_state = build_depth_stencil_state(caps, depth_stencil, *depth_format)?;
    let samples = map_sample_count(*sample_count)?;
    let sample_masks = [*sample_mask];
    let ms_state = build_multisample_state(samples, *alpha_to_coverage_enable, &sample_masks);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(&FRAGMENT_SHADER_DYNAMIC_STATES);
    let (depth_vk, stencil_vk) = resolve_depth_stencil_formats(*depth_format, format_support)?;
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .depth_attachment_format(depth_vk)
        .stencil_attachment_format(stencil_vk);
    let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
    let infos = [vk::GraphicsPipelineCreateInfo::default()
        .flags(GPL_LIB_FLAGS)
        .stages(&stage_infos)
        .depth_stencil_state(&ds_state)
        .multisample_state(&ms_state)
        .dynamic_state(&dynamic_state)
        .layout(vk_layout)
        .push_next(&mut rendering_info)
        .push_next(&mut gpl_info)];
    // SAFETY: `modules`, `prepared`, `sample_masks`, `vk_layout`, and chained structs outlive this call.
    let res = unsafe { device.create_graphics_pipelines(cache, &infos, None) };
    extract_single_pipeline(device, res, GfxOperation::CreateGraphicsPipelineLibrary)
}

fn build_fragment_output_library(
    device: &ash::Device,
    cache: vk::PipelineCache,
    caps: &GpuCapabilities,
    format_support: FormatSupport,
    part: &PipelineLibraryPart,
) -> Result<vk::Pipeline, VulkanError> {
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
        format_support.contains(FormatSupport::A8_UNORM),
    );
    let (depth_vk, stencil_vk) = resolve_depth_stencil_formats(*depth_format, format_support)?;
    let blend_out = build_color_blend_attachments(caps, color_formats, blend)?;
    let samples = map_sample_count(*sample_count)?;
    let sample_masks = [*sample_mask];
    let ms_state = build_multisample_state(samples, blend.alpha_to_coverage_enable, &sample_masks);
    let blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(blend_out.logic_op_enable)
        .logic_op(blend_out.logic_op)
        .attachments(&blend_out.attachments);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(&FRAGMENT_OUTPUT_DYNAMIC_STATES);
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&vk_colors)
        .depth_attachment_format(depth_vk)
        .stencil_attachment_format(stencil_vk);
    let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
    let infos = [vk::GraphicsPipelineCreateInfo::default()
        .flags(GPL_LIB_FLAGS)
        .multisample_state(&ms_state)
        .color_blend_state(&blend_state)
        .dynamic_state(&dynamic_state)
        .push_next(&mut rendering_info)
        .push_next(&mut gpl_info)];
    // SAFETY: `vk_colors`, `blend_out.attachments`, `sample_masks`, and chained structs outlive this call.
    let res = unsafe { device.create_graphics_pipelines(cache, &infos, None) };
    extract_single_pipeline(device, res, GfxOperation::CreateGraphicsPipelineLibrary)
}

pub fn create_raw_gpl_library(
    ctx: &PipelineBuildContext<'_>,
    part: &PipelineLibraryPart,
    vk_layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, VulkanError> {
    match part {
        PipelineLibraryPart::VertexInput { .. } => build_vi_library(ctx.device, ctx.cache, part),
        PipelineLibraryPart::PreRasterization { .. } => {
            build_pre_raster_library(ctx.device, ctx.cache, ctx.caps, part, vk_layout)
        }
        PipelineLibraryPart::FragmentShader { .. } => build_fragment_shader_library(
            ctx.device,
            ctx.cache,
            ctx.caps,
            ctx.format_support,
            part,
            vk_layout,
        ),
        PipelineLibraryPart::FragmentOutput { .. } => {
            build_fragment_output_library(ctx.device, ctx.cache, ctx.caps, ctx.format_support, part)
        }
    }
}

pub fn create_raw_linked_graphics_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    vk_libs: &[vk::Pipeline],
    vk_layout: vk::PipelineLayout,
    mode: PipelineLinkMode,
) -> Result<vk::Pipeline, VulkanError> {
    let flags = match mode {
        PipelineLinkMode::FastLink => vk::PipelineCreateFlags::empty(),
        PipelineLinkMode::LinkTimeOptimized => vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT,
    };
    let mut lib_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(vk_libs);
    let infos = [vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .layout(vk_layout)
        .push_next(&mut lib_info)];
    // SAFETY: Every handle in `vk_libs` and `vk_layout` is live and owned by `device`, and
    // `lib_info` stays valid through `create_graphics_pipelines`.
    let res = unsafe { device.create_graphics_pipelines(cache, &infos, None) };
    extract_single_pipeline(device, res, GfxOperation::LinkGraphicsPipeline)
}

pub fn create_raw_monolithic_graphics_pipeline(
    ctx: &PipelineBuildContext<'_>,
    desc: &PipelineStateDescriptor,
    variant: &DrawVariantKey,
    stages: &[CompiledShaderStage],
    vk_layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, VulkanError> {
    let mut modules = ShaderModuleBatch::new(ctx.device);
    let mut prepared = Vec::with_capacity(stages.len());
    for stage in stages {
        if !matches!(stage.stage, ShaderStage::Vertex | ShaderStage::Fragment) {
            return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage: stage.stage,
            }));
        }
        prepared.push(prepare_shader_stage(&mut modules, ctx.caps, stage)?);
    }
    let stage_infos: Vec<vk::PipelineShaderStageCreateInfo<'_>> =
        prepared.iter_mut().map(build_stage_create_info).collect();

    let vi_data = build_vertex_input_data(
        &desc.input_elements,
        &variant.vertex_strides,
        desc.topology_class,
        variant.primitive_topology,
        desc.strip_cut,
    )?;
    let vi_state = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&vi_data.bindings)
        .vertex_attribute_descriptions(&vi_data.attributes);
    let ia_state = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vi_data.topology)
        .primitive_restart_enable(vi_data.primitive_restart_enable);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&MONOLITHIC_DYNAMIC_STATES);
    let rasterizer = desc.effective_rasterizer(variant);
    let raster_state = build_rasterization_state(ctx.caps, &rasterizer)?;

    let (effective_colors, effective_depth) = desc.effective_render_target_formats(variant);
    let vk_colors = resolve_color_formats(
        &effective_colors,
        ctx.format_support.contains(FormatSupport::A8_UNORM),
    );
    let (depth_vk, stencil_vk) =
        resolve_depth_stencil_formats(effective_depth, ctx.format_support)?;
    let ds_state = build_depth_stencil_state(ctx.caps, &desc.depth_stencil, effective_depth)?;
    let samples = map_sample_count(desc.sample_count)?;
    let sample_masks = [desc.sample_mask];
    let ms_state =
        build_multisample_state(samples, desc.blend.alpha_to_coverage_enable, &sample_masks);
    let blend_out = build_color_blend_attachments(ctx.caps, &effective_colors, &desc.blend)?;
    let blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(blend_out.logic_op_enable)
        .logic_op(blend_out.logic_op)
        .attachments(&blend_out.attachments);
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&vk_colors)
        .depth_attachment_format(depth_vk)
        .stencil_attachment_format(stencil_vk);

    let infos = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stage_infos)
        .vertex_input_state(&vi_state)
        .input_assembly_state(&ia_state)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster_state)
        .multisample_state(&ms_state)
        .depth_stencil_state(&ds_state)
        .color_blend_state(&blend_state)
        .dynamic_state(&dynamic_state)
        .layout(vk_layout)
        .push_next(&mut rendering_info)];
    // SAFETY: All stage modules, descriptor slices, and chained structs remain alive for this call.
    let res = unsafe {
        ctx.device
            .create_graphics_pipelines(ctx.cache, &infos, None)
    };
    extract_single_pipeline(ctx.device, res, GfxOperation::CreateGraphicsPipeline)
}

pub fn create_raw_compute_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    caps: &GpuCapabilities,
    stage: &CompiledShaderStage,
    vk_layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, VulkanError> {
    if stage.stage != ShaderStage::Compute {
        return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
            stage: stage.stage,
        }));
    }
    let mut modules = ShaderModuleBatch::new(device);
    let mut prepared = prepare_shader_stage(&mut modules, caps, stage)?;
    let stage_info = build_stage_create_info(&mut prepared);
    let infos = [vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(vk_layout)];
    // SAFETY: `modules`, `prepared`, and `vk_layout` remain live for `create_compute_pipelines`.
    let res = unsafe { device.create_compute_pipelines(cache, &infos, None) };
    extract_single_pipeline(device, res, GfxOperation::CreateComputePipeline)
}
