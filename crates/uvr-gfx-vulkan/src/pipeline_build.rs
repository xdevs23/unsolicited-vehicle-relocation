// SPDX-License-Identifier: MIT

mod gpl;

use ash::vk;
use uvr_gfx_core::{
    CompiledShaderStage, DrawVariantKey, GfxError, GfxOperation, GpuCapabilities,
    PipelineErrorKind, PipelineKind, PipelineStageMask, PipelineStateDescriptor, ShaderStage,
};

pub use self::gpl::{create_raw_gpl_library, create_raw_linked_graphics_pipeline};
use crate::error::VulkanError;
use crate::pipeline_formats::{
    map_sample_count, resolve_color_formats, resolve_depth_stencil_formats,
};
use crate::pipeline_state::{
    ShaderModuleBatch, build_color_blend_attachments, build_depth_stencil_state,
    build_multisample_state, build_rasterization_state, build_stage_create_info,
    build_vertex_input_data, monolithic_dynamic_states, prepare_shader_stage,
    validate_shader_stage_supported, viewport_and_scissor_state,
};
use crate::probe_queries::FormatSupport;

pub struct PipelineBuildContext<'a> {
    pub device: &'a ash::Device,
    pub cache: vk::PipelineCache,
    pub caps: &'a GpuCapabilities,
    pub format_support: FormatSupport,
    pub creation_feedback: bool,
    pub use_viewport_with_count: bool,
}

pub struct RawCreatedPipeline {
    pub pipeline: vk::Pipeline,
    pub driver_cache_hit: bool,
}

#[derive(Default)]
pub(crate) struct PipelineFeedback {
    pipeline_feedback: vk::PipelineCreationFeedback,
}

impl PipelineFeedback {
    pub(crate) fn create_info(&mut self) -> vk::PipelineCreationFeedbackCreateInfo<'_> {
        vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut self.pipeline_feedback)
    }

    pub(crate) fn is_cache_hit(&self) -> bool {
        self.pipeline_feedback.flags.contains(
            vk::PipelineCreationFeedbackFlags::VALID
                | vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT,
        )
    }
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

pub(super) fn extract_single_pipeline(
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

fn validate_monolithic_graphics_stages(
    caps: &GpuCapabilities,
    kind: PipelineKind,
    stages: &[CompiledShaderStage],
) -> Result<bool, VulkanError> {
    let mut seen = PipelineStageMask::empty();
    for stage in stages {
        let bit = stage.stage.to_stage_mask();
        if seen.contains(bit) {
            return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                stage: stage.stage,
            }));
        }
        seen.insert(bit);
    }
    match kind {
        PipelineKind::Graphics => {
            for stage in stages {
                if !matches!(stage.stage, ShaderStage::Vertex | ShaderStage::Fragment) {
                    return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                        stage: stage.stage,
                    }));
                }
            }
            Ok(false)
        }
        PipelineKind::Mesh => {
            validate_shader_stage_supported(caps, ShaderStage::Mesh)?;
            for stage in stages {
                match stage.stage {
                    ShaderStage::Mesh | ShaderStage::Fragment => {}
                    ShaderStage::Task => validate_shader_stage_supported(caps, ShaderStage::Task)?,
                    other => {
                        return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
                            stage: other,
                        }));
                    }
                }
            }
            if !seen.contains(PipelineStageMask::MESH) {
                return Err(pipe_err(PipelineErrorKind::MissingRequiredStage {
                    stage: ShaderStage::Mesh,
                }));
            }
            Ok(true)
        }
        PipelineKind::Compute => Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
            stage: ShaderStage::Compute,
        })),
    }
}

fn attach_geometry_input<'a>(
    mut create_info: vk::GraphicsPipelineCreateInfo<'a>,
    geometry_input: Option<(
        &'a vk::PipelineVertexInputStateCreateInfo<'a>,
        &'a vk::PipelineInputAssemblyStateCreateInfo<'a>,
    )>,
) -> vk::GraphicsPipelineCreateInfo<'a> {
    if let Some((vi, ia)) = geometry_input {
        create_info = create_info.vertex_input_state(vi).input_assembly_state(ia);
    }
    create_info
}

pub fn create_raw_monolithic_graphics_pipeline(
    ctx: &PipelineBuildContext<'_>,
    desc: &PipelineStateDescriptor,
    variant: &DrawVariantKey,
    stages: &[CompiledShaderStage],
    vk_layout: vk::PipelineLayout,
) -> Result<RawCreatedPipeline, VulkanError> {
    let is_mesh = validate_monolithic_graphics_stages(ctx.caps, desc.kind, stages)?;
    let mut modules = ShaderModuleBatch::new(ctx.device);
    let mut prepared = Vec::with_capacity(stages.len());
    for stage in stages {
        prepared.push(prepare_shader_stage(&mut modules, ctx.caps, stage)?);
    }
    let stage_infos: Vec<vk::PipelineShaderStageCreateInfo<'_>> =
        prepared.iter_mut().map(build_stage_create_info).collect();

    let vi_data = if is_mesh {
        None
    } else {
        Some(build_vertex_input_data(
            &desc.input_elements,
            &variant.vertex_strides,
            desc.topology_class,
            variant.primitive_topology,
            desc.strip_cut,
        )?)
    };
    let vi_ia_states = vi_data.as_ref().map(|vi| {
        (
            vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&vi.bindings)
                .vertex_attribute_descriptions(&vi.attributes),
            vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vi.topology)
                .primitive_restart_enable(vi.primitive_restart_enable),
        )
    });
    let viewport_state = viewport_and_scissor_state(ctx.use_viewport_with_count);
    let dyn_states = monolithic_dynamic_states(ctx.caps, ctx.use_viewport_with_count);
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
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

    let mut feedback = PipelineFeedback::default();
    let mut feedback_info = feedback.create_info();
    let mut create_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stage_infos)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster_state)
        .multisample_state(&ms_state)
        .depth_stencil_state(&ds_state)
        .color_blend_state(&blend_state)
        .dynamic_state(&dynamic_state)
        .layout(vk_layout)
        .push_next(&mut rendering_info);
    create_info =
        attach_geometry_input(create_info, vi_ia_states.as_ref().map(|(vi, ia)| (vi, ia)));
    if ctx.creation_feedback {
        create_info = create_info.push_next(&mut feedback_info);
    }
    let infos = [create_info];
    // SAFETY: All stage modules, descriptor slices, and chained structs remain alive for this call.
    let res = unsafe {
        ctx.device
            .create_graphics_pipelines(ctx.cache, &infos, None)
    };
    let pipeline = extract_single_pipeline(ctx.device, res, GfxOperation::CreateGraphicsPipeline)?;
    Ok(RawCreatedPipeline {
        pipeline,
        driver_cache_hit: ctx.creation_feedback && feedback.is_cache_hit(),
    })
}

pub fn create_raw_compute_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    caps: &GpuCapabilities,
    stage: &CompiledShaderStage,
    vk_layout: vk::PipelineLayout,
    creation_feedback: bool,
) -> Result<RawCreatedPipeline, VulkanError> {
    if stage.stage != ShaderStage::Compute {
        return Err(pipe_err(PipelineErrorKind::UnsupportedShaderStage {
            stage: stage.stage,
        }));
    }
    let mut modules = ShaderModuleBatch::new(device);
    let mut prepared = prepare_shader_stage(&mut modules, caps, stage)?;
    let stage_info = build_stage_create_info(&mut prepared);
    let mut feedback = PipelineFeedback::default();
    let mut feedback_info = feedback.create_info();
    let mut create_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(vk_layout);
    if creation_feedback {
        create_info = create_info.push_next(&mut feedback_info);
    }
    let infos = [create_info];
    // SAFETY: `modules`, `prepared`, `vk_layout`, and `feedback_info` remain live for
    // `create_compute_pipelines`.
    let res = unsafe { device.create_compute_pipelines(cache, &infos, None) };
    let pipeline = extract_single_pipeline(device, res, GfxOperation::CreateComputePipeline)?;
    Ok(RawCreatedPipeline {
        pipeline,
        driver_cache_hit: creation_feedback && feedback.is_cache_hit(),
    })
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use uvr_gfx_core::{
        Alignment, ApiVersion, CompiledShaderStage, DeviceKind, DeviceLimits, DriverIdentity,
        GfxError, GpuCapabilities, GpuFeatureFlags, PipelineCacheIdentity, PipelineErrorKind,
        PipelineKind, PipelineStageMask, ShaderStage, SubgroupCapabilities, SubgroupControlFlags,
        SubgroupOperationFlags,
    };

    use super::{attach_geometry_input, validate_monolithic_graphics_stages};
    use crate::pipeline_state::monolithic_dynamic_states;

    fn caps_with(features: GpuFeatureFlags) -> GpuCapabilities {
        let Ok(align_64) = Alignment::new(64) else {
            panic!("64 is a power of two");
        };
        GpuCapabilities {
            device_name: String::from("TestGpu"),
            device_kind: DeviceKind::Discrete,
            vendor_id: 0x1002,
            device_id: 0x744C,
            device_uuid: [0; 16],
            api_version: ApiVersion {
                major: 1,
                minor: 3,
                patch: 0,
            },
            driver: DriverIdentity {
                name: String::from("test"),
                info: String::from("1.0"),
                version: 1,
                driver_uuid: [0; 16],
            },
            pipeline_cache_id: PipelineCacheIdentity {
                vendor_id: 0x1002,
                device_id: 0x744C,
                cache_uuid: [0; 16],
                driver_version: 1,
            },
            pipeline_cache_probe: None,
            subgroup: SubgroupCapabilities {
                size: 32,
                min_size: Some(16),
                max_size: Some(32),
                max_compute_workgroup_subgroups: Some(32),
                supported_stages: PipelineStageMask::all(),
                required_size_stages: PipelineStageMask::empty(),
                quad_operations_in_all_stages: true,
                operations: SubgroupOperationFlags::BASIC,
                controls: SubgroupControlFlags::empty(),
            },
            limits: DeviceLimits {
                buffer_image_granularity: align_64,
                non_coherent_atom_size: align_64,
                min_memory_map_alignment: align_64,
                min_uniform_buffer_offset_alignment: align_64,
                min_storage_buffer_offset_alignment: align_64,
                min_texel_buffer_offset_alignment: align_64,
                optimal_buffer_copy_offset_alignment: align_64,
                optimal_buffer_copy_row_pitch_alignment: align_64,
                max_memory_allocation_count: 1024,
                max_memory_allocation_size: 1 << 30,
                max_buffer_size: Some(1 << 30),
                max_compute_shared_memory_size: 32_768,
                max_uniform_buffer_range: 65_536,
                max_storage_buffer_range: 134_217_728,
                max_bound_descriptor_sets: 4,
                max_push_constants_size: 128,
                max_descriptor_set_update_after_bind_samplers: 2048,
                max_per_stage_descriptor_update_after_bind_samplers: 2048,
                max_viewports: 16,
                timestamp_period_ns_bits: 1.0f32.to_bits(),
            },
            queue_families: Vec::new(),
            memory_heaps: Vec::new(),
            memory_types: Vec::new(),
            memory_budgets: None,
            memory_pressure: None,
            features,
        }
    }

    fn stage(stage: ShaderStage) -> CompiledShaderStage {
        CompiledShaderStage {
            stage,
            spirv_words: vec![1],
            entry_point: String::from("main"),
            required_subgroup_size: None,
            require_full_subgroups: false,
        }
    }

    #[test]
    fn monolithic_mesh_validation_gates_mesh_and_task_capabilities() {
        let none = caps_with(GpuFeatureFlags::empty());
        let mesh_only = caps_with(GpuFeatureFlags::MESH_SHADERS);
        let mesh_and_task =
            caps_with(GpuFeatureFlags::MESH_SHADERS | GpuFeatureFlags::TASK_SHADERS);

        let task_mesh_fs = [
            stage(ShaderStage::Task),
            stage(ShaderStage::Mesh),
            stage(ShaderStage::Fragment),
        ];
        let mesh_fs = [stage(ShaderStage::Mesh), stage(ShaderStage::Fragment)];

        assert_eq!(
            validate_monolithic_graphics_stages(&none, PipelineKind::Mesh, &mesh_fs)
                .map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedShaderStage {
                    stage: ShaderStage::Mesh,
                },
            })
        );
        assert_eq!(
            validate_monolithic_graphics_stages(&mesh_only, PipelineKind::Mesh, &mesh_fs).ok(),
            Some(true)
        );
        assert_eq!(
            validate_monolithic_graphics_stages(&mesh_only, PipelineKind::Mesh, &task_mesh_fs)
                .map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedShaderStage {
                    stage: ShaderStage::Task,
                },
            })
        );
        assert_eq!(
            validate_monolithic_graphics_stages(&mesh_and_task, PipelineKind::Mesh, &task_mesh_fs)
                .ok(),
            Some(true)
        );
        assert_eq!(
            validate_monolithic_graphics_stages(
                &mesh_and_task,
                PipelineKind::Mesh,
                &[stage(ShaderStage::Task), stage(ShaderStage::Fragment)],
            )
            .map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::MissingRequiredStage {
                    stage: ShaderStage::Mesh,
                },
            })
        );
        assert_eq!(
            validate_monolithic_graphics_stages(
                &mesh_and_task,
                PipelineKind::Mesh,
                &[stage(ShaderStage::Vertex), stage(ShaderStage::Mesh)],
            )
            .map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedShaderStage {
                    stage: ShaderStage::Vertex,
                },
            })
        );
        assert_eq!(
            validate_monolithic_graphics_stages(
                &mesh_and_task,
                PipelineKind::Graphics,
                &[stage(ShaderStage::Mesh)],
            )
            .map_err(GfxError::from),
            Err(GfxError::PipelineFailed {
                reason: PipelineErrorKind::UnsupportedShaderStage {
                    stage: ShaderStage::Mesh,
                },
            })
        );
        assert_eq!(
            validate_monolithic_graphics_stages(
                &mesh_and_task,
                PipelineKind::Graphics,
                &[stage(ShaderStage::Vertex), stage(ShaderStage::Fragment)],
            )
            .ok(),
            Some(false)
        );
    }

    #[test]
    fn attach_geometry_input_omits_vertex_input_and_input_assembly_for_mesh() {
        let mesh_info = attach_geometry_input(vk::GraphicsPipelineCreateInfo::default(), None);
        assert!(mesh_info.p_vertex_input_state.is_null());
        assert!(mesh_info.p_input_assembly_state.is_null());

        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default();
        let gfx_info =
            attach_geometry_input(vk::GraphicsPipelineCreateInfo::default(), Some((&vi, &ia)));
        assert!(!gfx_info.p_vertex_input_state.is_null());
        assert!(!gfx_info.p_input_assembly_state.is_null());

        let dyn_states = monolithic_dynamic_states(&caps_with(GpuFeatureFlags::empty()), false);
        assert!(!dyn_states.contains(&vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE));
        assert!(!dyn_states.contains(&vk::DynamicState::PRIMITIVE_TOPOLOGY));
    }
}
