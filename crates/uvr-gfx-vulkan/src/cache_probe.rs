// SPDX-License-Identifier: MIT

use ash::vk;
use rspirv::binary::Assemble;
use rspirv::dr::Builder;
use uvr_gfx_core::{GfxOperation, PipelineCacheProbe};

use crate::error::VulkanError;

enum ProbeHandle {
    ShaderModule(vk::ShaderModule),
    PipelineLayout(vk::PipelineLayout),
    PipelineCache(vk::PipelineCache),
}

struct ProbeGuard<'a> {
    device: &'a ash::Device,
    handle: ProbeHandle,
}

impl Drop for ProbeGuard<'_> {
    fn drop(&mut self) {
        match self.handle {
            ProbeHandle::ShaderModule(handle) => {
                // SAFETY: `handle` was created by `self.device` and is unreferenced at drop.
                unsafe {
                    self.device.destroy_shader_module(handle, None);
                }
            }
            ProbeHandle::PipelineLayout(handle) => {
                // SAFETY: `handle` was created by `self.device` and all probe pipelines
                // referencing it were destroyed before this guard drops.
                unsafe {
                    self.device.destroy_pipeline_layout(handle, None);
                }
            }
            ProbeHandle::PipelineCache(handle) => {
                // SAFETY: `handle` was created by `self.device` and is unreferenced at drop.
                unsafe {
                    self.device.destroy_pipeline_cache(handle, None);
                }
            }
        }
    }
}

fn destroy_pipelines(device: &ash::Device, pipelines: &[vk::Pipeline]) {
    for &pipeline in pipelines {
        if pipeline != vk::Pipeline::null() {
            // SAFETY: `pipeline` is a non-null handle returned by `device.create_compute_pipelines`
            // and was never submitted to any queue.
            unsafe {
                device.destroy_pipeline(pipeline, None);
            }
        }
    }
}

pub fn build_noop_compute_spirv() -> Result<Vec<u32>, VulkanError> {
    let mut builder = Builder::new();
    builder.set_version(1, 5);
    builder.capability(spirv::Capability::Shader);
    builder.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);

    let void_ty = builder.type_void();
    let fn_ty = builder.type_function(void_ty, Vec::new());
    let entry = builder.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)?;
    let entry_block = builder.begin_block(None)?;
    builder.name(entry_block, "entry");
    builder.ret()?;
    builder.end_function()?;

    builder.entry_point(spirv::ExecutionModel::GLCompute, entry, "main", Vec::new());
    builder.execution_mode(entry, spirv::ExecutionMode::LocalSize, [1, 1, 1]);

    Ok(builder.module().assemble())
}

fn create_probe_cache<'a>(
    device: &'a ash::Device,
    initial_data: &[u8],
) -> Result<(vk::PipelineCache, ProbeGuard<'a>), VulkanError> {
    let info = vk::PipelineCacheCreateInfo::default().initial_data(initial_data);
    // SAFETY: `device` is a live logical device and `initial_data` remains valid for the
    // duration of `create_pipeline_cache`.
    let handle = unsafe { device.create_pipeline_cache(&info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::ProbePipelineCache, err))?;
    Ok((
        handle,
        ProbeGuard {
            device,
            handle: ProbeHandle::PipelineCache(handle),
        },
    ))
}

fn try_probe_cache_hit(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    cache: vk::PipelineCache,
    fail_on_compile_required: bool,
    use_feedback: bool,
) -> Result<bool, VulkanError> {
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(c"main");

    let flags = if fail_on_compile_required {
        vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    } else {
        vk::PipelineCreateFlags::empty()
    };

    let mut pipeline_feedback = vk::PipelineCreationFeedback::default();
    let mut stage_feedback = [vk::PipelineCreationFeedback::default()];
    let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
        .pipeline_creation_feedback(&mut pipeline_feedback)
        .pipeline_stage_creation_feedbacks(&mut stage_feedback);

    let mut create_info = vk::ComputePipelineCreateInfo::default()
        .flags(flags)
        .stage(stage)
        .layout(layout);
    if use_feedback {
        create_info = create_info.push_next(&mut feedback_info);
    }

    let infos = [create_info];
    // SAFETY: `device`, `layout`, `shader`, `cache`, and the `feedback_info` chain remain
    // valid throughout `create_compute_pipelines`; any returned handles are destroyed
    // immediately below on both success and failure.
    let result = unsafe { device.create_compute_pipelines(cache, &infos, None) };
    match result {
        Ok(pipelines) => {
            destroy_pipelines(device, &pipelines);
            let hit = use_feedback
                && pipeline_feedback
                    .flags
                    .contains(vk::PipelineCreationFeedbackFlags::VALID)
                && pipeline_feedback
                    .flags
                    .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
            Ok(hit)
        }
        Err((pipelines, vk::Result::PIPELINE_COMPILE_REQUIRED)) if fail_on_compile_required => {
            destroy_pipelines(device, &pipelines);
            Ok(false)
        }
        Err((pipelines, err)) => {
            destroy_pipelines(device, &pipelines);
            Err(VulkanError::driver(GfxOperation::ProbePipelineCache, err))
        }
    }
}

fn compile_probe_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    cache: vk::PipelineCache,
) -> Result<(), VulkanError> {
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(c"main");

    let infos = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    // SAFETY: `device`, `layout`, `shader`, and `cache` remain valid throughout
    // `create_compute_pipelines`; any returned handles are destroyed immediately below.
    match unsafe { device.create_compute_pipelines(cache, &infos, None) } {
        Ok(pipelines) => {
            destroy_pipelines(device, &pipelines);
            Ok(())
        }
        Err((pipelines, err)) => {
            destroy_pipelines(device, &pipelines);
            Err(VulkanError::driver(GfxOperation::ProbePipelineCache, err))
        }
    }
}

pub fn run_pipeline_cache_probe(
    device: &ash::Device,
    enable_v13: bool,
    cache_control_enabled: bool,
) -> Result<PipelineCacheProbe, VulkanError> {
    let code = build_noop_compute_spirv()?;
    let shader_info = vk::ShaderModuleCreateInfo::default().code(&code);
    // SAFETY: `code` is valid assembled SPIR-V 1.5 words aligned to `u32` and `device` is live.
    let shader_handle = unsafe { device.create_shader_module(&shader_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::ProbePipelineCache, err))?;
    let shader_guard = ProbeGuard {
        device,
        handle: ProbeHandle::ShaderModule(shader_handle),
    };

    let layout_info = vk::PipelineLayoutCreateInfo::default();
    // SAFETY: `device` is live and empty `PipelineLayoutCreateInfo` has no external borrows.
    let layout_handle = unsafe { device.create_pipeline_layout(&layout_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::ProbePipelineCache, err))?;
    let layout_guard = ProbeGuard {
        device,
        handle: ProbeHandle::PipelineLayout(layout_handle),
    };

    let (empty_cache, empty_cache_guard) = create_probe_cache(device, &[])?;

    let driver_internal_hit = if enable_v13 && cache_control_enabled {
        try_probe_cache_hit(
            device,
            layout_handle,
            shader_handle,
            empty_cache,
            true,
            true,
        )?
    } else {
        false
    };

    compile_probe_pipeline(device, layout_handle, shader_handle, empty_cache)?;

    // SAFETY: `empty_cache` is a valid pipeline cache created by `device`.
    let serialized = unsafe { device.get_pipeline_cache_data(empty_cache) }
        .map_err(|err| VulkanError::driver(GfxOperation::ProbePipelineCache, err))?;

    let (imported_cache, imported_cache_guard) = create_probe_cache(device, &serialized)?;
    let imported_hit = if enable_v13 {
        try_probe_cache_hit(
            device,
            layout_handle,
            shader_handle,
            imported_cache,
            cache_control_enabled,
            true,
        )?
    } else {
        false
    };

    drop(imported_cache_guard);
    drop(empty_cache_guard);
    drop(layout_guard);
    drop(shader_guard);

    Ok(PipelineCacheProbe {
        driver_internal_hit,
        serialized_bytes: serialized.len(),
        imported_hit,
    })
}
