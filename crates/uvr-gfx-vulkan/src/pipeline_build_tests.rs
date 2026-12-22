// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    Alignment, ApiVersion, CompiledShaderStage, DeviceKind, DeviceLimits, DriverIdentity, GfxError,
    GpuCapabilities, GpuFeatureFlags, PipelineCacheIdentity, PipelineErrorKind, PipelineKind,
    PipelineStageMask, ShaderStage, SubgroupCapabilities, SubgroupControlFlags,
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
            max_descriptor_set_update_after_bind_storage_buffers: 1_000_000,
            max_per_stage_descriptor_update_after_bind_storage_buffers: 1_000_000,
            max_descriptor_set_update_after_bind_sampled_images: 1_000_000,
            max_per_stage_descriptor_update_after_bind_sampled_images: 1_000_000,
            max_descriptor_set_update_after_bind_storage_images: 1_000_000,
            max_per_stage_descriptor_update_after_bind_storage_images: 1_000_000,
            max_per_stage_update_after_bind_resources: 4_000_000,
            max_update_after_bind_descriptors_in_all_pools: 4_000_000,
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
    let mesh_and_task = caps_with(GpuFeatureFlags::MESH_SHADERS | GpuFeatureFlags::TASK_SHADERS);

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
        validate_monolithic_graphics_stages(&mesh_and_task, PipelineKind::Mesh, &task_mesh_fs).ok(),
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
