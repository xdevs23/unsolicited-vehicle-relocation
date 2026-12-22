// SPDX-License-Identifier: MIT

use std::fmt;

use bitflags::bitflags;

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct GpuFeatureFlags: u64 {
        const UNIFIED_MEMORY = 1 << 0;
        const DESCRIPTOR_INDEXING = 1 << 1;
        const MESH_SHADERS = 1 << 2;
        const RAY_TRACING = 1 << 3;
        const TIMELINE_SEMAPHORE = 1 << 4;
        const SYNCHRONIZATION2 = 1 << 5;
        const DYNAMIC_RENDERING = 1 << 6;
        const BUFFER_DEVICE_ADDRESS = 1 << 7;
        const SCALAR_BLOCK_LAYOUT = 1 << 8;
        const SHADER_DEMOTE_TO_HELPER = 1 << 9;
        const PIPELINE_CREATION_CACHE_CONTROL = 1 << 10;
        const MAINTENANCE4 = 1 << 11;
        const GRAPHICS_PIPELINE_LIBRARY = 1 << 12;
        const GPL_FAST_LINKING = 1 << 13;
        const SHADER_OBJECT = 1 << 14;
        const DESCRIPTOR_BUFFER = 1 << 15;
        const EXTENDED_DYNAMIC_STATE3 = 1 << 16;
        const DYNAMIC_RENDERING_LOCAL_READ = 1 << 17;
        const MEMORY_BUDGET = 1 << 18;
        const SYNC_FD_EXPORT = 1 << 19;
        const EXTERNAL_MEMORY_HOST = 1 << 20;
        const PRESENT_WAYLAND = 1 << 21;
        const PRESENT_HEADLESS = 1 << 22;
        const SWAPCHAIN_MAINTENANCE1 = 1 << 23;
        const SHADER_FLOAT16 = 1 << 24;
        const SHADER_INT16 = 1 << 25;
        const STORAGE_BUFFER_16BIT_ACCESS = 1 << 26;
        const SHADER_FLOAT64 = 1 << 27;
        const SHADER_INT64 = 1 << 28;
        const FILL_MODE_NON_SOLID = 1 << 29;
        const DUAL_SRC_BLEND = 1 << 30;
        const INDEPENDENT_BLEND = 1 << 31;
        const DEPTH_BIAS_CLAMP = 1 << 32;
        const DEPTH_CLAMP = 1 << 33;
        const DEPTH_BOUNDS = 1 << 34;
        const LOGIC_OP = 1 << 35;
        const SAMPLER_MIRROR_CLAMP_TO_EDGE = 1 << 36;
        const STORAGE_IMAGE_FORMATLESS = 1 << 37;
        const STORAGE_IMAGE_MULTISAMPLE = 1 << 38;
        const FRAGMENT_STORES_AND_ATOMICS = 1 << 39;
        const VERTEX_PIPELINE_STORES_AND_ATOMICS = 1 << 40;
        const SAMPLER_HEAP_INDEXING = 1 << 41;
        const MULTI_VIEWPORT = 1 << 42;
        const MULTI_DRAW_INDIRECT = 1 << 43;
        const DRAW_INDIRECT_COUNT = 1 << 44;
        const TASK_SHADERS = 1 << 45;
        const SHADER_RESOURCE_MIN_LOD = 1 << 46;
        const SHADER_IMAGE_INT64_ATOMICS = 1 << 47;
        const RESOURCE_HEAP_INDEXING = 1 << 48;
        const SHADER_DRAW_PARAMETERS = 1 << 49;
        const GEOMETRY_SHADER = 1 << 50;
        const DYNAMIC_RENDERING_UNUSED_ATTACHMENTS = 1 << 51;
        const SAMPLE_RATE_SHADING = 1 << 52;
    }
}

const GPU_FEATURE_LABELS: [(GpuFeatureFlags, &str); 53] = [
    (GpuFeatureFlags::UNIFIED_MEMORY, "unified_memory"),
    (GpuFeatureFlags::DESCRIPTOR_INDEXING, "descriptor_indexing"),
    (GpuFeatureFlags::MESH_SHADERS, "mesh_shaders"),
    (GpuFeatureFlags::RAY_TRACING, "ray_tracing"),
    (GpuFeatureFlags::TIMELINE_SEMAPHORE, "timeline_semaphore"),
    (GpuFeatureFlags::SYNCHRONIZATION2, "synchronization2"),
    (GpuFeatureFlags::DYNAMIC_RENDERING, "dynamic_rendering"),
    (
        GpuFeatureFlags::BUFFER_DEVICE_ADDRESS,
        "buffer_device_address",
    ),
    (GpuFeatureFlags::SCALAR_BLOCK_LAYOUT, "scalar_block_layout"),
    (
        GpuFeatureFlags::SHADER_DEMOTE_TO_HELPER,
        "shader_demote_to_helper",
    ),
    (
        GpuFeatureFlags::PIPELINE_CREATION_CACHE_CONTROL,
        "pipeline_creation_cache_control",
    ),
    (GpuFeatureFlags::MAINTENANCE4, "maintenance4"),
    (
        GpuFeatureFlags::GRAPHICS_PIPELINE_LIBRARY,
        "graphics_pipeline_library",
    ),
    (GpuFeatureFlags::GPL_FAST_LINKING, "gpl_fast_linking"),
    (GpuFeatureFlags::SHADER_OBJECT, "shader_object"),
    (GpuFeatureFlags::DESCRIPTOR_BUFFER, "descriptor_buffer"),
    (
        GpuFeatureFlags::EXTENDED_DYNAMIC_STATE3,
        "extended_dynamic_state3",
    ),
    (
        GpuFeatureFlags::DYNAMIC_RENDERING_LOCAL_READ,
        "dynamic_rendering_local_read",
    ),
    (GpuFeatureFlags::MEMORY_BUDGET, "memory_budget"),
    (GpuFeatureFlags::SYNC_FD_EXPORT, "sync_fd_export"),
    (
        GpuFeatureFlags::EXTERNAL_MEMORY_HOST,
        "external_memory_host",
    ),
    (GpuFeatureFlags::PRESENT_WAYLAND, "present_wayland"),
    (GpuFeatureFlags::PRESENT_HEADLESS, "present_headless"),
    (
        GpuFeatureFlags::SWAPCHAIN_MAINTENANCE1,
        "swapchain_maintenance1",
    ),
    (GpuFeatureFlags::SHADER_FLOAT16, "shader_float16"),
    (GpuFeatureFlags::SHADER_INT16, "shader_int16"),
    (
        GpuFeatureFlags::STORAGE_BUFFER_16BIT_ACCESS,
        "storage_buffer_16bit_access",
    ),
    (GpuFeatureFlags::SHADER_FLOAT64, "shader_float64"),
    (GpuFeatureFlags::SHADER_INT64, "shader_int64"),
    (GpuFeatureFlags::FILL_MODE_NON_SOLID, "fill_mode_non_solid"),
    (GpuFeatureFlags::DUAL_SRC_BLEND, "dual_src_blend"),
    (GpuFeatureFlags::INDEPENDENT_BLEND, "independent_blend"),
    (GpuFeatureFlags::DEPTH_BIAS_CLAMP, "depth_bias_clamp"),
    (GpuFeatureFlags::DEPTH_CLAMP, "depth_clamp"),
    (GpuFeatureFlags::DEPTH_BOUNDS, "depth_bounds"),
    (GpuFeatureFlags::LOGIC_OP, "logic_op"),
    (
        GpuFeatureFlags::SAMPLER_MIRROR_CLAMP_TO_EDGE,
        "sampler_mirror_clamp_to_edge",
    ),
    (
        GpuFeatureFlags::STORAGE_IMAGE_FORMATLESS,
        "storage_image_formatless",
    ),
    (
        GpuFeatureFlags::STORAGE_IMAGE_MULTISAMPLE,
        "storage_image_multisample",
    ),
    (
        GpuFeatureFlags::FRAGMENT_STORES_AND_ATOMICS,
        "fragment_stores_and_atomics",
    ),
    (
        GpuFeatureFlags::VERTEX_PIPELINE_STORES_AND_ATOMICS,
        "vertex_pipeline_stores_and_atomics",
    ),
    (
        GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
        "sampler_heap_indexing",
    ),
    (GpuFeatureFlags::MULTI_VIEWPORT, "multi_viewport"),
    (GpuFeatureFlags::MULTI_DRAW_INDIRECT, "multi_draw_indirect"),
    (GpuFeatureFlags::DRAW_INDIRECT_COUNT, "draw_indirect_count"),
    (GpuFeatureFlags::TASK_SHADERS, "task_shaders"),
    (
        GpuFeatureFlags::SHADER_RESOURCE_MIN_LOD,
        "shader_resource_min_lod",
    ),
    (
        GpuFeatureFlags::SHADER_IMAGE_INT64_ATOMICS,
        "shader_image_int64_atomics",
    ),
    (
        GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
        "resource_heap_indexing",
    ),
    (
        GpuFeatureFlags::SHADER_DRAW_PARAMETERS,
        "shader_draw_parameters",
    ),
    (GpuFeatureFlags::GEOMETRY_SHADER, "geometry_shader"),
    (
        GpuFeatureFlags::DYNAMIC_RENDERING_UNUSED_ATTACHMENTS,
        "dynamic_rendering_unused_attachments",
    ),
    (GpuFeatureFlags::SAMPLE_RATE_SHADING, "sample_rate_shading"),
];

impl fmt::Display for GpuFeatureFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut wrote_any = false;
        for (flag, label) in GPU_FEATURE_LABELS {
            if self.contains(flag) {
                if wrote_any {
                    f.write_str(", ")?;
                }
                f.write_str(label)?;
                wrote_any = true;
            }
        }
        if !wrote_any {
            f.write_str("none")?;
        }
        Ok(())
    }
}
