// SPDX-License-Identifier: MIT

use std::fmt;
use std::num::NonZeroU64;

use bitflags::bitflags;

use crate::error::GfxError;
use crate::pipeline::PipelineStageMask;
use crate::timestamp::ceil_timestamp_period_ns;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ApiVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl fmt::Display for ApiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    Discrete,
    Integrated,
    Virtual,
    Cpu,
    Other,
}

impl DeviceKind {
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Discrete => 4,
            Self::Integrated => 3,
            Self::Virtual => 2,
            Self::Cpu => 1,
            Self::Other => 0,
        }
    }
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Discrete => "discrete",
            Self::Integrated => "integrated",
            Self::Virtual => "virtual",
            Self::Cpu => "cpu",
            Self::Other => "other",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverIdentity {
    pub name: String,
    pub info: String,
    pub version: u32,
    pub driver_uuid: [u8; 16],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineCacheIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub cache_uuid: [u8; 16],
    pub driver_version: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineCacheProbe {
    pub driver_internal_hit: bool,
    pub serialized_bytes: usize,
    pub imported_hit: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Alignment(NonZeroU64);

impl Alignment {
    pub fn new(value: u64) -> Result<Self, GfxError> {
        match NonZeroU64::new(value) {
            Some(nz) if value.is_power_of_two() => Ok(Self(nz)),
            _ => Err(GfxError::InvalidAlignment { value }),
        }
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for Alignment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceLimits {
    pub buffer_image_granularity: Alignment,
    pub non_coherent_atom_size: Alignment,
    pub min_memory_map_alignment: Alignment,
    pub min_uniform_buffer_offset_alignment: Alignment,
    pub min_storage_buffer_offset_alignment: Alignment,
    pub min_texel_buffer_offset_alignment: Alignment,
    pub optimal_buffer_copy_offset_alignment: Alignment,
    pub optimal_buffer_copy_row_pitch_alignment: Alignment,
    pub max_memory_allocation_count: u32,
    pub max_memory_allocation_size: u64,
    pub max_buffer_size: Option<u64>,
    pub max_compute_shared_memory_size: u32,
    pub max_uniform_buffer_range: u32,
    pub max_storage_buffer_range: u32,
    pub max_bound_descriptor_sets: u32,
    pub max_push_constants_size: u32,
    pub max_descriptor_set_update_after_bind_samplers: u32,
    pub max_per_stage_descriptor_update_after_bind_samplers: u32,
    pub max_viewports: u32,
    pub timestamp_period_ns_bits: u32,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct SubgroupOperationFlags: u32 {
        const BASIC = 1 << 0;
        const VOTE = 1 << 1;
        const ARITHMETIC = 1 << 2;
        const BALLOT = 1 << 3;
        const SHUFFLE = 1 << 4;
        const SHUFFLE_RELATIVE = 1 << 5;
        const CLUSTERED = 1 << 6;
        const QUAD = 1 << 7;
    }
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct SubgroupControlFlags: u32 {
        const SIZE_CONTROL = 1 << 0;
        const COMPUTE_FULL_SUBGROUPS = 1 << 1;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubgroupCapabilities {
    pub size: u32,
    pub min_size: Option<u32>,
    pub max_size: Option<u32>,
    pub max_compute_workgroup_subgroups: Option<u32>,
    pub supported_stages: PipelineStageMask,
    pub required_size_stages: PipelineStageMask,
    pub quad_operations_in_all_stages: bool,
    pub operations: SubgroupOperationFlags,
    pub controls: SubgroupControlFlags,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct MemoryPropertyFlags: u32 {
        const DEVICE_LOCAL = 1 << 0;
        const HOST_VISIBLE = 1 << 1;
        const HOST_COHERENT = 1 << 2;
        const HOST_CACHED = 1 << 3;
        const LAZILY_ALLOCATED = 1 << 4;
        const PROTECTED = 1 << 5;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryHeapInfo {
    pub heap_index: u32,
    pub size_bytes: u64,
    pub device_local: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryTypeInfo {
    pub type_index: u32,
    pub heap_index: u32,
    pub properties: MemoryPropertyFlags,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    pub heap_index: u32,
    pub budget_bytes: u64,
    pub usage_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBudgetSnapshot {
    pub budgets: Option<Vec<MemoryBudget>>,
    pub pressure: Option<MemoryPressure>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryPressure {
    Nominal,
    Elevated,
    Critical,
}

impl MemoryPressure {
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Nominal => 0,
            Self::Elevated => 1,
            Self::Critical => 2,
        }
    }
}

impl fmt::Display for MemoryPressure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Nominal => "nominal",
            Self::Elevated => "elevated",
            Self::Critical => "critical",
        };
        f.write_str(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QueueRole {
    Graphics,
    Compute,
    Transfer,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct QueueCapabilityFlags: u32 {
        const GRAPHICS = 1 << 0;
        const COMPUTE = 1 << 1;
        const TRANSFER = 1 << 2;
        const SPARSE_BINDING = 1 << 3;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueFamilyInfo {
    pub family_index: u32,
    pub capabilities: QueueCapabilityFlags,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: [u32; 3],
}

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
    }
}

const GPU_FEATURE_LABELS: [(GpuFeatureFlags, &str); 48] = [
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuCapabilities {
    pub device_name: String,
    pub device_kind: DeviceKind,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_uuid: [u8; 16],
    pub api_version: ApiVersion,
    pub driver: DriverIdentity,
    pub pipeline_cache_id: PipelineCacheIdentity,
    pub pipeline_cache_probe: Option<PipelineCacheProbe>,
    pub subgroup: SubgroupCapabilities,
    pub limits: DeviceLimits,
    pub queue_families: Vec<QueueFamilyInfo>,
    pub memory_heaps: Vec<MemoryHeapInfo>,
    pub memory_types: Vec<MemoryTypeInfo>,
    pub memory_budgets: Option<Vec<MemoryBudget>>,
    pub memory_pressure: Option<MemoryPressure>,
    pub features: GpuFeatureFlags,
}

#[must_use]
pub fn select_primary_graphics_queue_family(
    families: &[QueueFamilyInfo],
) -> Option<&QueueFamilyInfo> {
    families
        .iter()
        .find(|f| {
            f.queue_count > 0
                && f.capabilities
                    .contains(QueueCapabilityFlags::GRAPHICS | QueueCapabilityFlags::COMPUTE)
        })
        .or_else(|| {
            families.iter().find(|f| {
                f.queue_count > 0 && f.capabilities.contains(QueueCapabilityFlags::GRAPHICS)
            })
        })
}

impl GpuCapabilities {
    #[must_use]
    pub fn primary_graphics_queue_family(&self) -> Option<&QueueFamilyInfo> {
        select_primary_graphics_queue_family(&self.queue_families)
    }

    #[must_use]
    pub fn supports_pipeline_timestamps(&self) -> bool {
        self.primary_graphics_queue_family()
            .is_some_and(|family| family.timestamp_valid_bits > 0)
    }

    #[must_use]
    pub const fn timestamp_period_ns(&self) -> f32 {
        f32::from_bits(self.limits.timestamp_period_ns_bits)
    }

    #[must_use]
    pub fn timestamp_pair_quantization_ns(&self) -> u64 {
        ceil_timestamp_period_ns(self.timestamp_period_ns())
            .map_or(0, |period| period.saturating_mul(2))
    }
}
