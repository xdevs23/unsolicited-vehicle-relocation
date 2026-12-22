// SPDX-License-Identifier: MIT

use std::fmt;
use std::num::NonZeroU64;

use bitflags::bitflags;

pub use crate::capabilities_features::GpuFeatureFlags;
use crate::error::GfxError;
use crate::pipeline::PipelineStageMask;
use crate::root_layout::{
    D3D12_MAX_ROOT_COST, D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
    RESOURCE_HEAP_META_STRIDE_BYTES,
};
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
    pub max_descriptor_set_update_after_bind_storage_buffers: u32,
    pub max_per_stage_descriptor_update_after_bind_storage_buffers: u32,
    pub max_descriptor_set_update_after_bind_sampled_images: u32,
    pub max_per_stage_descriptor_update_after_bind_sampled_images: u32,
    pub max_descriptor_set_update_after_bind_storage_images: u32,
    pub max_per_stage_descriptor_update_after_bind_storage_images: u32,
    pub max_per_stage_update_after_bind_resources: u32,
    pub max_update_after_bind_descriptors_in_all_pools: u32,
    pub max_viewports: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub timestamp_period_ns_bits: u32,
}

impl DeviceLimits {
    #[must_use]
    pub fn max_resource_heap_descriptors(&self) -> u32 {
        let per_kind_headroom = D3D12_MAX_ROOT_COST + 8;
        let stage_headroom = D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + D3D12_MAX_ROOT_COST * 4;
        let per_stage_cap = self
            .max_per_stage_update_after_bind_resources
            .saturating_sub(stage_headroom)
            / 3;
        let all_pools_cap = self.max_update_after_bind_descriptors_in_all_pools / 3;
        let meta_stride = u64::from(RESOURCE_HEAP_META_STRIDE_BYTES);
        let mut max_meta_bytes = u64::from(self.max_storage_buffer_range);
        if let Some(max_buffer_size) = self.max_buffer_size {
            max_meta_bytes = max_meta_bytes.min(max_buffer_size);
        }
        if self.max_memory_allocation_size > 0 {
            max_meta_bytes = max_meta_bytes.min(self.max_memory_allocation_size);
        }
        let stride_buffer_cap = u32::try_from(max_meta_bytes / meta_stride).unwrap_or(u32::MAX);
        self.max_descriptor_set_update_after_bind_storage_buffers
            .saturating_sub(per_kind_headroom)
            .min(
                self.max_per_stage_descriptor_update_after_bind_storage_buffers
                    .saturating_sub(per_kind_headroom),
            )
            .min(
                self.max_descriptor_set_update_after_bind_sampled_images
                    .saturating_sub(per_kind_headroom),
            )
            .min(
                self.max_per_stage_descriptor_update_after_bind_sampled_images
                    .saturating_sub(per_kind_headroom),
            )
            .min(
                self.max_descriptor_set_update_after_bind_storage_images
                    .saturating_sub(per_kind_headroom),
            )
            .min(
                self.max_per_stage_descriptor_update_after_bind_storage_images
                    .saturating_sub(per_kind_headroom),
            )
            .min(per_stage_cap)
            .min(all_pools_cap)
            .min(stride_buffer_cap)
    }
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

    #[must_use]
    pub fn max_resource_heap_descriptors(&self) -> u32 {
        if !self
            .features
            .contains(GpuFeatureFlags::RESOURCE_HEAP_INDEXING)
        {
            return 0;
        }
        self.limits.max_resource_heap_descriptors()
    }
}
