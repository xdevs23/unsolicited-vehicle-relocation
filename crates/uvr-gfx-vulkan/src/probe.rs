// SPDX-License-Identifier: MIT

use ash::vk;
use uvr_gfx_core::{
    DeviceKind, DeviceLimits, DriverIdentity, GfxError, GfxOperation, GpuCapabilities,
    MemoryBudget, MemoryHeapInfo, MemoryTypeInfo, PipelineCacheIdentity, ProbeFailureKind,
    QueueCapabilityFlags, QueueFamilyInfo, QueueRole,
};

use crate::error::VulkanError;
use crate::feature_flags::{assemble_feature_flags, build_subgroup_capabilities};
use crate::features::{ResolvedDevicePlan, resolve_device_plan};
use crate::instance::VulkanInstance;
use crate::mapping::{
    DeviceExtensionSet, SupportedFeatureMask, VK_API_1_2, effective_api_version, map_api_version,
    map_device_kind, map_device_limits, map_memory_properties, map_queue_capabilities,
};
use crate::pressure::derive_memory_pressure;
use crate::probe_queries::{
    ExtendedProperties, FormatSupport, probe_sync_fd_export, query_extended_properties,
    query_format_support, query_supported_features,
};
use crate::sampler::SamplerDeviceCaps;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueueSelection {
    pub graphics: u32,
    pub compute: u32,
    pub transfer: u32,
}

impl QueueSelection {
    #[must_use]
    pub const fn family_for_role(self, role: QueueRole) -> u32 {
        match role {
            QueueRole::Graphics => self.graphics,
            QueueRole::Compute => self.compute,
            QueueRole::Transfer => self.transfer,
        }
    }
}

pub struct ProbedDevice {
    pub physical_device: vk::PhysicalDevice,
    pub plan: ResolvedDevicePlan,
    pub queue_selection: QueueSelection,
    pub format_support: FormatSupport,
    pub sampler_caps: SamplerDeviceCaps,
    pub timestamp_period_ns: f32,
    pub capabilities: GpuCapabilities,
}

#[must_use]
pub fn select_queue_families(families: &[QueueFamilyInfo]) -> Option<QueueSelection> {
    let graphics = families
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
        })?
        .family_index;

    let transfer = families
        .iter()
        .find(|f| {
            f.queue_count > 0
                && f.capabilities.contains(QueueCapabilityFlags::TRANSFER)
                && !f.capabilities.contains(QueueCapabilityFlags::GRAPHICS)
                && !f.capabilities.contains(QueueCapabilityFlags::COMPUTE)
        })
        .map_or(graphics, |f| f.family_index);

    Some(QueueSelection {
        graphics,
        compute: graphics,
        transfer,
    })
}

pub fn select_best_device_index(
    devices: &[(DeviceKind, [u8; 16])],
    preferred_uuid: Option<[u8; 16]>,
) -> Result<usize, GfxError> {
    if devices.is_empty() {
        return Err(GfxError::CapabilityProbeFailed {
            detail: ProbeFailureKind::NoCompatibleDevice,
        });
    }

    if let Some(target_uuid) = preferred_uuid {
        let mut matched: Option<usize> = None;
        for (index, (_, uuid)) in devices.iter().enumerate() {
            if *uuid == target_uuid {
                if matched.is_some() {
                    return Err(GfxError::AmbiguousPhysicalDevice);
                }
                matched = Some(index);
            }
        }
        return matched.ok_or(GfxError::DeviceUnavailable);
    }

    let mut best_index = 0usize;
    let mut best_rank = devices[0].0.rank();
    let mut tied = false;

    for (index, (kind, _)) in devices.iter().enumerate().skip(1) {
        let rank = kind.rank();
        if rank > best_rank {
            best_rank = rank;
            best_index = index;
            tied = false;
        } else if rank == best_rank {
            tied = true;
        }
    }

    if tied {
        return Err(GfxError::AmbiguousPhysicalDevice);
    }

    Ok(best_index)
}

pub fn probe_and_select_device(
    instance: &VulkanInstance,
    preferred_uuid: Option<[u8; 16]>,
    enable_presentation: bool,
) -> Result<ProbedDevice, VulkanError> {
    // SAFETY: `instance.raw()` is a live `ash::Instance`; `enumerate_physical_devices`
    // returns owned physical device handles bound to this instance.
    let raw_devices = unsafe { instance.raw().enumerate_physical_devices() }
        .map_err(|err| VulkanError::driver(GfxOperation::EnumerateDevices, err))?;

    if raw_devices.is_empty() {
        return Err(VulkanError::from(GfxError::CapabilityProbeFailed {
            detail: ProbeFailureKind::NoPhysicalDevice,
        }));
    }

    let mut candidates = Vec::new();
    for pdevice in raw_devices {
        if let Some(probed) = probe_single_device(instance, pdevice, enable_presentation)? {
            candidates.push(probed);
        }
    }

    let selection_keys: Vec<(DeviceKind, [u8; 16])> = candidates
        .iter()
        .map(|cand| (cand.capabilities.device_kind, cand.capabilities.device_uuid))
        .collect();

    let chosen_index = select_best_device_index(&selection_keys, preferred_uuid)?;
    Ok(candidates.swap_remove(chosen_index))
}

pub fn query_memory_budgets(
    instance: &VulkanInstance,
    physical_device: vk::PhysicalDevice,
    heap_count: usize,
    has_memory_budget: bool,
) -> Option<Vec<MemoryBudget>> {
    if !has_memory_budget {
        return None;
    }

    let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut mem_props2 =
        vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);

    // SAFETY: `physical_device` belongs to `instance`, `budget_props` outlives `mem_props2`,
    // and `VK_EXT_memory_budget` was verified present before chaining `budget_props`.
    unsafe {
        instance
            .raw()
            .get_physical_device_memory_properties2(physical_device, &mut mem_props2);
    }

    let valid_count = heap_count.min(budget_props.heap_budget.len());
    let mut budgets = Vec::with_capacity(valid_count);
    for idx in 0..valid_count {
        if let Ok(heap_index) = u32::try_from(idx) {
            budgets.push(MemoryBudget {
                heap_index,
                budget_bytes: budget_props.heap_budget[idx],
                usage_bytes: budget_props.heap_usage[idx],
            });
        }
    }
    Some(budgets)
}

fn probe_single_device(
    instance: &VulkanInstance,
    physical_device: vk::PhysicalDevice,
    enable_presentation: bool,
) -> Result<Option<ProbedDevice>, VulkanError> {
    // SAFETY: `physical_device` belongs to `instance` and `get_physical_device_properties`
    // has no extra preconditions.
    let base_props = unsafe {
        instance
            .raw()
            .get_physical_device_properties(physical_device)
    };
    let effective_version = effective_api_version(instance.api_version(), base_props.api_version);
    if effective_version < VK_API_1_2 {
        return Ok(None);
    }

    let queue_families = query_queue_families(instance, physical_device);
    let Some(queue_selection) = select_queue_families(&queue_families) else {
        return Ok(None);
    };

    // SAFETY: `physical_device` belongs to `instance`; enumerates all device extensions.
    let ext_props = unsafe {
        instance
            .raw()
            .enumerate_device_extension_properties(physical_device)
    }
    .map_err(|err| VulkanError::driver(GfxOperation::EnumerateDevices, err))?;

    let supported_extensions = DeviceExtensionSet::from_properties(&ext_props)?;
    let queried_props = query_extended_properties(
        instance,
        physical_device,
        supported_extensions,
        effective_version,
    );
    let supported_features = query_supported_features(
        instance,
        physical_device,
        supported_extensions,
        effective_version,
    );
    let sync_fd_export = probe_sync_fd_export(instance, physical_device, supported_extensions);
    let memory = query_memory_info(instance, physical_device, supported_extensions);

    let plan = resolve_device_plan(
        instance.extensions(),
        supported_extensions,
        supported_features,
        effective_version,
        enable_presentation,
    );
    let format_support = query_format_support(
        instance,
        physical_device,
        plan.enabled_features
            .contains(SupportedFeatureMask::MAINTENANCE5),
    );

    let limits = map_device_limits(
        &queried_props.core.limits,
        queried_props.vk11.max_memory_allocation_size,
        &queried_props.vk12,
        queried_props.vk13.map(|v| v.max_buffer_size),
    )?;
    let features = assemble_feature_flags(
        instance.extensions(),
        &plan,
        queried_props.flags,
        &limits,
        sync_fd_export,
        &memory.heaps,
        &memory.types,
    );
    let sampler_caps = SamplerDeviceCaps {
        anisotropy_enabled: plan.core_features.sampler_anisotropy == vk::TRUE,
        max_sampler_anisotropy: queried_props.core.limits.max_sampler_anisotropy,
        max_sampler_lod_bias: queried_props.core.limits.max_sampler_lod_bias,
        mirror_clamp_to_edge_enabled: plan
            .enabled_features
            .contains(SupportedFeatureMask::SAMPLER_MIRROR_CLAMP_TO_EDGE),
    };
    let capabilities = build_gpu_capabilities(
        &queried_props,
        &plan,
        limits,
        queue_families,
        memory,
        features,
    );

    Ok(Some(ProbedDevice {
        physical_device,
        plan,
        queue_selection,
        format_support,
        sampler_caps,
        timestamp_period_ns: queried_props.core.limits.timestamp_period,
        capabilities,
    }))
}

struct MemoryInventory {
    heaps: Vec<MemoryHeapInfo>,
    types: Vec<MemoryTypeInfo>,
    budgets: Option<Vec<MemoryBudget>>,
}

fn build_gpu_capabilities(
    queried_props: &ExtendedProperties,
    plan: &ResolvedDevicePlan,
    limits: DeviceLimits,
    queue_families: Vec<QueueFamilyInfo>,
    memory: MemoryInventory,
    features: uvr_gfx_core::GpuFeatureFlags,
) -> GpuCapabilities {
    let subgroup = build_subgroup_capabilities(queried_props, plan.enabled_features);
    let memory_pressure = derive_memory_pressure(&memory.heaps, memory.budgets.as_deref());

    let device_name = queried_props
        .core
        .device_name_as_c_str()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let driver_name = queried_props
        .vk12
        .driver_name_as_c_str()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let driver_info = queried_props
        .vk12
        .driver_info_as_c_str()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    GpuCapabilities {
        device_name,
        device_kind: map_device_kind(queried_props.core.device_type),
        vendor_id: queried_props.core.vendor_id,
        device_id: queried_props.core.device_id,
        device_uuid: queried_props.vk11.device_uuid,
        api_version: map_api_version(queried_props.core.api_version),
        driver: DriverIdentity {
            name: driver_name,
            info: driver_info,
            version: queried_props.core.driver_version,
            driver_uuid: queried_props.vk11.driver_uuid,
        },
        pipeline_cache_id: PipelineCacheIdentity {
            vendor_id: queried_props.core.vendor_id,
            device_id: queried_props.core.device_id,
            cache_uuid: queried_props.core.pipeline_cache_uuid,
            driver_version: queried_props.core.driver_version,
        },
        pipeline_cache_probe: None,
        subgroup,
        limits,
        queue_families,
        memory_heaps: memory.heaps,
        memory_types: memory.types,
        memory_budgets: memory.budgets,
        memory_pressure,
        features,
    }
}

fn query_queue_families(
    instance: &VulkanInstance,
    physical_device: vk::PhysicalDevice,
) -> Vec<QueueFamilyInfo> {
    // SAFETY: `physical_device` belongs to `instance`.
    let raw = unsafe {
        instance
            .raw()
            .get_physical_device_queue_family_properties(physical_device)
    };
    raw.iter()
        .enumerate()
        .filter_map(|(idx, prop)| {
            let family_index = u32::try_from(idx).ok()?;
            Some(QueueFamilyInfo {
                family_index,
                capabilities: map_queue_capabilities(prop.queue_flags),
                queue_count: prop.queue_count,
                timestamp_valid_bits: prop.timestamp_valid_bits,
                min_image_transfer_granularity: [
                    prop.min_image_transfer_granularity.width,
                    prop.min_image_transfer_granularity.height,
                    prop.min_image_transfer_granularity.depth,
                ],
            })
        })
        .collect()
}

fn query_memory_info(
    instance: &VulkanInstance,
    physical_device: vk::PhysicalDevice,
    exts: DeviceExtensionSet,
) -> MemoryInventory {
    let mut mem_props2 = vk::PhysicalDeviceMemoryProperties2::default();
    // SAFETY: `physical_device` belongs to `instance`.
    unsafe {
        instance
            .raw()
            .get_physical_device_memory_properties2(physical_device, &mut mem_props2);
    }

    let mem = mem_props2.memory_properties;
    let heap_count = usize::try_from(mem.memory_heap_count)
        .unwrap_or(0)
        .min(mem.memory_heaps.len());
    let mut heaps = Vec::with_capacity(heap_count);
    for idx in 0..heap_count {
        if let Ok(heap_index) = u32::try_from(idx) {
            let heap = mem.memory_heaps[idx];
            heaps.push(MemoryHeapInfo {
                heap_index,
                size_bytes: heap.size,
                device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
            });
        }
    }

    let type_count = usize::try_from(mem.memory_type_count)
        .unwrap_or(0)
        .min(mem.memory_types.len());
    let mut types = Vec::with_capacity(type_count);
    for idx in 0..type_count {
        if let Ok(type_index) = u32::try_from(idx) {
            let mem_type = mem.memory_types[idx];
            types.push(MemoryTypeInfo {
                type_index,
                heap_index: mem_type.heap_index,
                properties: map_memory_properties(mem_type.property_flags),
            });
        }
    }

    let budgets = query_memory_budgets(
        instance,
        physical_device,
        heaps.len(),
        exts.contains(DeviceExtensionSet::MEMORY_BUDGET),
    );
    MemoryInventory {
        heaps,
        types,
        budgets,
    }
}
