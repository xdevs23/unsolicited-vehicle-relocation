// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use ash::vk;
use uvr_gfx_core::{
    DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec, GfxError, GfxOperation,
    GpuCapabilities, GpuFeatureFlags, PipelineErrorKind, PipelineLayoutDesc, PipelineStageMask,
};

use crate::error::VulkanError;
use crate::pipeline_formats::{map_descriptor_type, map_stage_mask};
use crate::sampler_heap_set::SAMPLER_HEAP_BINDING_FLAGS;

pub struct PipelineBundle {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set_layouts: Vec<vk::DescriptorSetLayout>,
    pub bindings: Vec<DescriptorBindingSpec>,
    pub push_constant_bytes: u32,
}

fn pipe_err(reason: PipelineErrorKind) -> VulkanError {
    VulkanError::from(GfxError::PipelineFailed { reason })
}

pub fn destroy_set_layouts(device: &ash::Device, set_layouts: &[vk::DescriptorSetLayout]) {
    for &set_layout in set_layouts {
        // SAFETY: `set_layout` was created by `device` and no pipeline layout references it anymore.
        unsafe {
            device.destroy_descriptor_set_layout(set_layout, None);
        }
    }
}

fn validate_uab_sampler_totals(
    caps: &GpuCapabilities,
    bindings: &[DescriptorBindingSpec],
    var_sampler: (u32, u32, u32),
) -> Result<(), VulkanError> {
    const ALL_STAGES: [PipelineStageMask; 8] = [
        PipelineStageMask::VERTEX,
        PipelineStageMask::TESSELLATION_CONTROL,
        PipelineStageMask::TESSELLATION_EVALUATION,
        PipelineStageMask::GEOMETRY,
        PipelineStageMask::TASK,
        PipelineStageMask::MESH,
        PipelineStageMask::FRAGMENT,
        PipelineStageMask::COMPUTE,
    ];
    let mut total_samplers = 0u64;
    let mut per_stage = [0u64; 8];
    for spec in bindings {
        if spec.kind != DescriptorBindingKind::Sampler {
            continue;
        }
        let count = match spec.shape {
            DescriptorBindingShape::Fixed => u64::from(spec.count.max(1)),
            DescriptorBindingShape::VariableUpdateAfterBind { max_count } => u64::from(max_count),
        };
        total_samplers = total_samplers.saturating_add(count);
        for (idx, stage) in ALL_STAGES.iter().enumerate() {
            if spec.stages.contains(*stage) {
                per_stage[idx] = per_stage[idx].saturating_add(count);
            }
        }
    }
    let max_set = u64::from(caps.limits.max_descriptor_set_update_after_bind_samplers);
    let max_stage = u64::from(
        caps.limits
            .max_per_stage_descriptor_update_after_bind_samplers,
    );
    if total_samplers > max_set || per_stage.into_iter().any(|count| count > max_stage) {
        let (set, binding, max_count) = var_sampler;
        return Err(pipe_err(
            PipelineErrorKind::InvalidVariableDescriptorBinding {
                set,
                binding,
                max_count,
            },
        ));
    }
    Ok(())
}

pub fn validate_pipeline_layout_limits(
    caps: &GpuCapabilities,
    desc: &PipelineLayoutDesc,
) -> Result<(), VulkanError> {
    if !desc.push_constant_bytes.is_multiple_of(4)
        || desc.push_constant_bytes > caps.limits.max_push_constants_size
    {
        return Err(pipe_err(PipelineErrorKind::PushConstantSizeOutOfRange {
            bytes: desc.push_constant_bytes,
        }));
    }
    let uab_limit = caps
        .limits
        .max_descriptor_set_update_after_bind_samplers
        .min(
            caps.limits
                .max_per_stage_descriptor_update_after_bind_samplers,
        );
    let mut set_variable: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut set_max_binding: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
    let mut var_sampler: Option<(u32, u32, u32)> = None;
    for spec in &desc.bindings {
        if spec.set >= caps.limits.max_bound_descriptor_sets {
            return Err(pipe_err(PipelineErrorKind::TooManyDescriptorSets {
                set_index: spec.set,
            }));
        }
        if let Some((max_b, count_at_max)) = set_max_binding.get_mut(&spec.set) {
            if spec.binding > *max_b {
                *max_b = spec.binding;
                *count_at_max = 1;
            } else if spec.binding == *max_b {
                *count_at_max += 1;
            }
        } else {
            set_max_binding.extend([(spec.set, (spec.binding, 1))]);
        }
        if let DescriptorBindingShape::VariableUpdateAfterBind { max_count } = spec.shape {
            if !caps
                .features
                .contains(GpuFeatureFlags::SAMPLER_HEAP_INDEXING)
            {
                return Err(pipe_err(PipelineErrorKind::UnsupportedFeature {
                    feature: GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
                }));
            }
            if max_count == 0 || max_count > uab_limit {
                return Err(pipe_err(
                    PipelineErrorKind::InvalidVariableDescriptorBinding {
                        set: spec.set,
                        binding: spec.binding,
                        max_count,
                    },
                ));
            }
            if set_variable
                .insert(spec.set, (spec.binding, max_count))
                .is_some()
            {
                return Err(pipe_err(
                    PipelineErrorKind::InvalidVariableDescriptorBinding {
                        set: spec.set,
                        binding: spec.binding,
                        max_count,
                    },
                ));
            }
            if spec.kind == DescriptorBindingKind::Sampler && var_sampler.is_none() {
                var_sampler = Some((spec.set, spec.binding, max_count));
            }
        }
    }
    for (set, (var_binding, max_count)) in set_variable {
        let Some(&(max_binding, count_at_max)) = set_max_binding.get(&set) else {
            continue;
        };
        if var_binding != max_binding || count_at_max != 1 {
            return Err(pipe_err(
                PipelineErrorKind::InvalidVariableDescriptorBinding {
                    set,
                    binding: var_binding,
                    max_count,
                },
            ));
        }
    }
    if let Some(var_sampler) = var_sampler {
        validate_uab_sampler_totals(caps, &desc.bindings, var_sampler)?;
    }
    Ok(())
}

struct PerSetBindings {
    bindings: Vec<vk::DescriptorSetLayoutBinding<'static>>,
    flags: Vec<vk::DescriptorBindingFlags>,
    has_variable: bool,
}

pub(crate) fn push_constant_stage_flags(features: GpuFeatureFlags) -> vk::ShaderStageFlags {
    let mut flags = vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE;
    if features.contains(GpuFeatureFlags::MESH_SHADERS) {
        flags |= vk::ShaderStageFlags::MESH_EXT;
    }
    if features.contains(GpuFeatureFlags::TASK_SHADERS) {
        flags |= vk::ShaderStageFlags::TASK_EXT;
    }
    flags
}

pub fn create_raw_pipeline_layout(
    device: &ash::Device,
    caps: &GpuCapabilities,
    desc: &PipelineLayoutDesc,
) -> Result<(vk::PipelineLayout, Vec<vk::DescriptorSetLayout>), VulkanError> {
    validate_pipeline_layout_limits(caps, desc)?;

    let mut per_set: BTreeMap<u32, PerSetBindings> = BTreeMap::new();
    let mut max_set: Option<u32> = None;
    for spec in &desc.bindings {
        max_set = Some(max_set.map_or(spec.set, |cur| cur.max(spec.set)));
        let (descriptor_count, binding_flags, is_variable) = match spec.shape {
            DescriptorBindingShape::Fixed => (
                spec.count.max(1),
                vk::DescriptorBindingFlags::empty(),
                false,
            ),
            DescriptorBindingShape::VariableUpdateAfterBind { max_count } => {
                (max_count, SAMPLER_HEAP_BINDING_FLAGS, true)
            }
        };
        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(spec.binding)
            .descriptor_type(map_descriptor_type(spec.kind))
            .descriptor_count(descriptor_count)
            .stage_flags(map_stage_mask(spec.stages));
        let entry = per_set.entry(spec.set).or_insert_with(|| PerSetBindings {
            bindings: Vec::new(),
            flags: Vec::new(),
            has_variable: false,
        });
        entry.bindings.push(binding);
        entry.flags.push(binding_flags);
        entry.has_variable |= is_variable;
    }

    let mut set_layouts = Vec::new();
    if let Some(highest) = max_set {
        for set_idx in 0..=highest {
            let set_layout_res = if let Some(entry) = per_set.get(&set_idx) {
                if entry.has_variable {
                    let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default()
                        .binding_flags(&entry.flags);
                    let set_info = vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                        .bindings(&entry.bindings)
                        .push_next(&mut flags_info);
                    // SAFETY: `device` is live and `entry.bindings`, `entry.flags`, and `flags_info` outlive `set_info`.
                    unsafe { device.create_descriptor_set_layout(&set_info, None) }
                } else {
                    let set_info =
                        vk::DescriptorSetLayoutCreateInfo::default().bindings(&entry.bindings);
                    // SAFETY: `device` is live and `entry.bindings` stays valid across `create_descriptor_set_layout`.
                    unsafe { device.create_descriptor_set_layout(&set_info, None) }
                }
            } else {
                let set_info = vk::DescriptorSetLayoutCreateInfo::default();
                // SAFETY: `device` is live and empty `DescriptorSetLayoutCreateInfo` borrows nothing.
                unsafe { device.create_descriptor_set_layout(&set_info, None) }
            };
            let set_layout = match set_layout_res {
                Ok(layout) => layout,
                Err(err) => {
                    destroy_set_layouts(device, &set_layouts);
                    return Err(VulkanError::driver(
                        GfxOperation::CreateDescriptorSetLayout,
                        err,
                    ));
                }
            };
            set_layouts.push(set_layout);
        }
    }

    let push_ranges = if desc.push_constant_bytes > 0 {
        vec![
            vk::PushConstantRange::default()
                .stage_flags(push_constant_stage_flags(caps.features))
                .offset(0)
                .size(desc.push_constant_bytes),
        ]
    } else {
        Vec::new()
    };

    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    // SAFETY: `device` is live and `set_layouts` and `push_ranges` remain valid for this call.
    let layout = match unsafe { device.create_pipeline_layout(&layout_info, None) } {
        Ok(layout) => layout,
        Err(err) => {
            destroy_set_layouts(device, &set_layouts);
            return Err(VulkanError::driver(GfxOperation::CreatePipelineLayout, err));
        }
    };

    Ok((layout, set_layouts))
}

pub fn create_raw_pipeline_cache(
    device: &ash::Device,
    initial_data: &[u8],
    operation: GfxOperation,
) -> Result<vk::PipelineCache, VulkanError> {
    let info = if initial_data.is_empty() {
        vk::PipelineCacheCreateInfo::default()
    } else {
        vk::PipelineCacheCreateInfo::default().initial_data(initial_data)
    };
    // SAFETY: `device` is a live logical device and `initial_data` remains valid during `create_pipeline_cache`.
    unsafe { device.create_pipeline_cache(&info, None) }
        .map_err(|err| VulkanError::driver(operation, err))
}

pub fn destroy_raw_pipeline_cache(device: &ash::Device, cache: vk::PipelineCache) {
    if cache != vk::PipelineCache::null() {
        // SAFETY: `cache` is owned by `device` and no active compilation or merge references it.
        unsafe {
            device.destroy_pipeline_cache(cache, None);
        }
    }
}

pub fn export_raw_pipeline_cache(
    device: &ash::Device,
    cache: vk::PipelineCache,
) -> Result<Vec<u8>, VulkanError> {
    if cache == vk::PipelineCache::null() {
        return Ok(Vec::new());
    }
    // SAFETY: `cache` is a live pipeline cache created by `device` and is either exclusively owned or immutable while pinned.
    unsafe { device.get_pipeline_cache_data(cache) }
        .map_err(|err| VulkanError::driver(GfxOperation::ExportPipelineCache, err))
}

pub fn merge_raw_pipeline_caches(
    device: &ash::Device,
    dst_cache: vk::PipelineCache,
    sources: &[vk::PipelineCache],
    operation: GfxOperation,
) -> Result<(), VulkanError> {
    if sources.is_empty() {
        return Ok(());
    }
    if dst_cache == vk::PipelineCache::null() {
        return Err(pipe_err(PipelineErrorKind::CacheSerializationFailed));
    }
    // SAFETY: `dst_cache` is exclusively held by the caller and every source cache in `sources` is a distinct live cache owned by `device`.
    unsafe { device.merge_pipeline_caches(dst_cache, sources) }
        .map_err(|err| VulkanError::driver(operation, err))
}
