// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use ash::vk;
use uvr_gfx_core::{
    DepthStencilFlags, DescriptorBindingKind, DescriptorBindingShape, DescriptorBindingSpec,
    GfxError, GfxOperation, GpuCapabilities, GpuFeatureFlags, PipelineDepthStencilSummary,
    PipelineErrorKind, PipelineLayoutDesc, PipelineStageMask, PixelFormat,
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
    pub writes_depth_stencil: bool,
}

#[must_use]
pub const fn depth_stencil_writes_attachment(
    ds: &PipelineDepthStencilSummary,
    depth_format: PixelFormat,
) -> bool {
    let has_depth = !matches!(depth_format, PixelFormat::Unknown);
    let depth_write = has_depth
        && ds.flags.contains(DepthStencilFlags::DEPTH_ENABLE)
        && ds.flags.contains(DepthStencilFlags::DEPTH_WRITE_ALL);
    let stencil_write = depth_format.has_stencil()
        && ds.flags.contains(DepthStencilFlags::STENCIL_ENABLE)
        && ds.stencil_write_mask != 0;
    depth_write || stencil_write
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

const fn variable_uab_kind_limits(
    caps: &GpuCapabilities,
    kind: DescriptorBindingKind,
) -> Option<(GpuFeatureFlags, u32, u32)> {
    match kind {
        DescriptorBindingKind::Sampler => Some((
            GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
            caps.limits.max_descriptor_set_update_after_bind_samplers,
            caps.limits
                .max_per_stage_descriptor_update_after_bind_samplers,
        )),
        DescriptorBindingKind::StorageBuffer => Some((
            GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
            caps.limits
                .max_descriptor_set_update_after_bind_storage_buffers,
            caps.limits
                .max_per_stage_descriptor_update_after_bind_storage_buffers,
        )),
        DescriptorBindingKind::SampledTexture => Some((
            GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
            caps.limits
                .max_descriptor_set_update_after_bind_sampled_images,
            caps.limits
                .max_per_stage_descriptor_update_after_bind_sampled_images,
        )),
        DescriptorBindingKind::StorageTexture => Some((
            GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
            caps.limits
                .max_descriptor_set_update_after_bind_storage_images,
            caps.limits
                .max_per_stage_descriptor_update_after_bind_storage_images,
        )),
        DescriptorBindingKind::UniformBuffer => None,
    }
}

const ALL_PIPELINE_STAGES: [PipelineStageMask; 8] = [
    PipelineStageMask::VERTEX,
    PipelineStageMask::TESSELLATION_CONTROL,
    PipelineStageMask::TESSELLATION_EVALUATION,
    PipelineStageMask::GEOMETRY,
    PipelineStageMask::TASK,
    PipelineStageMask::MESH,
    PipelineStageMask::FRAGMENT,
    PipelineStageMask::COMPUTE,
];

fn validate_uab_kind_totals(
    bindings: &[DescriptorBindingSpec],
    kind: DescriptorBindingKind,
    first_var: (u32, u32, u32),
    max_set_limit: u32,
    max_stage_limit: u32,
) -> Result<(), VulkanError> {
    let mut total = 0u64;
    let mut per_stage = [0u64; 8];
    for spec in bindings {
        if spec.kind != kind {
            continue;
        }
        let count = match spec.shape {
            DescriptorBindingShape::Fixed => u64::from(spec.count.max(1)),
            DescriptorBindingShape::VariableUpdateAfterBind { max_count } => u64::from(max_count),
        };
        total = total.saturating_add(count);
        for (idx, stage) in ALL_PIPELINE_STAGES.iter().enumerate() {
            if spec.stages.contains(*stage) {
                per_stage[idx] = per_stage[idx].saturating_add(count);
            }
        }
    }
    let max_set = u64::from(max_set_limit);
    let max_stage = u64::from(max_stage_limit);
    if total > max_set || per_stage.into_iter().any(|count| count > max_stage) {
        let (set, binding, max_count) = first_var;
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

fn validate_uab_per_stage_total_resources(
    bindings: &[DescriptorBindingSpec],
    first_var: (u32, u32, u32),
    max_per_stage_resources: u32,
) -> Result<(), VulkanError> {
    let mut per_stage = [0u64; 8];
    for spec in bindings {
        let count = match spec.shape {
            DescriptorBindingShape::Fixed => u64::from(spec.count.max(1)),
            DescriptorBindingShape::VariableUpdateAfterBind { max_count } => u64::from(max_count),
        };
        for (idx, stage) in ALL_PIPELINE_STAGES.iter().enumerate() {
            if spec.stages.contains(*stage) {
                per_stage[idx] = per_stage[idx].saturating_add(count);
            }
        }
    }
    let limit = u64::from(max_per_stage_resources);
    if per_stage.into_iter().any(|count| count > limit) {
        let (set, binding, max_count) = first_var;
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

#[derive(Clone, Copy)]
struct KindUabCheck {
    first_var: (u32, u32, u32),
    max_set_limit: u32,
    max_stage_limit: u32,
}

fn record_set_max_binding(
    set_max_binding: &mut BTreeMap<u32, (u32, usize)>,
    set: u32,
    binding: u32,
) {
    if let Some((max_b, count_at_max)) = set_max_binding.get_mut(&set) {
        if binding > *max_b {
            *max_b = binding;
            *count_at_max = 1;
        } else if binding == *max_b {
            *count_at_max += 1;
        }
    } else {
        set_max_binding.extend([(set, (binding, 1))]);
    }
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
    let mut set_variable: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut set_max_binding: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
    let mut var_by_kind: BTreeMap<DescriptorBindingKind, KindUabCheck> = BTreeMap::new();
    for spec in &desc.bindings {
        if spec.set >= caps.limits.max_bound_descriptor_sets {
            return Err(pipe_err(PipelineErrorKind::TooManyDescriptorSets {
                set_index: spec.set,
            }));
        }
        record_set_max_binding(&mut set_max_binding, spec.set, spec.binding);
        if let DescriptorBindingShape::VariableUpdateAfterBind { max_count } = spec.shape {
            let Some((required_feature, max_set_limit, max_stage_limit)) =
                variable_uab_kind_limits(caps, spec.kind)
            else {
                return Err(pipe_err(
                    PipelineErrorKind::InvalidVariableDescriptorBinding {
                        set: spec.set,
                        binding: spec.binding,
                        max_count,
                    },
                ));
            };
            if !caps.features.contains(required_feature) {
                return Err(pipe_err(PipelineErrorKind::UnsupportedFeature {
                    feature: required_feature,
                }));
            }
            let uab_limit = max_set_limit.min(max_stage_limit);
            if max_count == 0
                || max_count > uab_limit
                || set_variable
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
            if !var_by_kind.contains_key(&spec.kind) {
                var_by_kind.extend([(
                    spec.kind,
                    KindUabCheck {
                        first_var: (spec.set, spec.binding, max_count),
                        max_set_limit,
                        max_stage_limit,
                    },
                )]);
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
    let mut first_var_overall: Option<(u32, u32, u32)> = None;
    for (kind, check) in var_by_kind {
        if first_var_overall.is_none() {
            first_var_overall = Some(check.first_var);
        }
        validate_uab_kind_totals(
            &desc.bindings,
            kind,
            check.first_var,
            check.max_set_limit,
            check.max_stage_limit,
        )?;
    }
    if let Some(first_var) = first_var_overall {
        validate_uab_per_stage_total_resources(
            &desc.bindings,
            first_var,
            caps.limits.max_per_stage_update_after_bind_resources,
        )?;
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
) -> Result<(), VulkanError> {
    if sources.is_empty() {
        return Ok(());
    }
    if dst_cache == vk::PipelineCache::null() {
        return Err(pipe_err(PipelineErrorKind::CacheSerializationFailed));
    }
    // SAFETY: `dst_cache` is exclusively held by the caller and every source cache in `sources` is a distinct live cache owned by `device`.
    unsafe { device.merge_pipeline_caches(dst_cache, sources) }
        .map_err(|err| VulkanError::driver(GfxOperation::MergePipelineCaches, err))
}
