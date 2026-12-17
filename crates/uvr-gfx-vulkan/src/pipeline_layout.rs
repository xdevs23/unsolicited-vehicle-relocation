// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use ash::vk;
use uvr_gfx_core::{
    DescriptorBindingSpec, GfxError, GfxOperation, GpuCapabilities, PipelineErrorKind,
    PipelineLayoutDesc,
};

use crate::error::VulkanError;
use crate::pipeline_formats::{map_descriptor_type, map_stage_mask};

pub struct TempPipelineCacheGuard<'a> {
    pub device: &'a ash::Device,
    pub handle: vk::PipelineCache,
}

impl Drop for TempPipelineCacheGuard<'_> {
    fn drop(&mut self) {
        if self.handle != vk::PipelineCache::null() {
            // SAFETY: `self.handle` is a temporary cache created by `self.device` and is unreferenced at drop.
            unsafe {
                self.device.destroy_pipeline_cache(self.handle, None);
            }
        }
    }
}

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
    for spec in &desc.bindings {
        if spec.set >= caps.limits.max_bound_descriptor_sets {
            return Err(pipe_err(PipelineErrorKind::TooManyDescriptorSets {
                set_index: spec.set,
            }));
        }
    }
    Ok(())
}

pub fn create_raw_pipeline_layout(
    device: &ash::Device,
    caps: &GpuCapabilities,
    desc: &PipelineLayoutDesc,
) -> Result<(vk::PipelineLayout, Vec<vk::DescriptorSetLayout>), VulkanError> {
    validate_pipeline_layout_limits(caps, desc)?;

    let mut per_set: BTreeMap<u32, Vec<vk::DescriptorSetLayoutBinding<'static>>> = BTreeMap::new();
    let mut max_set: Option<u32> = None;
    for spec in &desc.bindings {
        max_set = Some(max_set.map_or(spec.set, |cur| cur.max(spec.set)));
        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(spec.binding)
            .descriptor_type(map_descriptor_type(spec.kind))
            .descriptor_count(spec.count.max(1))
            .stage_flags(map_stage_mask(spec.stages));
        per_set.entry(spec.set).or_default().push(binding);
    }

    let mut set_layouts = Vec::new();
    if let Some(highest) = max_set {
        for set_idx in 0..=highest {
            let bindings = per_set.get(&set_idx).map_or(&[][..], Vec::as_slice);
            let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
            // SAFETY: `device` is live and `bindings` stays valid across `create_descriptor_set_layout`.
            let set_layout = match unsafe { device.create_descriptor_set_layout(&set_info, None) } {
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
                .stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE)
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

pub fn export_raw_pipeline_cache(
    device: &ash::Device,
    cache: vk::PipelineCache,
) -> Result<Vec<u8>, VulkanError> {
    if cache == vk::PipelineCache::null() {
        return Ok(Vec::new());
    }
    // SAFETY: `cache` is a live pipeline cache created by `device` protected by shared read lock.
    unsafe { device.get_pipeline_cache_data(cache) }
        .map_err(|err| VulkanError::driver(GfxOperation::ExportPipelineCache, err))
}

pub fn merge_raw_pipeline_cache(
    device: &ash::Device,
    dst_cache: vk::PipelineCache,
    data: &[u8],
) -> Result<(), VulkanError> {
    if data.is_empty() {
        return Ok(());
    }
    let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
    // SAFETY: `device` is a live logical device and `data` remains valid during `create_pipeline_cache`.
    let src_cache = unsafe { device.create_pipeline_cache(&info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::ImportPipelineCache, err))?;
    let guard = TempPipelineCacheGuard {
        device,
        handle: src_cache,
    };
    if dst_cache == vk::PipelineCache::null() {
        return Err(pipe_err(PipelineErrorKind::CacheSerializationFailed));
    }
    let sources = [guard.handle];
    // SAFETY: `dst_cache` is exclusively locked for mutation and `sources` holds a distinct live cache owned by `device`.
    unsafe { device.merge_pipeline_caches(dst_cache, &sources) }
        .map_err(|err| VulkanError::driver(GfxOperation::ImportPipelineCache, err))?;
    drop(guard);
    Ok(())
}
