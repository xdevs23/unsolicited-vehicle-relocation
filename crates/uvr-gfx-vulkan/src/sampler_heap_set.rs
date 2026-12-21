// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::slice;

use ash::vk;
use uvr_gfx_core::{
    D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE, GfxError, GfxOperation, GpuCapabilities,
    GpuFeatureFlags, SAMPLER_HEAP_BINDING, SamplerHeapSetHandle, SamplerHeapUpdate,
    SubmissionTicket, sampler_heap_stage_mask,
};

use crate::error::VulkanError;
use crate::pipeline_formats::map_stage_mask;
use crate::queue_tickets::QueueTicketSet;
use crate::sampler::{SamplerCache, SamplerDeviceCaps};
use crate::sync::CompletionEngine;

pub(crate) const SAMPLER_HEAP_BINDING_FLAGS: vk::DescriptorBindingFlags =
    vk::DescriptorBindingFlags::from_raw(
        vk::DescriptorBindingFlags::PARTIALLY_BOUND.as_raw()
            | vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT.as_raw()
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND.as_raw()
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING.as_raw(),
    );

struct SamplerHeapSetEntry {
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    descriptor_count: u32,
    tickets: QueueTicketSet,
}

struct RetiredSamplerHeapSet {
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    tickets: QueueTicketSet,
}

fn destroy_raw_set_resources(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) {
    if pool != vk::DescriptorPool::null() {
        // SAFETY: `pool` was created by `device` and all submissions referencing sets allocated from it have completed.
        unsafe { device.destroy_descriptor_pool(pool, None) };
    }
    if layout != vk::DescriptorSetLayout::null() {
        // SAFETY: `layout` was created by `device` and no live descriptor set or pipeline layout references it.
        unsafe { device.destroy_descriptor_set_layout(layout, None) };
    }
}

pub(crate) fn validate_sampler_heap_size(
    caps: &GpuCapabilities,
    descriptor_count: u32,
) -> Result<(), VulkanError> {
    if !caps
        .features
        .contains(GpuFeatureFlags::SAMPLER_HEAP_INDEXING)
    {
        return Err(VulkanError::from(GfxError::UnsupportedFeature {
            missing: GpuFeatureFlags::SAMPLER_HEAP_INDEXING,
        }));
    }
    let max_count = D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE
        .min(caps.limits.max_descriptor_set_update_after_bind_samplers)
        .min(
            caps.limits
                .max_per_stage_descriptor_update_after_bind_samplers,
        );
    if descriptor_count == 0 || descriptor_count > max_count {
        return Err(VulkanError::from(GfxError::InvalidSamplerHeapSize {
            descriptor_count,
            max_count,
        }));
    }
    Ok(())
}

fn create_raw_sampler_heap_entry(
    device: &ash::Device,
    caps: &GpuCapabilities,
    default_sampler: vk::Sampler,
    descriptor_count: u32,
) -> Result<SamplerHeapSetEntry, VulkanError> {
    validate_sampler_heap_size(caps, descriptor_count)?;
    let count_usize = usize::try_from(descriptor_count).map_err(|_| {
        VulkanError::from(GfxError::InvalidSamplerHeapSize {
            descriptor_count,
            max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        })
    })?;

    let mut stage_flags = map_stage_mask(sampler_heap_stage_mask(
        caps.features.contains(GpuFeatureFlags::MESH_SHADERS),
    ));
    if !caps.features.contains(GpuFeatureFlags::TASK_SHADERS) {
        stage_flags &= !vk::ShaderStageFlags::TASK_EXT;
    }
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(SAMPLER_HEAP_BINDING)
        .descriptor_type(vk::DescriptorType::SAMPLER)
        .descriptor_count(D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE)
        .stage_flags(stage_flags);
    let binding_flags = [SAMPLER_HEAP_BINDING_FLAGS];
    let mut flags_info =
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
    let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
        .bindings(slice::from_ref(&binding))
        .push_next(&mut flags_info);
    // SAFETY: Vulkan FFI (`vkCreateDescriptorSetLayout`) is unavoidable via `ash::Device`; `device` is live and `binding`, `binding_flags`, and `flags_info` outlive `layout_info`.
    let layout = unsafe { device.create_descriptor_set_layout(&layout_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateDescriptorSetLayout, err))?;

    let pool_size = vk::DescriptorPoolSize {
        ty: vk::DescriptorType::SAMPLER,
        descriptor_count,
    };
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
        .max_sets(1)
        .pool_sizes(slice::from_ref(&pool_size));
    // SAFETY: Vulkan FFI (`vkCreateDescriptorPool`) is unavoidable via `ash::Device`; `device` is live and `pool_size` outlives `pool_info`.
    let pool = match unsafe { device.create_descriptor_pool(&pool_info, None) } {
        Ok(pool) => pool,
        Err(err) => {
            destroy_raw_set_resources(device, vk::DescriptorPool::null(), layout);
            return Err(VulkanError::driver(GfxOperation::CreateDescriptorPool, err));
        }
    };

    let variable_counts = [descriptor_count];
    let mut var_info = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
        .descriptor_counts(&variable_counts);
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(slice::from_ref(&layout))
        .push_next(&mut var_info);
    // SAFETY: Vulkan FFI (`vkAllocateDescriptorSets`) is unavoidable via `ash::Device`; `pool`, `layout`, `variable_counts`, and `var_info` are live and valid for this call.
    let sets = match unsafe { device.allocate_descriptor_sets(&alloc_info) } {
        Ok(sets) => sets,
        Err(err) => {
            destroy_raw_set_resources(device, pool, layout);
            return Err(VulkanError::driver(
                GfxOperation::AllocateDescriptorSets,
                err,
            ));
        }
    };
    let Some(&set) = sets.first() else {
        destroy_raw_set_resources(device, pool, layout);
        return Err(VulkanError::driver(
            GfxOperation::AllocateDescriptorSets,
            vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        ));
    };

    let image_infos =
        vec![vk::DescriptorImageInfo::default().sampler(default_sampler); count_usize];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(SAMPLER_HEAP_BINDING)
        .dst_array_element(0)
        .descriptor_type(vk::DescriptorType::SAMPLER)
        .image_info(&image_infos);
    // SAFETY: Vulkan FFI (`vkUpdateDescriptorSets`) is unavoidable via `ash::Device`; `set`, `default_sampler`, and `image_infos` are live and `image_infos.len() == descriptor_count`.
    unsafe { device.update_descriptor_sets(slice::from_ref(&write), &[]) };

    Ok(SamplerHeapSetEntry {
        layout,
        pool,
        set,
        descriptor_count,
        tickets: QueueTicketSet::default(),
    })
}

pub struct SamplerHeapSetPool {
    entries: HashMap<SamplerHeapSetHandle, SamplerHeapSetEntry>,
    retired: Vec<RetiredSamplerHeapSet>,
    default_fallback: Option<SamplerHeapSetEntry>,
    next_id: Option<NonZeroU64>,
}

impl SamplerHeapSetPool {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            retired: Vec::new(),
            default_fallback: None,
            next_id: Some(NonZeroU64::MIN),
        }
    }

    pub fn create(
        &mut self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        default_sampler: vk::Sampler,
        descriptor_count: u32,
    ) -> Result<SamplerHeapSetHandle, VulkanError> {
        let handle_nz = self
            .next_id
            .ok_or(VulkanError::from(GfxError::HandleSpaceExhausted))?;
        let handle = SamplerHeapSetHandle::new(handle_nz);
        if self.entries.contains_key(&handle) {
            return Err(VulkanError::from(GfxError::HandleSpaceExhausted));
        }
        let entry = create_raw_sampler_heap_entry(device, caps, default_sampler, descriptor_count)?;
        self.next_id = handle_nz.checked_add(1);
        self.entries.extend([(handle, entry)]);
        Ok(handle)
    }

    pub fn update(
        &self,
        device: &ash::Device,
        samplers: &mut SamplerCache,
        sampler_caps: SamplerDeviceCaps,
        handle: SamplerHeapSetHandle,
        updates: &[SamplerHeapUpdate],
    ) -> Result<(), VulkanError> {
        let entry = self
            .entries
            .get(&handle)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidSamplerHeapSetHandle { handle }))?;
        if updates.is_empty() {
            return Ok(());
        }
        for update in updates {
            if update.index >= entry.descriptor_count {
                return Err(VulkanError::from(GfxError::SamplerHeapIndexOutOfBounds {
                    index: update.index,
                    descriptor_count: entry.descriptor_count,
                }));
            }
        }
        let mut resolved = Vec::with_capacity(updates.len());
        for update in updates {
            let vk_sampler = samplers.get_or_create(device, sampler_caps, update.sampler)?;
            resolved.push((
                update.index,
                vk::DescriptorImageInfo::default().sampler(vk_sampler),
            ));
        }
        let vk_writes: Vec<vk::WriteDescriptorSet<'_>> = resolved
            .iter()
            .map(|(index, image_info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(entry.set)
                    .dst_binding(SAMPLER_HEAP_BINDING)
                    .dst_array_element(*index)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(slice::from_ref(image_info))
            })
            .collect();
        // SAFETY: Vulkan FFI (`vkUpdateDescriptorSets`) is unavoidable via `ash::Device`; `entry.set` was allocated with `UPDATE_AFTER_BIND`, every index was bounds-checked against `entry.descriptor_count`, and `resolved` and all cached samplers outlive this call.
        unsafe { device.update_descriptor_sets(&vk_writes, &[]) };
        Ok(())
    }

    pub fn destroy(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
        handle: SamplerHeapSetHandle,
    ) -> Result<(), VulkanError> {
        self.drain_retired(device, completion)?;
        let entry = self
            .entries
            .remove(&handle)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidSamplerHeapSetHandle { handle }))?;
        if entry
            .tickets
            .all_completed_with(|ticket| completion.is_completed(ticket))?
        {
            destroy_raw_set_resources(device, entry.pool, entry.layout);
        } else {
            self.retired.push(RetiredSamplerHeapSet {
                layout: entry.layout,
                pool: entry.pool,
                tickets: entry.tickets,
            });
        }
        Ok(())
    }

    pub fn get_set(&self, handle: SamplerHeapSetHandle) -> Result<vk::DescriptorSet, VulkanError> {
        self.entries
            .get(&handle)
            .map(|entry| entry.set)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidSamplerHeapSetHandle { handle }))
    }

    pub fn get_or_create_fallback(
        &mut self,
        device: &ash::Device,
        caps: &GpuCapabilities,
        default_sampler: vk::Sampler,
    ) -> Result<vk::DescriptorSet, VulkanError> {
        if let Some(ref entry) = self.default_fallback {
            return Ok(entry.set);
        }
        let entry = create_raw_sampler_heap_entry(
            device,
            caps,
            default_sampler,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
        )?;
        let set = entry.set;
        self.default_fallback = Some(entry);
        Ok(set)
    }

    pub fn record_ticket(&mut self, handle: SamplerHeapSetHandle, ticket: SubmissionTicket) {
        if let Some(entry) = self.entries.get_mut(&handle) {
            entry.tickets.record(ticket);
        }
    }

    pub fn drain_retired(
        &mut self,
        device: &ash::Device,
        completion: &CompletionEngine,
    ) -> Result<(), VulkanError> {
        let mut ready_indices = Vec::new();
        for (idx, item) in self.retired.iter().enumerate() {
            if item
                .tickets
                .all_completed_with(|ticket| completion.is_completed(ticket))?
            {
                ready_indices.push(idx);
            }
        }
        for idx in ready_indices.into_iter().rev() {
            let item = self.retired.swap_remove(idx);
            destroy_raw_set_resources(device, item.pool, item.layout);
        }
        Ok(())
    }

    pub fn destroy_all(&mut self, device: &ash::Device) {
        if let Some(entry) = self.default_fallback.take() {
            destroy_raw_set_resources(device, entry.pool, entry.layout);
        }
        for (_, entry) in self.entries.drain() {
            destroy_raw_set_resources(device, entry.pool, entry.layout);
        }
        for item in self.retired.drain(..) {
            destroy_raw_set_resources(device, item.pool, item.layout);
        }
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
#[path = "sampler_heap_set_tests.rs"]
mod tests;
