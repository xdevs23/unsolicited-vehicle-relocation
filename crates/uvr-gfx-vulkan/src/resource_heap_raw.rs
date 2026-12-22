// SPDX-License-Identifier: MIT

use std::slice;

use ash::vk;
use uvr_gfx_core::{
    GfxError, GfxOperation, GpuCapabilities, GpuFeatureFlags, MemoryRole, PressureCause,
    RESOURCE_HEAP_BINDING, RESOURCE_HEAP_META_STRIDE_BYTES, sampler_heap_stage_mask,
};

use crate::allocator::{AllocatorContext, VulkanAllocator};
use crate::buffer::create_raw_buffer;
use crate::command_record::NullDescriptorSupport;
use crate::error::VulkanError;
use crate::pipeline_formats::map_stage_mask;
use crate::queue_tickets::QueueTicketSet;
use crate::resource_heap_state::{ResourceHeapSlotTracker, validate_resource_heap_size};
use crate::sampler_heap_set::SAMPLER_HEAP_BINDING_FLAGS;
use crate::slab::MemoryAllocation;

const ZERO_FILL_CHUNK_BYTES: usize = 65_536;

#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceHeapVulkanSets {
    pub buffers_set: vk::DescriptorSet,
    pub sampled_images_set: vk::DescriptorSet,
    pub storage_images_set: vk::DescriptorSet,
    pub stride_buffer: vk::Buffer,
    pub stride_buffer_size: u64,
}

pub(crate) struct FallbackStrideBuffer {
    pub buffer: vk::Buffer,
    pub allocation: MemoryAllocation,
    pub size: u64,
}

pub(crate) struct ResourceHeapSetEntry {
    pub buffers_layout: vk::DescriptorSetLayout,
    pub sampled_images_layout: vk::DescriptorSetLayout,
    pub storage_images_layout: vk::DescriptorSetLayout,
    pub pool: vk::DescriptorPool,
    pub buffers_set: vk::DescriptorSet,
    pub sampled_images_set: vk::DescriptorSet,
    pub storage_images_set: vk::DescriptorSet,
    pub stride_buffer: vk::Buffer,
    pub stride_allocation: MemoryAllocation,
    pub stride_buffer_size: u64,
    pub descriptor_count: u32,
    pub tracker: ResourceHeapSlotTracker,
    pub tickets: QueueTicketSet,
}

impl ResourceHeapSetEntry {
    pub(crate) const fn sets(&self) -> ResourceHeapVulkanSets {
        ResourceHeapVulkanSets {
            buffers_set: self.buffers_set,
            sampled_images_set: self.sampled_images_set,
            storage_images_set: self.storage_images_set,
            stride_buffer: self.stride_buffer,
            stride_buffer_size: self.stride_buffer_size,
        }
    }

    pub(crate) const fn layouts(&self) -> [vk::DescriptorSetLayout; 3] {
        [
            self.buffers_layout,
            self.sampled_images_layout,
            self.storage_images_layout,
        ]
    }
}

pub(crate) struct RetiredResourceHeapSet {
    pub buffers_layout: vk::DescriptorSetLayout,
    pub sampled_images_layout: vk::DescriptorSetLayout,
    pub storage_images_layout: vk::DescriptorSetLayout,
    pub pool: vk::DescriptorPool,
    pub tickets: QueueTicketSet,
}

pub(crate) fn destroy_descriptor_resources(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layouts: [vk::DescriptorSetLayout; 3],
) {
    if pool != vk::DescriptorPool::null() {
        // SAFETY: `pool` was created by `device` and all submissions referencing sets allocated from it have completed.
        unsafe { device.destroy_descriptor_pool(pool, None) };
    }
    for layout in layouts {
        if layout != vk::DescriptorSetLayout::null() {
            // SAFETY: `layout` was created by `device` and no live descriptor set or pipeline layout references it.
            unsafe { device.destroy_descriptor_set_layout(layout, None) };
        }
    }
}

pub(crate) fn free_allocation_with_pressure(
    device: &ash::Device,
    allocator: &mut VulkanAllocator,
    allocation: MemoryAllocation,
) -> Result<(), VulkanError> {
    let freed = allocator.free_allocation(device, allocation)?;
    if freed > 0 {
        allocator.queue_pressure_event(PressureCause::AllocationEvent, None, false);
    }
    Ok(())
}

fn resource_heap_stage_flags(caps: &GpuCapabilities) -> vk::ShaderStageFlags {
    let mut stage_flags = map_stage_mask(sampler_heap_stage_mask(
        caps.features.contains(GpuFeatureFlags::MESH_SHADERS),
    ));
    if !caps.features.contains(GpuFeatureFlags::TASK_SHADERS) {
        stage_flags &= !vk::ShaderStageFlags::TASK_EXT;
    }
    stage_flags
}

fn create_heap_set_layout(
    device: &ash::Device,
    descriptor_type: vk::DescriptorType,
    max_count: u32,
    stage_flags: vk::ShaderStageFlags,
) -> Result<vk::DescriptorSetLayout, VulkanError> {
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(RESOURCE_HEAP_BINDING)
        .descriptor_type(descriptor_type)
        .descriptor_count(max_count)
        .stage_flags(stage_flags);
    let binding_flags = [SAMPLER_HEAP_BINDING_FLAGS];
    let mut flags_info =
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
    let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
        .bindings(slice::from_ref(&binding))
        .push_next(&mut flags_info);
    // SAFETY: Vulkan FFI (`vkCreateDescriptorSetLayout`) via `ash::Device`; `device` is live and `binding`, `binding_flags`, and `flags_info` outlive `layout_info`.
    unsafe { device.create_descriptor_set_layout(&layout_info, None) }
        .map_err(|err| VulkanError::driver(GfxOperation::CreateDescriptorSetLayout, err))
}

fn cleanup_failed_stride_buffer(
    device: &ash::Device,
    allocator: &mut VulkanAllocator,
    buffer: vk::Buffer,
    allocation: MemoryAllocation,
) {
    // SAFETY: `buffer` has not escaped and initialization failed.
    unsafe { device.destroy_buffer(buffer, None) };
    if let Err(free_err) = free_allocation_with_pressure(device, allocator, allocation) {
        eprintln!(
            "uvr-gfx-vulkan: failed freeing stride buffer allocation during error rollback: {free_err}"
        );
    }
}

pub(crate) fn create_zeroed_stride_buffer(
    ctx: &AllocatorContext<'_>,
    allocator: &mut VulkanAllocator,
    descriptor_count: u32,
) -> Result<(vk::Buffer, MemoryAllocation, u64), VulkanError> {
    let size = u64::from(descriptor_count.max(1))
        .checked_mul(u64::from(RESOURCE_HEAP_META_STRIDE_BYTES))
        .ok_or_else(|| VulkanError::from(GfxError::InvalidBufferSize))?;
    let buffer = create_raw_buffer(
        ctx.device,
        size,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        ctx.queue_families,
    )?;
    let allocation = match allocator.allocate_for_buffer(ctx, buffer, MemoryRole::Dynamic, false) {
        Ok(alloc) => alloc,
        Err(err) => {
            // SAFETY: `buffer` was just created and allocation failed before binding.
            unsafe { ctx.device.destroy_buffer(buffer, None) };
            return Err(err);
        }
    };
    // SAFETY: `buffer` and `allocation.memory` belong to `ctx.device` and `allocation.offset` satisfies alignment requirements.
    if let Err(err) = unsafe {
        ctx.device
            .bind_buffer_memory(buffer, allocation.memory, allocation.offset)
    } {
        cleanup_failed_stride_buffer(ctx.device, allocator, buffer, allocation);
        return Err(VulkanError::driver(GfxOperation::BindBufferMemory, err));
    }

    let atom_size = ctx.capabilities.limits.non_coherent_atom_size.get();
    let chunk_cap = u64::try_from(ZERO_FILL_CHUNK_BYTES)
        .map_err(|_| VulkanError::from(GfxError::InvalidBufferSize))?;
    let chunk_len = usize::try_from(size.min(chunk_cap))
        .map_err(|_| VulkanError::from(GfxError::InvalidBufferSize))?;
    let chunk_len_u64 =
        u64::try_from(chunk_len).map_err(|_| VulkanError::from(GfxError::InvalidBufferSize))?;
    let zeros = vec![0u8; chunk_len];
    let mut offset = 0u64;
    while offset < size {
        let rem = size - offset;
        let step = usize::try_from(rem.min(chunk_len_u64))
            .map_err(|_| VulkanError::from(GfxError::InvalidBufferSize))?;
        if let Err(err) = allocation.write_mapped(offset, &zeros[..step]) {
            cleanup_failed_stride_buffer(ctx.device, allocator, buffer, allocation);
            return Err(err);
        }
        let step_u64 =
            u64::try_from(step).map_err(|_| VulkanError::from(GfxError::InvalidBufferSize))?;
        offset = offset
            .checked_add(step_u64)
            .ok_or_else(|| VulkanError::from(GfxError::InvalidBufferSize))?;
    }
    if let Err(err) = allocation.flush_mapped_range(ctx.device, 0, size, atom_size) {
        cleanup_failed_stride_buffer(ctx.device, allocator, buffer, allocation);
        return Err(err);
    }

    Ok((buffer, allocation, size))
}

fn initialize_null_slot_zero(
    device: &ash::Device,
    buffers_set: vk::DescriptorSet,
    sampled_images_set: vk::DescriptorSet,
    storage_images_set: vk::DescriptorSet,
) {
    let null_buf = vk::DescriptorBufferInfo::default()
        .buffer(vk::Buffer::null())
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let null_sampled = vk::DescriptorImageInfo::default()
        .image_view(vk::ImageView::null())
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let null_storage = vk::DescriptorImageInfo::default()
        .image_view(vk::ImageView::null())
        .image_layout(vk::ImageLayout::GENERAL);
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(buffers_set)
            .dst_binding(RESOURCE_HEAP_BINDING)
            .dst_array_element(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(slice::from_ref(&null_buf)),
        vk::WriteDescriptorSet::default()
            .dst_set(sampled_images_set)
            .dst_binding(RESOURCE_HEAP_BINDING)
            .dst_array_element(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(slice::from_ref(&null_sampled)),
        vk::WriteDescriptorSet::default()
            .dst_set(storage_images_set)
            .dst_binding(RESOURCE_HEAP_BINDING)
            .dst_array_element(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(slice::from_ref(&null_storage)),
    ];
    // SAFETY: `device` has `nullDescriptor` enabled, all three sets were allocated with at least 1 slot, and descriptor infos outlive this call.
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn create_three_heap_layouts(
    device: &ash::Device,
    max_count: u32,
    stage_flags: vk::ShaderStageFlags,
) -> Result<[vk::DescriptorSetLayout; 3], VulkanError> {
    let buffers_layout = create_heap_set_layout(
        device,
        vk::DescriptorType::STORAGE_BUFFER,
        max_count,
        stage_flags,
    )?;
    let sampled_images_layout = match create_heap_set_layout(
        device,
        vk::DescriptorType::SAMPLED_IMAGE,
        max_count,
        stage_flags,
    ) {
        Ok(layout) => layout,
        Err(err) => {
            destroy_descriptor_resources(
                device,
                vk::DescriptorPool::null(),
                [
                    buffers_layout,
                    vk::DescriptorSetLayout::null(),
                    vk::DescriptorSetLayout::null(),
                ],
            );
            return Err(err);
        }
    };
    let storage_images_layout = match create_heap_set_layout(
        device,
        vk::DescriptorType::STORAGE_IMAGE,
        max_count,
        stage_flags,
    ) {
        Ok(layout) => layout,
        Err(err) => {
            destroy_descriptor_resources(
                device,
                vk::DescriptorPool::null(),
                [
                    buffers_layout,
                    sampled_images_layout,
                    vk::DescriptorSetLayout::null(),
                ],
            );
            return Err(err);
        }
    };
    Ok([buffers_layout, sampled_images_layout, storage_images_layout])
}

pub(crate) fn create_raw_resource_heap_entry(
    ctx: &AllocatorContext<'_>,
    allocator: &mut VulkanAllocator,
    null_descriptor: NullDescriptorSupport,
    descriptor_count: u32,
    write_null_slot_zero: bool,
) -> Result<ResourceHeapSetEntry, VulkanError> {
    if !null_descriptor.is_enabled() {
        return Err(VulkanError::from(GfxError::UnsupportedFeature {
            missing: GpuFeatureFlags::RESOURCE_HEAP_INDEXING,
        }));
    }
    let max_count = validate_resource_heap_size(ctx.capabilities, descriptor_count)?;
    let stage_flags = resource_heap_stage_flags(ctx.capabilities);
    let layouts = create_three_heap_layouts(ctx.device, max_count, stage_flags)?;
    let [buffers_layout, sampled_images_layout, storage_images_layout] = layouts;

    let pool_sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLED_IMAGE,
            descriptor_count,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count,
        },
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
        .max_sets(3)
        .pool_sizes(&pool_sizes);
    // SAFETY: Vulkan FFI (`vkCreateDescriptorPool`) via `ash::Device`; `ctx.device` is live and `pool_sizes` outlives `pool_info`.
    let pool = match unsafe { ctx.device.create_descriptor_pool(&pool_info, None) } {
        Ok(pool) => pool,
        Err(err) => {
            destroy_descriptor_resources(ctx.device, vk::DescriptorPool::null(), layouts);
            return Err(VulkanError::driver(GfxOperation::CreateDescriptorPool, err));
        }
    };

    let variable_counts = [descriptor_count; 3];
    let mut var_info = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
        .descriptor_counts(&variable_counts);
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts)
        .push_next(&mut var_info);
    // SAFETY: Vulkan FFI (`vkAllocateDescriptorSets`) via `ash::Device`; `pool`, `layouts`, `variable_counts`, and `var_info` are live for this call.
    let sets = match unsafe { ctx.device.allocate_descriptor_sets(&alloc_info) } {
        Ok(sets) => sets,
        Err(err) => {
            destroy_descriptor_resources(ctx.device, pool, layouts);
            return Err(VulkanError::driver(
                GfxOperation::AllocateDescriptorSets,
                err,
            ));
        }
    };
    let [buffers_set, sampled_images_set, storage_images_set] = if let [b, s, u] = sets.as_slice() {
        [*b, *s, *u]
    } else {
        destroy_descriptor_resources(ctx.device, pool, layouts);
        return Err(VulkanError::driver(
            GfxOperation::AllocateDescriptorSets,
            vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        ));
    };

    let (stride_buffer, stride_allocation, stride_buffer_size) =
        match create_zeroed_stride_buffer(ctx, allocator, descriptor_count) {
            Ok(parts) => parts,
            Err(err) => {
                destroy_descriptor_resources(ctx.device, pool, layouts);
                return Err(err);
            }
        };

    if write_null_slot_zero {
        initialize_null_slot_zero(
            ctx.device,
            buffers_set,
            sampled_images_set,
            storage_images_set,
        );
    }

    Ok(ResourceHeapSetEntry {
        buffers_layout,
        sampled_images_layout,
        storage_images_layout,
        pool,
        buffers_set,
        sampled_images_set,
        storage_images_set,
        stride_buffer,
        stride_allocation,
        stride_buffer_size,
        descriptor_count,
        tracker: ResourceHeapSlotTracker::new(),
        tickets: QueueTicketSet::default(),
    })
}
