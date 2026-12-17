// SPDX-License-Identifier: MIT

use std::array;

use ash::vk;
use uvr_gfx_core::{DescriptorBindingKind, GfxOperation};

use crate::error::VulkanError;
use crate::pipeline_formats::map_descriptor_type;

const DESCRIPTOR_KINDS: [DescriptorBindingKind; 5] = [
    DescriptorBindingKind::UniformBuffer,
    DescriptorBindingKind::StorageBuffer,
    DescriptorBindingKind::SampledTexture,
    DescriptorBindingKind::StorageTexture,
    DescriptorBindingKind::Sampler,
];

pub const DESCRIPTOR_TYPE_COUNT: usize = DESCRIPTOR_KINDS.len();

const DEFAULT_CHUNK_MAX_SETS: u32 = 512;
const DEFAULT_CHUNK_COUNTS: [u32; DESCRIPTOR_TYPE_COUNT] = [2048, 4096, 4096, 1024, 1024];

#[must_use]
pub const fn descriptor_kind_slot(kind: DescriptorBindingKind) -> usize {
    match kind {
        DescriptorBindingKind::UniformBuffer => 0,
        DescriptorBindingKind::StorageBuffer => 1,
        DescriptorBindingKind::SampledTexture => 2,
        DescriptorBindingKind::StorageTexture => 3,
        DescriptorBindingKind::Sampler => 4,
    }
}

#[derive(Debug, Clone, Copy)]
struct ChunkPoolSpec {
    max_sets: u32,
    pool_sizes: [vk::DescriptorPoolSize; DESCRIPTOR_TYPE_COUNT],
}

fn compute_chunk_pool_spec(
    requested_sets: usize,
    requested_counts: [u32; DESCRIPTOR_TYPE_COUNT],
) -> Result<ChunkPoolSpec, VulkanError> {
    let min_sets = u32::try_from(requested_sets).map_err(|_| {
        VulkanError::driver(
            GfxOperation::CreateDescriptorPool,
            vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        )
    })?;
    let max_sets = DEFAULT_CHUNK_MAX_SETS.max(min_sets);
    let pool_sizes = array::from_fn(|idx| vk::DescriptorPoolSize {
        ty: map_descriptor_type(DESCRIPTOR_KINDS[idx]),
        descriptor_count: DEFAULT_CHUNK_COUNTS[idx].max(requested_counts[idx]),
    });
    Ok(ChunkPoolSpec {
        max_sets,
        pool_sizes,
    })
}

const fn is_pool_exhausted(err: vk::Result) -> bool {
    matches!(
        err,
        vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL
    )
}

pub struct DescriptorPoolArena {
    pools: Vec<vk::DescriptorPool>,
    active_index: usize,
    used_count: usize,
}

impl DescriptorPoolArena {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pools: Vec::new(),
            active_index: 0,
            used_count: 0,
        }
    }

    pub fn allocate_sets(
        &mut self,
        device: &ash::Device,
        set_layouts: &[vk::DescriptorSetLayout],
        type_counts: [u32; DESCRIPTOR_TYPE_COUNT],
    ) -> Result<Vec<vk::DescriptorSet>, VulkanError> {
        self.allocate_sets_with(
            set_layouts,
            type_counts,
            |spec| {
                let pool_info = vk::DescriptorPoolCreateInfo::default()
                    .max_sets(spec.max_sets)
                    .pool_sizes(&spec.pool_sizes);
                // SAFETY: Vulkan FFI (`vkCreateDescriptorPool`) is unavoidable via `ash::Device`; `device` is a live logical device and `spec.pool_sizes` is non-empty and outlives `pool_info`.
                unsafe { device.create_descriptor_pool(&pool_info, None) }
            },
            |pool, layouts| {
                let alloc_info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(layouts);
                // SAFETY: Vulkan FFI (`vkAllocateDescriptorSets`) is unavoidable via `ash::Device`; `pool` belongs to `device` and is exclusively owned by this command slot, and `layouts` are live non-empty descriptor set layouts.
                unsafe { device.allocate_descriptor_sets(&alloc_info) }
            },
        )
    }

    pub fn reset_used(&mut self, device: &ash::Device) -> Result<(), VulkanError> {
        self.reset_used_with(|pool| {
            // SAFETY: Vulkan FFI (`vkResetDescriptorPool`) is unavoidable via `ash::Device`; `pool` belongs to `device`, is exclusively owned by this command slot, and any previous submission using it has completed or was never submitted.
            unsafe { device.reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty()) }
        })
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        self.destroy_with(|pool| {
            // SAFETY: Vulkan FFI (`vkDestroyDescriptorPool`) is unavoidable via `ash::Device`; `pool` belongs to `device` and the device is idle during shutdown.
            unsafe { device.destroy_descriptor_pool(pool, None) };
        });
    }

    fn allocate_sets_with<C, A>(
        &mut self,
        set_layouts: &[vk::DescriptorSetLayout],
        type_counts: [u32; DESCRIPTOR_TYPE_COUNT],
        mut create_pool: C,
        mut allocate: A,
    ) -> Result<Vec<vk::DescriptorSet>, VulkanError>
    where
        C: FnMut(&ChunkPoolSpec) -> Result<vk::DescriptorPool, vk::Result>,
        A: FnMut(
            vk::DescriptorPool,
            &[vk::DescriptorSetLayout],
        ) -> Result<Vec<vk::DescriptorSet>, vk::Result>,
    {
        if set_layouts.is_empty() {
            return Ok(Vec::new());
        }

        let mut idx = self.active_index;
        while let Some(&pool) = self.pools.get(idx) {
            match allocate(pool, set_layouts) {
                Ok(sets) => {
                    self.active_index = idx;
                    self.used_count = self.used_count.max(idx + 1);
                    return Ok(sets);
                }
                Err(err) if is_pool_exhausted(err) => {
                    idx += 1;
                }
                Err(err) => {
                    return Err(VulkanError::driver(
                        GfxOperation::AllocateDescriptorSets,
                        err,
                    ));
                }
            }
        }

        let spec = compute_chunk_pool_spec(set_layouts.len(), type_counts)?;
        let pool = create_pool(&spec)
            .map_err(|err| VulkanError::driver(GfxOperation::CreateDescriptorPool, err))?;
        let new_idx = self.pools.len();
        self.pools.push(pool);
        let sets = allocate(pool, set_layouts)
            .map_err(|err| VulkanError::driver(GfxOperation::AllocateDescriptorSets, err))?;
        self.active_index = new_idx;
        self.used_count = self.pools.len();
        Ok(sets)
    }

    fn reset_used_with<R>(&mut self, mut reset_pool: R) -> Result<(), VulkanError>
    where
        R: FnMut(vk::DescriptorPool) -> Result<(), vk::Result>,
    {
        for &pool in self.pools.iter().take(self.used_count) {
            reset_pool(pool)
                .map_err(|err| VulkanError::driver(GfxOperation::RecordCommands, err))?;
        }
        self.active_index = 0;
        self.used_count = 0;
        Ok(())
    }

    fn destroy_with<D>(&mut self, mut destroy_pool: D)
    where
        D: FnMut(vk::DescriptorPool),
    {
        for pool in self.pools.drain(..) {
            destroy_pool(pool);
        }
        self.active_index = 0;
        self.used_count = 0;
    }
}

#[cfg(test)]
#[path = "descriptor_arena_tests.rs"]
mod tests;
