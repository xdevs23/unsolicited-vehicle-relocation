// SPDX-License-Identifier: MIT

use std::collections::VecDeque;

use ash::vk::{self, Handle};
use uvr_gfx_core::{DescriptorBindingKind, GfxOperation};

use crate::descriptor_arena::{
    ChunkPoolSpec, DESCRIPTOR_TYPE_COUNT, DescriptorPoolArena, compute_chunk_pool_spec,
    descriptor_kind_slot,
};
use crate::error::VulkanError;

fn fake_layouts(count: usize) -> Vec<vk::DescriptorSetLayout> {
    (0..count)
        .map(|i| vk::DescriptorSetLayout::from_raw((i as u64) + 1))
        .collect()
}

fn fake_sets(pool: vk::DescriptorPool, count: usize) -> Vec<vk::DescriptorSet> {
    let base = pool.as_raw().saturating_mul(1000);
    (0..count)
        .map(|i| vk::DescriptorSet::from_raw(base + (i as u64) + 1))
        .collect()
}

struct FakePoolDriver {
    next_pool_id: u64,
    created_specs: Vec<ChunkPoolSpec>,
    alloc_attempts: Vec<vk::DescriptorPool>,
    scripted: VecDeque<Result<(), vk::Result>>,
}

impl FakePoolDriver {
    fn new(scripted: impl IntoIterator<Item = Result<(), vk::Result>>) -> Self {
        Self {
            next_pool_id: 1,
            created_specs: Vec::new(),
            alloc_attempts: Vec::new(),
            scripted: scripted.into_iter().collect(),
        }
    }

    fn allocate(
        &mut self,
        arena: &mut DescriptorPoolArena,
        layouts: &[vk::DescriptorSetLayout],
        counts: [u32; DESCRIPTOR_TYPE_COUNT],
    ) -> Result<Vec<vk::DescriptorSet>, VulkanError> {
        arena.allocate_sets_with(
            layouts,
            counts,
            |spec| {
                self.created_specs.push(*spec);
                let handle = vk::DescriptorPool::from_raw(self.next_pool_id);
                self.next_pool_id += 1;
                Ok(handle)
            },
            |pool, ls| {
                self.alloc_attempts.push(pool);
                match self.scripted.pop_front() {
                    Some(Ok(())) | None => Ok(fake_sets(pool, ls.len())),
                    Some(Err(err)) => Err(err),
                }
            },
        )
    }
}

#[test]
fn chunk_spec_uses_default_capacities_for_normal_draws() {
    let Ok(spec) = compute_chunk_pool_spec(4, [8, 16, 32, 4, 2]) else {
        panic!("normal draw request must produce chunk spec");
    };
    assert_eq!(spec.max_sets, 512);
    assert_eq!(
        spec.pool_sizes[descriptor_kind_slot(DescriptorBindingKind::UniformBuffer)].ty,
        vk::DescriptorType::UNIFORM_BUFFER
    );
    assert_eq!(
        spec.pool_sizes[descriptor_kind_slot(DescriptorBindingKind::UniformBuffer)]
            .descriptor_count,
        2048
    );
    assert_eq!(
        spec.pool_sizes[descriptor_kind_slot(DescriptorBindingKind::StorageBuffer)].ty,
        vk::DescriptorType::STORAGE_BUFFER
    );
    assert_eq!(
        spec.pool_sizes[descriptor_kind_slot(DescriptorBindingKind::StorageBuffer)]
            .descriptor_count,
        4096
    );
    assert_eq!(
        spec.pool_sizes[descriptor_kind_slot(DescriptorBindingKind::SampledTexture)].ty,
        vk::DescriptorType::SAMPLED_IMAGE
    );
    assert_eq!(
        spec.pool_sizes[descriptor_kind_slot(DescriptorBindingKind::SampledTexture)]
            .descriptor_count,
        4096
    );
    assert_eq!(
        spec.pool_sizes[descriptor_kind_slot(DescriptorBindingKind::StorageTexture)].ty,
        vk::DescriptorType::STORAGE_IMAGE
    );
    assert_eq!(
        spec.pool_sizes[descriptor_kind_slot(DescriptorBindingKind::StorageTexture)]
            .descriptor_count,
        1024
    );
    assert_eq!(
        spec.pool_sizes[descriptor_kind_slot(DescriptorBindingKind::Sampler)].ty,
        vk::DescriptorType::SAMPLER
    );
    assert_eq!(
        spec.pool_sizes[descriptor_kind_slot(DescriptorBindingKind::Sampler)].descriptor_count,
        1024
    );
}

#[test]
fn chunk_spec_grows_to_fit_oversized_draws() {
    let requested = [3000, 128, 9000, 2048, 500];
    let Ok(spec) = compute_chunk_pool_spec(768, requested) else {
        panic!("oversized draw request must produce chunk spec");
    };
    assert_eq!(spec.max_sets, 768);
    assert_eq!(spec.pool_sizes[0].descriptor_count, 3000);
    assert_eq!(spec.pool_sizes[1].descriptor_count, 4096);
    assert_eq!(spec.pool_sizes[2].descriptor_count, 9000);
    assert_eq!(spec.pool_sizes[3].descriptor_count, 2048);
    assert_eq!(spec.pool_sizes[4].descriptor_count, 1024);
}

#[test]
fn chunk_spec_rejects_set_count_overflowing_u32() {
    let overflow_sets = usize::try_from(u64::from(u32::MAX) + 1).unwrap_or(usize::MAX);
    if u32::try_from(overflow_sets).is_err() {
        assert!(matches!(
            compute_chunk_pool_spec(overflow_sets, [0; DESCRIPTOR_TYPE_COUNT]),
            Err(VulkanError::Driver {
                operation: GfxOperation::CreateDescriptorPool,
                result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            })
        ));
    }
}

fn reset_ok(arena: &mut DescriptorPoolArena) -> Vec<vk::DescriptorPool> {
    let mut reset_pools = Vec::new();
    let res = arena.reset_used_with(|pool| {
        reset_pools.push(pool);
        Ok(())
    });
    assert!(res.is_ok());
    reset_pools
}

fn destroy_all(arena: &mut DescriptorPoolArena) -> Vec<vk::DescriptorPool> {
    let mut destroyed = Vec::new();
    arena.destroy_with(|pool| destroyed.push(pool));
    destroyed
}

#[test]
fn empty_layout_request_skips_pool_creation_and_allocation() {
    let mut arena = DescriptorPoolArena::new();
    let mut driver = FakePoolDriver::new([]);

    let Ok(sets) = driver.allocate(&mut arena, &[], [0; DESCRIPTOR_TYPE_COUNT]) else {
        panic!("empty layout allocation must succeed");
    };
    assert_eq!(sets, []);
    assert_eq!(driver.created_specs.len(), 0);
    assert_eq!(driver.alloc_attempts, []);
}

#[test]
fn grows_on_pool_exhaustion_and_reuses_reset_pools_in_steady_state() {
    let mut arena = DescriptorPoolArena::new();
    let layouts = fake_layouts(2);
    let mut driver = FakePoolDriver::new([
        Ok(()),
        Ok(()),
        Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY),
        Ok(()),
        Err(vk::Result::ERROR_FRAGMENTED_POOL),
        Ok(()),
    ]);

    for _ in 0..4 {
        assert!(
            driver
                .allocate(&mut arena, &layouts, [4, 0, 0, 0, 0])
                .is_ok()
        );
    }

    let p1 = vk::DescriptorPool::from_raw(1);
    let p2 = vk::DescriptorPool::from_raw(2);
    let p3 = vk::DescriptorPool::from_raw(3);
    assert_eq!(driver.created_specs.len(), 3);
    assert_eq!(driver.alloc_attempts, vec![p1, p1, p1, p2, p2, p3]);
    assert_eq!(reset_ok(&mut arena), vec![p1, p2, p3]);

    driver.alloc_attempts.clear();
    driver.scripted = VecDeque::from([Ok(()), Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY), Ok(())]);

    assert!(
        driver
            .allocate(&mut arena, &layouts, [4, 0, 0, 0, 0])
            .is_ok()
    );
    assert!(
        driver
            .allocate(&mut arena, &layouts, [4, 0, 0, 0, 0])
            .is_ok()
    );
    assert_eq!(driver.created_specs.len(), 3);
    assert_eq!(driver.alloc_attempts, vec![p1, p1, p2]);
    assert_eq!(reset_ok(&mut arena), vec![p1, p2]);
    assert_eq!(destroy_all(&mut arena), vec![p1, p2, p3]);
}

#[test]
fn oversized_draw_exhausting_existing_pools_allocates_oversized_chunk() {
    let mut arena = DescriptorPoolArena::new();
    let small_layouts = fake_layouts(1);
    let huge_layouts = fake_layouts(600);
    let mut driver =
        FakePoolDriver::new([Ok(()), Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY), Ok(())]);

    assert!(
        driver
            .allocate(&mut arena, &small_layouts, [1, 0, 0, 0, 0])
            .is_ok()
    );
    assert!(
        driver
            .allocate(&mut arena, &huge_layouts, [4096, 0, 0, 0, 0])
            .is_ok()
    );
    assert_eq!(driver.created_specs.len(), 2);
    assert_eq!(driver.created_specs[0].max_sets, 512);
    assert_eq!(driver.created_specs[1].max_sets, 600);
    assert_eq!(driver.created_specs[1].pool_sizes[0].descriptor_count, 4096);
}

#[test]
fn non_pool_allocation_errors_fail_immediately_and_preserve_reset_tracking() {
    let mut arena = DescriptorPoolArena::new();
    let layouts = fake_layouts(1);
    let mut driver = FakePoolDriver::new([Ok(()), Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)]);

    assert!(
        driver
            .allocate(&mut arena, &layouts, [1, 0, 0, 0, 0])
            .is_ok()
    );

    let err = driver.allocate(&mut arena, &layouts, [1, 0, 0, 0, 0]);
    assert_eq!(driver.created_specs.len(), 1);
    assert!(matches!(
        err,
        Err(VulkanError::Driver {
            operation: GfxOperation::AllocateDescriptorSets,
            result: vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        })
    ));

    assert_eq!(reset_ok(&mut arena), vec![vk::DescriptorPool::from_raw(1)]);
}

#[test]
fn create_pool_error_propagates_without_corrupting_used_tracking() {
    let mut arena = DescriptorPoolArena::new();
    let layouts = fake_layouts(1);
    let mut driver = FakePoolDriver::new([Ok(())]);

    assert!(
        driver
            .allocate(&mut arena, &layouts, [1, 0, 0, 0, 0])
            .is_ok()
    );

    let err = arena.allocate_sets_with(
        &layouts,
        [1, 0, 0, 0, 0],
        |_| Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
        |_, _| Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY),
    );
    assert!(matches!(
        err,
        Err(VulkanError::Driver {
            operation: GfxOperation::CreateDescriptorPool,
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        })
    ));

    assert_eq!(reset_ok(&mut arena), vec![vk::DescriptorPool::from_raw(1)]);
}

#[test]
fn newly_created_pool_is_not_leaked_if_initial_allocation_fails() {
    let mut arena = DescriptorPoolArena::new();
    let layouts = fake_layouts(1);

    let err = arena.allocate_sets_with(
        &layouts,
        [1, 0, 0, 0, 0],
        |_| Ok(vk::DescriptorPool::from_raw(7)),
        |_, _| Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
    );
    assert!(matches!(
        err,
        Err(VulkanError::Driver {
            operation: GfxOperation::AllocateDescriptorSets,
            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        })
    ));

    assert_eq!(
        destroy_all(&mut arena),
        vec![vk::DescriptorPool::from_raw(7)]
    );
}

#[test]
fn failed_reset_preserves_used_count_for_subsequent_retry() {
    let mut arena = DescriptorPoolArena::new();
    let layouts = fake_layouts(1);
    let mut driver =
        FakePoolDriver::new([Ok(()), Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY), Ok(())]);

    assert!(
        driver
            .allocate(&mut arena, &layouts, [1, 0, 0, 0, 0])
            .is_ok()
    );
    assert!(
        driver
            .allocate(&mut arena, &layouts, [1, 0, 0, 0, 0])
            .is_ok()
    );

    let first_reset = arena.reset_used_with(|pool| {
        if pool == vk::DescriptorPool::from_raw(2) {
            Err(vk::Result::ERROR_DEVICE_LOST)
        } else {
            Ok(())
        }
    });
    assert!(matches!(
        first_reset,
        Err(VulkanError::Driver {
            operation: GfxOperation::RecordCommands,
            result: vk::Result::ERROR_DEVICE_LOST,
        })
    ));

    assert_eq!(
        reset_ok(&mut arena),
        vec![
            vk::DescriptorPool::from_raw(1),
            vk::DescriptorPool::from_raw(2),
        ]
    );
}
