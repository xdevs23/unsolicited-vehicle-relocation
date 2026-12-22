// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_gfx_core::{GfxError, MemoryPropertyFlags, MemoryRole, MemoryTypeInfo, UploadRoute};

use crate::memory_select::{
    PoolKey, SlabPlanInput, TilingClass, derive_upload_route, halve_slab_candidate,
    plan_slab_or_dedicated, select_memory_type, select_spillover_memory_type,
    spillover_headroom_bytes, usable_primary_heap_budget,
};

#[test]
fn discrete_gpu_prefers_pure_vram_for_gpu_only_and_host_cached_for_upload_skipping_rebar() {
    let types = [
        MemoryTypeInfo {
            type_index: 0,
            heap_index: 0,
            properties: MemoryPropertyFlags::DEVICE_LOCAL,
        },
        MemoryTypeInfo {
            type_index: 1,
            heap_index: 0,
            properties: MemoryPropertyFlags::DEVICE_LOCAL
                | MemoryPropertyFlags::HOST_VISIBLE
                | MemoryPropertyFlags::HOST_COHERENT,
        },
        MemoryTypeInfo {
            type_index: 2,
            heap_index: 1,
            properties: MemoryPropertyFlags::HOST_VISIBLE
                | MemoryPropertyFlags::HOST_COHERENT
                | MemoryPropertyFlags::HOST_CACHED,
        },
        MemoryTypeInfo {
            type_index: 3,
            heap_index: 0,
            properties: MemoryPropertyFlags::DEVICE_LOCAL | MemoryPropertyFlags::PROTECTED,
        },
    ];

    let Ok(gpu_type) = select_memory_type(&types, 0b1111, MemoryRole::GpuOnly) else {
        panic!("must select GpuOnly type");
    };
    assert_eq!(gpu_type.type_index, 0);
    assert_eq!(derive_upload_route(gpu_type), UploadRoute::StagedCopy);

    let Ok(upload_type) = select_memory_type(&types, 0b1111, MemoryRole::Upload) else {
        panic!("must select Upload type");
    };
    assert_eq!(upload_type.type_index, 2);
    assert_eq!(derive_upload_route(upload_type), UploadRoute::DirectWrite);

    let Ok(readback_type) = select_memory_type(&types, 0b1111, MemoryRole::Readback) else {
        panic!("must select Readback type");
    };
    assert_eq!(readback_type.type_index, 2);

    let Ok(dynamic_type) = select_memory_type(&types, 0b1111, MemoryRole::Dynamic) else {
        panic!("must select ReBAR Dynamic type");
    };
    assert_eq!(dynamic_type.type_index, 1);

    let Ok(dynamic_fallback) = select_memory_type(&types, 0b0101, MemoryRole::Dynamic) else {
        panic!("must fall back to host-visible type for Dynamic");
    };
    assert_eq!(dynamic_fallback.type_index, 2);

    assert_eq!(
        select_memory_type(&types, 0b1000, MemoryRole::GpuOnly),
        Err(GfxError::NoCompatibleMemoryType {
            role: MemoryRole::GpuOnly,
        })
    );
}

#[test]
fn uma_prefers_host_cached_for_upload_and_granularity_one_collapses_tiling_class() {
    let uma_types = [
        MemoryTypeInfo {
            type_index: 0,
            heap_index: 0,
            properties: MemoryPropertyFlags::DEVICE_LOCAL
                | MemoryPropertyFlags::HOST_VISIBLE
                | MemoryPropertyFlags::HOST_COHERENT,
        },
        MemoryTypeInfo {
            type_index: 1,
            heap_index: 0,
            properties: MemoryPropertyFlags::DEVICE_LOCAL
                | MemoryPropertyFlags::HOST_VISIBLE
                | MemoryPropertyFlags::HOST_COHERENT
                | MemoryPropertyFlags::HOST_CACHED,
        },
    ];

    let Ok(gpu_type) = select_memory_type(&uma_types, 0b11, MemoryRole::GpuOnly) else {
        panic!("must select UMA GpuOnly type");
    };
    assert_eq!(derive_upload_route(gpu_type), UploadRoute::DirectWrite);

    let Ok(upload_type) = select_memory_type(&uma_types, 0b11, MemoryRole::Upload) else {
        panic!("must select UMA Upload type");
    };
    assert_eq!(upload_type.type_index, 1);

    assert_eq!(
        PoolKey::new(0, TilingClass::Linear, false, true, 1),
        PoolKey::new(0, TilingClass::NonLinear, false, true, 1)
    );
    assert_ne!(
        PoolKey::new(0, TilingClass::Linear, false, true, 1),
        PoolKey::new(0, TilingClass::NonLinear, false, false, 1)
    );
    assert_ne!(
        PoolKey::new(0, TilingClass::Linear, false, true, 4096),
        PoolKey::new(0, TilingClass::NonLinear, false, true, 4096)
    );
}

#[test]
fn dedicated_buffer_uses_exact_requirements_size_while_slabs_round_to_atom_size() {
    let Ok(dedicated) = plan_slab_or_dedicated(SlabPlanInput {
        request_size: 5000,
        atom_size: 64,
        last_slab_size: None,
        max_memory_allocation_size: 1 << 30,
        max_memory_allocation_count: 4096,
        heap_size_bytes: 1 << 30,
        remaining_heap_budget: Some(1 << 29),
        dedicated_required: true,
    }) else {
        panic!("dedicated plan must succeed");
    };
    assert!(dedicated.use_dedicated);
    assert_eq!(dedicated.candidate_size, 5000);

    let Ok(slab) = plan_slab_or_dedicated(SlabPlanInput {
        request_size: 3000,
        atom_size: 64,
        last_slab_size: None,
        max_memory_allocation_size: 1 << 30,
        max_memory_allocation_count: 4096,
        heap_size_bytes: 1 << 30,
        remaining_heap_budget: Some(1 << 29),
        dedicated_required: false,
    }) else {
        panic!("slab plan must succeed");
    };
    assert!(!slab.use_dedicated);
    assert_eq!(slab.candidate_size % 64, 0);
    assert_eq!(slab.candidate_size, 4096);
}

#[test]
fn geometric_slab_plan_grows_past_small_initial_slab_caps_at_heap_share_and_uses_dedicated_for_huge()
 {
    let Ok(first) = plan_slab_or_dedicated(SlabPlanInput {
        request_size: 3000,
        atom_size: 64,
        last_slab_size: None,
        max_memory_allocation_size: 1 << 30,
        max_memory_allocation_count: 4096,
        heap_size_bytes: 1 << 30,
        remaining_heap_budget: Some(1 << 29),
        dedicated_required: false,
    }) else {
        panic!("first slab plan must succeed");
    };
    assert!(!first.use_dedicated);
    assert_eq!(first.candidate_size, 4096);

    let Ok(second) = plan_slab_or_dedicated(SlabPlanInput {
        request_size: 2048,
        atom_size: 64,
        last_slab_size: Some(4096),
        max_memory_allocation_size: 1 << 30,
        max_memory_allocation_count: 4096,
        heap_size_bytes: 1 << 30,
        remaining_heap_budget: Some(1 << 29),
        dedicated_required: false,
    }) else {
        panic!("second slab plan must succeed");
    };
    assert!(!second.use_dedicated);
    assert_eq!(second.candidate_size, 8192);

    let Ok(grew) = plan_slab_or_dedicated(SlabPlanInput {
        request_size: 5000,
        atom_size: 64,
        last_slab_size: Some(4096),
        max_memory_allocation_size: 1 << 30,
        max_memory_allocation_count: 4096,
        heap_size_bytes: 1 << 30,
        remaining_heap_budget: Some(1 << 29),
        dedicated_required: false,
    }) else {
        panic!("larger request after small slab must grow slab pool");
    };
    assert!(!grew.use_dedicated);
    assert_eq!(grew.candidate_size, 16_384);

    let Ok(capped) = plan_slab_or_dedicated(SlabPlanInput {
        request_size: 4 << 20,
        atom_size: 64,
        last_slab_size: Some(64 << 20),
        max_memory_allocation_size: 1 << 30,
        max_memory_allocation_count: 4096,
        heap_size_bytes: 1 << 30,
        remaining_heap_budget: Some(1 << 29),
        dedicated_required: false,
    }) else {
        panic!("slab growth must cap at heap share");
    };
    assert!(!capped.use_dedicated);
    assert_eq!(capped.candidate_size, 64 << 20);

    let Ok(huge) = plan_slab_or_dedicated(SlabPlanInput {
        request_size: 40 << 20,
        atom_size: 64,
        last_slab_size: Some(4096),
        max_memory_allocation_size: 1 << 30,
        max_memory_allocation_count: 4096,
        heap_size_bytes: 1 << 30,
        remaining_heap_budget: Some(1 << 29),
        dedicated_required: false,
    }) else {
        panic!("huge request must succeed as dedicated");
    };
    assert!(huge.use_dedicated);
    assert_eq!(huge.candidate_size, 40 << 20);

    assert_eq!(halve_slab_candidate(8192, 2048, 64), Some(4096));
    assert_eq!(halve_slab_candidate(4096, 2048, 64), Some(2048));
    assert_eq!(halve_slab_candidate(2048, 2048, 64), None);
}

#[test]
fn small_heap_suballocates_medium_request_in_slab_instead_of_dedicated() {
    let Ok(plan) = plan_slab_or_dedicated(SlabPlanInput {
        request_size: 16 << 20,
        atom_size: 4096,
        last_slab_size: None,
        max_memory_allocation_size: 256 << 20,
        max_memory_allocation_count: 4096,
        heap_size_bytes: 256 << 20,
        remaining_heap_budget: Some(256 << 20),
        dedicated_required: false,
    }) else {
        panic!("16 MiB request on 256 MiB heap must succeed");
    };
    assert!(!plan.use_dedicated);
    assert_eq!(plan.candidate_size, 16 << 20);

    let Ok(grown) = plan_slab_or_dedicated(SlabPlanInput {
        request_size: 16 << 20,
        atom_size: 4096,
        last_slab_size: Some(16 << 20),
        max_memory_allocation_size: 256 << 20,
        max_memory_allocation_count: 4096,
        heap_size_bytes: 256 << 20,
        remaining_heap_budget: Some(256 << 20),
        dedicated_required: false,
    }) else {
        panic!("subsequent 16 MiB slab growth on 256 MiB heap must succeed");
    };
    assert!(!grown.use_dedicated);
    assert_eq!(grown.candidate_size, 32 << 20);

    let Ok(oversized) = plan_slab_or_dedicated(SlabPlanInput {
        request_size: 40 << 20,
        atom_size: 4096,
        last_slab_size: Some(16 << 20),
        max_memory_allocation_size: 256 << 20,
        max_memory_allocation_count: 4096,
        heap_size_bytes: 256 << 20,
        remaining_heap_budget: Some(256 << 20),
        dedicated_required: false,
    }) else {
        panic!("oversized request on 256 MiB heap must succeed as dedicated");
    };
    assert!(oversized.use_dedicated);
    assert_eq!(oversized.candidate_size, 40 << 20);
}

#[test]
fn spillover_selects_alternate_heap_for_gpu_only_and_dynamic_and_skips_single_heap() {
    let discrete_types = [
        MemoryTypeInfo {
            type_index: 0,
            heap_index: 0,
            properties: MemoryPropertyFlags::DEVICE_LOCAL,
        },
        MemoryTypeInfo {
            type_index: 1,
            heap_index: 0,
            properties: MemoryPropertyFlags::DEVICE_LOCAL
                | MemoryPropertyFlags::HOST_VISIBLE
                | MemoryPropertyFlags::HOST_COHERENT,
        },
        MemoryTypeInfo {
            type_index: 2,
            heap_index: 1,
            properties: MemoryPropertyFlags::HOST_VISIBLE
                | MemoryPropertyFlags::HOST_COHERENT
                | MemoryPropertyFlags::HOST_CACHED,
        },
    ];

    let gpu_spill = select_spillover_memory_type(&discrete_types, 0b111, MemoryRole::GpuOnly, 0);
    assert_eq!(
        gpu_spill.map(|t| (t.type_index, t.heap_index)),
        Some((2, 1))
    );

    let dyn_spill = select_spillover_memory_type(&discrete_types, 0b111, MemoryRole::Dynamic, 0);
    assert_eq!(
        dyn_spill.map(|t| (t.type_index, t.heap_index)),
        Some((2, 1))
    );

    assert_eq!(
        select_spillover_memory_type(&discrete_types, 0b111, MemoryRole::Upload, 0),
        None
    );
    assert_eq!(
        select_spillover_memory_type(&discrete_types, 0b111, MemoryRole::Readback, 0),
        None
    );
    assert_eq!(
        select_spillover_memory_type(&discrete_types, 0b011, MemoryRole::GpuOnly, 0),
        None
    );
}

#[test]
fn spillover_headroom_reserves_eighth_of_device_local_heap_only_when_spillover_exists() {
    let heaps = [
        uvr_gfx_core::MemoryHeapInfo {
            heap_index: 0,
            size_bytes: 8 << 30,
            device_local: true,
        },
        uvr_gfx_core::MemoryHeapInfo {
            heap_index: 1,
            size_bytes: 64 << 30,
            device_local: false,
        },
    ];
    assert_eq!(spillover_headroom_bytes(&heaps, 0), 1 << 30);
    assert_eq!(spillover_headroom_bytes(&heaps, 1), 0);
    assert_eq!(
        usable_primary_heap_budget(Some(2 << 30), &heaps, 0, true),
        Some(1 << 30)
    );
    assert_eq!(
        usable_primary_heap_budget(Some(512 << 20), &heaps, 0, true),
        Some(0)
    );
    assert_eq!(
        usable_primary_heap_budget(Some(512 << 20), &heaps, 0, false),
        Some(512 << 20)
    );
    assert_eq!(
        usable_primary_heap_budget(Some(512 << 20), &heaps, 1, true),
        Some(512 << 20)
    );
    assert_eq!(usable_primary_heap_budget(None, &heaps, 0, true), None);
}
