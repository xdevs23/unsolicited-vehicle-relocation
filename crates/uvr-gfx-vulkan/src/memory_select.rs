// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_gfx_core::{
    GfxError, MemoryHeapInfo, MemoryPropertyFlags, MemoryRole, MemoryTypeInfo, UploadRoute,
};

const SMALL_HEAP_SLAB_CAP_FLOOR: u64 = 64 * 1024 * 1024;

#[must_use]
pub const fn align_up(value: u64, align: u64) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(added) => Some(added & !mask),
        None => None,
    }
}

#[must_use]
pub const fn align_down(value: u64, align: u64) -> u64 {
    if align == 0 || !align.is_power_of_two() {
        return value;
    }
    value & !(align - 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TilingClass {
    Linear,
    NonLinear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PoolKey {
    pub memory_type_index: u32,
    pub tiling: TilingClass,
    pub device_address: bool,
    pub mapped: bool,
}

impl PoolKey {
    #[must_use]
    pub const fn new(
        memory_type_index: u32,
        tiling: TilingClass,
        device_address: bool,
        mapped: bool,
        buffer_image_granularity: u64,
    ) -> Self {
        let normalized_tiling = if buffer_image_granularity <= 1 {
            TilingClass::Linear
        } else {
            tiling
        };
        Self {
            memory_type_index,
            tiling: normalized_tiling,
            device_address,
            mapped,
        }
    }
}

pub fn select_memory_type(
    types: &[MemoryTypeInfo],
    type_bits: u32,
    role: MemoryRole,
) -> Result<MemoryTypeInfo, GfxError> {
    let excluded = MemoryPropertyFlags::PROTECTED | MemoryPropertyFlags::LAZILY_ALLOCATED;
    let tiers: &[(MemoryPropertyFlags, MemoryPropertyFlags)] = match role {
        MemoryRole::GpuOnly => &[
            (
                MemoryPropertyFlags::DEVICE_LOCAL,
                MemoryPropertyFlags::HOST_VISIBLE,
            ),
            (
                MemoryPropertyFlags::DEVICE_LOCAL,
                MemoryPropertyFlags::empty(),
            ),
        ],
        MemoryRole::Upload => &[
            (
                MemoryPropertyFlags::HOST_VISIBLE
                    | MemoryPropertyFlags::HOST_COHERENT
                    | MemoryPropertyFlags::HOST_CACHED,
                MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_CACHED,
                MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE,
                MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE
                    | MemoryPropertyFlags::HOST_COHERENT
                    | MemoryPropertyFlags::HOST_CACHED,
                MemoryPropertyFlags::empty(),
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_CACHED,
                MemoryPropertyFlags::empty(),
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE,
                MemoryPropertyFlags::empty(),
            ),
        ],
        MemoryRole::Readback => &[
            (
                MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_CACHED,
                MemoryPropertyFlags::empty(),
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE,
                MemoryPropertyFlags::empty(),
            ),
        ],
        MemoryRole::Dynamic => &[
            (
                MemoryPropertyFlags::DEVICE_LOCAL
                    | MemoryPropertyFlags::HOST_VISIBLE
                    | MemoryPropertyFlags::HOST_COHERENT,
                MemoryPropertyFlags::empty(),
            ),
            (
                MemoryPropertyFlags::DEVICE_LOCAL | MemoryPropertyFlags::HOST_VISIBLE,
                MemoryPropertyFlags::empty(),
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE
                    | MemoryPropertyFlags::HOST_COHERENT
                    | MemoryPropertyFlags::HOST_CACHED,
                MemoryPropertyFlags::empty(),
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_CACHED,
                MemoryPropertyFlags::empty(),
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE,
                MemoryPropertyFlags::empty(),
            ),
        ],
    };

    for &(required, forbidden) in tiers {
        for &mem_type in types {
            if mem_type.type_index >= u32::BITS {
                continue;
            }
            if (type_bits & (1u32 << mem_type.type_index)) == 0 {
                continue;
            }
            if mem_type.properties.intersects(excluded) {
                continue;
            }
            if mem_type.properties.contains(required) && !mem_type.properties.intersects(forbidden)
            {
                return Ok(mem_type);
            }
        }
    }

    Err(GfxError::NoCompatibleMemoryType { role })
}

#[must_use]
pub fn select_spillover_memory_type(
    types: &[MemoryTypeInfo],
    type_bits: u32,
    role: MemoryRole,
    exhausted_heap: u32,
) -> Option<MemoryTypeInfo> {
    let excluded = MemoryPropertyFlags::PROTECTED | MemoryPropertyFlags::LAZILY_ALLOCATED;
    let tiers: &[(MemoryPropertyFlags, MemoryPropertyFlags)] = match role {
        MemoryRole::GpuOnly => &[
            (
                MemoryPropertyFlags::empty(),
                MemoryPropertyFlags::HOST_VISIBLE,
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT,
                MemoryPropertyFlags::empty(),
            ),
            (MemoryPropertyFlags::empty(), MemoryPropertyFlags::empty()),
        ],
        MemoryRole::Dynamic => &[
            (
                MemoryPropertyFlags::HOST_VISIBLE
                    | MemoryPropertyFlags::HOST_COHERENT
                    | MemoryPropertyFlags::HOST_CACHED,
                MemoryPropertyFlags::empty(),
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_CACHED,
                MemoryPropertyFlags::empty(),
            ),
            (
                MemoryPropertyFlags::HOST_VISIBLE,
                MemoryPropertyFlags::empty(),
            ),
        ],
        MemoryRole::Upload | MemoryRole::Readback => return None,
    };

    for &(required, forbidden) in tiers {
        for &mem_type in types {
            if mem_type.heap_index == exhausted_heap || mem_type.type_index >= u32::BITS {
                continue;
            }
            if (type_bits & (1u32 << mem_type.type_index)) == 0 {
                continue;
            }
            if mem_type.properties.intersects(excluded) {
                continue;
            }
            if mem_type.properties.contains(required) && !mem_type.properties.intersects(forbidden)
            {
                return Some(mem_type);
            }
        }
    }
    None
}

#[must_use]
pub fn spillover_headroom_bytes(heaps: &[MemoryHeapInfo], heap_index: u32) -> u64 {
    heaps
        .iter()
        .find(|h| h.heap_index == heap_index && h.device_local)
        .map_or(0, |h| h.size_bytes / 8)
}

#[must_use]
pub fn usable_primary_heap_budget(
    remaining_budget: Option<u64>,
    heaps: &[MemoryHeapInfo],
    heap_index: u32,
    has_spillover: bool,
) -> Option<u64> {
    let rem = remaining_budget?;
    if !has_spillover {
        return Some(rem);
    }
    Some(rem.saturating_sub(spillover_headroom_bytes(heaps, heap_index)))
}

#[must_use]
pub const fn derive_upload_route(mem_type: MemoryTypeInfo) -> UploadRoute {
    if mem_type
        .properties
        .contains(MemoryPropertyFlags::HOST_VISIBLE)
    {
        UploadRoute::DirectWrite
    } else {
        UploadRoute::StagedCopy
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabSizePlan {
    pub candidate_size: u64,
    pub aligned_request: u64,
    pub hard_cap: u64,
    pub use_dedicated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabPlanInput {
    pub request_size: u64,
    pub atom_size: u64,
    pub last_slab_size: Option<u64>,
    pub max_memory_allocation_size: u64,
    pub max_memory_allocation_count: u32,
    pub heap_size_bytes: u64,
    pub remaining_heap_budget: Option<u64>,
    pub dedicated_required: bool,
}

pub fn plan_slab_or_dedicated(input: SlabPlanInput) -> Result<SlabSizePlan, GfxError> {
    let raw_hard_cap = input.max_memory_allocation_size.min(input.heap_size_bytes);
    if input.dedicated_required {
        if input.request_size > raw_hard_cap {
            return Err(GfxError::OutOfDeviceMemory {
                requested_bytes: input.request_size,
                available_bytes: input.remaining_heap_budget.map(|rem| rem.min(raw_hard_cap)),
            });
        }
        return Ok(SlabSizePlan {
            candidate_size: input.request_size,
            aligned_request: input.request_size,
            hard_cap: raw_hard_cap,
            use_dedicated: true,
        });
    }

    let aligned_request =
        align_up(input.request_size, input.atom_size).ok_or(GfxError::OutOfDeviceMemory {
            requested_bytes: input.request_size,
            available_bytes: input.remaining_heap_budget,
        })?;

    let hard_cap = align_down(raw_hard_cap, input.atom_size);
    if aligned_request > hard_cap {
        if input.request_size <= raw_hard_cap {
            return Ok(SlabSizePlan {
                candidate_size: input.request_size,
                aligned_request: input.request_size,
                hard_cap: raw_hard_cap,
                use_dedicated: true,
            });
        }
        return Err(GfxError::OutOfDeviceMemory {
            requested_bytes: aligned_request,
            available_bytes: input.remaining_heap_budget.map(|rem| rem.min(hard_cap)),
        });
    }

    let soft_cap = input.remaining_heap_budget.map_or(hard_cap, |rem| {
        align_down(rem, input.atom_size).min(hard_cap)
    });
    let target_slabs = u64::from(input.max_memory_allocation_count / 16).max(16);
    let heap_share = align_down(input.heap_size_bytes / target_slabs, input.atom_size);
    let small_heap_share =
        align_down(input.heap_size_bytes / 4, input.atom_size).min(SMALL_HEAP_SLAB_CAP_FLOOR);
    let target_heap_cap = heap_share.max(small_heap_share);
    let slab_cap = if target_heap_cap >= input.atom_size {
        soft_cap.min(target_heap_cap)
    } else {
        soft_cap
    };

    if aligned_request > slab_cap / 2 {
        return Ok(SlabSizePlan {
            candidate_size: aligned_request,
            aligned_request,
            hard_cap,
            use_dedicated: true,
        });
    }

    let min_for_request = aligned_request
        .saturating_mul(2)
        .checked_next_power_of_two()
        .unwrap_or(slab_cap);
    let raw_next = match input.last_slab_size {
        None => input
            .request_size
            .checked_next_power_of_two()
            .unwrap_or(slab_cap),
        Some(prev) => prev.saturating_mul(2).max(min_for_request),
    };
    let next_aligned = align_up(raw_next, input.atom_size).unwrap_or(slab_cap);
    let capped_slab = next_aligned.min(slab_cap).max(aligned_request);

    Ok(SlabSizePlan {
        candidate_size: capped_slab,
        aligned_request,
        hard_cap,
        use_dedicated: false,
    })
}

#[must_use]
pub fn halve_slab_candidate(current: u64, aligned_request: u64, atom_size: u64) -> Option<u64> {
    if current <= aligned_request {
        return None;
    }
    let halved = align_up(current / 2, atom_size)
        .unwrap_or(aligned_request)
        .max(aligned_request);
    (halved < current).then_some(halved)
}
