// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]

use uvr_gfx_core::{GfxError, MemoryPropertyFlags, MemoryRole, MemoryTypeInfo, UploadRoute};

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

impl TilingClass {
    #[must_use]
    pub const fn from_is_linear(is_linear: bool) -> Self {
        if is_linear {
            Self::Linear
        } else {
            Self::NonLinear
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PoolKey {
    pub memory_type_index: u32,
    pub tiling: TilingClass,
    pub device_address: bool,
}

impl PoolKey {
    #[must_use]
    pub const fn new(
        memory_type_index: u32,
        tiling: TilingClass,
        device_address: bool,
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
    pub heap_size_bytes: u64,
    pub remaining_heap_budget: Option<u64>,
    pub dedicated_preferred: bool,
}

pub fn plan_slab_or_dedicated(input: SlabPlanInput) -> Result<SlabSizePlan, GfxError> {
    let raw_hard_cap = input.max_memory_allocation_size.min(input.heap_size_bytes);
    if input.dedicated_preferred {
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

    let raw_next = match input.last_slab_size {
        None => input
            .request_size
            .checked_next_power_of_two()
            .unwrap_or(hard_cap),
        Some(prev) => prev.saturating_mul(2),
    };
    let next_aligned = align_up(raw_next, input.atom_size).unwrap_or(hard_cap);
    let capped_slab = next_aligned
        .min(soft_cap.max(aligned_request))
        .max(aligned_request);

    let exceeds_half = match input.last_slab_size {
        Some(_) => aligned_request > capped_slab / 2,
        None => aligned_request > hard_cap / 2,
    };

    Ok(SlabSizePlan {
        candidate_size: if exceeds_half {
            aligned_request
        } else {
            capped_slab
        },
        aligned_request,
        hard_cap,
        use_dedicated: exceeds_half,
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

#[cfg(test)]
mod tests {
    use uvr_gfx_core::{GfxError, MemoryPropertyFlags, MemoryRole, MemoryTypeInfo, UploadRoute};

    use crate::memory_select::{
        PoolKey, SlabPlanInput, TilingClass, derive_upload_route, halve_slab_candidate,
        plan_slab_or_dedicated, select_memory_type,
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
            PoolKey::new(0, TilingClass::Linear, false, 1),
            PoolKey::new(0, TilingClass::NonLinear, false, 1)
        );
        assert_ne!(
            PoolKey::new(0, TilingClass::Linear, false, 4096),
            PoolKey::new(0, TilingClass::NonLinear, false, 4096)
        );
    }

    #[test]
    fn dedicated_buffer_uses_exact_requirements_size_while_slabs_round_to_atom_size() {
        let Ok(dedicated) = plan_slab_or_dedicated(SlabPlanInput {
            request_size: 5000,
            atom_size: 64,
            last_slab_size: None,
            max_memory_allocation_size: 1 << 30,
            heap_size_bytes: 1 << 30,
            remaining_heap_budget: Some(1 << 29),
            dedicated_preferred: true,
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
            heap_size_bytes: 1 << 30,
            remaining_heap_budget: Some(1 << 29),
            dedicated_preferred: false,
        }) else {
            panic!("slab plan must succeed");
        };
        assert!(!slab.use_dedicated);
        assert_eq!(slab.candidate_size % 64, 0);
        assert_eq!(slab.candidate_size, 4096);
    }

    #[test]
    fn geometric_slab_plan_doubles_caps_and_halves_on_fallback() {
        let Ok(first) = plan_slab_or_dedicated(SlabPlanInput {
            request_size: 3000,
            atom_size: 64,
            last_slab_size: None,
            max_memory_allocation_size: 1 << 30,
            heap_size_bytes: 1 << 30,
            remaining_heap_budget: Some(1 << 29),
            dedicated_preferred: false,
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
            heap_size_bytes: 1 << 30,
            remaining_heap_budget: Some(1 << 29),
            dedicated_preferred: false,
        }) else {
            panic!("second slab plan must succeed");
        };
        assert!(!second.use_dedicated);
        assert_eq!(second.candidate_size, 8192);

        let Ok(large) = plan_slab_or_dedicated(SlabPlanInput {
            request_size: 5000,
            atom_size: 64,
            last_slab_size: Some(4096),
            max_memory_allocation_size: 1 << 30,
            heap_size_bytes: 1 << 30,
            remaining_heap_budget: Some(1 << 29),
            dedicated_preferred: false,
        }) else {
            panic!("large plan must succeed");
        };
        assert!(large.use_dedicated);
        assert_eq!(large.candidate_size, 5056);

        assert_eq!(halve_slab_candidate(8192, 2048, 64), Some(4096));
        assert_eq!(halve_slab_candidate(4096, 2048, 64), Some(2048));
        assert_eq!(halve_slab_candidate(2048, 2048, 64), None);
    }
}
