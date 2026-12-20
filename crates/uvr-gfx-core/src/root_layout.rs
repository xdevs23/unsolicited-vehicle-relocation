// SPDX-License-Identifier: MIT

use crate::pipeline::PipelineStageMask;

pub const SAMPLER_HEAP_DESCRIPTOR_SET: u32 = 4;
pub const SAMPLER_HEAP_BINDING: u32 = 0;
pub const D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE: u32 = 2048;
pub const D3D12_MAX_ROOT_COST: u32 = 64;
pub const RESOURCE_HEAP_FALLBACK_LANES: u32 = 27;
pub const DESCRIPTOR_BINDING_PARAM_STRIDE: u32 = D3D12_MAX_ROOT_COST + RESOURCE_HEAP_FALLBACK_LANES;

#[must_use]
pub const fn resource_heap_fallback_binding_in_group(sgpr_quad: u32, group: u32) -> Option<u32> {
    if sgpr_quad >= RESOURCE_HEAP_FALLBACK_LANES {
        return None;
    }
    let Some(base) = group.checked_mul(DESCRIPTOR_BINDING_PARAM_STRIDE) else {
        return None;
    };
    base.checked_add(D3D12_MAX_ROOT_COST + sgpr_quad)
}

#[must_use]
pub const fn resource_heap_fallback_binding(sgpr_quad: u32) -> Option<u32> {
    resource_heap_fallback_binding_in_group(sgpr_quad, 0)
}

#[must_use]
pub const fn decode_resource_binding(binding: u32) -> Option<(u32, u32)> {
    let lane = binding % DESCRIPTOR_BINDING_PARAM_STRIDE;
    if lane >= D3D12_MAX_ROOT_COST {
        return None;
    }
    Some((lane, binding / DESCRIPTOR_BINDING_PARAM_STRIDE))
}

#[must_use]
pub const fn sampler_heap_stage_mask(mesh_shaders: bool) -> PipelineStageMask {
    let base = PipelineStageMask::ALL_GRAPHICS.union(PipelineStageMask::COMPUTE);
    if mesh_shaders {
        base.union(PipelineStageMask::TASK)
            .union(PipelineStageMask::MESH)
    } else {
        base
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootArgumentKind {
    DescriptorTable {
        num_descriptors: Option<u32>,
        is_sampler: bool,
    },
    RootConstants {
        num_32bit_values: u32,
    },
    RootCbv,
    RootSrv,
    RootUav,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct RootArgumentLayout {
    parameters: Vec<RootArgumentKind>,
    static_sampler_slot_end: u32,
}

impl RootArgumentLayout {
    #[must_use]
    pub const fn new(parameters: Vec<RootArgumentKind>) -> Self {
        Self {
            parameters,
            static_sampler_slot_end: 0,
        }
    }

    #[must_use]
    pub const fn with_static_sampler_slot_end(mut self, static_sampler_slot_end: u32) -> Self {
        self.static_sampler_slot_end = static_sampler_slot_end;
        self
    }

    #[must_use]
    pub const fn static_sampler_slot_end(&self) -> u32 {
        self.static_sampler_slot_end
    }

    #[must_use]
    pub fn parameters(&self) -> &[RootArgumentKind] {
        &self.parameters
    }

    #[must_use]
    pub fn constant_count(&self, parameter: u32) -> Option<u32> {
        let idx = usize::try_from(parameter).ok()?;
        match *self.parameters.get(idx)? {
            RootArgumentKind::RootConstants { num_32bit_values } => Some(num_32bit_values),
            _ => None,
        }
    }

    #[must_use]
    pub fn push_offset_dwords(&self, parameter: u32) -> Option<u32> {
        let idx = usize::try_from(parameter).ok()?;
        if !matches!(
            self.parameters.get(idx),
            Some(RootArgumentKind::RootConstants { .. })
        ) {
            return None;
        }
        let mut offset = 0u32;
        for kind in &self.parameters[..idx] {
            if let RootArgumentKind::RootConstants { num_32bit_values } = *kind {
                offset = offset.checked_add(num_32bit_values)?;
            }
        }
        Some(offset)
    }

    #[must_use]
    pub fn resolve_push_dword(&self, parameter: u32, dword: u32) -> Option<u32> {
        let count = self.constant_count(parameter)?;
        if dword >= count {
            return None;
        }
        self.push_offset_dwords(parameter)?.checked_add(dword)
    }

    #[must_use]
    pub fn total_push_constant_dwords(&self) -> Option<u32> {
        self.parameters
            .iter()
            .try_fold(0u32, |acc, kind| match *kind {
                RootArgumentKind::RootConstants { num_32bit_values } => {
                    acc.checked_add(num_32bit_values)
                }
                _ => Some(acc),
            })
    }

    #[must_use]
    pub fn table_binding(&self, parameter: u32, slot: u32) -> Option<u32> {
        if parameter >= D3D12_MAX_ROOT_COST {
            return None;
        }
        let idx = usize::try_from(parameter).ok()?;
        let RootArgumentKind::DescriptorTable { is_sampler, .. } = *self.parameters.get(idx)?
        else {
            return None;
        };
        let encoded = slot
            .checked_mul(DESCRIPTOR_BINDING_PARAM_STRIDE)?
            .checked_add(parameter)?;
        if is_sampler {
            self.static_sampler_slot_end.checked_add(encoded)
        } else {
            Some(encoded)
        }
    }

    #[must_use]
    pub fn table_is_sampler(&self, parameter: u32) -> Option<bool> {
        if parameter >= D3D12_MAX_ROOT_COST {
            return None;
        }
        let idx = usize::try_from(parameter).ok()?;
        match *self.parameters.get(idx)? {
            RootArgumentKind::DescriptorTable { is_sampler, .. } => Some(is_sampler),
            _ => None,
        }
    }

    #[must_use]
    pub fn table_slot_count(&self, parameter: u32) -> Option<Option<u32>> {
        if parameter >= D3D12_MAX_ROOT_COST {
            return None;
        }
        let idx = usize::try_from(parameter).ok()?;
        match *self.parameters.get(idx)? {
            RootArgumentKind::DescriptorTable {
                num_descriptors, ..
            } => Some(num_descriptors),
            _ => None,
        }
    }

    #[must_use]
    pub fn root_descriptor_binding(&self, parameter: u32) -> Option<u32> {
        if parameter >= D3D12_MAX_ROOT_COST {
            return None;
        }
        let idx = usize::try_from(parameter).ok()?;
        match *self.parameters.get(idx)? {
            RootArgumentKind::RootCbv | RootArgumentKind::RootSrv | RootArgumentKind::RootUav => {
                Some(parameter)
            }
            _ => None,
        }
    }

    #[must_use]
    pub const fn decode_sampler_binding(&self, binding: u32) -> Option<(u32, u32)> {
        match binding.checked_sub(self.static_sampler_slot_end) {
            Some(encoded) => decode_resource_binding(encoded),
            None => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        D3D12_MAX_ROOT_COST, DESCRIPTOR_BINDING_PARAM_STRIDE, RESOURCE_HEAP_FALLBACK_LANES,
        RootArgumentKind, RootArgumentLayout, decode_resource_binding,
        resource_heap_fallback_binding, resource_heap_fallback_binding_in_group,
        sampler_heap_stage_mask,
    };
    use crate::pipeline::PipelineStageMask;

    const STRIDE: u32 = DESCRIPTOR_BINDING_PARAM_STRIDE;

    #[test]
    fn sampler_heap_stage_mask_includes_task_and_mesh_only_when_enabled() {
        let base = PipelineStageMask::ALL_GRAPHICS | PipelineStageMask::COMPUTE;
        assert_eq!(sampler_heap_stage_mask(false), base);
        assert_eq!(
            sampler_heap_stage_mask(true),
            base | PipelineStageMask::TASK | PipelineStageMask::MESH
        );
    }

    #[test]
    fn root_argument_layout_computes_counts_and_push_offsets() {
        let empty = RootArgumentLayout::default();
        assert_eq!(empty.parameters(), &[]);
        assert_eq!(empty.constant_count(0), None);
        assert_eq!(empty.push_offset_dwords(0), None);
        assert_eq!(empty.resolve_push_dword(0, 0), None);
        assert_eq!(empty.total_push_constant_dwords(), Some(0));

        let layout = RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(4),
                is_sampler: false,
            },
            RootArgumentKind::RootConstants {
                num_32bit_values: 2,
            },
            RootArgumentKind::RootCbv,
            RootArgumentKind::RootConstants {
                num_32bit_values: 4,
            },
            RootArgumentKind::RootSrv,
            RootArgumentKind::RootUav,
        ]);
        assert_eq!(layout.parameters().len(), 6);
        assert_eq!(layout.constant_count(0), None);
        assert_eq!(layout.constant_count(1), Some(2));
        assert_eq!(layout.constant_count(2), None);
        assert_eq!(layout.constant_count(3), Some(4));
        assert_eq!(layout.constant_count(6), None);
        assert_eq!(layout.push_offset_dwords(0), None);
        assert_eq!(layout.push_offset_dwords(1), Some(0));
        assert_eq!(layout.push_offset_dwords(2), None);
        assert_eq!(layout.push_offset_dwords(3), Some(2));
        assert_eq!(layout.resolve_push_dword(1, 0), Some(0));
        assert_eq!(layout.resolve_push_dword(1, 1), Some(1));
        assert_eq!(layout.resolve_push_dword(1, 2), None);
        assert_eq!(layout.resolve_push_dword(3, 3), Some(5));
        assert_eq!(layout.resolve_push_dword(3, 4), None);
        assert_eq!(layout.total_push_constant_dwords(), Some(6));
    }

    #[test]
    fn push_offset_and_total_return_none_on_overflow() {
        let layout = RootArgumentLayout::new(vec![
            RootArgumentKind::RootConstants {
                num_32bit_values: u32::MAX,
            },
            RootArgumentKind::RootConstants {
                num_32bit_values: 1,
            },
            RootArgumentKind::RootConstants {
                num_32bit_values: 2,
            },
        ]);
        assert_eq!(layout.push_offset_dwords(0), Some(0));
        assert_eq!(layout.push_offset_dwords(1), Some(u32::MAX));
        assert_eq!(layout.push_offset_dwords(2), None);
        assert_eq!(layout.resolve_push_dword(1, 0), Some(u32::MAX));
        assert_eq!(layout.resolve_push_dword(2, 0), None);
        assert_eq!(layout.total_push_constant_dwords(), None);
    }

    #[test]
    fn interleaved_table_and_root_descriptor_bindings_are_disjoint_and_invertible() {
        let layout = RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(1),
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(6),
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(4),
                is_sampler: true,
            },
            RootArgumentKind::RootConstants {
                num_32bit_values: 8,
            },
            RootArgumentKind::RootCbv,
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(2),
                is_sampler: true,
            },
            RootArgumentKind::RootSrv,
            RootArgumentKind::RootUav,
        ]);

        assert_eq!(layout.table_is_sampler(0), Some(false));
        assert_eq!(layout.table_is_sampler(2), Some(true));
        assert_eq!(layout.table_is_sampler(3), None);
        assert_eq!(layout.table_is_sampler(4), None);
        assert_eq!(layout.table_slot_count(0), Some(Some(1)));
        assert_eq!(layout.table_slot_count(1), Some(Some(6)));
        assert_eq!(layout.table_slot_count(4), None);

        assert_eq!(layout.table_binding(0, 0), Some(0));
        assert_eq!(layout.table_binding(0, 2), Some(2 * STRIDE));
        assert_eq!(layout.table_binding(0, 86), Some(86 * STRIDE));
        assert_eq!(decode_resource_binding(86 * STRIDE), Some((0, 86)));

        assert_eq!(layout.table_binding(1, 0), Some(1));
        assert_eq!(layout.table_binding(1, 5), Some(5 * STRIDE + 1));
        assert_eq!(decode_resource_binding(5 * STRIDE + 1), Some((1, 5)));

        assert_eq!(layout.table_binding(2, 0), Some(2));
        assert_eq!(layout.table_binding(2, 3), Some(3 * STRIDE + 2));
        assert_eq!(layout.table_binding(5, 0), Some(5));
        assert_eq!(layout.table_binding(5, 1), Some(STRIDE + 5));

        assert_eq!(layout.root_descriptor_binding(0), None);
        assert_eq!(layout.root_descriptor_binding(3), None);
        assert_eq!(layout.root_descriptor_binding(4), Some(4));
        assert_eq!(layout.root_descriptor_binding(6), Some(6));
        assert_eq!(layout.root_descriptor_binding(7), Some(7));
        assert_eq!(decode_resource_binding(4), Some((4, 0)));

        assert_eq!(resource_heap_fallback_binding(0), Some(D3D12_MAX_ROOT_COST));
        assert_eq!(
            resource_heap_fallback_binding(RESOURCE_HEAP_FALLBACK_LANES - 1),
            Some(STRIDE - 1)
        );
        assert_eq!(
            resource_heap_fallback_binding(RESOURCE_HEAP_FALLBACK_LANES),
            None
        );
        assert_eq!(
            resource_heap_fallback_binding_in_group(0, 1),
            Some(STRIDE + D3D12_MAX_ROOT_COST)
        );
        let last_grouped =
            resource_heap_fallback_binding_in_group(RESOURCE_HEAP_FALLBACK_LANES - 1, 14);
        assert_eq!(last_grouped, Some(15 * STRIDE - 1));
        assert_eq!(last_grouped.and_then(decode_resource_binding), None);
        assert_eq!(
            resource_heap_fallback_binding_in_group(RESOURCE_HEAP_FALLBACK_LANES, 1),
            None
        );
        assert_eq!(resource_heap_fallback_binding_in_group(0, u32::MAX), None);
        assert_eq!(decode_resource_binding(D3D12_MAX_ROOT_COST), None);
        assert_eq!(decode_resource_binding(STRIDE - 1), None);
        assert_eq!(decode_resource_binding(STRIDE + D3D12_MAX_ROOT_COST), None);
    }

    #[test]
    fn multiple_unbounded_tables_are_disjoint_and_root_cost_and_overflow_are_rejected() {
        let multi_unbounded = RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: true,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: true,
            },
        ]);

        assert_eq!(multi_unbounded.table_binding(0, 0), Some(0));
        assert_eq!(multi_unbounded.table_binding(1, 0), Some(1));
        assert_eq!(multi_unbounded.table_binding(0, 100), Some(100 * STRIDE));
        assert_eq!(
            multi_unbounded.table_binding(1, 100),
            Some(100 * STRIDE + 1)
        );
        assert_eq!(multi_unbounded.table_binding(2, 0), Some(2));
        assert_eq!(multi_unbounded.table_binding(3, 0), Some(3));
        assert_eq!(multi_unbounded.table_binding(2, 10), Some(10 * STRIDE + 2));
        assert_eq!(multi_unbounded.table_binding(3, 10), Some(10 * STRIDE + 3));
        assert_eq!(
            multi_unbounded.table_binding(0, (u32::MAX / STRIDE) + 1),
            None
        );

        let mut oversized = vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(1),
                is_sampler: false,
            };
            usize::try_from(D3D12_MAX_ROOT_COST).unwrap_or(64)
        ];
        oversized.push(RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: false,
        });
        oversized.push(RootArgumentKind::RootCbv);
        let oversized_layout = RootArgumentLayout::new(oversized);
        assert_eq!(
            oversized_layout.table_binding(D3D12_MAX_ROOT_COST - 1, 0),
            Some(D3D12_MAX_ROOT_COST - 1)
        );
        assert_eq!(oversized_layout.table_binding(D3D12_MAX_ROOT_COST, 0), None);
        assert_eq!(oversized_layout.table_is_sampler(D3D12_MAX_ROOT_COST), None);
        assert_eq!(oversized_layout.table_slot_count(D3D12_MAX_ROOT_COST), None);
        assert_eq!(
            oversized_layout.root_descriptor_binding(D3D12_MAX_ROOT_COST + 1),
            None
        );
    }

    #[test]
    fn static_sampler_slot_end_offsets_sampler_tables_and_round_trips_decoding() {
        let layout = RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(4),
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(2),
                is_sampler: true,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: true,
            },
        ])
        .with_static_sampler_slot_end(6);

        assert_eq!(layout.static_sampler_slot_end(), 6);
        assert_eq!(layout.table_binding(0, 0), Some(0));
        assert_eq!(layout.table_binding(0, 3), Some(3 * STRIDE));
        assert_eq!(layout.table_binding(1, 0), Some(7));
        assert_eq!(layout.table_binding(1, 1), Some(6 + STRIDE + 1));
        assert_eq!(layout.table_binding(1, 2), Some(6 + 2 * STRIDE + 1));
        assert_eq!(layout.table_binding(2, 0), Some(8));
        assert_eq!(layout.decode_sampler_binding(5), None);
        assert_eq!(layout.decode_sampler_binding(7), Some((1, 0)));
        assert_eq!(
            layout.decode_sampler_binding(6 + 2 * STRIDE + 1),
            Some((1, 2))
        );
        assert_eq!(layout.decode_sampler_binding(8), Some((2, 0)));
        assert_eq!(layout.decode_sampler_binding(6 + D3D12_MAX_ROOT_COST), None);

        let overflow = RootArgumentLayout::new(vec![RootArgumentKind::DescriptorTable {
            num_descriptors: Some(1),
            is_sampler: true,
        }])
        .with_static_sampler_slot_end(u32::MAX);
        assert_eq!(overflow.table_binding(0, 0), Some(u32::MAX));
        assert_eq!(overflow.table_binding(0, 1), None);
    }
}
