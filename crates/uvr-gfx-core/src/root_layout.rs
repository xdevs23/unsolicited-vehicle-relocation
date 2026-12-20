// SPDX-License-Identifier: MIT

use crate::pipeline::PipelineStageMask;

pub const SAMPLER_HEAP_DESCRIPTOR_SET: u32 = 4;
pub const SAMPLER_HEAP_BINDING: u32 = 0;
pub const D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE: u32 = 2048;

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

    fn resolve_namespace_base(&self, target_idx: usize, is_sampler: bool) -> Option<u32> {
        let mut cursor = if is_sampler {
            self.static_sampler_slot_end
        } else {
            0
        };
        let mut target_base: Option<u32> = None;
        let mut unbounded_idx: Option<usize> = None;
        for (idx, &kind) in self.parameters.iter().enumerate() {
            match kind {
                RootArgumentKind::DescriptorTable {
                    num_descriptors: Some(count),
                    is_sampler: table_is_sampler,
                } if table_is_sampler == is_sampler => {
                    if idx == target_idx {
                        target_base = Some(cursor);
                    }
                    cursor = cursor.checked_add(count)?;
                }
                RootArgumentKind::DescriptorTable {
                    num_descriptors: None,
                    is_sampler: table_is_sampler,
                } if table_is_sampler == is_sampler => {
                    if unbounded_idx.is_some() {
                        return None;
                    }
                    unbounded_idx = Some(idx);
                }
                RootArgumentKind::RootCbv
                | RootArgumentKind::RootSrv
                | RootArgumentKind::RootUav
                    if !is_sampler =>
                {
                    if idx == target_idx {
                        target_base = Some(cursor);
                    }
                    cursor = cursor.checked_add(1)?;
                }
                _ => {}
            }
        }
        if let Some(base) = target_base {
            Some(base)
        } else if unbounded_idx == Some(target_idx) {
            Some(cursor)
        } else {
            None
        }
    }

    #[must_use]
    pub fn table_base_binding(&self, parameter: u32) -> Option<u32> {
        let idx = usize::try_from(parameter).ok()?;
        let RootArgumentKind::DescriptorTable { is_sampler, .. } = *self.parameters.get(idx)?
        else {
            return None;
        };
        self.resolve_namespace_base(idx, is_sampler)
    }

    #[must_use]
    pub fn has_unbounded_resource_table(&self) -> bool {
        self.parameters.iter().any(|&kind| {
            matches!(
                kind,
                RootArgumentKind::DescriptorTable {
                    num_descriptors: None,
                    is_sampler: false,
                }
            )
        })
    }

    #[must_use]
    pub fn table_binding(&self, parameter: u32, slot: u32) -> Option<u32> {
        let idx = usize::try_from(parameter).ok()?;
        let RootArgumentKind::DescriptorTable {
            num_descriptors,
            is_sampler,
        } = *self.parameters.get(idx)?
        else {
            return None;
        };
        if let Some(count) = num_descriptors
            && slot >= count
        {
            return None;
        }
        let base = self.resolve_namespace_base(idx, is_sampler)?;
        base.checked_add(slot)
    }

    #[must_use]
    pub fn table_is_sampler(&self, parameter: u32) -> Option<bool> {
        let idx = usize::try_from(parameter).ok()?;
        match *self.parameters.get(idx)? {
            RootArgumentKind::DescriptorTable { is_sampler, .. } => Some(is_sampler),
            _ => None,
        }
    }

    #[must_use]
    pub fn table_slot_count(&self, parameter: u32) -> Option<Option<u32>> {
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
        let idx = usize::try_from(parameter).ok()?;
        match *self.parameters.get(idx)? {
            RootArgumentKind::RootCbv | RootArgumentKind::RootSrv | RootArgumentKind::RootUav => {
                self.resolve_namespace_base(idx, false)
            }
            _ => None,
        }
    }

    #[must_use]
    pub fn total_bounded_resource_bindings(&self) -> Option<u32> {
        self.parameters
            .iter()
            .try_fold(0u32, |acc, kind| match *kind {
                RootArgumentKind::DescriptorTable {
                    num_descriptors: Some(count),
                    is_sampler: false,
                } => acc.checked_add(count),
                RootArgumentKind::RootCbv
                | RootArgumentKind::RootSrv
                | RootArgumentKind::RootUav => acc.checked_add(1),
                _ => Some(acc),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{RootArgumentKind, RootArgumentLayout, sampler_heap_stage_mask};
    use crate::pipeline::PipelineStageMask;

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
    fn table_and_root_descriptor_bindings_are_disjoint_across_tables_and_namespaces() {
        let layout = RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(197),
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
        assert_eq!(layout.table_slot_count(0), Some(Some(197)));
        assert_eq!(layout.table_slot_count(1), Some(Some(6)));
        assert_eq!(layout.table_slot_count(4), None);

        assert_eq!(layout.table_binding(0, 0), Some(0));
        assert_eq!(layout.table_binding(0, 86), Some(86));
        assert_eq!(layout.table_binding(0, 196), Some(196));
        assert_eq!(layout.table_binding(0, 197), None);

        assert_eq!(layout.table_binding(1, 0), Some(197));
        assert_eq!(layout.table_binding(1, 5), Some(202));
        assert_eq!(layout.table_binding(1, 6), None);

        assert_eq!(layout.table_binding(2, 0), Some(0));
        assert_eq!(layout.table_binding(2, 3), Some(3));
        assert_eq!(layout.table_binding(2, 4), None);

        assert_eq!(layout.table_binding(5, 0), Some(4));
        assert_eq!(layout.table_binding(5, 1), Some(5));
        assert_eq!(layout.table_binding(5, 2), None);

        assert_eq!(layout.root_descriptor_binding(0), None);
        assert_eq!(layout.root_descriptor_binding(3), None);
        assert_eq!(layout.root_descriptor_binding(4), Some(203));
        assert_eq!(layout.root_descriptor_binding(6), Some(204));
        assert_eq!(layout.root_descriptor_binding(7), Some(205));
        assert_eq!(layout.total_bounded_resource_bindings(), Some(206));
    }

    #[test]
    fn unbounded_tables_follow_bounded_in_each_namespace_and_reject_duplicate_unbounded() {
        let valid = RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(4),
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: true,
            },
            RootArgumentKind::RootCbv,
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(3),
                is_sampler: true,
            },
        ]);

        assert_eq!(valid.table_slot_count(0), Some(None));
        assert_eq!(valid.table_binding(1, 0), Some(0));
        assert_eq!(valid.table_binding(1, 3), Some(3));
        assert_eq!(valid.root_descriptor_binding(3), Some(4));
        assert_eq!(valid.table_binding(0, 0), Some(5));
        assert_eq!(valid.table_binding(0, 100), Some(105));
        assert_eq!(valid.total_bounded_resource_bindings(), Some(5));

        assert_eq!(valid.table_binding(4, 0), Some(0));
        assert_eq!(valid.table_binding(4, 2), Some(2));
        assert_eq!(valid.table_binding(2, 0), Some(3));
        assert_eq!(valid.table_binding(2, 10), Some(13));

        let dup_resource_unbounded = RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: false,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(2),
                is_sampler: true,
            },
        ]);
        assert_eq!(dup_resource_unbounded.table_binding(0, 0), None);
        assert_eq!(dup_resource_unbounded.table_binding(1, 0), None);
        assert_eq!(dup_resource_unbounded.table_binding(2, 1), Some(1));

        let dup_sampler_unbounded = RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: true,
            },
            RootArgumentKind::DescriptorTable {
                num_descriptors: None,
                is_sampler: true,
            },
        ]);
        assert_eq!(dup_sampler_unbounded.table_binding(0, 0), None);
        assert_eq!(dup_sampler_unbounded.table_binding(1, 0), None);

        let overflow = RootArgumentLayout::new(vec![
            RootArgumentKind::DescriptorTable {
                num_descriptors: Some(u32::MAX),
                is_sampler: false,
            },
            RootArgumentKind::RootCbv,
        ]);
        assert_eq!(overflow.table_binding(0, 0), None);
        assert_eq!(overflow.root_descriptor_binding(1), None);
        assert_eq!(overflow.total_bounded_resource_bindings(), None);
    }

    #[test]
    fn static_sampler_slot_end_offsets_sampler_tables_without_affecting_resources() {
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
        assert_eq!(layout.table_base_binding(0), Some(0));
        assert_eq!(layout.table_binding(0, 0), Some(0));
        assert_eq!(layout.table_base_binding(1), Some(6));
        assert_eq!(layout.table_binding(1, 0), Some(6));
        assert_eq!(layout.table_binding(1, 1), Some(7));
        assert_eq!(layout.table_binding(1, 2), None);
        assert_eq!(layout.table_base_binding(2), Some(8));
        assert_eq!(layout.table_binding(2, 0), Some(8));
        assert!(!layout.has_unbounded_resource_table());
    }
}
