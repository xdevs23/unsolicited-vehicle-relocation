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
    DescriptorTable,
    RootConstants { num_32bit_values: u32 },
    RootCbv,
    RootSrv,
    RootUav,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct RootArgumentLayout {
    parameters: Vec<RootArgumentKind>,
}

impl RootArgumentLayout {
    #[must_use]
    pub const fn new(parameters: Vec<RootArgumentKind>) -> Self {
        Self { parameters }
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
            RootArgumentKind::DescriptorTable,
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
}
