// SPDX-License-Identifier: MIT

use crate::pipeline::PipelineStageMask;

pub const SAMPLED_IMAGE_SET: u32 = 1;
pub const STORAGE_IMAGE_SET: u32 = 3;
pub const SAMPLER_HEAP_DESCRIPTOR_SET: u32 = 4;
pub const SAMPLER_HEAP_BINDING: u32 = 0;
pub const D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE: u32 = 2048;
pub const RESOURCE_HEAP_STORAGE_BUFFER_SET: u32 = 6;
pub const RESOURCE_HEAP_SAMPLED_IMAGE_SET: u32 = 7;
pub const RESOURCE_HEAP_STORAGE_IMAGE_SET: u32 = 8;
pub const RESOURCE_HEAP_BINDING: u32 = 0;
pub const RESOURCE_HEAP_STRIDE_BINDING: u32 = 2;
pub const RESOURCE_HEAP_META_STRIDE_BYTES: u32 = 8;
pub const D3D12_MAX_ROOT_COST: u32 = 64;
pub const DESCRIPTOR_BINDING_PARAM_STRIDE: u32 = D3D12_MAX_ROOT_COST;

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
#[path = "root_layout_tests.rs"]
mod tests;
