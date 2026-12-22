// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use uvr_gfx_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
    D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE, DescriptorBindingKind, DescriptorBindingShape,
    DescriptorBindingSpec, GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, GfxError,
    GpuCapabilities, GpuFeatureFlags, PipelineErrorKind, PipelineLayoutDesc, PipelineStageMask,
    RESOURCE_HEAP_BINDING, RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_BUFFER_SET,
    RESOURCE_HEAP_STORAGE_IMAGE_SET, RESOURCE_HEAP_STRIDE_BINDING, SAMPLER_HEAP_BINDING,
    SAMPLER_HEAP_DESCRIPTOR_SET, sampler_heap_stage_mask,
};
use uvr_shader_core::{BindingCount, ResourceBinding, ResourceKind};

use crate::compile::CompiledStageEntry;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutHeapCaps {
    pub mesh_shaders: bool,
    pub task_shaders: bool,
    pub max_resource_heap_descriptors: u32,
}

impl LayoutHeapCaps {
    #[must_use]
    pub fn from_capabilities(caps: &GpuCapabilities) -> Self {
        Self {
            mesh_shaders: caps.features.contains(GpuFeatureFlags::MESH_SHADERS),
            task_shaders: caps.features.contains(GpuFeatureFlags::TASK_SHADERS),
            max_resource_heap_descriptors: caps.max_resource_heap_descriptors(),
        }
    }

    #[must_use]
    pub fn heap_stage_mask(self) -> PipelineStageMask {
        let mut stages = sampler_heap_stage_mask(self.mesh_shaders);
        if !self.task_shaders {
            stages.remove(PipelineStageMask::TASK);
        }
        stages
    }
}

type BindingTuple = (
    u32,
    u32,
    DescriptorBindingKind,
    u32,
    PipelineStageMask,
    DescriptorBindingShape,
);

fn special_binding_tuple(
    kind: ResourceKind,
    stage_mask: PipelineStageMask,
    heap_caps: LayoutHeapCaps,
) -> Option<BindingTuple> {
    let heap_stages = heap_caps.heap_stage_mask();
    let res_max = heap_caps.max_resource_heap_descriptors;
    match kind {
        ResourceKind::SamplerHeap => Some((
            SAMPLER_HEAP_DESCRIPTOR_SET,
            SAMPLER_HEAP_BINDING,
            DescriptorBindingKind::Sampler,
            D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
            heap_stages,
            DescriptorBindingShape::VariableUpdateAfterBind {
                max_count: D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE,
            },
        )),
        ResourceKind::ResourceHeapBuffers => Some((
            RESOURCE_HEAP_STORAGE_BUFFER_SET,
            RESOURCE_HEAP_BINDING,
            DescriptorBindingKind::StorageBuffer,
            res_max,
            heap_stages,
            DescriptorBindingShape::VariableUpdateAfterBind { max_count: res_max },
        )),
        ResourceKind::ResourceHeapSampledImages => Some((
            RESOURCE_HEAP_SAMPLED_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            DescriptorBindingKind::SampledTexture,
            res_max,
            heap_stages,
            DescriptorBindingShape::VariableUpdateAfterBind { max_count: res_max },
        )),
        ResourceKind::ResourceHeapStorageImages => Some((
            RESOURCE_HEAP_STORAGE_IMAGE_SET,
            RESOURCE_HEAP_BINDING,
            DescriptorBindingKind::StorageTexture,
            res_max,
            heap_stages,
            DescriptorBindingShape::VariableUpdateAfterBind { max_count: res_max },
        )),
        ResourceKind::GlobalVaTable => Some((
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            GLOBAL_VA_TABLE_BINDING,
            DescriptorBindingKind::StorageBuffer,
            1,
            stage_mask,
            DescriptorBindingShape::Fixed,
        )),
        ResourceKind::BufferStrideTable => Some((
            BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
            BUFFER_STRIDE_TABLE_BINDING,
            DescriptorBindingKind::StorageBuffer,
            1,
            stage_mask,
            DescriptorBindingShape::Fixed,
        )),
        ResourceKind::ResourceHeapStrideTable => Some((
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            RESOURCE_HEAP_STRIDE_BINDING,
            DescriptorBindingKind::StorageBuffer,
            1,
            stage_mask,
            DescriptorBindingShape::Fixed,
        )),
        _ => None,
    }
}

fn binding_spec_for_resource(
    entry: &CompiledStageEntry,
    stage_mask: PipelineStageMask,
    binding: &ResourceBinding,
    heap_caps: LayoutHeapCaps,
    push_constant_bytes: &mut u32,
) -> Option<DescriptorBindingSpec> {
    if let ResourceKind::RootConstants { num_32bit_values } = binding.kind {
        let bytes = num_32bit_values.max(1).saturating_mul(4);
        *push_constant_bytes = (*push_constant_bytes).max(bytes);
        return None;
    }
    let (set, slot, kind, count, stages, shape) =
        if let Some(tuple) = special_binding_tuple(binding.kind, stage_mask, heap_caps) {
            tuple
        } else {
            let kind = match binding.kind {
                ResourceKind::UniformBuffer => DescriptorBindingKind::UniformBuffer,
                ResourceKind::StorageBuffer => DescriptorBindingKind::StorageBuffer,
                ResourceKind::SampledTexture => DescriptorBindingKind::SampledTexture,
                ResourceKind::StorageTexture => DescriptorBindingKind::StorageTexture,
                ResourceKind::Sampler | ResourceKind::InlineSampler(_) => {
                    DescriptorBindingKind::Sampler
                }
                _ => return None,
            };
            let count = match binding.count {
                BindingCount::Fixed(n) => n.max(1),
                BindingCount::Unbounded => 1,
            };
            (
                binding.set,
                binding.binding,
                kind,
                count,
                stage_mask,
                DescriptorBindingShape::Fixed,
            )
        };
    let key = (set, slot);
    let is_fixed_image = matches!(
        kind,
        DescriptorBindingKind::SampledTexture | DescriptorBindingKind::StorageTexture
    ) && matches!(shape, DescriptorBindingShape::Fixed);
    let image_component_type = is_fixed_image
        .then(|| entry.image_component_types.get(&key).copied())
        .flatten();
    let image_view_kind = is_fixed_image
        .then(|| entry.image_view_kinds.get(&key).copied())
        .flatten();
    Some(DescriptorBindingSpec {
        set,
        binding: slot,
        kind,
        count,
        stages,
        shape,
        image_component_type,
        image_view_kind,
    })
}

pub fn build_pipeline_layout_desc(
    entries: &[&CompiledStageEntry],
    heap_caps: LayoutHeapCaps,
) -> Result<PipelineLayoutDesc, GfxError> {
    let mut bindings_map: BTreeMap<(u32, u32), DescriptorBindingSpec> = BTreeMap::new();
    let mut push_constant_bytes = 0u32;

    for entry in entries {
        push_constant_bytes = push_constant_bytes.max(entry.root_push_constant_bytes);
        let stage_mask = entry.stage.stage.to_stage_mask();
        for binding in &entry.bindings {
            let Some(spec) = binding_spec_for_resource(
                entry,
                stage_mask,
                binding,
                heap_caps,
                &mut push_constant_bytes,
            ) else {
                continue;
            };
            let key = (spec.set, spec.binding);
            if let Some(existing) = bindings_map.get_mut(&key) {
                let merged_component =
                    match (existing.image_component_type, spec.image_component_type) {
                        (Some(prev), Some(next)) => prev.merge(next),
                        (Some(prev), None) => Some(prev),
                        (None, Some(next)) => Some(next),
                        (None, None) => None,
                    };
                let component_conflict = existing.image_component_type.is_some()
                    && spec.image_component_type.is_some()
                    && merged_component.is_none();
                let view_kind_conflict = matches!(
                    (existing.image_view_kind, spec.image_view_kind),
                    (Some(prev), Some(next)) if prev != next
                );
                if existing.kind != spec.kind
                    || existing.count != spec.count
                    || existing.shape != spec.shape
                    || component_conflict
                    || view_kind_conflict
                {
                    return Err(GfxError::PipelineFailed {
                        reason: PipelineErrorKind::IncompatibleBindings {
                            set: spec.set,
                            binding: spec.binding,
                        },
                    });
                }
                existing.stages |= spec.stages;
                existing.image_component_type = merged_component;
                if existing.image_view_kind.is_none() {
                    existing.image_view_kind = spec.image_view_kind;
                }
            } else {
                bindings_map.extend([(key, spec)]);
            }
        }
    }

    Ok(PipelineLayoutDesc {
        bindings: bindings_map.into_values().collect(),
        push_constant_bytes,
    })
}
