// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;
use std::sync::Arc;

use uvr_gfx_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, DescriptorBindingKind,
    DescriptorBindingShape, DrawVariantKey, GLOBAL_VA_TABLE_BINDING,
    GLOBAL_VA_TABLE_DESCRIPTOR_SET, InlineSamplerBinding, PipelineLayoutDesc,
    PipelineStateDescriptor, RESOURCE_HEAP_SAMPLED_IMAGE_SET, RESOURCE_HEAP_STORAGE_BUFFER_SET,
    RESOURCE_HEAP_STORAGE_IMAGE_SET, RESOURCE_HEAP_STRIDE_BINDING, RootArgumentLayout,
    SAMPLED_IMAGE_SET, SAMPLER_HEAP_DESCRIPTOR_SET, STORAGE_IMAGE_SET, ShaderStage,
    decode_resource_binding,
};
use uvr_shader_core::ResourceKind;

use crate::cache::PipelineMetadata;
use crate::cache_types::PipelineLayoutFlags;
use crate::compile::{CompiledStageEntry, resolve_vertex_inputs};

pub(crate) type CompiledStageList = Vec<(
    ShaderStage,
    uvr_gfx_core::ContentDigest,
    Arc<CompiledStageEntry>,
)>;

pub(crate) fn layout_uses_sampler_heap(layout: &PipelineLayoutDesc) -> bool {
    layout.bindings.iter().any(|b| {
        b.set == SAMPLER_HEAP_DESCRIPTOR_SET
            && matches!(
                b.shape,
                DescriptorBindingShape::VariableUpdateAfterBind { .. }
            )
    })
}

pub(crate) fn layout_uses_resource_heap(layout: &PipelineLayoutDesc) -> bool {
    layout.bindings.iter().any(|b| {
        matches!(
            b.set,
            RESOURCE_HEAP_STORAGE_BUFFER_SET
                | RESOURCE_HEAP_SAMPLED_IMAGE_SET
                | RESOURCE_HEAP_STORAGE_IMAGE_SET
        ) && matches!(
            b.shape,
            DescriptorBindingShape::VariableUpdateAfterBind { .. }
        )
    })
}

pub(crate) fn layout_uses_resource_heap_sampled_images(layout: &PipelineLayoutDesc) -> bool {
    layout.bindings.iter().any(|b| {
        b.set == RESOURCE_HEAP_SAMPLED_IMAGE_SET
            && matches!(
                b.shape,
                DescriptorBindingShape::VariableUpdateAfterBind { .. }
            )
    })
}

pub(crate) fn layout_uses_resource_heap_storage_images(layout: &PipelineLayoutDesc) -> bool {
    layout.bindings.iter().any(|b| {
        b.set == RESOURCE_HEAP_STORAGE_IMAGE_SET
            && matches!(
                b.shape,
                DescriptorBindingShape::VariableUpdateAfterBind { .. }
            )
    })
}

pub(crate) fn layout_uses_resource_heap_stride_table(layout: &PipelineLayoutDesc) -> bool {
    layout.bindings.iter().any(|b| {
        b.set == GLOBAL_VA_TABLE_DESCRIPTOR_SET
            && b.binding == RESOURCE_HEAP_STRIDE_BINDING
            && b.kind == DescriptorBindingKind::StorageBuffer
    })
}

pub(crate) fn layout_uses_global_va_table(layout: &PipelineLayoutDesc) -> bool {
    layout.bindings.iter().any(|b| {
        b.set == GLOBAL_VA_TABLE_DESCRIPTOR_SET
            && b.binding == GLOBAL_VA_TABLE_BINDING
            && b.kind == DescriptorBindingKind::StorageBuffer
    })
}

pub(crate) fn layout_uses_buffer_stride_table(layout: &PipelineLayoutDesc) -> bool {
    layout.bindings.iter().any(|b| {
        b.set == BUFFER_STRIDE_TABLE_DESCRIPTOR_SET
            && b.binding == BUFFER_STRIDE_TABLE_BINDING
            && b.kind == DescriptorBindingKind::StorageBuffer
    })
}

fn layout_fixed_image_bindings(
    layout: &PipelineLayoutDesc,
    set: u32,
    kind: DescriptorBindingKind,
) -> Vec<u32> {
    let mut bindings: Vec<u32> = layout
        .bindings
        .iter()
        .filter(|spec| {
            spec.set == set && spec.kind == kind && spec.shape == DescriptorBindingShape::Fixed
        })
        .map(|spec| spec.binding)
        .collect();
    bindings.sort_unstable();
    bindings.dedup();
    bindings
}

pub(crate) fn layout_fixed_sampled_image_bindings(layout: &PipelineLayoutDesc) -> Vec<u32> {
    layout_fixed_image_bindings(
        layout,
        SAMPLED_IMAGE_SET,
        DescriptorBindingKind::SampledTexture,
    )
}

pub(crate) fn layout_fixed_storage_image_bindings(layout: &PipelineLayoutDesc) -> Vec<u32> {
    layout_fixed_image_bindings(
        layout,
        STORAGE_IMAGE_SET,
        DescriptorBindingKind::StorageTexture,
    )
}

pub(crate) struct StageSlotSummary {
    pub(crate) descriptor_slot_count: u32,
    pub(crate) sampler_slot_count: u32,
    pub(crate) table_slot_limits: Vec<(u32, u32)>,
    pub(crate) sampler_table_slot_limits: Vec<(u32, u32)>,
}

pub(crate) fn stage_slot_counts(
    entries: &[&CompiledStageEntry],
    root_layout: Option<&RootArgumentLayout>,
) -> StageSlotSummary {
    let mut descriptor_slot_count = 0u32;
    let mut sampler_slot_count = 0u32;
    let mut table_limits: BTreeMap<u32, u32> = BTreeMap::new();
    let mut sampler_table_limits: BTreeMap<u32, u32> = BTreeMap::new();

    for entry in entries {
        for b in &entry.bindings {
            let next = b.binding.saturating_add(1);
            match b.kind {
                ResourceKind::RootConstants { .. }
                | ResourceKind::SamplerHeap
                | ResourceKind::GlobalVaTable
                | ResourceKind::BufferStrideTable
                | ResourceKind::ResourceHeapBuffers
                | ResourceKind::ResourceHeapSampledImages
                | ResourceKind::ResourceHeapStorageImages
                | ResourceKind::ResourceHeapStrideTable => {}
                ResourceKind::InlineSampler(_) => {
                    if root_layout.is_none() {
                        sampler_slot_count = sampler_slot_count.max(next);
                    }
                }
                ResourceKind::Sampler => {
                    if b.set == 2 {
                        if let Some(layout) = root_layout {
                            if b.binding < layout.static_sampler_slot_end() {
                                sampler_slot_count = sampler_slot_count.max(next);
                            } else if let Some((param, slot)) =
                                layout.decode_sampler_binding(b.binding)
                            {
                                let cur = sampler_table_limits.entry(param).or_insert(0);
                                *cur = (*cur).max(slot.saturating_add(1));
                            }
                        } else {
                            sampler_slot_count = sampler_slot_count.max(next);
                            if let Some((param, slot)) = decode_resource_binding(b.binding) {
                                let cur = sampler_table_limits.entry(param).or_insert(0);
                                *cur = (*cur).max(slot.saturating_add(1));
                            }
                        }
                    } else if root_layout.is_none() {
                        sampler_slot_count = sampler_slot_count.max(next);
                    }
                }
                ResourceKind::UniformBuffer
                | ResourceKind::StorageBuffer
                | ResourceKind::SampledTexture
                | ResourceKind::StorageTexture => {
                    if let Some((param, slot)) = decode_resource_binding(b.binding) {
                        descriptor_slot_count = descriptor_slot_count.max(next);
                        if matches!(b.set, 0 | 1 | 3) {
                            let cur = table_limits.entry(param).or_insert(0);
                            *cur = (*cur).max(slot.saturating_add(1));
                        }
                    }
                }
            }
        }
    }

    StageSlotSummary {
        descriptor_slot_count,
        sampler_slot_count,
        table_slot_limits: table_limits.into_iter().collect(),
        sampler_table_slot_limits: sampler_table_limits.into_iter().collect(),
    }
}

pub(crate) fn apply_vertex_input_semantics(
    desc: &PipelineStateDescriptor,
    variant: &DrawVariantKey,
    compiled_entries: &CompiledStageList,
) -> (Option<PipelineStateDescriptor>, Option<DrawVariantKey>) {
    let vs_inputs = compiled_entries
        .iter()
        .find(|(st, _, _)| *st == ShaderStage::Vertex)
        .map_or(&[][..], |(_, _, entry)| entry.vertex_inputs.as_slice());
    if vs_inputs.is_empty() || desc.input_elements.is_empty() {
        return (None, None);
    }
    let (input_elements, vertex_strides) =
        resolve_vertex_inputs(&desc.input_elements, &variant.vertex_strides, vs_inputs);
    let mut next_desc = desc.clone();
    next_desc.input_elements = input_elements;
    let mut next_variant = variant.clone();
    next_variant.vertex_strides = vertex_strides;
    (Some(next_desc), Some(next_variant))
}

pub(crate) fn build_pipeline_metadata(
    layout_desc: &PipelineLayoutDesc,
    entries: &[&CompiledStageEntry],
    root_layout: Option<&RootArgumentLayout>,
    inline_samplers: Vec<InlineSamplerBinding>,
    compute_workgroup_size: Option<[u32; 3]>,
) -> PipelineMetadata {
    let slots = stage_slot_counts(entries, root_layout);
    let mut layout_flags = PipelineLayoutFlags::empty();
    if layout_uses_sampler_heap(layout_desc) {
        layout_flags.insert(PipelineLayoutFlags::SAMPLER_HEAP);
    }
    if layout_uses_global_va_table(layout_desc) {
        layout_flags.insert(PipelineLayoutFlags::GLOBAL_VA_TABLE);
    }
    if layout_uses_buffer_stride_table(layout_desc) {
        layout_flags.insert(PipelineLayoutFlags::BUFFER_STRIDE_TABLE);
    }
    if layout_uses_resource_heap(layout_desc) {
        layout_flags.insert(PipelineLayoutFlags::RESOURCE_HEAP);
    }
    if layout_uses_resource_heap_sampled_images(layout_desc) {
        layout_flags.insert(PipelineLayoutFlags::RESOURCE_HEAP_SAMPLED_IMAGES);
    }
    if layout_uses_resource_heap_storage_images(layout_desc) {
        layout_flags.insert(PipelineLayoutFlags::RESOURCE_HEAP_STORAGE_IMAGES);
    }
    if layout_uses_resource_heap_stride_table(layout_desc) {
        layout_flags.insert(PipelineLayoutFlags::RESOURCE_HEAP_STRIDE_TABLE);
    }
    if entries.iter().any(|entry| entry.uses_heap_guest_address) {
        layout_flags.insert(PipelineLayoutFlags::HEAP_GUEST_ADDRESS);
    }
    PipelineMetadata {
        descriptor_slot_count: slots.descriptor_slot_count,
        sampler_slot_count: slots.sampler_slot_count,
        table_slot_limits: slots.table_slot_limits,
        sampler_table_slot_limits: slots.sampler_table_slot_limits,
        inline_samplers,
        fixed_sampled_image_bindings: layout_fixed_sampled_image_bindings(layout_desc),
        fixed_storage_image_bindings: layout_fixed_storage_image_bindings(layout_desc),
        layout_flags,
        compute_workgroup_size,
    }
}
