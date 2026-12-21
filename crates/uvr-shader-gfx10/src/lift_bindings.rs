// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{
    BUFFER_STRIDE_TABLE_BINDING, BUFFER_STRIDE_TABLE_DESCRIPTOR_SET, BindingCount,
    GLOBAL_VA_TABLE_BINDING, GLOBAL_VA_TABLE_DESCRIPTOR_SET, IrBlock, IrErrorKind, IrOp,
    ResourceBinding, ResourceKind, SAMPLER_HEAP_BINDING, SAMPLER_HEAP_DESCRIPTOR_SET, SamplerDesc,
    SamplerRef, ShaderError, resource_heap_fallback_binding_in_group,
};

use crate::descriptor_flow::ResolvedBindings;
use crate::lift::LiftContext;

impl LiftContext<'_> {
    pub fn resolve_descriptor_slots(
        &self,
        pc: usize,
        base_sgpr: u8,
        dwords: u8,
    ) -> Result<Vec<u32>, ShaderError> {
        self.resolve_descriptor_slots_in_group(pc, base_sgpr, dwords, 0)
    }

    pub(crate) fn resolve_descriptor_slots_in_group(
        &self,
        pc: usize,
        base_sgpr: u8,
        dwords: u8,
        fallback_group: u32,
    ) -> Result<Vec<u32>, ShaderError> {
        let block = self.cur_cfg_block;
        match self
            .descriptor_flow
            .resolve_descriptor_bindings(block, pc, base_sgpr, dwords)?
        {
            ResolvedBindings::Single(binding) => return Ok(vec![binding]),
            ResolvedBindings::Multi(bindings) => return Ok(bindings),
            ResolvedBindings::Fallback => {}
        }
        if self
            .descriptor_flow
            .is_resource_heap_descriptor(block, pc, base_sgpr, dwords)
        {
            let binding =
                resource_heap_fallback_binding_in_group(u32::from(base_sgpr / 4), fallback_group)
                    .ok_or(ShaderError::InvalidIr {
                    block,
                    reason: IrErrorKind::DescriptorBindingOverflow,
                })?;
            return Ok(vec![binding]);
        }
        if let Some(&(slot, _)) = self.sgpr_descriptor_slot.get(&base_sgpr) {
            return Ok(vec![slot]);
        }
        Ok(vec![
            self.map_legacy_resource_slot(u32::from(base_sgpr / 4))?,
        ])
    }
}

#[derive(Default)]
struct UsedBindings {
    read_buffers: BTreeSet<u32>,
    write_buffers: BTreeSet<u32>,
    sampled_textures: BTreeSet<u32>,
    loaded_textures: BTreeSet<u32>,
    samplers: BTreeSet<u32>,
    uses_sampler_heap: bool,
    uses_global_va_table: bool,
    uses_buffer_stride_table: bool,
    storage_textures: BTreeSet<u32>,
}

fn collect_used_bindings(blocks: &[IrBlock]) -> UsedBindings {
    let mut usage = UsedBindings::default();
    for block in blocks {
        for inst in &block.instructions {
            match inst.op {
                IrOp::BufferLoad { binding_index, .. } => {
                    usage.read_buffers.extend([binding_index]);
                }
                IrOp::BufferStride { .. } => {
                    usage.uses_buffer_stride_table = true;
                }
                IrOp::BufferStore { binding_index, .. }
                | IrOp::BufferAtomic { binding_index, .. }
                | IrOp::BufferAtomicCompareExchange { binding_index, .. } => {
                    usage.write_buffers.extend([binding_index]);
                }
                IrOp::GlobalLoad { .. }
                | IrOp::GlobalStore { .. }
                | IrOp::GlobalAtomic { .. }
                | IrOp::GlobalAtomicCompareExchange { .. } => {
                    usage.uses_global_va_table = true;
                }
                IrOp::ImageLoad {
                    texture_binding, ..
                }
                | IrOp::ImageQuerySize {
                    texture_binding, ..
                } => {
                    usage.loaded_textures.extend([texture_binding]);
                }
                IrOp::ImageSample {
                    texture_binding,
                    sampler,
                    ..
                }
                | IrOp::ImageGather {
                    texture_binding,
                    sampler,
                    ..
                }
                | IrOp::ImageQueryLod {
                    texture_binding,
                    sampler,
                    ..
                } => {
                    usage.sampled_textures.extend([texture_binding]);
                    match sampler {
                        SamplerRef::Binding(slot) => usage.samplers.extend([slot]),
                        SamplerRef::Heap { .. } => usage.uses_sampler_heap = true,
                    }
                }
                IrOp::ImageStore {
                    texture_binding, ..
                }
                | IrOp::ImageAtomic {
                    texture_binding, ..
                }
                | IrOp::ImageAtomicCompareExchange {
                    texture_binding, ..
                } => {
                    usage.storage_textures.extend([texture_binding]);
                }
                _ => {}
            }
        }
    }
    usage
}

fn explicit_bindings_valid(
    explicit: &[ResourceBinding],
    usage: &UsedBindings,
    inline_samplers: &BTreeMap<u32, SamplerDesc>,
) -> bool {
    let mut seen: BTreeMap<(u32, u32), (ResourceKind, BindingCount)> = BTreeMap::new();
    for binding in explicit {
        let key = (binding.set, binding.binding);
        let value = (binding.kind, binding.count);
        if let Some(&existing) = seen.get(&key) {
            if existing != value {
                return false;
            }
        } else {
            seen.extend([(key, value)]);
        }
    }

    let has_writable_buffers = usage.write_buffers.iter().all(|&idx| {
        explicit
            .iter()
            .any(|b| b.binding == idx && b.kind == ResourceKind::StorageBuffer)
    });
    if !has_writable_buffers {
        return false;
    }

    let has_readable_buffers = usage.read_buffers.iter().all(|&idx| {
        explicit.iter().any(|b| {
            b.binding == idx
                && matches!(
                    b.kind,
                    ResourceKind::StorageBuffer
                        | ResourceKind::UniformBuffer
                        | ResourceKind::RootConstants { .. }
                )
        })
    });
    if !has_readable_buffers {
        return false;
    }

    let has_storage_textures = usage.storage_textures.iter().all(|&idx| {
        explicit
            .iter()
            .any(|b| b.binding == idx && b.kind == ResourceKind::StorageTexture)
    });
    if !has_storage_textures {
        return false;
    }

    let has_sampled_textures = usage.sampled_textures.iter().all(|&idx| {
        explicit
            .iter()
            .any(|b| b.binding == idx && b.kind == ResourceKind::SampledTexture)
    });
    if !has_sampled_textures {
        return false;
    }

    let has_loaded_textures = usage.loaded_textures.iter().all(|&idx| {
        explicit.iter().any(|b| {
            b.binding == idx
                && matches!(
                    b.kind,
                    ResourceKind::SampledTexture | ResourceKind::StorageTexture
                )
        })
    });
    if !has_loaded_textures {
        return false;
    }

    usage.samplers.iter().all(|&idx| {
        if inline_samplers.contains_key(&idx) {
            let shadowed_non_set2 = explicit
                .iter()
                .any(|b| b.binding == idx && b.set != 2 && b.kind.is_sampler());
            let set2_conflict = explicit
                .iter()
                .any(|b| b.set == 2 && b.binding == idx && !b.kind.is_sampler());
            !shadowed_non_set2 && !set2_conflict
        } else {
            explicit
                .iter()
                .any(|b| b.binding == idx && b.kind == ResourceKind::Sampler)
        }
    })
}

fn append_special_bindings(bindings: &mut Vec<ResourceBinding>, usage: &UsedBindings) {
    if usage.uses_sampler_heap && !bindings.iter().any(|b| b.kind.is_sampler_heap()) {
        bindings.push(ResourceBinding::new(
            SAMPLER_HEAP_DESCRIPTOR_SET,
            SAMPLER_HEAP_BINDING,
            ResourceKind::SamplerHeap,
            BindingCount::Unbounded,
        ));
    }
    if usage.uses_global_va_table && !bindings.iter().any(|b| b.kind.is_global_va_table()) {
        bindings.push(ResourceBinding::new(
            GLOBAL_VA_TABLE_DESCRIPTOR_SET,
            GLOBAL_VA_TABLE_BINDING,
            ResourceKind::GlobalVaTable,
            BindingCount::Fixed(1),
        ));
    }
    if usage.uses_buffer_stride_table && !bindings.iter().any(|b| b.kind.is_buffer_stride_table()) {
        bindings.push(ResourceBinding::new(
            BUFFER_STRIDE_TABLE_DESCRIPTOR_SET,
            BUFFER_STRIDE_TABLE_BINDING,
            ResourceKind::BufferStrideTable,
            BindingCount::Fixed(1),
        ));
    }
}

pub fn reconcile_bindings(
    explicit: &[ResourceBinding],
    blocks: &[IrBlock],
    inline_samplers: &BTreeMap<u32, SamplerDesc>,
) -> Vec<ResourceBinding> {
    let usage = collect_used_bindings(blocks);
    if explicit_bindings_valid(explicit, &usage, inline_samplers) {
        let mut attached_inline = BTreeSet::new();
        let mut reconciled: Vec<ResourceBinding> = explicit
            .iter()
            .copied()
            .map(|mut binding| {
                if binding.set == 2
                    && binding.kind.is_sampler()
                    && let Some(&desc) = inline_samplers.get(&binding.binding)
                {
                    binding.kind = ResourceKind::InlineSampler(desc);
                    attached_inline.extend([binding.binding]);
                }
                binding
            })
            .collect();
        for (&slot, &desc) in inline_samplers {
            if usage.samplers.contains(&slot) && !attached_inline.contains(&slot) {
                reconciled.push(ResourceBinding::new(
                    2,
                    slot,
                    ResourceKind::InlineSampler(desc),
                    BindingCount::Fixed(1),
                ));
            }
        }
        append_special_bindings(&mut reconciled, &usage);
        return reconciled;
    }

    let mut bindings = Vec::new();
    for &binding in usage.read_buffers.union(&usage.write_buffers) {
        bindings.push(ResourceBinding::new(
            0,
            binding,
            ResourceKind::StorageBuffer,
            BindingCount::Fixed(1),
        ));
    }
    for &binding in usage.sampled_textures.union(&usage.loaded_textures) {
        if !usage.sampled_textures.contains(&binding) && usage.storage_textures.contains(&binding) {
            continue;
        }
        bindings.push(ResourceBinding::new(
            1,
            binding,
            ResourceKind::SampledTexture,
            BindingCount::Fixed(1),
        ));
    }
    for &binding in &usage.samplers {
        let kind = inline_samplers
            .get(&binding)
            .copied()
            .map_or(ResourceKind::Sampler, ResourceKind::InlineSampler);
        bindings.push(ResourceBinding::new(
            2,
            binding,
            kind,
            BindingCount::Fixed(1),
        ));
    }
    for &binding in &usage.storage_textures {
        bindings.push(ResourceBinding::new(
            3,
            binding,
            ResourceKind::StorageTexture,
            BindingCount::Fixed(1),
        ));
    }
    append_special_bindings(&mut bindings, &usage);
    bindings
}
