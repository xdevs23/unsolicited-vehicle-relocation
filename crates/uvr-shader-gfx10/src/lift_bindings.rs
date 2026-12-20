// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{
    BindingCount, IrBlock, IrOp, ResourceBinding, ResourceKind, SAMPLER_HEAP_BINDING,
    SAMPLER_HEAP_DESCRIPTOR_SET, SamplerDesc, SamplerRef,
};

#[derive(Default)]
struct UsedBindings {
    read_buffers: BTreeSet<u32>,
    write_buffers: BTreeSet<u32>,
    sampled_textures: BTreeSet<u32>,
    loaded_textures: BTreeSet<u32>,
    samplers: BTreeSet<u32>,
    uses_sampler_heap: bool,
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
                IrOp::BufferStore { binding_index, .. }
                | IrOp::BufferAtomic { binding_index, .. }
                | IrOp::BufferAtomicCompareExchange { binding_index, .. } => {
                    usage.write_buffers.extend([binding_index]);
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
        if usage.uses_sampler_heap && !reconciled.iter().any(|b| b.kind.is_sampler_heap()) {
            reconciled.push(ResourceBinding::new(
                SAMPLER_HEAP_DESCRIPTOR_SET,
                SAMPLER_HEAP_BINDING,
                ResourceKind::SamplerHeap,
                BindingCount::Unbounded,
            ));
        }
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
    if usage.uses_sampler_heap {
        bindings.push(ResourceBinding::new(
            SAMPLER_HEAP_DESCRIPTOR_SET,
            SAMPLER_HEAP_BINDING,
            ResourceKind::SamplerHeap,
            BindingCount::Unbounded,
        ));
    }
    bindings
}
