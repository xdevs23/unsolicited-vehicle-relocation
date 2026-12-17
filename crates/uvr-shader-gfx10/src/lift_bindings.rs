// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use uvr_shader_core::{BindingCount, IrBlock, IrOp, ResourceBinding, ResourceKind};

#[derive(Default)]
struct UsedBindings {
    read_buffers: BTreeSet<u32>,
    write_buffers: BTreeSet<u32>,
    sampled_textures: BTreeSet<u32>,
    loaded_textures: BTreeSet<u32>,
    samplers: BTreeSet<u32>,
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
                    sampler_binding,
                    ..
                }
                | IrOp::ImageGather {
                    texture_binding,
                    sampler_binding,
                    ..
                } => {
                    usage.sampled_textures.extend([texture_binding]);
                    usage.samplers.extend([sampler_binding]);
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

fn explicit_bindings_valid(explicit: &[ResourceBinding], usage: &UsedBindings) -> bool {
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
        explicit
            .iter()
            .any(|b| b.binding == idx && b.kind == ResourceKind::Sampler)
    })
}

pub fn reconcile_bindings(
    explicit: &[ResourceBinding],
    blocks: &[IrBlock],
) -> Vec<ResourceBinding> {
    let usage = collect_used_bindings(blocks);
    if explicit_bindings_valid(explicit, &usage) {
        return explicit.to_vec();
    }

    let mut bindings = Vec::new();
    for &binding in usage.read_buffers.union(&usage.write_buffers) {
        bindings.push(ResourceBinding {
            set: 0,
            binding,
            kind: ResourceKind::StorageBuffer,
            count: BindingCount::Fixed(1),
        });
    }
    for &binding in usage.sampled_textures.union(&usage.loaded_textures) {
        if !usage.sampled_textures.contains(&binding) && usage.storage_textures.contains(&binding) {
            continue;
        }
        bindings.push(ResourceBinding {
            set: 1,
            binding,
            kind: ResourceKind::SampledTexture,
            count: BindingCount::Fixed(1),
        });
    }
    for &binding in &usage.samplers {
        bindings.push(ResourceBinding {
            set: 2,
            binding,
            kind: ResourceKind::Sampler,
            count: BindingCount::Fixed(1),
        });
    }
    for &binding in &usage.storage_textures {
        bindings.push(ResourceBinding {
            set: 3,
            binding,
            kind: ResourceKind::StorageTexture,
            count: BindingCount::Fixed(1),
        });
    }
    bindings
}

#[cfg(test)]
mod tests {
    use uvr_shader_core::{
        BindingCount, BlockId, ImageDim, ImageSampleLod, IrBlock, IrInst, IrOp, IrType,
        ResourceBinding, ResourceKind, ScalarType, ValueId,
    };

    use super::reconcile_bindings;

    fn fixed_binding(set: u32, binding: u32, kind: ResourceKind) -> ResourceBinding {
        ResourceBinding {
            set,
            binding,
            kind,
            count: BindingCount::Fixed(1),
        }
    }

    fn inst(result: Option<u32>, result_type: IrType, op: IrOp) -> IrInst {
        IrInst {
            result: result.map(ValueId),
            result_type,
            op,
        }
    }

    #[test]
    fn preserves_valid_explicit_bindings_verbatim() {
        let explicit = vec![
            fixed_binding(0, 0, ResourceKind::UniformBuffer),
            fixed_binding(0, 1, ResourceKind::SampledTexture),
            fixed_binding(0, 2, ResourceKind::Sampler),
        ];
        let blocks = vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(
                    Some(0),
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Const { bits: 0 },
                ),
                inst(
                    Some(1),
                    IrType::Scalar(ScalarType::U32),
                    IrOp::BufferLoad {
                        binding_index: 0,
                        byte_offset: ValueId(0),
                    },
                ),
                inst(
                    Some(2),
                    IrType::Vector {
                        lanes: 4,
                        scalar: ScalarType::F32,
                    },
                    IrOp::ImageSample {
                        texture_binding: 1,
                        sampler_binding: 2,
                        dim: ImageDim::D2,
                        coords: ValueId(0),
                        lod: ImageSampleLod::Implicit,
                        dref: None,
                        const_offset: None,
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }];

        assert_eq!(reconcile_bindings(&explicit, &blocks), explicit);
    }

    #[test]
    fn synthesizes_four_set_layout_for_colliding_and_missing_sgpr_bindings() {
        let colliding = vec![
            fixed_binding(0, 0, ResourceKind::UniformBuffer),
            fixed_binding(0, 0, ResourceKind::SampledTexture),
        ];
        let vec4_f32 = IrType::Vector {
            lanes: 4,
            scalar: ScalarType::F32,
        };
        let blocks = vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(
                    Some(0),
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Const { bits: 0 },
                ),
                inst(
                    Some(1),
                    IrType::Scalar(ScalarType::U32),
                    IrOp::BufferLoad {
                        binding_index: 0,
                        byte_offset: ValueId(0),
                    },
                ),
                inst(
                    None,
                    IrType::Void,
                    IrOp::BufferStore {
                        binding_index: 2,
                        byte_offset: ValueId(0),
                        value: ValueId(1),
                        predicate: None,
                    },
                ),
                inst(
                    Some(2),
                    vec4_f32,
                    IrOp::ImageSample {
                        texture_binding: 1,
                        sampler_binding: 3,
                        dim: ImageDim::D2,
                        coords: ValueId(0),
                        lod: ImageSampleLod::Implicit,
                        dref: None,
                        const_offset: None,
                    },
                ),
                inst(
                    Some(3),
                    vec4_f32,
                    IrOp::ImageLoad {
                        texture_binding: 4,
                        dim: ImageDim::D2,
                        coords: ValueId(0),
                        sample: None,
                    },
                ),
                inst(
                    None,
                    IrType::Void,
                    IrOp::ImageStore {
                        texture_binding: 5,
                        dim: ImageDim::D2,
                        coords: ValueId(0),
                        sample: None,
                        value: ValueId(2),
                        predicate: None,
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }];

        let expected = vec![
            fixed_binding(0, 0, ResourceKind::StorageBuffer),
            fixed_binding(0, 2, ResourceKind::StorageBuffer),
            fixed_binding(1, 1, ResourceKind::SampledTexture),
            fixed_binding(1, 4, ResourceKind::SampledTexture),
            fixed_binding(2, 3, ResourceKind::Sampler),
            fixed_binding(3, 5, ResourceKind::StorageTexture),
        ];

        assert_eq!(reconcile_bindings(&colliding, &blocks), expected);
        assert_eq!(reconcile_bindings(&[], &blocks), expected);
    }

    #[test]
    fn synthesizes_storage_buffer_when_explicit_binding_is_not_writable() {
        let readonly_explicit = vec![fixed_binding(0, 0, ResourceKind::UniformBuffer)];
        let blocks = vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(
                    Some(0),
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Const { bits: 0 },
                ),
                inst(
                    None,
                    IrType::Void,
                    IrOp::BufferStore {
                        binding_index: 0,
                        byte_offset: ValueId(0),
                        value: ValueId(0),
                        predicate: None,
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }];

        assert_eq!(
            reconcile_bindings(&readonly_explicit, &blocks),
            vec![fixed_binding(0, 0, ResourceKind::StorageBuffer)]
        );
    }

    #[test]
    fn rejects_storage_texture_only_explicit_binding_for_image_sample_and_separates_binding_zero() {
        let storage_only = vec![
            fixed_binding(0, 0, ResourceKind::StorageTexture),
            fixed_binding(0, 1, ResourceKind::Sampler),
        ];
        let vec4_f32 = IrType::Vector {
            lanes: 4,
            scalar: ScalarType::F32,
        };
        let blocks = vec![IrBlock {
            id: BlockId(0),
            instructions: vec![
                inst(
                    Some(0),
                    IrType::Scalar(ScalarType::U32),
                    IrOp::Const { bits: 0 },
                ),
                inst(
                    Some(1),
                    vec4_f32,
                    IrOp::ImageSample {
                        texture_binding: 0,
                        sampler_binding: 1,
                        dim: ImageDim::D2,
                        coords: ValueId(0),
                        lod: ImageSampleLod::Implicit,
                        dref: None,
                        const_offset: None,
                    },
                ),
                inst(
                    None,
                    IrType::Void,
                    IrOp::ImageStore {
                        texture_binding: 0,
                        dim: ImageDim::D2,
                        coords: ValueId(0),
                        sample: None,
                        value: ValueId(1),
                        predicate: None,
                    },
                ),
                inst(None, IrType::Void, IrOp::Return),
            ],
        }];

        assert_eq!(
            reconcile_bindings(&storage_only, &blocks),
            vec![
                fixed_binding(1, 0, ResourceKind::SampledTexture),
                fixed_binding(2, 1, ResourceKind::Sampler),
                fixed_binding(3, 0, ResourceKind::StorageTexture),
            ]
        );
    }
}
