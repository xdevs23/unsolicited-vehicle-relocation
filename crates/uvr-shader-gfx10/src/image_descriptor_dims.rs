// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use rustc_hash::{FxHashMap, FxHashSet};
use uvr_shader_core::{ExprId, ImageDim, IrModule, IrOp, ResourceRef, ValueEquiv, ValueId};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DescriptorAccess {
    Image { dim: ImageDim, is_cube: bool },
    Buffer,
}

#[derive(Default)]
pub(crate) struct DescriptorAccesses {
    equiv: ValueEquiv,
    by_binding: FxHashMap<u32, DescriptorAccess>,
    by_heap_index: FxHashMap<ValueId, DescriptorAccess>,
    by_heap_joined: FxHashMap<ValueId, DescriptorAccess>,
    by_heap_expr: FxHashMap<ExprId, DescriptorAccess>,
}

fn accessed_descriptor(op: &IrOp) -> Option<(ResourceRef, DescriptorAccess)> {
    match *op {
        IrOp::ImageSample { texture, dim, .. }
        | IrOp::ImageGather { texture, dim, .. }
        | IrOp::ImageQueryLod { texture, dim, .. }
        | IrOp::ImageLoad { texture, dim, .. }
        | IrOp::ImageStore { texture, dim, .. }
        | IrOp::ImageAtomic { texture, dim, .. }
        | IrOp::ImageAtomicCompareExchange { texture, dim, .. }
        | IrOp::ImageQuerySize { texture, dim, .. } => Some((
            texture,
            DescriptorAccess::Image {
                dim,
                is_cube: dim == ImageDim::Cube,
            },
        )),
        IrOp::BufferLoad { buffer, .. }
        | IrOp::BufferStride { buffer, .. }
        | IrOp::BufferByteLength { buffer }
        | IrOp::BufferGuestAddress { buffer }
        | IrOp::BufferStore { buffer, .. }
        | IrOp::BufferMaskedStore { buffer, .. }
        | IrOp::BufferFormatLoad { buffer, .. }
        | IrOp::BufferFormatStore { buffer, .. }
        | IrOp::BufferAtomic { buffer, .. }
        | IrOp::BufferAtomicCompareExchange { buffer, .. } => {
            Some((buffer, DescriptorAccess::Buffer))
        }
        _ => None,
    }
}

fn record_first<K: Eq + std::hash::Hash>(
    accesses: &mut FxHashMap<K, DescriptorAccess>,
    descriptor: K,
    access: DescriptorAccess,
) {
    if !accesses.contains_key(&descriptor) {
        accesses.extend([(descriptor, access)]);
    }
}

impl DescriptorAccesses {
    pub(crate) fn of_module(
        module: &IrModule,
        is_word_read: impl Fn(ValueId) -> bool,
        cube_bindings: &BTreeSet<u32>,
        cube_heap_indices: &[ValueId],
    ) -> Self {
        let equiv = ValueEquiv::of_blocks(&module.blocks);
        let mut cube_indices: FxHashSet<ValueId> = FxHashSet::default();
        let mut cube_joined: FxHashSet<ValueId> = FxHashSet::default();
        let mut cube_exprs: FxHashSet<ExprId> = FxHashSet::default();
        for &index in cube_heap_indices {
            cube_indices.extend([index]);
            for source in equiv.joined_sources(index) {
                cube_joined.extend([source]);
                cube_exprs.extend([equiv.expr_of(source)]);
            }
        }
        let mut accesses = Self {
            equiv,
            by_binding: FxHashMap::default(),
            by_heap_index: FxHashMap::default(),
            by_heap_joined: FxHashMap::default(),
            by_heap_expr: FxHashMap::default(),
        };
        for inst in module.blocks.iter().flat_map(|block| &block.instructions) {
            if inst.result.is_some_and(&is_word_read) {
                continue;
            }
            let Some((descriptor, mut access)) = accessed_descriptor(&inst.op) else {
                continue;
            };
            match descriptor {
                ResourceRef::Binding(binding) => {
                    if let DescriptorAccess::Image { is_cube, .. } = &mut access {
                        *is_cube |= cube_bindings.contains(&binding);
                    }
                    record_first(&mut accesses.by_binding, binding, access);
                }
                ResourceRef::Heap { index, .. } => {
                    let mut direct_access = access;
                    if let DescriptorAccess::Image { is_cube, .. } = &mut direct_access {
                        *is_cube |= cube_indices.contains(&index);
                    }
                    record_first(&mut accesses.by_heap_index, index, direct_access);
                    for source in accesses.equiv.joined_sources(index) {
                        let expr = accesses.equiv.expr_of(source);
                        let mut joined_access = access;
                        if let DescriptorAccess::Image { is_cube, .. } = &mut joined_access {
                            *is_cube |= cube_joined.contains(&source);
                        }
                        record_first(&mut accesses.by_heap_joined, source, joined_access);
                        let mut expr_access = access;
                        if let DescriptorAccess::Image { is_cube, .. } = &mut expr_access {
                            *is_cube |= cube_exprs.contains(&expr);
                        }
                        record_first(&mut accesses.by_heap_expr, expr, expr_access);
                    }
                }
            }
        }
        accesses
    }

    pub(crate) fn access_of(&self, descriptor: ResourceRef) -> Option<DescriptorAccess> {
        match descriptor {
            ResourceRef::Binding(binding) => self.by_binding.get(&binding).copied(),
            ResourceRef::Heap { index, .. } => self
                .by_heap_index
                .get(&index)
                .copied()
                .or_else(|| self.by_heap_joined.get(&index).copied())
                .or_else(|| self.by_heap_expr.get(&self.equiv.expr_of(index)).copied())
                .or_else(|| {
                    let sources = self.equiv.joined_sources(index);
                    sources
                        .iter()
                        .find_map(|&source| {
                            self.by_heap_index
                                .get(&source)
                                .or_else(|| self.by_heap_joined.get(&source))
                                .copied()
                        })
                        .or_else(|| {
                            sources.into_iter().find_map(|source| {
                                self.by_heap_expr.get(&self.equiv.expr_of(source)).copied()
                            })
                        })
                }),
        }
    }
}
