// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use rspirv::dr::{Builder, Operand};
use spirv::{Decoration, MemorySemantics, Scope, Word};
use uvr_shader_core::{IrOp, ResourceRef, ScalarType};

use crate::policy_scan::ResourceHeapStorageKey;
use crate::types::TypeCache;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AtomicSemantics {
    pub(crate) on_write: MemorySemantics,
    pub(crate) on_failed_exchange: MemorySemantics,
}

impl AtomicSemantics {
    pub(crate) const RELAXED: Self = Self {
        on_write: MemorySemantics::RELAXED,
        on_failed_exchange: MemorySemantics::RELAXED,
    };
}

#[derive(Debug, Default)]
pub struct CoherentMemory {
    pub(crate) buffers: BTreeSet<u32>,
    pub(crate) resource_heap_buffers: bool,
    pub(crate) global_memory: bool,
    pub(crate) textures: BTreeSet<u32>,
    pub(crate) resource_heap_images: BTreeSet<ResourceHeapStorageKey>,
}

impl CoherentMemory {
    fn record_buffer(&mut self, buffer: ResourceRef) {
        match buffer {
            ResourceRef::Binding(binding_index) => self.buffers.extend([binding_index]),
            ResourceRef::Heap { .. } => self.resource_heap_buffers = true,
        }
    }

    pub(crate) fn record_op(&mut self, op: &IrOp) {
        match *op {
            IrOp::BufferLoad {
                buffer,
                coherent: true,
                ..
            }
            | IrOp::BufferFormatLoad {
                buffer,
                coherent: true,
                ..
            }
            | IrOp::BufferStore {
                buffer,
                coherent: true,
                ..
            }
            | IrOp::BufferMaskedStore {
                buffer,
                coherent: true,
                ..
            }
            | IrOp::BufferFormatStore {
                buffer,
                coherent: true,
                ..
            }
            | IrOp::BufferAtomic { buffer, .. }
            | IrOp::BufferAtomicCompareExchange { buffer, .. } => self.record_buffer(buffer),
            IrOp::GlobalLoad { coherent: true, .. }
            | IrOp::GlobalStore { coherent: true, .. }
            | IrOp::GlobalAtomic { .. }
            | IrOp::GlobalAtomicCompareExchange { .. } => self.global_memory = true,
            IrOp::ImageLoad {
                texture: ResourceRef::Binding(binding_index),
                coherent: true,
                ..
            }
            | IrOp::ImageStore {
                texture: ResourceRef::Binding(binding_index),
                coherent: true,
                ..
            }
            | IrOp::ImageAtomic {
                texture: ResourceRef::Binding(binding_index),
                ..
            }
            | IrOp::ImageAtomicCompareExchange {
                texture: ResourceRef::Binding(binding_index),
                ..
            } => self.textures.extend([binding_index]),
            _ => {}
        }
    }

    pub(crate) fn storage_classes(&self) -> MemorySemantics {
        let mut classes = MemorySemantics::empty();
        if !self.buffers.is_empty() || self.resource_heap_buffers || self.global_memory {
            classes |= MemorySemantics::UNIFORM_MEMORY;
        }
        if !self.textures.is_empty() || !self.resource_heap_images.is_empty() {
            classes |= MemorySemantics::IMAGE_MEMORY;
        }
        classes
    }

    pub(crate) fn atomic_semantics(&self, scope: Scope) -> AtomicSemantics {
        let classes = self.storage_classes();
        if scope != Scope::Device || classes.is_empty() {
            return AtomicSemantics::RELAXED;
        }
        AtomicSemantics {
            on_write: MemorySemantics::ACQUIRE_RELEASE | classes,
            on_failed_exchange: MemorySemantics::ACQUIRE | classes,
        }
    }
}

pub(crate) fn declare_coherent_word_block(builder: &mut Builder, types: &mut TypeCache) -> Word {
    let u32_ty = types.scalar_ty(builder, ScalarType::U32);
    let struct_id = builder.id();
    let struct_ty = builder.type_struct_id(Some(struct_id), [u32_ty]);
    builder.decorate(struct_ty, Decoration::Block, []);
    builder.member_decorate(struct_ty, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    builder.member_decorate(struct_ty, 0, Decoration::Coherent, []);
    struct_ty
}
