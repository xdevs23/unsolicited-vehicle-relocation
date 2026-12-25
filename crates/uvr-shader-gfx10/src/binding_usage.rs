// SPDX-License-Identifier: MIT

use std::collections::BTreeSet;

use bitflags::bitflags;
use rustc_hash::FxHashSet;
use uvr_shader_core::{ExprId, IrBlock, IrOp, ResourceRef, SamplerRef, ValueEquiv, ValueId};

bitflags! {
    #[derive(Default, Clone, Copy)]
    pub(crate) struct SpecialBindingFlags: u8 {
        const SAMPLER_HEAP = 1 << 0;
        const GLOBAL_VA_TABLE = 1 << 1;
        const BUFFER_STRIDE_TABLE = 1 << 2;
        const RESOURCE_HEAP_BUFFERS = 1 << 3;
        const RESOURCE_HEAP_SAMPLED_IMAGES = 1 << 4;
        const RESOURCE_HEAP_STORAGE_IMAGES = 1 << 5;
        const RESOURCE_HEAP_STRIDE_TABLE = 1 << 6;
    }
}

#[derive(Default)]
pub(crate) struct UsedBindings {
    pub(crate) read_buffers: BTreeSet<u32>,
    pub(crate) write_buffers: BTreeSet<u32>,
    pub(crate) byte_length_buffers: BTreeSet<u32>,
    pub(crate) sampled_textures: BTreeSet<u32>,
    pub(crate) loaded_textures: BTreeSet<u32>,
    pub(crate) samplers: BTreeSet<u32>,
    pub(crate) special: SpecialBindingFlags,
    pub(crate) storage_textures: BTreeSet<u32>,
}

impl UsedBindings {
    fn record_heap_buffer(&mut self) {
        self.special.insert(
            SpecialBindingFlags::RESOURCE_HEAP_BUFFERS
                | SpecialBindingFlags::RESOURCE_HEAP_STRIDE_TABLE,
        );
    }

    fn record_buffer_read(&mut self, buffer: ResourceRef) {
        match buffer {
            ResourceRef::Binding(binding_index) => self.read_buffers.extend([binding_index]),
            ResourceRef::Heap { .. } => self.record_heap_buffer(),
        }
    }

    fn record_buffer_write(&mut self, buffer: ResourceRef) {
        match buffer {
            ResourceRef::Binding(binding_index) => self.write_buffers.extend([binding_index]),
            ResourceRef::Heap { .. } => self.record_heap_buffer(),
        }
    }

    fn record_guest_address_lookup(&mut self, buffer: ResourceRef) {
        self.special.insert(SpecialBindingFlags::GLOBAL_VA_TABLE);
        if let ResourceRef::Binding(_) = buffer {
            self.special
                .insert(SpecialBindingFlags::BUFFER_STRIDE_TABLE);
        }
    }

    fn record_element_lookup(&mut self, buffer: ResourceRef) {
        self.special.insert(match buffer {
            ResourceRef::Binding(_) => SpecialBindingFlags::BUFFER_STRIDE_TABLE,
            ResourceRef::Heap { .. } => SpecialBindingFlags::RESOURCE_HEAP_STRIDE_TABLE,
        });
    }
}

fn record_used_op(
    op: &IrOp,
    usage: &mut UsedBindings,
    heap_storage_ids: &mut BTreeSet<ValueId>,
    deferred_heap_reads: &mut Vec<ValueId>,
) {
    match *op {
        IrOp::BufferLoad { buffer, .. } => usage.record_buffer_read(buffer),
        IrOp::BufferByteLength { buffer } => {
            usage.record_buffer_read(buffer);
            if let ResourceRef::Binding(binding_index) = buffer {
                usage.byte_length_buffers.extend([binding_index]);
            }
        }
        IrOp::BufferStride { buffer, .. } => usage.record_element_lookup(buffer),
        IrOp::BufferGuestAddress { buffer } => usage.record_guest_address_lookup(buffer),
        IrOp::BufferFormatLoad { buffer, .. } => {
            usage.record_buffer_read(buffer);
            usage.record_element_lookup(buffer);
        }
        IrOp::BufferFormatStore { buffer, .. } => {
            usage.record_buffer_write(buffer);
            usage.record_element_lookup(buffer);
        }
        IrOp::BufferStore { buffer, .. }
        | IrOp::BufferMaskedStore { buffer, .. }
        | IrOp::BufferAtomic { buffer, .. }
        | IrOp::BufferAtomicCompareExchange { buffer, .. } => usage.record_buffer_write(buffer),
        IrOp::GlobalLoad { .. }
        | IrOp::GlobalStore { .. }
        | IrOp::GlobalAtomic { .. }
        | IrOp::GlobalAtomicCompareExchange { .. } => {
            usage.special.insert(SpecialBindingFlags::GLOBAL_VA_TABLE);
        }
        IrOp::ImageLoad { texture, .. } | IrOp::ImageQuerySize { texture, .. } => match texture {
            ResourceRef::Binding(binding_index) => usage.loaded_textures.extend([binding_index]),
            ResourceRef::Heap { index, .. } => deferred_heap_reads.push(index),
        },
        IrOp::ImageSample {
            texture, sampler, ..
        }
        | IrOp::ImageGather {
            texture, sampler, ..
        }
        | IrOp::ImageQueryLod {
            texture, sampler, ..
        } => {
            match texture {
                ResourceRef::Binding(binding_index) => {
                    usage.sampled_textures.extend([binding_index]);
                }
                ResourceRef::Heap { .. } => usage
                    .special
                    .insert(SpecialBindingFlags::RESOURCE_HEAP_SAMPLED_IMAGES),
            }
            match sampler {
                SamplerRef::Binding(slot) => usage.samplers.extend([slot]),
                SamplerRef::Heap { .. } => usage.special.insert(SpecialBindingFlags::SAMPLER_HEAP),
            }
        }
        IrOp::ImageStore { texture, .. }
        | IrOp::ImageAtomic { texture, .. }
        | IrOp::ImageAtomicCompareExchange { texture, .. } => match texture {
            ResourceRef::Binding(binding_index) => usage.storage_textures.extend([binding_index]),
            ResourceRef::Heap { index, .. } => {
                usage
                    .special
                    .insert(SpecialBindingFlags::RESOURCE_HEAP_STORAGE_IMAGES);
                heap_storage_ids.extend([index]);
            }
        },
        _ => {}
    }
}

pub(crate) fn collect_used_bindings(blocks: &[IrBlock]) -> UsedBindings {
    let mut usage = UsedBindings::default();
    let mut heap_storage_ids: BTreeSet<ValueId> = BTreeSet::new();
    let mut deferred_heap_reads: Vec<ValueId> = Vec::new();
    for block in blocks {
        for inst in &block.instructions {
            record_used_op(
                &inst.op,
                &mut usage,
                &mut heap_storage_ids,
                &mut deferred_heap_reads,
            );
        }
    }
    if deferred_heap_reads.is_empty() {
        return usage;
    }
    let equiv = ValueEquiv::of_blocks(blocks);
    let mut heap_storage_exprs: FxHashSet<ExprId> = FxHashSet::default();
    let mut heap_storage_consts: FxHashSet<u64> = FxHashSet::default();
    for id in heap_storage_ids {
        for source in equiv.joined_sources(id) {
            heap_storage_exprs.extend([equiv.expr_of(source)]);
            if let Some(bits) = equiv.const_uint(source) {
                heap_storage_consts.extend([bits]);
            }
        }
    }
    for index in deferred_heap_reads {
        let is_uav = equiv.joined_sources(index).into_iter().any(|source| {
            heap_storage_exprs.contains(&equiv.expr_of(source))
                || equiv
                    .const_uint(source)
                    .is_some_and(|bits| heap_storage_consts.contains(&bits))
        });
        if !is_uav {
            usage
                .special
                .insert(SpecialBindingFlags::RESOURCE_HEAP_SAMPLED_IMAGES);
        }
    }
    usage
}
