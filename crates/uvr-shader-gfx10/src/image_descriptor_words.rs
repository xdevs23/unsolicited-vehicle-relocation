// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::{FxHashMap, FxHashSet};
use uvr_shader_core::{
    BlockId, ImageDim, IrBlock, IrModule, IrOp, IrType, ResourceRef, ScalarType, ValueId,
};

use crate::dense_val::DenseValSet;
use crate::descriptor_index_uses::restore_index_uses;
use crate::image_descriptor_demand::DescriptorWordDemand;
use crate::image_descriptor_dims::{DescriptorAccess, DescriptorAccesses};
use crate::image_descriptor_fields::{DescriptorFetchShape, DescriptorWord, dim_of_slice_reads};
use crate::image_descriptor_word_emitter::{ResolvedKind, ResolvedWord, WordEmitter};
use crate::ir_dce::eliminate_dead_instructions;
use crate::lift::LiftContext;
use crate::lift_bindings::ResourceChoices;
use crate::ssa::RegKey;
use crate::ssa_rewrite::map_uses_in_op;
use crate::texel_reads::ValueUsers;
use crate::texel_walk::ValueDefs;

#[derive(Default)]
pub(crate) struct ImageDescriptorWords {
    word_by_read: BTreeMap<ValueId, (DescriptorWord, DescriptorFetchShape)>,
    index_of_base_word: BTreeMap<ValueId, ValueId>,
    base_word_of_binding: BTreeMap<(u32, DescriptorFetchShape), ValueId>,
    selector_compares: FxHashSet<ValueId>,
    index_values: FxHashMap<ValueId, ValueId>,
    cube_bindings: BTreeSet<u32>,
    cube_heap_indices: Vec<ValueId>,
}

impl ImageDescriptorWords {
    pub(crate) fn is_word_read(&self, value: ValueId) -> bool {
        self.word_by_read.contains_key(&value)
    }

    pub(crate) fn record_selector_compare(&mut self, compare: ValueId) {
        self.selector_compares.extend([compare]);
    }

    pub(crate) fn restore_index_uses(
        &mut self,
        blocks: &mut [IrBlock],
        masked_writes: &mut DenseValSet,
    ) {
        self.index_values = restore_index_uses(
            blocks,
            &self.index_of_base_word,
            &self.selector_compares,
            masked_writes,
        );
        for index in &mut self.cube_heap_indices {
            if let Some(&restored) = self.index_values.get(index) {
                *index = restored;
            }
        }
    }

    pub(crate) fn record_cube_resource(&mut self, resource: &ResourceChoices) {
        match resource {
            ResourceChoices::Bindings(bindings) => {
                self.cube_bindings.extend(bindings.iter().copied());
            }
            ResourceChoices::RootDescriptor(binding) => self.cube_bindings.extend([*binding]),
            ResourceChoices::Heap(index) => self.cube_heap_indices.push(*index),
        }
    }
}

impl LiftContext<'_> {
    fn base_word_read(
        &mut self,
        block: BlockId,
        resource: ResourceRef,
        index: ValueId,
        shape: DescriptorFetchShape,
        read_op: IrOp,
    ) -> ValueId {
        let word_ty = IrType::Scalar(ScalarType::U32);
        let read = match resource {
            ResourceRef::Binding(binding) => *self
                .image_descriptor_words
                .base_word_of_binding
                .entry((binding, shape))
                .or_insert_with(|| self.ssa.push_entry_inst(word_ty, read_op)),
            ResourceRef::Heap { .. } => self.ssa.emit(block, word_ty, read_op),
        };
        self.image_descriptor_words
            .index_of_base_word
            .extend([(read, index)]);
        read
    }

    pub(crate) fn write_descriptor_words(
        &mut self,
        block: BlockId,
        first_sgpr: u8,
        resource: ResourceRef,
        index: ValueId,
        shape: DescriptorFetchShape,
    ) {
        let read_op = match shape {
            DescriptorFetchShape::Resource8 => IrOp::ImageQuerySize {
                texture: resource,
                dim: ImageDim::D2,
                lod: self.ssa.emit_const(ScalarType::U32, 0),
            },
            DescriptorFetchShape::BufferOnly => IrOp::BufferByteLength { buffer: resource },
        };
        for &word in DescriptorWord::fetched_by(shape) {
            let read = if word == DescriptorWord::Zero {
                self.base_word_read(block, resource, index, shape, read_op.clone())
            } else {
                self.ssa
                    .emit(block, IrType::Scalar(ScalarType::U32), read_op.clone())
            };
            self.image_descriptor_words
                .word_by_read
                .extend([(read, (word, shape))]);
            let sgpr = first_sgpr.wrapping_add(word.sgpr_offset());
            self.ssa.write_reg(RegKey::Sgpr(sgpr), block, read);
        }
    }
}

fn resolved_reads(
    module: &IrModule,
    words: &ImageDescriptorWords,
    masked_writes: &DenseValSet,
) -> BTreeMap<ValueId, ResolvedWord> {
    let defs = ValueDefs::of_module(module, masked_writes);
    let users = ValueUsers::of_defs(&defs);
    let live_reads: Vec<(ValueId, DescriptorWord, DescriptorFetchShape)> = words
        .word_by_read
        .iter()
        .filter(|&(&read, _)| defs.inst(read).is_some())
        .map(|(&read, &(word, shape))| (read, word, shape))
        .collect();
    if live_reads.is_empty() {
        return BTreeMap::new();
    }
    let demand = DescriptorWordDemand::of_reads(
        module,
        &defs,
        &users,
        live_reads.iter().map(|&(read, word, _)| (read, word)),
    );
    let accesses = DescriptorAccesses::of_module(
        module,
        |value| words.word_by_read.contains_key(&value),
        &words.cube_bindings,
        &words.cube_heap_indices,
    );
    let slice_bits = |texture: ResourceRef| {
        live_reads
            .iter()
            .filter(|&&(read, word, _)| {
                word == DescriptorWord::Four
                    && defs
                        .inst(read)
                        .is_some_and(|inst| queried_resource(&inst.op) == Some(texture))
            })
            .fold(0, |bits, &(read, _, _)| bits | demand.bits_of(read))
    };
    live_reads
        .iter()
        .copied()
        .filter_map(|(read, word, shape)| {
            let resource = queried_resource(&defs.inst(read)?.op)?;
            let kind = match shape {
                DescriptorFetchShape::BufferOnly => match accesses.access_of(resource) {
                    Some(DescriptorAccess::Image { dim, is_cube }) => {
                        ResolvedKind::Image { dim, is_cube }
                    }
                    Some(DescriptorAccess::Buffer) | None => ResolvedKind::Buffer,
                },
                DescriptorFetchShape::Resource8 => match accesses.access_of(resource) {
                    Some(DescriptorAccess::Image { dim, is_cube }) => {
                        ResolvedKind::Image { dim, is_cube }
                    }
                    Some(DescriptorAccess::Buffer) => ResolvedKind::Buffer,
                    None => ResolvedKind::Image {
                        dim: dim_of_slice_reads(slice_bits(resource)),
                        is_cube: false,
                    },
                },
            };
            Some((
                read,
                ResolvedWord {
                    word,
                    demanded_bits: demand.bits_of(read),
                    address_bits: demand.address_bits_of(read),
                    kind,
                },
            ))
        })
        .collect()
}

const fn queried_resource(op: &IrOp) -> Option<ResourceRef> {
    match *op {
        IrOp::ImageQuerySize { texture, .. } => Some(texture),
        IrOp::BufferByteLength { buffer } => Some(buffer),
        _ => None,
    }
}

impl ImageDescriptorWords {
    fn redundant_index_copies(
        &self,
        module: &IrModule,
        reads: &BTreeMap<ValueId, ResolvedWord>,
    ) -> FxHashMap<ValueId, ValueId> {
        if self.index_values.is_empty() || reads.values().any(ResolvedWord::is_guest_address) {
            return FxHashMap::default();
        }
        let defined: FxHashSet<ValueId> = module
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|inst| inst.result)
            .collect();
        self.index_values
            .iter()
            .filter(|(carrier, _)| {
                !self.index_of_base_word.contains_key(carrier) && defined.contains(carrier)
            })
            .map(|(&carrier, &index_copy)| (index_copy, carrier))
            .collect()
    }

    pub(crate) fn resolve_reads(&self, module: &mut IrModule, masked_writes: &DenseValSet) {
        let reads = resolved_reads(module, self, masked_writes);
        if reads.is_empty() {
            return;
        }
        let next_id = module
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|inst| inst.result)
            .max()
            .map_or(0, |id| id.0.saturating_add(1));
        let mut emitter = WordEmitter::numbered_from(next_id);
        let mut replacements = self.redundant_index_copies(module, &reads);
        for block in &mut module.blocks {
            emitter.replace_reads(block, &reads, &mut replacements);
        }
        for inst in module
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.instructions)
        {
            map_uses_in_op(&mut inst.op, &mut |used| {
                if let Some(&value) = replacements.get(used) {
                    *used = value;
                }
            });
        }
        eliminate_dead_instructions(module);
    }
}
