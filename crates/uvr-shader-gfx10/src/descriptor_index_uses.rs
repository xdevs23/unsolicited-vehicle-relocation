// SPDX-License-Identifier: MIT

use std::collections::BTreeMap;

use rustc_hash::{FxHashMap, FxHashSet};
use uvr_shader_core::{BinaryOp, ComparePredicate, IrBlock, IrInst, IrOp, ResourceRef, ValueId};

use crate::dense_val::DenseValSet;
use crate::ssa_rewrite::map_uses_in_op;
use crate::texel_walk::moves_lane_value;
use crate::uniformity::resource_refs_mut;

const fn copies_whole_words(op: &IrOp) -> bool {
    match op {
        IrOp::Phi { .. }
        | IrOp::Select { .. }
        | IrOp::Bitcast { .. }
        | IrOp::Convert { .. }
        | IrOp::Binary {
            op: BinaryOp::BitOr | BinaryOp::Shl,
            ..
        } => true,
        IrOp::Subgroup { op, .. } => moves_lane_value(*op),
        _ => false,
    }
}

fn heap_index(op: &mut IrOp) -> Option<&mut ValueId> {
    match resource_refs_mut(op).0 {
        Some(ResourceRef::Heap { index, .. }) => Some(index),
        _ => None,
    }
}

struct IndexUses<'a> {
    index_of_base_word: &'a BTreeMap<ValueId, ValueId>,
    selector_compares: &'a FxHashSet<ValueId>,
    carriers: FxHashMap<ValueId, Vec<ValueId>>,
}

impl<'a> IndexUses<'a> {
    fn of_blocks(
        blocks: &[IrBlock],
        index_of_base_word: &'a BTreeMap<ValueId, ValueId>,
        selector_compares: &'a FxHashSet<ValueId>,
    ) -> Self {
        let mut copies_of: FxHashMap<ValueId, Vec<ValueId>> = FxHashMap::default();
        for inst in blocks.iter().flat_map(|block| &block.instructions) {
            if let Some(result) = inst.result.filter(|_| copies_whole_words(&inst.op)) {
                inst.op.visit_uses(&mut |used| {
                    copies_of.entry(used).or_default().push(result);
                });
            }
        }
        let mut carriers: FxHashMap<ValueId, Vec<ValueId>> = FxHashMap::default();
        let mut pending: Vec<ValueId> = index_of_base_word.keys().copied().collect();
        while let Some(source) = pending.pop() {
            for &copy in copies_of.get(&source).map_or(&[][..], Vec::as_slice) {
                let sources = carriers.entry(copy).or_default();
                if sources.is_empty() {
                    pending.push(copy);
                }
                sources.push(source);
            }
        }
        Self {
            index_of_base_word,
            selector_compares,
            carriers,
        }
    }

    fn carries_base_word(&self, value: ValueId) -> bool {
        self.index_of_base_word.contains_key(&value) || self.carriers.contains_key(&value)
    }

    fn compares_descriptors(&self, inst: &IrInst) -> bool {
        let IrOp::Compare {
            predicate,
            lhs,
            rhs,
        } = inst.op
        else {
            return false;
        };
        inst.result
            .is_some_and(|result| self.selector_compares.contains(&result))
            || (matches!(predicate, ComparePredicate::Eq | ComparePredicate::Ne)
                && self.carries_base_word(lhs)
                && self.carries_base_word(rhs))
    }

    fn visit_index_operands(&self, inst: &mut IrInst, mut visit: impl FnMut(&mut ValueId)) {
        if let Some(index) = heap_index(&mut inst.op)
            && self.carries_base_word(*index)
        {
            visit(index);
        }
        if self.compares_descriptors(inst) {
            map_uses_in_op(&mut inst.op, &mut |operand| {
                if self.carries_base_word(*operand) {
                    visit(operand);
                }
            });
        }
    }

    fn index_carriers(&self, blocks: &mut [IrBlock]) -> FxHashSet<ValueId> {
        let mut pending = Vec::new();
        for inst in blocks.iter_mut().flat_map(|block| &mut block.instructions) {
            self.visit_index_operands(inst, |operand| pending.push(*operand));
        }
        let mut needed = FxHashSet::default();
        while let Some(value) = pending.pop() {
            if let Some(sources) = self.carriers.get(&value)
                && needed.insert(value)
            {
                pending.extend(sources.iter().copied());
            }
        }
        needed
    }
}

pub(crate) fn restore_index_uses(
    blocks: &mut [IrBlock],
    index_of_base_word: &BTreeMap<ValueId, ValueId>,
    selector_compares: &FxHashSet<ValueId>,
    masked_writes: &mut DenseValSet,
) -> FxHashMap<ValueId, ValueId> {
    if index_of_base_word.is_empty() {
        return FxHashMap::default();
    }
    let uses = IndexUses::of_blocks(blocks, index_of_base_word, selector_compares);
    let needed = uses.index_carriers(blocks);
    let mut next_id = blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|inst| inst.result)
        .max()
        .map_or(0, |id| id.0.saturating_add(1));
    let mut index_values: FxHashMap<ValueId, ValueId> = index_of_base_word
        .iter()
        .map(|(&word, &index)| (word, index))
        .collect();
    for inst in blocks.iter().flat_map(|block| &block.instructions) {
        if let Some(carrier) = inst.result.filter(|result| needed.contains(result)) {
            let index_copy = ValueId(next_id);
            next_id = next_id.saturating_add(1);
            index_values.extend([(carrier, index_copy)]);
            if masked_writes.contains(carrier) {
                masked_writes.insert(index_copy);
            }
        }
    }
    let to_index = |operand: &mut ValueId| {
        if let Some(&index) = index_values.get(operand) {
            *operand = index;
        }
    };
    for block in blocks {
        let original = std::mem::take(&mut block.instructions);
        block.instructions.reserve(original.len());
        for mut inst in original {
            uses.visit_index_operands(&mut inst, to_index);
            let index_copy = inst
                .result
                .filter(|result| needed.contains(result))
                .and_then(|carrier| index_values.get(&carrier))
                .map(|&index| {
                    let mut op = inst.op.clone();
                    map_uses_in_op(&mut op, &mut |operand| to_index(operand));
                    IrInst {
                        result: Some(index),
                        result_type: inst.result_type,
                        op,
                    }
                });
            block.instructions.push(inst);
            block.instructions.extend(index_copy);
        }
    }
    index_values
}
