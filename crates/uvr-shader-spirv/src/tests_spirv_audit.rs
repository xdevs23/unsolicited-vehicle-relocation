// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, BTreeSet};

use rspirv::dr::{Instruction, Module, Operand};
use spirv::{GlslStd450Op as GLOp, Op, StorageClass, Word};

use crate::tests::decode_spirv_module;

fn op_id(inst: &Instruction, idx: usize) -> Option<Word> {
    match inst.operands.get(idx) {
        Some(&Operand::IdRef(id)) => Some(id),
        _ => None,
    }
}

pub(crate) struct SpirvAudit {
    spv: Module,
    u32_consts: BTreeMap<Word, u32>,
    defs: BTreeMap<Word, Instruction>,
    workgroup_ptrs: BTreeSet<Word>,
    guarded_then: BTreeMap<Word, Word>,
}

impl SpirvAudit {
    pub(crate) fn from_words(words: &[u32]) -> Self {
        let spv = decode_spirv_module(words);
        let u32_types: BTreeSet<Word> = spv
            .types_global_values
            .iter()
            .filter(|i| {
                i.class.opcode == Op::TypeInt
                    && i.operands.first() == Some(&Operand::LiteralBit32(32))
                    && i.operands.get(1) == Some(&Operand::LiteralBit32(0))
            })
            .filter_map(|i| i.result_id)
            .collect();
        let mut u32_consts = BTreeMap::new();
        let mut workgroup_vars = BTreeSet::new();
        for inst in &spv.types_global_values {
            if inst.class.opcode == Op::Constant
                && inst.result_type.is_some_and(|t| u32_types.contains(&t))
                && let (Some(id), Some(&Operand::LiteralBit32(v))) =
                    (inst.result_id, inst.operands.first())
            {
                u32_consts.extend([(id, v)]);
            }
            if inst.class.opcode == Op::Variable
                && inst.operands.first() == Some(&Operand::StorageClass(StorageClass::Workgroup))
                && let Some(id) = inst.result_id
            {
                workgroup_vars.extend([id]);
            }
        }
        let mut defs = BTreeMap::new();
        let mut workgroup_ptrs = BTreeSet::new();
        let mut guarded_then = BTreeMap::new();
        for blk in spv.functions.iter().flat_map(|f| f.blocks.iter()) {
            for inst in &blk.instructions {
                if let Some(id) = inst.result_id {
                    defs.extend([(id, inst.clone())]);
                    if inst.class.opcode == Op::AccessChain
                        && op_id(inst, 0).is_some_and(|base| workgroup_vars.contains(&base))
                    {
                        workgroup_ptrs.extend([id]);
                    }
                }
            }
            if blk.instructions.len() >= 2 {
                let merge = &blk.instructions[blk.instructions.len() - 2];
                let branch = &blk.instructions[blk.instructions.len() - 1];
                if merge.class.opcode == Op::SelectionMerge
                    && branch.class.opcode == Op::BranchConditional
                    && let (Some(cond), Some(then_lbl)) = (op_id(branch, 0), op_id(branch, 1))
                {
                    guarded_then.extend([(then_lbl, cond)]);
                }
            }
        }
        Self {
            spv,
            u32_consts,
            defs,
            workgroup_ptrs,
            guarded_then,
        }
    }

    pub(crate) fn active_predicates(&self, total_threads: u32) -> BTreeSet<Word> {
        let Some(entry) = self.spv.functions.first().and_then(|f| f.blocks.first()) else {
            panic!("missing entry block");
        };
        let active: BTreeSet<Word> = entry
            .instructions
            .iter()
            .filter(|i| {
                i.class.opcode == Op::ULessThan
                    && op_id(i, 1).and_then(|r| self.u32_consts.get(&r)) == Some(&total_threads)
            })
            .filter_map(|i| i.result_id)
            .collect();
        assert_eq!(active.len(), 2, "expected lo/hi ULessThan {total_threads}");
        active
    }

    fn pred_masks_active(&self, id: Word, active: &BTreeSet<Word>) -> bool {
        let Some(def) = self.defs.get(&id) else {
            return false;
        };
        def.class.opcode == Op::LogicalAnd
            && [op_id(def, 0), op_id(def, 1)]
                .into_iter()
                .flatten()
                .any(|x| active.contains(&x))
    }

    pub(crate) fn assert_clamped_to(&self, max_idx: u32) {
        let count = self
            .spv
            .functions
            .iter()
            .flat_map(|f| f.blocks.iter())
            .flat_map(|b| b.instructions.iter())
            .filter(|i| {
                i.class.opcode == Op::ExtInst
                    && i.operands.get(1) == Some(&Operand::LiteralExtInstInteger(GLOp::UMin as u32))
                    && op_id(i, 3).and_then(|r| self.u32_consts.get(&r)) == Some(&max_idx)
            })
            .count();
        assert!(count >= 2, "expected UMin clamp against {max_idx}");
    }

    pub(crate) fn assert_guarded_ops(
        &self,
        active: &BTreeSet<Word>,
    ) -> (usize, usize, usize, usize) {
        let (mut stores, mut img_writes, mut atomics, mut shared_loads) = (0, 0, 0, 0);
        for blk in self.spv.functions.iter().flat_map(|f| f.blocks.iter()) {
            let blk_id = blk.label.as_ref().and_then(|l| l.result_id);
            for inst in &blk.instructions {
                let guarded = match inst.class.opcode {
                    Op::Store => {
                        stores += 1;
                        true
                    }
                    Op::ImageWrite => {
                        img_writes += 1;
                        true
                    }
                    Op::AtomicIAdd => {
                        atomics += 1;
                        true
                    }
                    Op::Load
                        if op_id(inst, 0).is_some_and(|p| self.workgroup_ptrs.contains(&p)) =>
                    {
                        shared_loads += 1;
                        true
                    }
                    _ => false,
                };
                if guarded {
                    let Some(cond) = blk_id.and_then(|id| self.guarded_then.get(&id).copied())
                    else {
                        panic!(
                            "{:?} must be inside OpSelectionMerge/OpBranchConditional",
                            inst.class.opcode
                        );
                    };
                    assert!(
                        active.contains(&cond) || self.pred_masks_active(cond, active),
                        "{:?} must be guarded by padded active predicate",
                        inst.class.opcode
                    );
                }
            }
        }
        (stores, img_writes, atomics, shared_loads)
    }

    pub(crate) fn assert_masked_vote(&self, opcode: Op, active: &BTreeSet<Word>) {
        let mut count = 0usize;
        for inst in self
            .spv
            .functions
            .iter()
            .flat_map(|f| f.blocks.iter())
            .flat_map(|b| b.instructions.iter())
            .filter(|i| i.class.opcode == opcode)
        {
            count += 1;
            let Some(pred) = op_id(inst, 1) else {
                panic!("{opcode:?} missing predicate operand");
            };
            assert!(
                self.pred_masks_active(pred, active),
                "{opcode:?} must mask predicate with OpLogicalAnd against active"
            );
        }
        assert!(count >= 2, "expected lo/hi {opcode:?}");
    }

    pub(crate) fn assert_all_masked(&self, active: &BTreeSet<Word>) {
        let mut count = 0usize;
        for inst in self
            .spv
            .functions
            .iter()
            .flat_map(|f| f.blocks.iter())
            .flat_map(|b| b.instructions.iter())
            .filter(|i| i.class.opcode == Op::GroupNonUniformAll)
        {
            count += 1;
            let Some(pred) = op_id(inst, 1).and_then(|id| self.defs.get(&id)) else {
                panic!("GroupNonUniformAll missing predicate def");
            };
            assert_eq!(pred.class.opcode, Op::LogicalOr);
            let has_not_active = [op_id(pred, 0), op_id(pred, 1)]
                .into_iter()
                .flatten()
                .filter_map(|id| self.defs.get(&id))
                .any(|d| {
                    d.class.opcode == Op::LogicalNot
                        && op_id(d, 0).is_some_and(|a| active.contains(&a))
                });
            assert!(
                has_not_active,
                "GroupNonUniformAll must combine OpLogicalNot(active) via OpLogicalOr"
            );
        }
        assert!(count >= 2, "expected lo/hi GroupNonUniformAll");
    }
}
