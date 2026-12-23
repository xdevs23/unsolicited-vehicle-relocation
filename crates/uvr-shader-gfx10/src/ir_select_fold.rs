// SPDX-License-Identifier: MIT

use rustc_hash::FxHashMap;
use uvr_shader_core::{
    BinaryOp, BlockId, IrInst, IrModule, IrOp, IrType, ScalarType, UnaryOp, ValueId,
};

use crate::cfg_graph::compute_rpo_from_entry;
use crate::ir_dce::{eliminate_dead_instructions, val_idx};
use crate::ir_select_cse::{CseOp, SimplifyOutcome, cse_key, simplify_inst};
use crate::ir_select_guard::{Guard, compute_demand_guards, rewrite_guarded_uses};
use crate::ssa_rewrite::map_uses_in_op;

#[derive(Clone, Copy)]
enum FoldableDef {
    Const(ScalarType, u64),
    Select {
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
    },
    BoolAnd(ValueId, ValueId),
    BoolNot(ValueId),
    Opaque,
}

#[derive(Clone, Copy)]
struct ValueDef {
    location: InstPosition,
    is_scalar_bool: bool,
    def: FoldableDef,
}

#[derive(Clone, Copy)]
pub(crate) struct InstPosition {
    pub(crate) block: usize,
    pub(crate) inst: usize,
}

#[derive(Default)]
pub(crate) struct ValueGraph {
    order_by_value: Vec<Option<u32>>,
    defs: Vec<ValueDef>,
    replacements: Vec<Option<ValueId>>,
    has_replacements: bool,
}

impl ValueGraph {
    fn reset(&mut self, max_val: usize) {
        self.order_by_value.clear();
        self.order_by_value.resize(max_val, None);
        self.replacements.clear();
        self.replacements.resize(max_val, None);
        self.defs.clear();
        self.has_replacements = false;
    }

    pub(crate) fn def_count(&self) -> usize {
        self.defs.len()
    }

    pub(crate) fn order_of(&self, id: ValueId) -> Option<u32> {
        self.order_by_value.get(val_idx(id)?).copied().flatten()
    }

    pub(crate) fn def_slot(&self, id: ValueId) -> Option<usize> {
        usize::try_from(self.order_of(id)?).ok()
    }

    pub(crate) fn position_of_slot(&self, slot: usize) -> Option<InstPosition> {
        self.defs.get(slot).map(|def| def.location)
    }

    fn def_of(&self, id: ValueId) -> Option<&ValueDef> {
        self.defs.get(self.def_slot(id)?)
    }

    pub(crate) fn is_scalar_bool(&self, id: ValueId) -> bool {
        self.def_of(id).is_some_and(|def| def.is_scalar_bool)
    }

    fn resolve(&self, mut id: ValueId) -> ValueId {
        while let Some(next) = val_idx(id).and_then(|i| self.replacements.get(i).copied().flatten())
        {
            if next == id {
                break;
            }
            id = next;
        }
        id
    }

    fn record_replacement(&mut self, from: ValueId, to: ValueId) {
        let to = self.resolve(to);
        if from == to {
            return;
        }
        if let Some(slot) = val_idx(from).and_then(|i| self.replacements.get_mut(i)) {
            *slot = Some(to);
            self.has_replacements = true;
        }
    }

    pub(crate) fn const_bool(&self, id: ValueId) -> Option<bool> {
        self.const_bits(id, ScalarType::Bool).map(|bits| bits != 0)
    }

    pub(crate) fn const_bits(&self, id: ValueId, expected_scalar: ScalarType) -> Option<u64> {
        match self.def_of(id)?.def {
            FoldableDef::Const(scalar, bits) if scalar == expected_scalar => Some(bits),
            _ => None,
        }
    }

    pub(crate) fn select_of(&self, id: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
        match self.def_of(id)?.def {
            FoldableDef::Select {
                cond,
                if_true,
                if_false,
            } => Some((cond, if_true, if_false)),
            _ => None,
        }
    }

    pub(crate) fn bool_and_of(&self, id: ValueId) -> Option<(ValueId, ValueId)> {
        match self.def_of(id)?.def {
            FoldableDef::BoolAnd(lhs, rhs) => Some((lhs, rhs)),
            _ => None,
        }
    }

    pub(crate) fn bool_not_of(&self, id: ValueId) -> Option<ValueId> {
        match self.def_of(id)?.def {
            FoldableDef::BoolNot(value) => Some(value),
            _ => None,
        }
    }

    pub(crate) fn is_not_of(&self, a: ValueId, b: ValueId) -> bool {
        self.bool_not_of(a) == Some(b) || self.bool_not_of(b) == Some(a)
    }

    pub(crate) fn unwrap_under_pred(&self, mut val: ValueId, pred: ValueId) -> ValueId {
        while let Some((cond, if_true, if_false)) = self.select_of(val) {
            if self.implies_true(pred, cond) {
                val = if_true;
            } else if self.implies_false(pred, cond) {
                val = if_false;
            } else {
                break;
            }
        }
        val
    }

    pub(crate) fn unwrap_under_neg_pred(&self, mut val: ValueId, pred: ValueId) -> ValueId {
        while let Some((cond, _, if_false)) = self.select_of(val) {
            if self.implies_true(cond, pred) {
                val = if_false;
            } else {
                break;
            }
        }
        val
    }

    pub(crate) fn unwrap_under_guard(&self, mut val: ValueId, guard: &Guard) -> ValueId {
        let Guard::Pred(preds) = guard else {
            return val;
        };
        while let Some((cond, if_true, if_false)) = self.select_of(val) {
            if preds.iter().any(|&p| self.implies_true(p, cond)) {
                val = if_true;
            } else if preds.iter().any(|&p| self.implies_false(p, cond)) {
                val = if_false;
            } else {
                break;
            }
        }
        val
    }

    pub(crate) fn ordered_bool_pair(&self, a: ValueId, b: ValueId) -> Option<(ValueId, ValueId)> {
        let oa = self.order_of(a)?;
        let ob = self.order_of(b)?;
        match oa.cmp(&ob) {
            std::cmp::Ordering::Less => Some((a, b)),
            std::cmp::Ordering::Greater => Some((b, a)),
            std::cmp::Ordering::Equal => None,
        }
    }

    fn classify_def(&self, inst: &IrInst) -> FoldableDef {
        let is_defined = |operand: ValueId| self.order_of(operand).is_some();
        let is_bool = inst.result_type == IrType::Scalar(ScalarType::Bool);
        match (&inst.op, inst.result_type) {
            (&IrOp::Const { bits }, IrType::Scalar(scalar)) => FoldableDef::Const(scalar, bits),
            (
                &IrOp::Select {
                    cond,
                    if_true,
                    if_false,
                },
                _,
            ) if self.is_scalar_bool(cond) && is_defined(if_true) && is_defined(if_false) => {
                FoldableDef::Select {
                    cond,
                    if_true,
                    if_false,
                }
            }
            (
                &IrOp::Binary {
                    op: BinaryOp::BitAnd,
                    lhs,
                    rhs,
                },
                _,
            ) if is_bool && is_defined(lhs) && is_defined(rhs) => FoldableDef::BoolAnd(lhs, rhs),
            (
                &IrOp::Unary {
                    op: UnaryOp::Not,
                    value,
                },
                _,
            ) if is_bool && is_defined(value) => FoldableDef::BoolNot(value),
            _ => FoldableDef::Opaque,
        }
    }

    fn record_def(&mut self, location: InstPosition, inst: &IrInst) {
        let Some(value_idx) = inst.result.and_then(val_idx) else {
            return;
        };
        let def = self.classify_def(inst);
        let Ok(order) = u32::try_from(self.defs.len()) else {
            return;
        };
        let Some(slot) = self.order_by_value.get_mut(value_idx) else {
            return;
        };
        *slot = Some(order);
        self.defs.push(ValueDef {
            location,
            is_scalar_bool: inst.result_type == IrType::Scalar(ScalarType::Bool),
            def,
        });
    }
}

fn compute_rpo(module: &IrModule) -> Vec<usize> {
    let max_blk = module
        .blocks
        .iter()
        .filter_map(|b| usize::try_from(b.id.0).ok().map(|i| i.saturating_add(1)))
        .max()
        .unwrap_or(0);
    let mut id_to_idx: Vec<Option<usize>> = vec![None; max_blk];
    for (idx, block) in module.blocks.iter().enumerate() {
        if let Ok(b_idx) = usize::try_from(block.id.0) {
            id_to_idx[b_idx] = Some(idx);
        }
    }
    let lookup = |id: BlockId| {
        usize::try_from(id.0)
            .ok()
            .and_then(|i| id_to_idx.get(i).copied().flatten())
    };
    let Some(entry_idx) = lookup(module.entry_block) else {
        return Vec::new();
    };
    let succs: Vec<Vec<usize>> = module
        .blocks
        .iter()
        .map(|block| {
            let mut out = Vec::new();
            for inst in &block.instructions {
                match inst.op {
                    IrOp::Branch { target } => {
                        if let Some(t) = lookup(target) {
                            out.push(t);
                        }
                    }
                    IrOp::BranchConditional {
                        true_target,
                        false_target,
                        ..
                    } => {
                        for target in [true_target, false_target] {
                            if let Some(t) = lookup(target) {
                                out.push(t);
                            }
                        }
                    }
                    _ => {}
                }
            }
            out
        })
        .collect();
    compute_rpo_from_entry(entry_idx, &succs)
}

fn run_forward_pass(module: &mut IrModule, rpo: &[usize], graph: &mut ValueGraph) -> bool {
    let entry_id = module.entry_block;
    let mut entry_cse: FxHashMap<(IrType, CseOp), ValueId> = FxHashMap::default();
    let mut block_cse: FxHashMap<(IrType, CseOp), ValueId> = FxHashMap::default();
    let mut changed = false;

    for &b_idx in rpo {
        let is_entry = module.blocks[b_idx].id == entry_id;
        block_cse.clear();
        for (i_idx, inst) in module.blocks[b_idx].instructions.iter_mut().enumerate() {
            map_uses_in_op(&mut inst.op, &mut |u| {
                let resolved = graph.resolve(*u);
                if resolved != *u {
                    *u = resolved;
                    changed = true;
                }
            });
            match simplify_inst(graph, inst) {
                SimplifyOutcome::Folded(replacement) => {
                    if let Some(res) = inst.result {
                        graph.record_replacement(res, replacement);
                    }
                    continue;
                }
                SimplifyOutcome::Rewritten => changed = true,
                SimplifyOutcome::Unchanged => {}
            }
            if let Some(res) = inst.result
                && let Some(key) = cse_key(inst.result_type, &inst.op)
            {
                let in_scope = if is_entry {
                    &mut entry_cse
                } else if let Some(&existing) = entry_cse.get(&key) {
                    graph.record_replacement(res, existing);
                    continue;
                } else {
                    &mut block_cse
                };
                let available = *in_scope.entry(key).or_insert(res);
                if available != res {
                    graph.record_replacement(res, available);
                    continue;
                }
            }
            graph.record_def(
                InstPosition {
                    block: b_idx,
                    inst: i_idx,
                },
                inst,
            );
        }
    }

    if graph.has_replacements {
        for inst in module.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
            map_uses_in_op(&mut inst.op, &mut |u| {
                let resolved = graph.resolve(*u);
                if resolved != *u {
                    *u = resolved;
                    changed = true;
                }
            });
        }
    }
    changed
}

pub fn fold_select_chains(module: &mut IrModule) {
    if module.blocks.is_empty() {
        return;
    }
    let max_val = module
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|i| i.result.and_then(val_idx).map(|idx| idx.saturating_add(1)))
        .max()
        .unwrap_or(0);
    if max_val == 0 {
        return;
    }
    let rpo = compute_rpo(module);
    if rpo.is_empty() {
        return;
    }
    let mut graph = ValueGraph::default();
    loop {
        graph.reset(max_val);
        let fwd_changed = run_forward_pass(module, &rpo, &mut graph);
        let guards = compute_demand_guards(module, &graph);
        let bwd_changed = rewrite_guarded_uses(module, &graph, &guards);
        if !fwd_changed && !bwd_changed {
            break;
        }
        eliminate_dead_instructions(module);
    }
}
